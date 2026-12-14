"""Fragility from record-grouped OOF predictions: hard vs soft; theta/beta with bootstrap CI (AJSE R1#3, R2#1,#4,#6)."""
import warnings, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")
D = "data/dataset.csv"
df = pd.read_csv(D); df["rec"] = df.groupby("Model_No").cumcount()
df["Bracing_enc"] = df.Bracing.map({"No": 0, "Yes": 1})
dd = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ"); eq = [c for c in dd if c.startswith("EQ_")]
F = ["Number_of_Columns", "Fill_Level", "Bracing_enc", "Period", "PGA"] + eq
X = dd[F].astype(float).values; y = (df.Damage_State - 1).values; g = df.rec.values

def mk(name, seed):
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=2)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))

def grouped_oof_proba(name, seed=42, k=10):
    rng = np.random.RandomState(seed); perm = rng.permutation(120); f = np.empty(120, int); f[perm] = np.arange(120) % k
    gf = f[g]; P = np.zeros((len(y), 5))
    for j in range(k):
        te = gf == j; m = mk(name, seed).fit(X[~te], y[~te]); P[te] = m.predict_proba(X[te])
    return P

def fit(pga, p):
    """MLE lognormal; p may be 0/1 (hard) or soft in [0,1]. Returns theta, beta."""
    s = p.sum()
    if s < 1e-6 or s > len(p) - 1e-6 or (np.all(p <= 0) or np.all(p >= 1)): return np.nan, np.nan
    def nll(q):
        th, be = np.exp(q); F_ = np.clip(norm.cdf(np.log(pga / th) / be), 1e-9, 1 - 1e-9)
        return -np.sum(p * np.log(F_) + (1 - p) * np.log(1 - F_))
    best = None
    for b0 in (0.2, 0.5, 1.0):
        r = minimize(nll, [np.log(np.median(pga)), np.log(b0)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
        if best is None or r.fun < best.fun: best = r
    return tuple(np.exp(best.x))

def boot(pga, p, B=300, seed=0):
    rng = np.random.RandomState(seed); n = len(pga); T = []; Bt = []
    for _ in range(B):
        i = rng.randint(0, n, n); th, be = fit(pga[i], p[i]); T.append(th); Bt.append(be)
    T = np.array(T); Bt = np.array(Bt)
    return np.nanpercentile(T, [2.5, 97.5]), np.nanpercentile(Bt, [2.5, 97.5])

out = []
for name in ["RF", "MLR"]:
    P = grouped_oof_proba(name)
    hard = P.argmax(1); print(name, "grouped-OOF acc", (hard == y).mean().round(3), flush=True)
    for t in sorted(df.Model_No.unique()):
        s = (df.Model_No == t).values; pga = df.PGA.values[s]
        for k in (1, 2, 3, 4):     # DS>=k+1
            fe = (y[s] >= k).astype(float); mh = (hard[s] >= k).astype(float); ms = P[s][:, k:].sum(1)
            row = dict(model=name, tank=t, DS=f"DS{k+1}", n_exc_FE=int(fe.sum()))
            for lab, p in (("FE", fe), ("hard", mh), ("soft", ms)):
                th, be = fit(pga, p); row[f"theta_{lab}"] = th; row[f"beta_{lab}"] = be
                if lab != "hard" and not np.isnan(th):
                    (tl, tu), (bl, bu) = boot(pga, p, B=200)
                    row.update({f"theta_{lab}_lo": tl, f"theta_{lab}_hi": tu, f"beta_{lab}_lo": bl, f"beta_{lab}_hi": bu})
            out.append(row)
    print(name, "done", flush=True)
r = pd.DataFrame(out); r.to_csv("results/fragility_grouped.csv", index=False)
pd.set_option("display.width", 250)
v = r.dropna(subset=["theta_FE", "theta_hard", "theta_soft"]).copy()
for lab in ("hard", "soft"):
    v[f"dth_{lab}"] = (v[f"theta_{lab}"] / v.theta_FE - 1) * 100
    v[f"dbe_{lab}"] = (v[f"beta_{lab}"] / v.beta_FE - 1) * 100
for name, s in v.groupby("model"):
    print(f"\n== {name}: valid cases n={len(s)}")
    for lab in ("hard", "soft"):
        print(f"{lab}: mean|dTheta|={s[f'dth_{lab}'].abs().mean():.1f}%  mean|dBeta|={s[f'dbe_{lab}'].abs().mean():.1f}%  "
              f"signed dBeta mean={s[f'dbe_{lab}'].mean():.1f}%  ML beta<FE in {(s[f'dbe_{lab}']<0).sum()}/{len(s)}")
print(r.round(3).to_string())
