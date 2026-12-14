"""Final-dataset fragility (116 records, 696 analyses), IM = PGA: FE vs ML (hard, soft) with bootstrap CIs over records.
Bootstrap: records resampled within each tank (one analysis per record per tank). OOF probabilities are held fixed in the bootstrap
(classifier-training variance is NOT included). AJSE R2#6."""
import warnings, sys, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
D = "data/dataset.csv"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 300
df = pd.read_csv(D); df["rec"] = df.groupby("Model_No").cumcount(); NR = df.rec.nunique()
df["Bracing_enc"] = df.Bracing.map({"No": 0, "Yes": 1})
dd = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ"); eq = [c for c in dd if c.startswith("EQ_")]
F = ["Number_of_Columns", "Fill_Level", "Bracing_enc", "Period", "PGA"] + eq
X = dd[F].astype(float).values; y = (df.Damage_State - 1).values; g = df.rec.values

def mk(name, seed):
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))

def oof(name, seed=42, k=10):
    rng = np.random.RandomState(seed); perm = rng.permutation(NR); f = np.empty(NR, int); f[perm] = np.arange(NR) % k
    gf = f[g]; P = np.zeros((len(y), 5))
    for j in range(k):
        te = gf == j; P[te] = mk(name, seed).fit(X[~te], y[~te]).predict_proba(X[te])
    return P

def fit(pga, p):
    if p.sum() < 1e-6 or p.sum() > len(p) - 1e-6: return np.nan, np.nan
    def nll(q):
        th, be = np.exp(q); F_ = np.clip(norm.cdf(np.log(pga / th) / be), 1e-9, 1 - 1e-9)
        return -np.sum(p * np.log(F_) + (1 - p) * np.log(1 - F_))
    best = None
    for b0 in (0.2, 0.5, 1.0):
        r = minimize(nll, [np.log(np.median(pga)), np.log(b0)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
        if best is None or r.fun < best.fun: best = r
    return tuple(np.exp(best.x))

def boot(pga, p, seed=0):
    rng = np.random.RandomState(seed); n = len(pga); T = []; Bt = []
    for _ in range(B):
        i = rng.randint(0, n, n); th, be = fit(pga[i], p[i]); T.append(th); Bt.append(be)
    T = np.array(T); Bt = np.array(Bt)
    if np.isnan(T).all(): return (np.nan, np.nan), (np.nan, np.nan), 0
    return np.nanpercentile(T, [2.5, 97.5]), np.nanpercentile(Bt, [2.5, 97.5]), int(np.isnan(T).sum())

def case(name, P, t, k):
    s = (df.Model_No == t).values; pga = df.PGA.values[s]
    fe = (y[s] >= k).astype(float); mh = (P[s].argmax(1) >= k).astype(float); ms = P[s][:, k:].sum(1)
    row = dict(model=name, tank=t, DS=f"DS{k+1}", n=int(s.sum()), n_exc_FE=int(fe.sum()), n_non_FE=int(len(fe) - fe.sum()))
    for lab, p in (("FE", fe), ("hard", mh), ("soft", ms)):
        th, be = fit(pga, p); row[f"theta_{lab}"] = th; row[f"beta_{lab}"] = be
        if not np.isnan(th) and lab != "hard":
            (tl, tu), (bl, bu), nfail = boot(pga, p)
            row.update({f"theta_{lab}_lo": tl, f"theta_{lab}_hi": tu, f"beta_{lab}_lo": bl, f"beta_{lab}_hi": bu, f"boot_fail_{lab}": nfail})
    return row

out = []
for name in ["RF", "MLR"]:
    P = oof(name); print(name, "grouped-OOF acc", ((P.argmax(1)) == y).mean().round(3), flush=True)
    jobs = [(t, k) for t in sorted(df.Model_No.unique()) for k in (1, 2, 3, 4)]
    out += Parallel(n_jobs=4)(delayed(case)(name, P, t, k) for t, k in jobs)
r = pd.DataFrame(out); r.to_csv("results/fragility_ci.csv", index=False)
print("saved", len(r))
