"""EXTENDED input set (PGA + Sa,gm(T1) + Arias). Nested record-grouped CV with hyperparameter search inside each outer fold (AJSE R2#5).
Outer: 5-fold, records (all 6 tank analyses of a record) kept together. Inner: 3-fold record-grouped grid search, macro-F1.
Dataset: data/dataset.csv (116 records, 696 analyses). Repetitions: REPS (different record->fold assignments)."""
import sys, warnings, itertools, json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb, mord
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
df = pd.read_csv("data/dataset.csv"); df["rec"] = df.groupby("Model_No").cumcount()
df["Br"] = df.Bracing.map({"No": 0, "Yes": 1})
dd = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ"); eq = [c for c in dd if c.startswith("EQ_")]
im = pd.read_csv("data/im_all.csv").sort_values("pos").reset_index(drop=True)
tank = dd.Model_No.str[-1].astype(int)
dd["Sa"] = [im.loc[r, f"Sagm_T{t}"] for r, t in zip(dd.rec, tank)]; dd["Arias"] = [im.loc[r, "Arias"] for r in dd.rec]
F = ["Number_of_Columns", "Fill_Level", "Br", "Period", "PGA", "Sa", "Arias"] + eq
X = dd[F].astype(float).values; y = (df.Damage_State - 1).values; g = df.rec.values; NR = g.max() + 1

GRID = {
 "RF": [dict(n_estimators=n, max_depth=d, min_samples_leaf=l) for n in (200, 500) for d in (5, 10, None) for l in (1, 3, 5)],
 "XGBoost": [dict(max_depth=d, learning_rate=lr, n_estimators=n) for d in (3, 4, 6) for lr in (0.05, 0.1) for n in (100, 200)],
 "MultinomialLR": [dict(C=c) for c in (0.1, 1, 10)],
 "OrdinalLR": [dict(alpha=a) for a in (0.1, 1, 10)],
}
def build(name, p, seed):
    if name == "RF": return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1, **p)
    if name == "XGBoost": return xgb.XGBClassifier(objective="multi:softprob", subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=1, **p)
    if name == "MultinomialLR": return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", **p))
    return make_pipeline(StandardScaler(), mord.LogisticAT(**p))
def fitpred(name, m, Xtr, ytr, Xte):
    if name == "XGBoost": m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else: m.fit(Xtr, ytr)
    return m.predict(Xte)
def mf1(yt, yp): return f1_score(yt, yp, average="macro", labels=range(5))

def inner_select(name, tr_idx, seed):
    recs = np.unique(g[tr_idx]); rng = np.random.RandomState(seed + 7); rng.shuffle(recs)
    fold_of = {r: i % 3 for i, r in enumerate(recs)}; gf = np.array([fold_of[r] for r in g[tr_idx]])
    best, bs = None, -1
    for p in GRID[name]:
        sc = []
        for k in range(3):
            tr = tr_idx[gf != k]; va = tr_idx[gf == k]
            sc.append(mf1(y[va], fitpred(name, build(name, p, seed), X[tr], y[tr], X[va])))
        if np.mean(sc) > bs: bs, best = np.mean(sc), p
    return best

def outer_fold(name, rep, k, gfold):
    te = np.where(gfold == k)[0]; tr = np.where(gfold != k)[0]
    best = inner_select(name, tr, rep)
    yp = fitpred(name, build(name, best, rep), X[tr], y[tr], X[te])
    return te, yp, best

rows = []; chosen = []
for rep in range(REPS):
    rng = np.random.RandomState(rep); perm = rng.permutation(NR); fo = np.empty(NR, int); fo[perm] = np.arange(NR) % 5; gfold = fo[g]
    for name in GRID:
        res = Parallel(n_jobs=4)(delayed(outer_fold)(name, rep, k, gfold) for k in range(5))
        oof = np.zeros(len(y), int)
        for te, yp, best in res: oof[te] = yp; chosen.append(dict(rep=rep, model=name, params=json.dumps(best, default=str)))
        rows.append(dict(rep=rep, model=name, acc=accuracy_score(y, oof), bal=balanced_accuracy_score(y, oof), mf1=mf1(y, oof), mcc=matthews_corrcoef(y, oof)))
        print(rep, name, {k: round(v, 3) for k, v in rows[-1].items() if k not in ("rep", "model")}, flush=True)
pd.DataFrame(rows).to_csv("results/nested_cv_ext.csv", index=False)
pd.DataFrame(chosen).to_csv("results/nested_cv_ext_params.csv", index=False)
print(pd.DataFrame(rows).groupby("model")[["acc", "bal", "mf1", "mcc"]].agg(["mean", "std"]).round(3).to_string())
