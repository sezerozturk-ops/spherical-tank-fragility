"""Record-grouped CV, leave-one-tank-out, repeated CV spread (AJSE R1#1,#2,#4; R2#1)."""
import sys, warnings, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold, GroupKFold
import xgboost as xgb, mord
warnings.filterwarnings("ignore")

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
D = "data/dataset.csv"
df = pd.read_csv(D)
df["rec"] = df.groupby("Model_No").cumcount()          # same position = same ground-motion record (verified)
df["Bracing_enc"] = df.Bracing.map({"No": 0, "Yes": 1})
dd = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ")
eq = [c for c in dd.columns if c.startswith("EQ_")]
F = ["Number_of_Columns", "Fill_Level", "Bracing_enc", "Period", "PGA"] + eq
X = dd[F].astype(float).values; y = (df.Damage_State - 1).values
g = df.rec.values; tank = df.Model_No.values

def models(seed):
    return {
     "RF": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=2),
     "XGBoost": xgb.XGBClassifier(objective="multi:softprob", max_depth=4, learning_rate=0.1, n_estimators=200, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=2),
     "MultinomialLR": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")),
     "OrdinalLR": make_pipeline(StandardScaler(), mord.LogisticAT(alpha=1.0)),
    }

def fit_pred(name, m, Xtr, ytr, Xte):
    if name == "XGBoost":
        from sklearn.utils.class_weight import compute_sample_weight
        m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        m.fit(Xtr, ytr)
    return m.predict(Xte)

def metrics(yt, yp):
    return dict(acc=accuracy_score(yt, yp), bal=balanced_accuracy_score(yt, yp),
                mf1=f1_score(yt, yp, average="macro", labels=range(5)), mcc=matthews_corrcoef(yt, yp))

rows = []
rng = np.random.RandomState(0)
for r in range(REPS):
    # (a) random stratified 5-fold (row-level, leaky)  (b) record-grouped 5-fold (random record->fold assignment)
    perm = rng.permutation(120); fold_of_rec = np.empty(120, int); fold_of_rec[perm] = np.arange(120) % 5
    gfold = fold_of_rec[g]
    skf = StratifiedKFold(5, shuffle=True, random_state=r)
    for scheme in ["random", "grouped"]:
        oof = {n: np.zeros(len(y), int) for n in models(0)}
        splits = skf.split(X, y) if scheme == "random" else [(np.where(gfold != k)[0], np.where(gfold == k)[0]) for k in range(5)]
        for tr, te in splits:
            for n, m in models(r).items():
                oof[n][te] = fit_pred(n, m, X[tr], y[tr], X[te])
        for n in oof:
            rows.append(dict(rep=r, scheme=scheme, model=n, **metrics(y, oof[n])))
    print("rep", r, "done", flush=True)
cv = pd.DataFrame(rows)
summ = cv.groupby(["scheme", "model"])[["acc", "bal", "mf1", "mcc"]].agg(["mean", "std"]).round(3)
print(summ.to_string())
cv.to_csv("results/cv_repeated.csv", index=False)

# Leave-one-tank-out (all records of one tank held out; trained on other 5 tanks)
lt = []
for t in sorted(set(tank)):
    te = tank == t
    for n, m in models(42).items():
        yp = fit_pred(n, m, X[~te], y[~te], X[te])
        lt.append(dict(tank=t, model=n, **metrics(y[te], yp)))
lt = pd.DataFrame(lt); lt.to_csv("results/loto.csv", index=False)
print(lt.pivot(index="tank", columns="model", values="bal").round(3).to_string())
print(lt.groupby("model")[["acc", "bal", "mf1"]].mean().round(3).to_string())
