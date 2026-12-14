"""Feature importance on the 116-record dataset (696 analyses). RF (300 trees, depth 10, leaf 3, balanced).
Gini: model fitted on all data. Permutation + SHAP: out-of-fold, record-grouped 5-fold (all six analyses of a record in one fold), 3 repetitions,
permutation = macro-F1 drop on the held-out fold, 30 repeats. EQ one-hot dummies reported individually and summed."""
import numpy as np, pandas as pd, shap, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
df=pd.read_csv("data/dataset.csv"); df["rec"]=df.groupby("Model_No").cumcount()
df["Bracing_enc"]=df.Bracing.map({"No":0,"Yes":1})
dd=pd.get_dummies(df,columns=["Earthquake_Type"],prefix="EQ",dtype=float); eq=[c for c in dd if c.startswith("EQ_")]
F=["Number_of_Columns","Fill_Level","Bracing_enc","Period","PGA"]+eq
X=dd[F].astype(float); y=(df.Damage_State-1).values; g=df.rec.values; NR=g.max()+1
mk=lambda s: RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_leaf=3,class_weight="balanced",random_state=s,n_jobs=2)
gini=pd.Series(mk(0).fit(X,y).feature_importances_,index=F)
P=[];S=[]
for rep in range(3):
    rng=np.random.RandomState(rep); perm=rng.permutation(NR); fo=np.empty(NR,int); fo[perm]=np.arange(NR)%5; gf=fo[g]
    pk=np.zeros(len(F)); sk=np.zeros(len(F)); n=0
    for k in range(5):
        te=gf==k; m=mk(rep).fit(X[~te],y[~te])
        pi=permutation_importance(m,X[te],y[te],n_repeats=30,random_state=rep,scoring="f1_macro",n_jobs=2)
        pk+=pi.importances_mean*te.sum()
        sv=np.array(shap.TreeExplainer(m).shap_values(X[te]))
        a=np.abs(sv).mean(axis=(0,2)) if sv.ndim==3 and sv.shape[0]==te.sum() else np.abs(sv).mean(axis=(0,1)) if sv.ndim==3 else np.abs(sv).mean(0)
        sk+=a*te.sum(); n+=te.sum()
    P.append(pk/n); S.append(sk/n)
res=pd.DataFrame({"gini":gini,"perm_mean":np.mean(P,0),"perm_sd":np.std(P,0),"shap_mean":np.mean(S,0),"shap_sd":np.std(S,0)},index=F)
res.to_csv("results/importance_grouped.csv")
print(res.round(4).to_string())
agg=res.copy(); agg.loc["EQ(sum)"]=res.loc[eq].sum(); agg=agg.drop(eq)
for c in ("gini","perm_mean","shap_mean"): print(c, agg[c].rank(ascending=False).astype(int).to_dict())
