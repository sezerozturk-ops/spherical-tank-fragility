import warnings, numpy as np, pandas as pd, sys
warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import xgboost as xgb, mord
from sklearn.utils.class_weight import compute_sample_weight
R=""
df=pd.read_csv(R+"data/dataset.csv"); df["pos"]=df.groupby("Model_No").cumcount()+1
im=pd.read_csv(R+"data/im_all.csv"); df=df.merge(im[["pos","Arias"]+[f"Sagm_T{k}" for k in range(1,7)]],on="pos")
df["k"]=df.Model_No.str.extract(r"(\d)")[0].astype(int); df["Sa"]=[r[f"Sagm_T{r.k}"] for _,r in df.iterrows()]
df["lnSa"]=np.log(df.Sa); df["lnAr"]=np.log(df.Arias); df["DS"]=df.Damage_State.astype(str).str.extract(r"(\d)")[0].astype(int)
df["rec"]=df.pos-1; df["Bracing_enc"]=df.Bracing.map({"No":0,"Yes":1})
dd=pd.get_dummies(df,columns=["Earthquake_Type"],prefix="EQ"); eq=[c for c in dd.columns if c.startswith("EQ_")]
F=["Number_of_Columns","Fill_Level","Bracing_enc","Period","PGA","lnSa","lnAr"]+eq
X=dd[F].astype(float).values; y=(df.DS-1).values; g=df.rec.values
cat=df.Earthquake_Type.values
def models(s):
    return {"RF":RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_leaf=3,class_weight="balanced",random_state=s,n_jobs=4),
     "XGBoost":xgb.XGBClassifier(objective="multi:softprob",max_depth=4,learning_rate=0.1,n_estimators=200,subsample=0.8,colsample_bytree=0.8,random_state=s,n_jobs=4),
     "MultinomialLR":make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000,class_weight="balanced")),
     "OrdinalLR":make_pipeline(StandardScaler(),mord.LogisticAT(alpha=1.0))}
REPS=10; rng=np.random.RandomState(0); out=[]
for r in range(REPS):
    perm=rng.permutation(116); fr=np.empty(116,int); fr[perm]=np.arange(116)%5; gf=fr[g]
    oof={n:np.zeros(len(y),int) for n in models(0)}
    for k in range(5):
        tr=np.where(gf!=k)[0]; te=np.where(gf==k)[0]
        for n,m in models(r).items():
            if n=="XGBoost": m.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr]))
            else: m.fit(X[tr],y[tr])
            oof[n][te]=m.predict(X[te])
    for n,p in oof.items():
        for c in np.unique(cat):
            i=cat==c
            out.append(dict(rep=r,model=n,cat=c,n=i.sum(),acc=accuracy_score(y[i],p[i]),within1=np.mean(abs(y[i]-p[i])<=1),mae=np.mean(abs(y[i]-p[i])),
              bal=balanced_accuracy_score(y[i],p[i])))
        i=np.ones(len(y),bool); out.append(dict(rep=r,model=n,cat="ALL",n=len(y),acc=accuracy_score(y,p),within1=np.mean(abs(y-p)<=1),mae=np.mean(abs(y-p)),bal=balanced_accuracy_score(y,p)))
    print("rep",r,flush=True)
o=pd.DataFrame(out); o.to_csv("results/cat_cv.csv",index=False)
s=o.groupby(["model","cat"])[["n","acc","within1","mae","bal"]].agg({"n":"first","acc":["mean","std"],"within1":"mean","mae":"mean","bal":"mean"}).round(3)
print(s.to_string())
print(pd.crosstab(cat,y+1))
