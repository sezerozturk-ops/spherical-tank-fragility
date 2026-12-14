"""Per-class performance of RF, main input set (tank params + PGA + Sa,gm(T1) + Arias + earthquake type), record-grouped 5-fold,
10 repetitions (as grouped scheme of cv_rep.csv); RF fixed hyperparameters (300, depth 10, leaf 3, balanced). Metrics pooled over out-of-fold predictions per repetition, then averaged."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix, matthews_corrcoef, accuracy_score, balanced_accuracy_score, f1_score
D=""
df=pd.read_csv(D+"data/dataset.csv"); df["rec"]=df.groupby("Model_No").cumcount(); df["Br"]=df.Bracing.map({"No":0,"Yes":1})
dd=pd.get_dummies(df,columns=["Earthquake_Type"],prefix="EQ",dtype=float); eq=[c for c in dd if c.startswith("EQ_")]
im=pd.read_csv(D+"data/im_all.csv").sort_values("pos").reset_index(drop=True); tank=dd.Model_No.str[-1].astype(int)
dd["Sa"]=[im.loc[r,f"Sagm_T{t}"] for r,t in zip(dd.rec,tank)]; dd["Arias"]=[im.loc[r,"Arias"] for r in dd.rec]
F=["Number_of_Columns","Fill_Level","Br","Period","PGA","Sa","Arias"]+eq
X=dd[F].astype(float).values; y=(df.Damage_State-1).values; g=df.rec.values; NR=g.max()+1
PC=[];AU=[];CM=[];OV=[]
rng=np.random.RandomState(0)
for rep in range(10):
    perm=rng.permutation(NR); fo=np.empty(NR,int); fo[perm]=np.arange(NR)%5; gf=fo[g]
    P=np.zeros((len(y),5))
    for k in range(5):
        te=gf==k; m=RandomForestClassifier(300,max_depth=10,min_samples_leaf=3,class_weight="balanced",random_state=rep,n_jobs=2).fit(X[~te],y[~te])
        P[te]=m.predict_proba(X[te])
    yp=P.argmax(1)
    p,r,f,s=precision_recall_fscore_support(y,yp,labels=range(5),zero_division=0); PC.append(np.c_[p,r,f])
    AU.append([roc_auc_score((y==c).astype(int),P[:,c]) for c in range(5)]); CM.append(confusion_matrix(y,yp,labels=range(5)))
    OV.append([accuracy_score(y,yp),balanced_accuracy_score(y,yp),f1_score(y,yp,average="macro"),matthews_corrcoef(y,yp)])
PC=np.mean(PC,0);AU=np.mean(AU,0);CM=np.mean(CM,0);OV=np.array(OV)
sup=np.bincount(y,minlength=5)
out=pd.DataFrame({"DS":[f"DS{i+1}" for i in range(5)],"precision":PC[:,0],"recall":PC[:,1],"f1":PC[:,2],"auroc":AU,"support":sup})
out.to_csv(D+"results/rf_perclass.csv",index=False); pd.DataFrame(CM).to_csv(D+"results/rf_confusion_mean.csv",index=False)
print(out.round(3).to_string()); print("macro AUROC",AU.mean().round(3)); print(np.round(CM,1))
print("overall mean/sd acc,bal,mf1,mcc",OV.mean(0).round(3),OV.std(0).round(3))
