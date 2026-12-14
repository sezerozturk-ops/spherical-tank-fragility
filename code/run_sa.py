import sys;sys.path.insert(0,'/home/claude')
import numpy as np,pandas as pd,os
from sa import sdof_sa,T
from idx_read import read_at2
d=pd.read_pickle('/tmp/rec/idx.pkl');m=pd.read_csv('/tmp/rec/match0.csv');m=m[m['diff']<1e-4]
rows=[]
for _,r in m.iterrows():
    g=d[(d.rsn==r.rsn)];h=g[~g.comp.str.contains('UP|DWN|DOWN|-V|V$',regex=True)]
    assert len(h)==2,(r.rsn,list(g.comp))
    S=[];P=[];pgv=[]
    for _,c in h.iterrows():
        x,dt=read_at2(c.path);S.append(sdof_sa(x*9.81,dt)/9.81);P.append(abs(x).max())
        vf=c.path.replace('.AT2','.VT2')
        if os.path.exists(vf):
            L=open(vf,errors='ignore').read().splitlines();import re
            n=int(re.search(r'NPTS=\s*(\d+)',L[3])[1]);v=np.array([float(t) for l in L[4:] for t in l.split()])[:n];pgv.append(abs(v).max())
    S=np.array(S);row=dict(pos=int(r.pos),rsn=r.rsn,PGA_h=max(P),PGV_h=max(pgv) if pgv else np.nan,dt=dt)
    for j,t in enumerate(T):
        row[f'Sagm_T{j+1}']=float(np.sqrt(S[0,j]*S[1,j]));row[f'Samax_T{j+1}']=float(S[:,j].max())
    rows.append(row);print(r.pos,r.rsn,flush=True)
pd.DataFrame(rows).to_csv('/tmp/rec/sa_peer.csv',index=False)
