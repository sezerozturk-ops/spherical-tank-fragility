import sys;sys.path.insert(0,'/home/claude')
import numpy as np,pandas as pd,zipfile,io,re
from sa import sdof_sa,T
U='/mnt/user-data/uploads/'
def asc(path_or_bytes):
    L=(open(path_or_bytes,errors='ignore').read() if isinstance(path_or_bytes,str) else path_or_bytes.decode(errors='ignore')).splitlines()
    dt=0.01
    for l in L:
        if l.startswith('SAMPLING_INTERVAL_S'): dt=float(l.split(':')[1])
    x=[];
    for l in L:
        if re.match(r'^\s*[-+0-9.eE]+\s*$',l): x.append(float(l))
    return np.array(x),dt
def xl(f,cols,sheet='Time Series',skip=2):
    d=pd.read_excel(U+f,sheet_name=sheet,header=None,skiprows=skip,usecols=cols);return d
rec={}
for pos,st,f in ((107,'2708','d67b6084-Antep_Islahiye_2708.xlsx'),(109,'2718','bad5bd09-Antep-Islahiye-2718.xlsx'),(110,'3126','3f5128d1-Hatay_Antakya_3126-Vs30350-sitec.xlsx'),(111,'3129','c0faa648-Hatay_Defne-3129-PGA1205.xlsx'),(116,'3123','1935b2fd-Hatay_Antakya-3123-PGA581.xlsx')):
    d=xl(f,[0,1,14]);rec[pos]=(st,d[1].astype(float).values,d[14].astype(float).values,0.01)
# 2712: window from 30 s
E=xl('21c1e9af-1794390891142_2712.xlsx',[1,2],'E-W');N=xl('21c1e9af-1794390891142_2712.xlsx',[1,2],'N-S')
t=E[1].astype(float).values;k=t>=30
rec[108]=('2712',E[2].astype(float).values[k],N[2].astype(float).values[k],0.01)
for pos,st,ext in ((112,'3137','dat'),(113,'3139','asc'),(114,'4615','dat')):
    import glob
    fe=glob.glob(U+f'*_{st}_*Acc_E.{ext}')[0];fn=glob.glob(U+f'*_{st}_*Acc_N.{ext}')[0]
    (a,dt),(b,_)=asc(fe),asc(fn);rec[pos]=(st,a,b,dt)
z=zipfile.ZipFile(glob.glob(U+'*NAR.zip')[0]);fs=z.namelist();print(fs)
fe=[f for f in fs if f.endswith('_E.asc') or '_E.' in f][0];fn=[f for f in fs if '_N.' in f][0]
(a,dt),(b,_)=asc(z.read(fe)),asc(z.read(fn));rec[115]=('NAR',a,b,dt)
rows=[]
for pos,(st,a,b,dt) in sorted(rec.items()):
    S=np.array([sdof_sa(a/981*9.81,dt)/9.81,sdof_sa(b/981*9.81,dt)/9.81])
    row=dict(pos=pos,station=st,PGA_h=max(abs(a).max(),abs(b).max())/981,dt=dt,npts=len(a))
    for j in range(6): row[f'Sagm_T{j+1}']=float(np.sqrt(S[0,j]*S[1,j]));row[f'Samax_T{j+1}']=float(S[:,j].max())
    rows.append(row);print(pos,st,round(row['PGA_h'],4),round(row['Sagm_T1'],3),flush=True)
pd.DataFrame(rows).to_csv('/tmp/rec/sa_maras.csv',index=False)
