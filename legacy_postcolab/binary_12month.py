"""Exploratory 365-day binary benchmark with IPCW weighted training and evaluation.
Patients censored before/at 365 days are unknown, not treated as survivors.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True,type=Path);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()));import extension as ex
O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);ex.O=O;TAU=365.;grid=[.01,.1,1.,10.]
def G(ref,q):
 t=ref.time.to_numpy();e=ref.event.to_numpy();u,inv,c=np.unique(t,return_inverse=True,return_counts=True);risk=len(t)-np.r_[0,np.cumsum(c)[:-1]];events=np.bincount(inv,weights=e);cens=c-events;den=risk-events;return np.r_[1.,np.cumprod(1-np.divide(cens,den,out=np.zeros_like(cens,dtype=float),where=den>0))][np.searchsorted(u,q,side='right')]
def weights(ref,d):
 t=d.time.to_numpy();case=(t<=TAU)&d.event.eq(1).to_numpy();ctrl=t>TAU;valid=case|ctrl;gg=G(ref,t);gt=G(ref,[TAU])[0];assert (gg[case]>.05).all() and gt>.05;w=np.zeros(len(d));w[case]=1/gg[case];w[ctrl]=1/gt;return case.astype(int),valid,w

def fit(tr,te,s,C):
 p=ex.prep(tr,te,s);y,k,w=weights(tr,tr);assert len(np.unique(y[k]))==2;clf=LogisticRegression(C=C,solver='lbfgs',max_iter=1000,tol=1e-9).fit(p[0][k],y[k],sample_weight=w[k]);assert clf.n_iter_.max()<1000;return clf.predict_proba(p[1])[:,1]
def evaluate(ref,d,r):
 y,k,w=weights(ref,d);return dict(n=len(d),cases=int(y.sum()),controls=int(k.sum()-y.sum()),early_censored=int((~k).sum()),auc=roc_auc_score(y[k],r[k],sample_weight=w[k]),ap=average_precision_score(y[k],r[k],sample_weight=w[k]),brier=np.sum(w*(r-y)**2)/len(d)) if len(np.unique(y[k]))==2 else dict(n=len(d),cases=int(y.sum()),controls=int(k.sum()-y.sum()),early_censored=int((~k).sum()),auc=np.nan,ap=np.nan,brier=np.nan)
def tune(tr,s,seed):
 rows=[]
 for C in grid:
  met=[]
  for aa,bb in ex.splits(tr,ex.J,seed):
   t,v=tr.iloc[aa],tr.iloc[bb];m=evaluate(t,v,fit(t,v,s,C));met.append(m)
  score=np.mean([m['brier'] for m in met]);rows.append(score)
 return grid[int(np.argmin(rows))],rows
D,C=ex.load();W=D[D.who.isin(ex.WHO)].copy();I=D[D.IDH_hotspot.notna()].copy();c325,raw=ex.load325();assert raw;models=lambda ctx,prefix:[ex.sp(prefix+n,k,ctx) for n,k in [('clinical','none'),('equal score','mean'),('ridge logistic','ridge')]];rows=[];pred=[];tuning=[];ext=[]
for run,d,ss in [('WHO_matched',W,models('none','')+models('who','WHO + ')),('IDH_matched',I,models('none','')+models('idh','IDH + '))]:
 for rep in range(3):
  for f,(aa,bb) in enumerate(ex.splits(d,ex.K,ex.SEED+rep)):
   tr,te=d.iloc[aa],d.iloc[bb]
   for s in ss:
    c,score=tune(tr,s,ex.SEED+1000+rep*100+f);r=fit(tr,te,s,c);key=dict(run=run,repeat=rep,fold=f,model=s[0]);rows.append(dict(key,C=c,**evaluate(tr,te,r)));tuning.extend(dict(key,C=c0,inner_brier=v) for c0,v in zip(grid,score));pred.extend(dict(key,patient=p,risk=v) for p,v in zip(te.patient,r))
for co,d,te,ss in [('CGGA693_all',D,C,models('none','')),('CGGA325',D,c325,models('none','')),('CGGA693_IDH_matched',I,C[C.IDH_hotspot.notna()],models('idh','IDH + ')),('CGGA325_IDH_matched',I,c325[c325.IDH_hotspot.notna()],models('idh','IDH + '))]:
 for s in ss:
  c,score=tune(d,s,ex.SEED+9000);r=fit(d,te,s,c);ext.append(dict(cohort=co,model=s[0],C=c,**evaluate(te,te,r)));tuning.extend(dict(run=co,model=s[0],repeat=-1,fold=-1,C=c0,inner_brier=v) for c0,v in zip(grid,score))
for v,n in [(rows,'binary_12month_folds'),(pred,'binary_12month_predictions'),(tuning,'binary_12month_tuning'),(ext,'binary_12month_external')]:pd.DataFrame(v).to_csv(O/(n+'.csv'),index=False)
r=pd.DataFrame(rows);summary=[]
for k,g in r.groupby(['run','model','repeat']):
 row=dict(zip(['run','model','repeat'],k));row['auc']=np.average(g.auc,weights=g.cases*g.controls) if g.auc.notna().all() else np.nan;row['ap']=np.average(g.ap,weights=g.cases) if g.ap.notna().all() else np.nan;row['brier']=np.average(g.brier,weights=g.n) if g.brier.notna().all() else np.nan;summary.append(row)
pd.DataFrame(summary).to_csv(O/'binary_12month_repeat.csv',index=False);print('binary completed',len(r),'outer fits');print(pd.DataFrame(summary).groupby(['run','model'])[['auc','ap','brier']].mean())
