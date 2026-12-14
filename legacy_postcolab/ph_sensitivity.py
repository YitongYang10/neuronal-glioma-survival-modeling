"""Exploratory PH diagnostics and held-out age-stratified Cox sensitivity.
Efficient score test for joint log-time interactions in unpenalized Breslow reference models;
not a formal inference procedure for selected penalized coefficients.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize,check_grad
from scipy.stats import chi2
from statsmodels.duration.hazard_regression import PHReg
ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True,type=Path);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()));import extension as ex,cox_core as core,calibration as cal
O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);ex.O=O;D,C=ex.load();W=D[D.who.isin(ex.WHO)].copy();I=D[D.IDH_hotspot.notna()].copy();U=W[W.purity.notna()].copy()

def brier(ref,d,s,tau):
 t=ref.time.to_numpy();e=ref.event.to_numpy();u,inv,c=np.unique(t,return_inverse=True,return_counts=True);risk=len(t)-np.r_[0,np.cumsum(c)[:-1]];ev=np.bincount(inv,weights=e);ce=c-ev;den=risk-ev;pr=np.r_[1.,np.cumprod(1-np.divide(ce,den,out=np.zeros_like(ce,dtype=float),where=den>0))];q=d.time.to_numpy();g=pr[np.searchsorted(u,q,side='right')];gt=pr[np.searchsorted(u,tau,side='right')];case=(q<=tau)&d.event.eq(1).to_numpy();ctrl=q>tau
 return ((s[case]**2/g[case]).sum()+((1-s[ctrl])**2/gt).sum())/len(d) if gt>.05 and (g[case]>.05).all() else np.nan
def strata(tr,te):
 cuts=np.unique(np.quantile(tr.age,[.25,.5,.75]));return np.searchsorted(cuts,tr.age,side='right'),np.searchsorted(cuts,te.age,side='right')
class StratLoss:
 def __init__(self,X,t,e,st):
  self.n=len(t);self.parts=[]
  for v in np.unique(st):
   k=st==v
   if e[k].sum():self.parts.append((int(k.sum()),core.CoxLoss(X[k],t[k],e[k])))
 def smooth(self,b,r):
  f=0.;g=np.zeros_like(b)
  for n,x in self.parts:
   ff,gg=x.smooth(b,np.zeros_like(r));f+=n*ff/self.n;g+=n*gg/self.n
  return f+.5*np.dot(r,b*b),g+r*b

def global_test(t,e,X,b,st):
 p=X.shape[1];U=np.zeros(2*p);H=np.zeros((2*p,2*p));gmean=np.log(t[e==1]).mean()
 for lev in np.unique(st):
  k=st==lev;tt,ee,xx=t[k],e[k],X[k];eta=xx@b;ww=np.exp(eta-eta.max());
  for u in np.unique(tt[ee==1]):
   at=tt>=u;dead=(tt==u)&(ee==1);nd=dead.sum();z=xx[at];w=ww[at];mu=w@z/w.sum();var=(z.T*w)@z/w.sum()-np.outer(mu,mu);score=xx[dead].sum(axis=0)-nd*mu;g=np.log(u)-gmean;U[:p]+=score;U[p:]+=g*score;H[:p,:p]+=nd*var;H[:p,p:]+=nd*g*var;H[p:,:p]+=nd*g*var;H[p:,p:]+=nd*g*g*var
 A,B,C=H[:p,:p],H[:p,p:],H[p:,p:];Ai=np.linalg.pinv(A,hermitian=True);v=U[p:]-B.T@Ai@U[:p];V=C-B.T@Ai@B;V=(V+V.T)/2;rank=np.linalg.matrix_rank(V,hermitian=True);stat=float(v@np.linalg.pinv(V,hermitian=True)@v);return stat,rank,chi2.sf(max(0,stat),rank),np.max(abs(U[:p]))
rows=[]
for ctx,data in [('none',D),('who',W),('idh',I),('who_purity',U)]:
 for kind in ['none','mean','ridge']:
  p=ex.prep(data,data,ex.sp('test',kind,ctx));t=data.time.to_numpy();e=data.event.to_numpy();
  for strat in (False,True):
   st=strata(data,data)[0] if strat else np.zeros(len(data));X=p[0][:,1:] if strat else p[0];obj=StratLoss(X,t,e,st);r=np.zeros(X.shape[1]);fit0=minimize(lambda b:obj.smooth(b,r),r,jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-14,gtol=1e-9));residual=max(abs(obj.smooth(fit0.x,r)[1]));row=dict(context=ctx,kind=kind,age_stratified=strat,n=len(data),events=int(e.sum()),stationarity=residual,max_abs_beta=max(abs(fit0.x)))
   if residual<1e-7 and max(abs(fit0.x))<10:
    stat,df,pv,score=global_test(t,e,X,fit0.x,st);row.update(statistic=stat,df=df,p=pv,nuisance_score_max=score,status='ok')
   else:row.update(status='unstable reference; not interpreted')
   rows.append(row)
pd.DataFrame(rows).to_csv(O/'global_PH_reference_tests.csv',index=False)

def prepare(tr,te,s):
 p=ex.prep(tr,te,s);st,sv=strata(tr,te);return p[0][:,1:],p[1][:,1:],p[3][1:],st,sv

def fit(tr,p,lr):
 X,Z,mask,st,sv=p;obj=StratLoss(X,tr.time.to_numpy(),tr.event.to_numpy(),st);r=lr*mask;res=minimize(lambda b:obj.smooth(b,r),np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-13,gtol=2e-7));resid=max(abs(obj.smooth(res.x,r)[1]));assert resid<6e-6;return X@res.x,Z@res.x,resid

def stratC(te,r,st):
 num=den=0.
 for k in np.unique(st):
  ix=st==k;c,n=core.concordance(te.time.to_numpy()[ix],te.event.to_numpy()[ix],r[ix]);
  if n:num+=c*n;den+=n
 return num/den,den
out=[];slist=[ex.sp('Clinical','none','none'),ex.sp('WHO + Clinical','none','who'),ex.sp('WHO + Ridge','ridge','who')];prev=pd.read_csv(a.bundle/'results/outer_predictions.csv');surv=pd.read_csv(a.bundle/'results/calibration_oof_survival.csv')
# Verify the stratified objective against a Breslow PHReg reference on one training split.
tr=W.iloc[ex.splits(W,5,ex.SEED)[0][0]];p=prepare(tr,tr,slist[1]);X,Z,mask,st,sv=p;obj=StratLoss(X,tr.time.to_numpy(),tr.event.to_numpy(),st);ref=PHReg(tr.time,X,status=tr.event,strata=st,ties='breslow').fit(disp=0);b=np.zeros(X.shape[1]);assert check_grad(lambda q:obj.smooth(q,np.zeros(len(q)))[0],lambda q:obj.smooth(q,np.zeros(len(q)))[1],b)<1e-6;assert np.max(abs(obj.smooth(ref.params,np.zeros(len(b)))[1]))<1e-7
for rep in range(3):
 for fold,(aa,bb) in enumerate(ex.splits(W,5,ex.SEED+rep)):
  tr,te=W.iloc[aa],W.iloc[bb]
  for s in slist:
   grid=ex.RIDGE if s[1]=='ridge' else [0.];scores=[]
   for lr in grid:
    num=den=0.
    for a0,b0 in ex.splits(tr,3,ex.SEED+1000+rep*100+fold):
     a,b=tr.iloc[a0],tr.iloc[b0];p=prepare(a,b,s);_,z,_=fit(a,p,lr);c,n=stratC(b,z,p[4]);num+=c*n;den+=n
    scores.append(num/den)
   lr=grid[int(np.argmax(scores))];p=prepare(tr,te,s);r0,r1,res=fit(tr,p,lr);old=prev[(prev.run=='WHO_matched')&(prev.model==s[0])&(prev.repeat==rep)&(prev.fold==fold)].set_index('patient').risk.reindex(te.patient).to_numpy();c,n=stratC(te,r1,p[4]);c0,n0=stratC(te,old,p[4]);assert n==n0
   for tau in (365.,1095.):
    z=np.full(len(te),np.nan)
    for v in np.unique(p[4]):
     a0=p[3]==v;b0=p[4]==v;assert a0.any();z[b0]=cal.survival(tr.iloc[np.flatnonzero(a0)],r0[a0],r1[b0],tau)
    s0=surv[(surv.run=='WHO_matched')&(surv.model==s[0])&(surv.repeat==rep)&(surv.fold==fold)&(surv.tau==tau)].set_index('patient').survival.reindex(te.patient).to_numpy();out.append(dict(model=s[0],repeat=rep,fold=fold,tau=tau,n=len(te),ridge=lr,residual=res,within_age_stratum_C=c,unstratified_within_age_C=c0,pairs=n,brier=brier(tr,te,z,tau),unstratified_brier=brier(tr,te,s0,tau)))
pd.DataFrame(out).to_csv(O/'age_stratified_CV.csv',index=False);print('PH joint tests:',len(rows),'age-stratified outer fits:',len(out)//2)
