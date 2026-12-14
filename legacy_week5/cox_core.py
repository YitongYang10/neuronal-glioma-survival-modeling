"""Estimator and metrics extracted unchanged from prior course script."""
import numpy as np
from scipy.optimize import minimize
TAU=1095.0

class CoxLoss:
    def __init__(self,X,t,e):
        X=np.asarray(X,float); t=np.asarray(t,float); e=np.asarray(e,float)
        assert np.isfinite(X).all() and np.isfinite(t).all() and (t>0).all() and np.isin(e,[0,1]).all() and e.sum()>0
        order=np.argsort(-t,kind='stable'); self.X=X[order]; self.e=e[order]; ts=t[order]; self.n=len(t)
        self.ends=np.r_[np.flatnonzero(ts[:-1]!=ts[1:]),len(ts)-1]
        cs=np.cumsum(self.e); self.de=np.diff(np.r_[0.,cs[self.ends]])
        self.event_ends=self.ends[self.de>0]; self.event_counts=self.de[self.de>0]
    def smooth(self,b,ridge):
        eta=self.X@b; eta=eta-eta.max() # invariant additive risk shift
        lden=np.logaddexp.accumulate(eta)
        loss=(self.event_counts@lden[self.event_ends]-self.e@eta)/self.n
        logs=np.full(self.n,-np.inf); logs[self.event_ends]=np.log(self.event_counts)-lden[self.event_ends]
        logweight=np.logaddexp.accumulate(logs[::-1])[::-1]
        q=np.exp(eta+logweight)
        grad=self.X.T@(q-self.e)/self.n
        return float(loss+0.5*np.dot(ridge,b*b)),grad+ridge*b

def fit_cox(X,t,e,mask,groups=(),lr=0.,lg=0.,l1=0.,weights=None,max_iter=1500,tol=2e-6):
    loss=CoxLoss(X,t,e); mask=np.asarray(mask,bool); p=X.shape[1]
    assert len(mask)==p
    rw=np.ones(p) if weights is None else np.asarray(weights,float)
    ridge=lr*mask*rw; groups=[np.asarray(g,int) for g in groups]
    assert all(mask[g].all() for g in groups)
    if groups: assert len(np.concatenate(groups))==len(set(np.concatenate(groups)))
    def penalty(b): return l1*np.abs(b[mask]).sum()+lg*sum(np.sqrt(len(g))*np.linalg.norm(b[g]) for g in groups)
    def prox(u,s):
        v=u.copy(); v[mask]=np.sign(v[mask])*np.maximum(np.abs(v[mask])-s*l1,0)
        for g in groups:
            norm=np.linalg.norm(v[g]); v[g]*=max(0.,1.-s*lg*np.sqrt(len(g))/max(norm,1e-300))
        return v
    if lg==0 and l1==0:
        res=minimize(lambda b:loss.smooth(b,ridge),np.zeros(p),jac=True,method='L-BFGS-B',options={'maxiter':max_iter,'ftol':1e-13,'gtol':tol/10})
        b=res.x; f,g=loss.smooth(b,ridge); residual=np.max(np.abs(g)); it=res.nit
    else:
        b=np.zeros(p); y=b.copy(); momentum=1.; step=1.; old=loss.smooth(b,ridge)[0]+penalty(b)
        for it in range(1,max_iter+1):
            fy,gy=loss.smooth(y,ridge); step=min(step*1.15,100.)
            while True:
                cand=prox(y-step*gy,step); delta=cand-y; fc,gc=loss.smooth(cand,ridge)
                if fc<=fy+gy@delta+np.dot(delta,delta)/(2*step)+1e-12: break
                step*=.5
                if step<1e-12: raise RuntimeError('Backtracking failed')
            obj=fc+penalty(cand)
            if obj>old+1e-10 and np.linalg.norm(y-b)>1e-12:
                y=b.copy(); momentum=1.; continue
            residual=np.max(np.abs(cand-prox(cand-step*gc,step)))/step
            newmomentum=(1+np.sqrt(1+4*momentum**2))/2
            y=cand+(momentum-1)/newmomentum*(cand-b)
            b=cand; old=obj; momentum=newmomentum
            if residual<tol: break
        f=loss.smooth(b,ridge)[0]+penalty(b)
    return dict(beta=b,objective=float(f),iterations=int(it),residual=float(residual),converged=bool(np.isfinite(b).all() and residual<tol*3))

def pairs(t,e):
    t=np.asarray(t); e=np.asarray(e)
    return np.where((e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0))))

def concordance(t,e,r,weights=None,tau=None):
    i,j=pairs(t,e); t=np.asarray(t); r=np.asarray(r)
    if tau is not None:
        keep=t[i]<=tau; i=i[keep]; j=j[keep]
    w=np.ones(len(i)) if weights is None else np.asarray(weights)[i]
    good=(r[i]>r[j])+0.5*(r[i]==r[j]); denom=w.sum()
    return (float(w@good/denom) if denom>0 else np.nan,float(denom))

def censor_survival(t,e,q):
    t=np.asarray(t); e=np.asarray(e); q=np.asarray(q)
    u,counts=np.unique(t,return_counts=True); risk=len(t)-np.r_[0,np.cumsum(counts)[:-1]]
    cens=np.array([np.sum((t==v)&(e==0)) for v in u]); surv=np.cumprod(1-cens/risk)
    idx=np.searchsorted(u,q,side='left')-1
    return np.r_[1.,surv][idx+1]

def metrics(train, test, risk):
    t=test.time.to_numpy(); e=test.event.to_numpy(); r=np.asarray(risk)
    c,n=concordance(t,e,r); G=censor_survival(train.time,train.event,t)
    usable=(e==1)&(t<=TAU); supported=(G[usable]>0.05).all()
    w=np.divide(1.,G**2,out=np.zeros_like(G),where=G>0.05)
    u,un=concordance(t,e,r,w,TAU) if supported else (np.nan,0)
    case=np.where(usable)[0]; ctrl=np.where(t>TAU)[0]
    auc=np.nan
    if len(case) and len(ctrl) and supported:
        v=(r[case,None]>r[ctrl])+0.5*(r[case,None]==r[ctrl]); cw=1/G[case]
        auc=float((v.mean(axis=1)*cw).sum()/cw.sum())
    row=dict(cindex=c,pairs=n,ipcw_cindex=u,ipcw_pairs=un,auc_3y=auc,auc_cases=len(case),auc_controls=len(ctrl))
    for g in sorted(test.grade_num.unique()):
        ix=test.grade_num.eq(g).to_numpy(); c_g,n_g=concordance(t[ix],e[ix],r[ix]); row[f'c_grade{int(g)}']=c_g; row[f'pairs_grade{int(g)}']=n_g
    return row

def slow_concordance(t,e,r):
    numerator=denominator=0
    for a in range(len(t)):
        for b in range(len(t)):
            if e[a]==1 and (t[a]<t[b] or (t[a]==t[b] and e[b]==0)):
                denominator+=1
                numerator+=1 if r[a]>r[b] else .5 if r[a]==r[b] else 0
    return numerator/denominator, float(denominator)
