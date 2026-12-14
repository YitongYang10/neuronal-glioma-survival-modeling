"""Training-fold Breslow baseline survival; IPCW Brier and descriptive held-out calibration.
No test outcomes enter fitted survival probabilities. External censor weights use evaluation cohort.
"""
from extension import *
from cox_core import censor_survival
from scipy.special import logsumexp

def survival(a,trainrisk,testrisk,tau):
 t=a.time.to_numpy();e=a.event.to_numpy();ev=np.unique(t[(e==1)&(t<=tau)]);shift=np.max(trainrisk)
 h=sum(((t==u)&(e==1)).sum()*np.exp(-logsumexp(trainrisk[t>=u]-shift)) for u in ev)
 return np.exp(-h*np.exp(testrisk-shift))
def km(t,e,tau):
 out=1.
 for u in np.unique(t[(e==1)&(t<=tau)]):out*=1-((t==u)&(e==1)).sum()/(t>=u).sum()
 return out

def brier(ref,d,s,tau):
 t=d.time.to_numpy();e=d.event.to_numpy();case=(t<=tau)&(e==1);ctrl=t>tau;g=censor_survival(ref.time,ref.event,t);gt=censor_survival(ref.time,ref.event,np.array([np.nextafter(float(tau),np.inf)]))[0]
 if gt<=.05 or (g[case]<=.05).any():return np.nan
 return ((s[case]**2/g[case]).sum()+((1-s[ctrl])**2/gt).sum())/len(d)
def main():
 d,c=load();w=d[d.who.isin(WHO)].copy();i=d[d.IDH_hotspot.notna()].copy();u=w[w.purity.notna()].copy();runs={'WHO_matched':(w,models()+models('who','WHO + ')+[sp('WHO + context interaction','group','who',True)]),'IDH_matched':(i,models()+models('idh','IDH + ')),'WHO_purity_matched':(u,models('who','WHO + ')+models('who_purity','WHO + purity + '))};pred=pd.read_csv(O/'outer_predictions.csv');coef=pd.read_csv(O/'outer_coefficients.csv');rows=[];allp=[]
 for run,(data,ss) in runs.items():
  for rep in range(R):
   for fold,(a,b) in enumerate(splits(data,K,SEED+rep)):
    tr=data.iloc[a];te=data.iloc[b]
    for s in ss:
     q=coef[(coef.run==run)&(coef.model==s[0])&(coef.repeat==rep)&(coef.fold==fold)].set_index('feature').beta;p=prep(tr,te,s);beta=q.reindex(p[2]).to_numpy();assert np.isfinite(beta).all();risk=p[1]@beta;ref=pred[(pred.run==run)&(pred.model==s[0])&(pred.repeat==rep)&(pred.fold==fold)].set_index('patient').risk.reindex(te.patient);np.testing.assert_allclose(risk,ref,atol=1e-9)
     for tau in [365.,1095.]:
      surv=survival(tr,p[0]@beta,risk,tau);score=brier(tr,te,surv,tau);rows.append(dict(run=run,model=s[0],repeat=rep,fold=fold,tau=tau,n=len(te),brier=score));allp.extend(dict(run=run,model=s[0],repeat=rep,fold=fold,tau=tau,patient=x,time=t,event=e,survival=v) for x,t,e,v in zip(te.patient,te.time,te.event,surv))
 save(rows,'calibration_fold_brier');save(allp,'calibration_oof_survival');r=pd.DataFrame(rows);res=[]
 for key,g in r.groupby(['run','model','repeat','tau']):
  ok=g.brier.notna();res.append(dict(zip(['run','model','repeat','tau'],key),brier=np.average(g.brier[ok],weights=g.n[ok]) if ok.all() else np.nan))
 save(res,'calibration_repeat_brier');res=pd.DataFrame(res);save(res.groupby(['run','model','tau']).brier.agg(['mean','min','max']).reset_index(),'calibration_summary')
 # First repeat only, disjoint held-out patient predictions; bins descriptive, not inferential.
 bins=[];q=pd.DataFrame(allp);q=q[q.repeat.eq(0)&q.tau.eq(1095.)]
 for (run,model),g in q.groupby(['run','model']):
  g=g.copy();g['bin']=pd.qcut(g.survival,4,duplicates='drop')
  for j,(_,b) in enumerate(g.groupby('bin',observed=True)):bins.append(dict(run=run,model=model,bin=j+1,n=len(b),events_by_tau=int(((b.time<=1095)&b.event.eq(1)).sum()),predicted_survival=b.survival.mean(),observed_KM=km(b.time.to_numpy(),b.event.to_numpy(),1095.)))
 save(bins,'calibration_bins');print('Calibration prediction reconstruction and Brier checks passed',len(rows),flush=True)
 # Strict frozen CGGA693 calibration only. Same complete cases as each fixed reference experiment.
 frozen=json.loads((O/'frozen_models.json').read_text());extp=pd.read_csv(O/'external_predictions.csv');out=[]
 c325,has_raw=load325(); cases=[('CGGA693_all',d,c,models()),('CGGA693_IDH_matched',i,c[c.IDH_hotspot.notna()].copy(),models()+models('idh','IDH + '))]
 if has_raw:cases += [('CGGA325',d,c325,models()),('CGGA325_IDH_matched',i,c325[c325.IDH_hotspot.notna()].copy(),models()+models('idh','IDH + '))]
 for label,tr,te,ss in cases:
  for s in ss:
   f=frozen[label+'|'+s[0]];p=prep(tr,te,s);assert p[2]==f['features'];beta=np.array(f['beta']);risk=p[1]@beta;ref=extp[(extp.cohort==label)&(extp.model==s[0])&(extp.policy=='Fixed TCGA')&(extp.subset=='All eligible')].set_index('patient').risk.reindex(te.patient);np.testing.assert_allclose(risk,ref,atol=1e-9)
   for tau in [365.,1095.]:
    surv=survival(tr,p[0]@beta,risk,tau);out.append(dict(cohort=label,model=s[0],tau=tau,n=len(te),brier=brier(te,te,surv,tau),predicted_survival=surv.mean(),observed_KM=km(te.time.to_numpy(),te.event.to_numpy(),tau)))
 save(out,'external_fixed_calibration');print('External calibration complete',flush=True)
if __name__=='__main__':main()
