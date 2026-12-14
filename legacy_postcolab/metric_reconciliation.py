"""Re-evaluate saved predictions under event-before-censor, right-continuous reverse KM.
No outcome information used to refit risk predictions. Compare to actual Colab library export.
Run with --bundle and --colab paths, writes to this script's results directory.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--colab',type=Path,required=True);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()))
import extension as ex, cox_core as core, calibration as cal
O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);ex.O=O

def G(ref,q):
 t=ref.time.to_numpy();e=ref.event.to_numpy();u,inv,c=np.unique(t,return_inverse=True,return_counts=True);risk=len(t)-np.r_[0,np.cumsum(c)[:-1]];events=np.bincount(inv,weights=e);cens=c-events;den=risk-events
 frac=np.divide(cens,den,out=np.zeros_like(cens,dtype=float),where=den>0);prob=np.cumprod(1-frac);return np.r_[1.,prob][np.searchsorted(u,q,side='right')]

def metrics(ref,d,z,surv=None):
 t=d.time.to_numpy();e=d.event.to_numpy();z=np.asarray(z);gg=G(ref,t);out={'Harrell C':core.concordance(t,e,z)[0]}
 for tau in (365.,1095.):
  case=(t<=tau)&(e==1);ctrl=t>tau;gt=G(ref,[tau])[0];ok=case.any() and ctrl.any() and (gg[case]>.05).all() and gt>.05
  if tau==1095.:
   w=np.divide(1.,gg**2,out=np.zeros_like(gg),where=gg>.05);out['IPCW C 3y']=core.concordance(t,e,z,w,tau)[0] if ok else np.nan
  out[f'AUC {int(tau)}d']=np.average(((z[case,None]>z[None,ctrl])+.5*(z[case,None]==z[None,ctrl])).mean(axis=1),weights=1/gg[case]) if ok else np.nan
  if surv is not None:
   s=surv[tau];out[f'Brier {int(tau)}d']=((s[case]**2/gg[case]).sum()+((1-s[ctrl])**2/gt).sum())/len(d) if ok else np.nan
 return out

def main():
 d,c=ex.load();w=d[d.who.isin(ex.WHO)].copy();i=d[d.IDH_hotspot.notna()].copy();u=w[w.purity.notna()].copy();runs={'WHO_matched':w,'IDH_matched':i,'WHO_purity_matched':u};ref=a.bundle/'results';pr=pd.read_csv(ref/'outer_predictions.csv');ps=pd.read_csv(ref/'calibration_oof_survival.csv');rows=[]
 def append(key,vals):rows.extend(dict(key,metric=k,corrected=v) for k,v in vals.items())
 for (run,rep,fold,m),g in pr.groupby(['run','repeat','fold','model']):
  data=runs[run];held=set(g.patient);te=data[data.patient.isin(held)];tr=data[~data.patient.isin(held)];pred=g.set_index('patient').risk.reindex(te.patient).to_numpy();q=ps[(ps.run==run)&(ps.repeat==rep)&(ps.fold==fold)&(ps.model==m)];survs={tau:q[q.tau==tau].set_index('patient').survival.reindex(te.patient).to_numpy() for tau in [365.,1095.]};append(dict(scope='internal',run=run,repeat=rep,fold=fold,model=m),metrics(tr,te,pred,survs))
 c325,raw=ex.load325();assert raw;targets={'CGGA693_all':(d,c),'CGGA693_IDH_matched':(i,c[c.IDH_hotspot.notna()]),'CGGA325':(d,c325),'CGGA325_IDH_matched':(i,c325[c325.IDH_hotspot.notna()])};ep=pd.read_csv(ref/'external_predictions.csv');frozen=json.loads((ref/'frozen_models.json').read_text());
 for (co,pol,sub,m),g in ep.groupby(['cohort','policy','subset','model']):
  tr,te0=targets[co];f=frozen[co+'|'+m];p=ex.prep(tr,te0,f['spec'],adapt=te0 if pol!='Fixed TCGA' else None);beta=np.array(f['beta']);z=p[1]@beta;te=te0.set_index('patient').loc[g.patient].reset_index();risk=pd.Series(z,index=te0.patient).reindex(te.patient).to_numpy();np.testing.assert_allclose(risk,g.risk,atol=1e-8);surv={tau:cal.survival(tr,p[0]@beta,risk,tau) for tau in [365.,1095.]} if pol=='Fixed TCGA' else None;append(dict(scope='external',run=co,policy=pol,subset=sub,model=m),metrics(te,te,risk,surv))
 new=pd.DataFrame(rows);old=pd.read_csv(a.colab/'library_metric_comparison.csv');keys=['scope','run','repeat','fold','model','metric','policy','subset'];q=old.merge(new,on=keys,validate='one_to_one');assert len(q)==len(old)==len(new);q['corrected_minus_library']=q.corrected-q.library;q['reconciliation_status']=np.where(q.library.isna(),'library_unsupported',np.where(q.corrected_minus_library.abs()<=1e-7,'agree','different'));q.to_csv(O/'metric_reconciliation.csv',index=False);print(q.groupby(['scope','metric','reconciliation_status']).size().to_string());print('max difference',q.corrected_minus_library.abs().max());print(q[q.reconciliation_status=='different'].head(10).to_string(index=False))
 # Report corrected internal aggregates with original per-fold aggregation conventions.
 f=pd.read_csv(ref/'outer_folds.csv');piv=q[q.scope=='internal'].pivot(index=['run','repeat','fold','model'],columns='metric',values='corrected').reset_index().merge(f,on=['run','repeat','fold','model']); # IPCW pair weights recomputed separately below
 ans=[]
 for (run,m,rep),z in piv.groupby(['run','model','repeat']):
  row=dict(run=run,model=m,repeat=rep)
  for metric in ['Brier 365d','Brier 1095d','AUC 365d','AUC 1095d']:
   weights=z.n if metric.startswith('Brier') else z.auc_cases if metric.endswith('1095d') else pd.Series([int(((runs[run].loc[runs[run].patient.isin(pr[(pr.run==run)&(pr.model==m)&(pr.repeat==rep)&(pr.fold==fd)].patient),'time']<=365)&(runs[run].loc[runs[run].patient.isin(pr[(pr.run==run)&(pr.model==m)&(pr.repeat==rep)&(pr.fold==fd)].patient),'event']==1)).sum()) for fd in z.fold],index=z.index)
   ok=z[metric].notna() & weights.gt(0);row[metric]=np.average(z.loc[ok,metric],weights=weights[ok]) if ok.any() else np.nan
  ans.append(row)
 pd.DataFrame(ans).to_csv(O/'corrected_horizon_repeat.csv',index=False)
if __name__=='__main__':main()
