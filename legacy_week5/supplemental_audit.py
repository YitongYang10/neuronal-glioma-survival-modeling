"""Additional time-horizon checks and independently computed Kaplan-Meier weights."""
from extension import *
from cox_core import censor_survival,pairs
from calibration import km,brier
from statsmodels.duration.survfunc import SurvfuncRight
from sklearn.metrics import average_precision_score,roc_auc_score

def check_km(t,e,q):
    sf=SurvfuncRight(t,1-e); j=np.searchsorted(sf.surv_times,q,side='left'); return np.r_[1.,sf.surv_prob][j]

def horizons(ref,d,risk):
 t=d.time.to_numpy();e=d.event.to_numpy();z=np.asarray(risk);out=[]
 gg=censor_survival(ref.time,ref.event,t);np.testing.assert_allclose(gg,check_km(ref.time.to_numpy(),ref.event.to_numpy(),t),atol=1e-12)
 for tau in [365.,1095.]:
  case=(t<=tau)&(e==1);control=t>tau;valid=case|control;gt=censor_survival(ref.time,ref.event,np.array([np.nextafter(tau,np.inf)]))[0];gt_ref=check_km(ref.time.to_numpy(),ref.event.to_numpy(),np.array([np.nextafter(tau,np.inf)]))[0];np.testing.assert_allclose(gt,gt_ref,atol=1e-12)
  auc=ap=np.nan
  if case.any() and control.any() and gt>.05 and (gg[case]>.05).all():
   weights=np.full(valid.sum(),1/gt);weights[case[valid]]=1/gg[case];auc=roc_auc_score(case[valid],z[valid],sample_weight=weights);ap=average_precision_score(case[valid],z[valid],sample_weight=weights)
   if tau==1095.:np.testing.assert_allclose(auc,metrics(ref,d,z)['auc_3y'],atol=1e-12)
  # Descriptive early and late comparable pairs by earlier event time. Not a formal PH test.
  a,b=pairs(t,e);good=(z[a]>z[b]).astype(float)+.5*(z[a]==z[b]);early=t[a]<=tau;late=~early
  out.append(dict(tau=tau,cases=int(case.sum()),controls=int(control.sum()),censored_before_or_at=int((~valid).sum()),ipcw_auc=auc,ipcw_average_precision=ap,early_cindex=good[early].mean() if early.any() else np.nan,early_pairs=int(early.sum()),late_cindex=good[late].mean() if late.any() else np.nan,late_pairs=int(late.sum())))
 return out

def main():
 d,c=load();w=d[d.who.isin(WHO)].copy();i=d[d.IDH_hotspot.notna()].copy();u=w[w.purity.notna()].copy();runs={'WHO_matched':w,'IDH_matched':i,'WHO_purity_matched':u};p=pd.read_csv(O/'outer_predictions.csv');rows=[]
 for (run,rep,fold,m),g in p.groupby(['run','repeat','fold','model']):
  a,b=splits(runs[run],K,SEED+rep)[fold];tr=runs[run].iloc[a];te=runs[run].iloc[b];z=g.set_index('patient').risk.reindex(te.patient).to_numpy();assert np.isfinite(z).all();rows.extend(dict(run=run,repeat=rep,fold=fold,model=m,**x) for x in horizons(tr,te,z))
 save(rows,'time_horizon_internal');r=pd.DataFrame(rows);s=[]
 for k,g in r.groupby(['run','model','tau','repeat']):
  row=dict(zip(['run','model','tau','repeat'],k));
  for col,wt in [('ipcw_auc','cases'),('ipcw_average_precision','cases'),('early_cindex','early_pairs'),('late_cindex','late_pairs')]:
   a=g[g[col].notna() & g[wt].gt(0)];row[col]=np.average(a[col],weights=a[wt]) if len(a) else np.nan
  s.append(row)
 save(s,'time_horizon_repeat');ep=pd.read_csv(O/'external_predictions.csv');rows=[]
 for (co,pol,sub,m),g in ep.groupby(['cohort','policy','subset','model']):
  g=g.rename(columns={'grade':'grade_num'});rows.extend(dict(cohort=co,policy=pol,subset=sub,model=m,**x) for x in horizons(g,g,g.risk.to_numpy()))
 save(rows,'time_horizon_external');print('Statsmodels reverse Kaplan-Meier and sklearn weighted ROC AUC cross-check passed on all evaluated folds and external sets; horizon-specific AP exported.')
if __name__=='__main__':main()
