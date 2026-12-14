"""Canonical post-cleaning external outputs. Never retrains frozen Cox models.
Prior 12-month binary models are refit from the same TCGA-only tuning values.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,sys,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--post',type=Path,required=True);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()));import extension as ex,cox_core as core,calibration as cal
O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);ex.O=O;R=a.bundle/'results';P=a.post/'results'
def G(ref,q):
 t=ref.time.to_numpy();e=ref.event.to_numpy();u,inv,c=np.unique(t,return_inverse=True,return_counts=True);risk=len(t)-np.r_[0,np.cumsum(c)[:-1]];ev=np.bincount(inv,weights=e);cens=c-ev;den=risk-ev;return np.r_[1.,np.cumprod(1-np.divide(cens,den,out=np.zeros_like(cens,dtype=float),where=den>0))][np.searchsorted(u,q,side='right')]
def metric(ref,d,z,surv=None):
 t=d.time.to_numpy();e=d.event.to_numpy();z=np.asarray(z);gg=G(ref,t);c,n=core.concordance(t,e,z);out=dict(cindex=c,pairs=n)
 for tau in [365.,1095.]:
  case=(t<=tau)&(e==1);ctrl=t>tau;gt=G(ref,[tau])[0];ok=case.any() and ctrl.any() and (gg[case]>.05).all() and gt>.05;tag=str(int(tau));out['auc_'+tag]=np.average(((z[case,None]>z[None,ctrl])+.5*(z[case,None]==z[None,ctrl])).mean(axis=1),weights=1/gg[case]) if ok else np.nan
  if tau==1095.:
   w=np.divide(1.,gg**2,out=np.zeros_like(gg),where=gg>.05);out['ipcw_cindex'],out['ipcw_pairs']=core.concordance(t,e,z,w,tau) if ok else (np.nan,0.)
  if surv is not None:
   s=surv[tau];out['brier_'+tag]=((s[case]**2/gg[case]).sum()+((1-s[ctrl])**2/gt).sum())/len(d) if ok else np.nan;out['mean_survival_'+tag]=s.mean();out['observed_KM_'+tag]=cal.km(t,e,tau)
 for g in sorted(d.grade_num.unique()):
  i=d.grade_num.eq(g).to_numpy();out[f'c_grade{int(g)}'],out[f'pairs_grade{int(g)}']=core.concordance(t[i],e[i],z[i])
 return out
D,C0=ex.load();I=D[D.IDH_hotspot.notna()].copy();c325,raw=ex.load325();assert raw;C=pd.read_csv(P/'whitespace_corrected_CGGA_model_data.csv');C4=pd.read_csv(P/'whitespace_corrected_CGGA_IV_model_data.csv');q=pd.read_csv(a.bundle/'inputs/cgga693_raw_count_sample_metrics.csv');C=C.merge(q[['sample','prior_59_cluster']],on='sample',validate='one_to_one');C['IDH_hotspot']=C.idh.map({'Mutant':1.,'Wildtype':0.});assert len(C)==270 and len(C4)==133
frozen=json.loads((R/'frozen_models.json').read_text());targets={'CGGA693_all':(D,C),'CGGA693_IDH_matched':(I,C[C.IDH_hotspot.notna()].copy()),'CGGA325':(D,c325),'CGGA325_IDH_matched':(I,c325[c325.IDH_hotspot.notna()].copy())};rows=[];pr=[];shift=[];decomp=[];rec=[];recpred=[];bi=[]
for co,(tr,te) in targets.items():
 for key,f in frozen.items():
  if not key.startswith(co+'|'):continue
  m=key.split('|')[1];s=f['spec'];p=ex.prep(tr,te,s);assert p[2]==f['features'];np.testing.assert_allclose(p[6].reindex(f['mean']).values,list(f['mean'].values()));np.testing.assert_allclose(p[7].reindex(f['sd']).values,list(f['sd'].values()));b=np.array(f['beta']);r=p[1]@b;trr=p[0]@b;adapt=ex.prep(tr,te,s,adapt=te)[1]@b
  for pol,z in [('Fixed TCGA',r),('Adapted cohort expression',adapt)]:
   for sub,k in [('All eligible',np.ones(len(te),bool)),('Unflagged',~te.qc_flag.to_numpy())]+([('Exclude 59-core',~te.prior_59_cluster.to_numpy())] if 'prior_59_cluster' in te else []):
    d=te.loc[k];v=z[k];surv={tau:cal.survival(tr,trr,v,tau) for tau in [365.,1095.]} if pol=='Fixed TCGA' else None;key=dict(cohort=co,model=m,policy=pol,subset=sub);rows.append(dict(key,n=len(d),events=int(d.event.sum()),**metric(d,d,v,surv)));pr.extend(dict(key,patient=pid,time=t,event=e,grade=g,risk=z0) for pid,t,e,g,z0 in zip(d.patient,d.time,d.event,d.grade_num,v))
  if ('IDH_matched' in co)!=m.startswith('IDH + '):continue
  # Decompose target expression-location shift without outcome adaptation; separate cross-fitted baseline recalibration.
  delta=(p[1].mean(0)-p[0].mean(0))*b;gene=np.array([n in ex.G or n=='equal_score' for n in p[2]]);gs=delta[gene].sum();cs=delta[~gene].sum();assert np.isclose(gs+cs,r.mean()-trr.mean())
  for n,v in zip(p[2],delta):shift.append(dict(cohort=co,model=m,feature=n,mean_logrisk_shift=v))
  for tau in [365.,1095.]:
   for pol,z in [('Fixed TCGA',r),('Target mean centering (genes only)',r-gs),('Target z-scaling (genes only)',adapt)]:
    sv=cal.survival(tr,trr,z,tau);met=metric(te,te,z,{365.:cal.survival(tr,trr,z,365.),1095.:cal.survival(tr,trr,z,1095.)});decomp.append(dict(cohort=co,model=m,policy=pol,tau=tau,n=len(te),gene_mean_logrisk_shift=gs,clinical_mean_logrisk_shift=cs,mean_predicted_survival=sv.mean(),observed_KM=cal.km(te.time.to_numpy(),te.event.to_numpy(),tau),brier=met['brier_'+str(int(tau))],C=met['cindex']))
  for fold,(aa,bb) in enumerate(StratifiedKFold(5,shuffle=True,random_state=4762).split(te,te.event)):
   ca,ev=te.iloc[aa],te.iloc[bb];assert not set(ca.patient)&set(ev.patient)
   for pol,z in [('Frozen source',r),('Target baseline recalibration',r),('Target baseline + gene adaptation',adapt)]:
    sv={tau:cal.survival(tr,trr,z[bb],tau) if pol=='Frozen source' else cal.survival(ca,z[aa],z[bb],tau) for tau in [365.,1095.]};met=metric(ca,ev,z[bb],sv)
    for tau in [365.,1095.]:rec.append(dict(cohort=co,model=m,fold=fold,policy=pol,tau=tau,n=len(ev),brier=met['brier_'+str(int(tau))],mean_survival=sv[tau].mean()));recpred.extend(dict(cohort=co,model=m,fold=fold,policy=pol,tau=tau,patient=pid,survival=v) for pid,v in zip(ev.patient,sv[tau]))
# Re-use stored TCGA-only selection for binary external benchmarks; train on same source, no retuning.
oldbi=pd.read_csv(P/'binary_12month_external.csv');
def weights(ref,d):
 t=d.time.to_numpy();case=(t<=365)&d.event.eq(1).to_numpy();ctrl=t>365;valid=case|ctrl;g=G(ref,t);gt=G(ref,[365])[0];assert (g[case]>.05).all() and gt>.05;w=np.zeros(len(d));w[case]=1/g[case];w[ctrl]=1/gt;return case.astype(int),valid,w
for co,(tr,te) in targets.items():
 for z in oldbi[oldbi.cohort==co].itertuples():
  kind='none' if z.model.endswith('clinical') else 'mean' if z.model.endswith('equal score') else 'ridge';s=ex.sp(z.model,kind,'idh' if z.model.startswith('IDH + ') else 'none');p=ex.prep(tr,te,s);y,k,w=weights(tr,tr);clf=LogisticRegression(C=z.C,solver='lbfgs',max_iter=1000,tol=1e-9).fit(p[0][k],y[k],sample_weight=w[k]);assert clf.n_iter_.max()<1000;pred=clf.predict_proba(p[1])[:,1];y,k,w=weights(te,te);bi.append(dict(cohort=co,model=z.model,C=z.C,n=len(te),cases=int(y.sum()),controls=int(k.sum()-y.sum()),early_censored=int((~k).sum()),auc=roc_auc_score(y[k],pred[k],sample_weight=w[k]),ap=average_precision_score(y[k],pred[k],sample_weight=w[k]),brier=np.sum(w*(pred-y)**2)/len(te)))
# All 19 historical frozen Cox predictors, with reconstructed eligibility and same original coefficients.
with zipfile.ZipFile(a.bundle/'prior_reference/ML4FG_Course_Submission_Verified.zip') as zz:
 oldf=json.loads(zz.read('ML4FG_Submission/reference_outputs/models/frozen_tcga_models.json'));oldpred=pd.read_csv(zz.open('ML4FG_Submission/reference_outputs/predictions/external_predictions.csv'))
B=pd.read_csv(a.bundle/'inputs/GBM_model_data.csv');historical=[];hp=[]
for key,f in oldf.items():
 co,m=key.split('__',1);tr,te=(D,C) if co=='LGG' else (B,C4);s=f['spec'];mu=pd.Series(f['reference_mean'],dtype=float);sd=pd.Series(f['reference_sd'],dtype=float);beta=np.array(f['coefficients']);cols=list(mu.index);names=f['feature_order'];
 def make(x,adapt=None):
  z=(x[cols]-mu)/sd
  if adapt is not None:
   genes=[g for g in cols if g not in ex.BASE];z.loc[:,genes]=(x[genes]-adapt[genes].mean())/adapt[genes].std(ddof=0)
  result={n:z[n].to_numpy() for n in names if n in z}
  if s['controls']:result.update(neuronal_control=z[ex.conf['control_genes'][:2]].mean(1).to_numpy(),proliferation_control=z[ex.conf['control_genes'][2:]].mean(1).to_numpy())
  if s['kind']=='mean':result['equal_mean']=z[s['genes']].mean(1).to_numpy()
  if s['kind']=='means':
   for g,gg in s['groups'].items():
    gg=[v for v in gg if v in s['genes']]
    if gg:result[g+'_mean']=z[gg].mean(1).to_numpy()
  return np.column_stack([result[n] for n in names])
 r=make(te)@beta;trr=make(tr)@beta;prev=oldpred.query("cohort==@co and model==@m and policy=='Fixed TCGA' and subset=='All eligible'");np.testing.assert_allclose(pd.Series(r,index=te.patient).reindex(prev.patient),prev.risk,atol=1e-8)
 for pol,z in [('Fixed TCGA',r),('CGGA expression adaptation',make(te,te)@beta)]:
  for sub,k in [('All eligible',np.ones(len(te),bool)),('Unflagged',~te.qc_flag.to_numpy())]:
   d=te.loc[k];sv={tau:cal.survival(tr,trr,z[k],tau) for tau in [365.,1095.]} if pol=='Fixed TCGA' else None;k0=dict(cohort=co,model=m,policy=pol,subset=sub);historical.append(dict(k0,n=len(d),events=int(d.event.sum()),**metric(d,d,z[k],sv)));hp.extend(dict(k0,patient=pid,risk=v,time=t,event=e,grade=g) for pid,v,t,e,g in zip(d.patient,z[k],d.time,d.event,d.grade_num))
for data,name in [(rows,'current_external_metrics'),(pr,'current_external_predictions'),(shift,'current_feature_logrisk_shift'),(decomp,'current_calibration_decomposition'),(rec,'current_recalibration_folds'),(recpred,'current_recalibration_predictions'),(bi,'current_binary_external'),(historical,'current_historical_external_metrics'),(hp,'current_historical_external_predictions')]:pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
# Canonical bootstrap: already executed 2,000-draw corrected CGGA693 and original unchanged CGGA325; do not rerun.
x=pd.read_csv(P/'CGGA693_whitespace_bootstrap.csv');y=pd.read_csv(P/'bootstrap_2000_primary.csv');z=pd.concat([x,y[y.cohort.str.startswith('CGGA325')]],ignore_index=True);assert len(z)==160;z.to_csv(O/'current_bootstrap_2000.csv',index=False)
print('Current external summary',len(rows),len(pr),'historical',len(historical),'binary',len(bi));print(pd.DataFrame(decomp).query("model=='Ridge' and tau==1095 and policy!='Target z-scaling (genes only)'").to_string(index=False))
