"""Post-Colab exploratory transport and stability analysis. Never refits frozen predictor.
Target recalibration uses disjoint calibration folds; original fixed predictions remain primary.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True,type=Path);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()))
import extension as ex, calibration as cal,cox_core as core
O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);ex.O=O
# Imported audit module expects both paths; use direct independent event-before-censor implementation.
def G(ref,q):
 t=ref.time.to_numpy();e=ref.event.to_numpy();u,inv,c=np.unique(t,return_inverse=True,return_counts=True);risk=len(t)-np.r_[0,np.cumsum(c)[:-1]];events=np.bincount(inv,weights=e);cens=c-events;den=risk-events;return np.r_[1.,np.cumprod(1-np.divide(cens,den,out=np.zeros_like(cens,dtype=float),where=den>0))][np.searchsorted(u,q,side='right')]
def brier(ref,d,s,tau):
 t=d.time.to_numpy();case=(t<=tau)&d.event.eq(1).to_numpy();ctrl=t>tau;gg=G(ref,t);gt=G(ref,[tau])[0];return ((s[case]**2/gg[case]).sum()+((1-s[ctrl])**2/gt).sum())/len(d) if (gg[case]>.05).all() and gt>.05 else np.nan
D,C=ex.load();c325,raw=ex.load325();assert raw;I=D[D.IDH_hotspot.notna()].copy();targets={'CGGA693_all':(D,C),'CGGA325':(D,c325),'CGGA693_IDH_matched':(I,C[C.IDH_hotspot.notna()]),'CGGA325_IDH_matched':(I,c325[c325.IDH_hotspot.notna()])};ref=a.bundle/'results';frozen=json.loads((ref/'frozen_models.json').read_text());p0=pd.read_csv(ref/'external_predictions.csv');shift=[];sc=[];rec=[];rp=[]
for co,(tr,te) in targets.items():
 for m in (['Clinical','Equal score','Ridge','Group Cox'] if 'IDH_matched' not in co else ['IDH + Clinical','IDH + Equal score','IDH + Ridge','IDH + Group Cox']):
  f=frozen[co+'|'+m];p=ex.prep(tr,te,f['spec']);beta=np.array(f['beta']);trainrisk=p[0]@beta;risk=p[1]@beta;r0=p0[(p0.cohort==co)&(p0.model==m)&(p0.policy=='Fixed TCGA')&(p0.subset=='All eligible')].set_index('patient').risk.reindex(te.patient).to_numpy();np.testing.assert_allclose(risk,r0,atol=1e-8);adapt=ex.prep(tr,te,f['spec'],adapt=te)[1]@beta;deltas=(p[1].mean(axis=0)-p[0].mean(axis=0))*beta;assert np.isclose(deltas.sum(),risk.mean()-trainrisk.mean());
  for n,v in zip(p[2],deltas):shift.append(dict(cohort=co,model=m,feature=n,mean_logrisk_shift=v))
  geneix=np.array([n in ex.G or n=='equal_score' for n in p[2]]);gene_shift=deltas[geneix].sum();clinical_shift=deltas[~geneix].sum();centered=risk-gene_shift
  for tau in [365.,1095.]:
   for policy,z in [('Fixed TCGA',risk),('Target mean centering (genes only)',centered),('Target z-scaling (genes only)',adapt)]:
    s=cal.survival(tr,trainrisk,z,tau);sc.append(dict(cohort=co,model=m,policy=policy,tau=tau,n=len(te),gene_mean_logrisk_shift=gene_shift,clinical_mean_logrisk_shift=clinical_shift,mean_predicted_survival=s.mean(),observed_KM=cal.km(te.time.to_numpy(),te.event.to_numpy(),tau),brier=brier(te,te,s,tau),C=core.concordance(te.time,te.event,z)[0]))
  # Recalibrate target baseline on 4/5 of target patients with the source risk held fixed; assess remaining 1/5.
  for fold,(aa,bb) in enumerate(StratifiedKFold(5,shuffle=True,random_state=4762).split(te,te.event)):
   ca=te.iloc[aa];ev=te.iloc[bb];assert not set(ca.patient)&set(ev.patient)
   for tau in [365.,1095.]:
    for policy,z in [('Frozen source',risk),('Target baseline recalibration',risk),('Target baseline + source-scale gene adaptation',adapt)]:
     # Adaptation here uses whole target expression (outcome-free, transductive sensitivity), explicitly not deployment.
     s=cal.survival(tr,trainrisk,z[bb],tau) if policy=='Frozen source' else cal.survival(ca,z[aa],z[bb],tau)
     rec.append(dict(cohort=co,model=m,fold=fold,policy=policy,tau=tau,n=len(ev),brier=brier(ca,ev,s,tau),mean_survival=s.mean()))
     rp.extend(dict(cohort=co,model=m,fold=fold,policy=policy,tau=tau,patient=p,survival=v) for p,v in zip(ev.patient,s))
for arr,name in [(shift,'feature_logrisk_shift'),(sc,'calibration_transport_decomposition'),(rec,'recalibration_fold'),(rp,'recalibration_heldout_predictions')]:pd.DataFrame(arr).to_csv(O/(name+'.csv'),index=False)
r=pd.DataFrame(rec);res=[]
for k,g in r.groupby(['cohort','model','policy','tau']):res.append(dict(zip(['cohort','model','policy','tau'],k),brier=np.average(g.brier,weights=g.n) if g.brier.notna().all() else np.nan,mean_survival=np.average(g.mean_survival,weights=g.n)))
pd.DataFrame(res).to_csv(O/'recalibration_summary.csv',index=False)
# Coefficient stability, same outer fits; zero means sparse selection, not proof of no association.
co=pd.read_csv(ref/'outer_coefficients.csv');rows=[]
for (run,m,feature),g in co.groupby(['run','model','feature']):
 if feature in ex.G or '*mechanism' in feature:rows.append(dict(run=run,model=m,feature=feature,n=len(g),median=g.beta.median(),q1=g.beta.quantile(.25),q3=g.beta.quantile(.75),positive=(g.beta>1e-6).mean(),negative=(g.beta< -1e-6).mean(),selected=(g.beta.abs()>1e-6).mean()))
pd.DataFrame(rows).to_csv(O/'molecular_coefficient_stability.csv',index=False)
# Conditional paired bootstrap: 2,000 grade-stratified resamples of frozen predictions. Multiplicity weighting retains duplicate-copy comparable pairs.
rng=np.random.default_rng(476299);out=[]
for (co,pol,sub),q in p0.query("policy=='Fixed TCGA' and subset=='All eligible'").groupby(['cohort','policy','subset']):
 meta=q.drop_duplicates('patient').set_index('patient')[['time','event','grade']];R=q.pivot(index='patient',columns='model',values='risk').reindex(meta.index);t=meta.time.to_numpy();e=meta.event.to_numpy();g=meta.grade.to_numpy();ii,jj=core.pairs(t,e);r=R.to_numpy();correct=(r[ii]>r[jj]).astype(float)+.5*(r[ii]==r[jj]);points=correct.mean(0);vals=[]
 for start in range(0,2000,50):
  counts=np.zeros((50,len(meta)))
  for grade in np.unique(g):
   ids=np.flatnonzero(g==grade);counts[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=50)
  weights=counts[:,ii]*counts[:,jj];den=weights.sum(1);vals.append(np.divide(weights@correct,den[:,None],out=np.full((50,r.shape[1]),np.nan),where=den[:,None]>0))
 vals=np.vstack(vals);names=list(R.columns)
 for j,m in enumerate(names):
  for k,b in [(-1,'')]+list(enumerate(names)):
   if k==j:continue
   z=vals[:,j] if k<0 else vals[:,j]-vals[:,k];lo,hi=np.nanquantile(z,[.025,.975]);out.append(dict(cohort=co,model=m,baseline=b,n_draws=2000,estimate=points[j] if k<0 else points[j]-points[k],lo=lo,hi=hi))
pd.DataFrame(out).to_csv(O/'bootstrap_2000_primary.csv',index=False)
print('transport decomposition, cross-fitted recalibration, stability, 2000 bootstrap complete')
