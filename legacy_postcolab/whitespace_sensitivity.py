"""Restore patients excluded solely because of whitespace in CGGA693 gender metadata.
Frozen coefficients and source scaling unchanged. Original archived cohorts preserved.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,sys,json
from pathlib import Path
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.bundle.resolve()));import extension as ex,cox_core as core,calibration as cal
O=Path(__file__).resolve().parent/'results';D,C=ex.load();I=D[D.IDH_hotspot.notna()].copy();cg=pd.read_csv(O/'whitespace_corrected_CGGA_model_data.csv');qc=pd.read_csv(a.bundle/'inputs/cgga693_raw_count_sample_metrics.csv');cg=cg.merge(qc[['sample','prior_59_cluster']],on='sample',validate='one_to_one');cg['IDH_hotspot']=cg.idh.map({'Mutant':1.,'Wildtype':0.});frozen=json.loads((a.bundle/'results/frozen_models.json').read_text());rows=[];pred=[]
for co,tr,te,ss in [('CGGA693_all',D,cg,ex.models()),('CGGA693_IDH_matched',I,cg[cg.IDH_hotspot.notna()],ex.models()+ex.models('idh','IDH + '))]:
 for s in ss:
  f=frozen[co+'|'+s[0]];p=ex.prep(tr,te,s);beta=np.array(f['beta']);assert p[2]==f['features'];r=p[1]@beta;adapt=ex.prep(tr,te,s,adapt=te)[1]@beta
  for pol,z in [('Fixed TCGA',r),('Adapted cohort expression',adapt)]:
   for sub,mask in [('All eligible',np.ones(len(te),bool)),('Unflagged',~te.qc_flag.to_numpy()),('Exclude 59-core',~te.prior_59_cluster.to_numpy())]:
    d=te.loc[mask];risk=z[mask];c,n=core.concordance(d.time,d.event,risk);s3=cal.survival(tr,p[0]@beta,risk,1095.) if pol=='Fixed TCGA' else None;key=dict(cohort=co,policy=pol,subset=sub,model=s[0]);rows.append(dict(key,n=len(d),events=int(d.event.sum()),C=c,mean_predicted_3y=s3.mean() if s3 is not None else np.nan,observed_KM_3y=cal.km(d.time.to_numpy(),d.event.to_numpy(),1095.)));pred.extend(dict(key,patient=i,risk=v,time=t,event=e,grade=g) for i,v,t,e,g in zip(d.patient,risk,d.time,d.event,d.grade_num))
pd.DataFrame(rows).to_csv(O/'CGGA693_whitespace_sensitivity.csv',index=False);pd.DataFrame(pred).to_csv(O/'CGGA693_whitespace_predictions.csv',index=False)
# Paired bootstrap on corrected fixed primary set; use same grade-stratified patient procedure.
rng=np.random.default_rng(476299);out=[]
for co,q in pd.DataFrame(pred).query("policy=='Fixed TCGA' and subset=='All eligible'").groupby('cohort'):
 meta=q.drop_duplicates('patient').set_index('patient')[['time','event','grade']];R=q.pivot(index='patient',columns='model',values='risk').reindex(meta.index);t=meta.time.to_numpy();e=meta.event.to_numpy();g=meta.grade.to_numpy();ii,jj=core.pairs(t,e);r=R.to_numpy();correct=(r[ii]>r[jj]).astype(float)+.5*(r[ii]==r[jj]);points=correct.mean(0);vals=[]
 for start in range(0,2000,50):
  counts=np.zeros((50,len(meta)))
  for grade in np.unique(g):
   ids=np.flatnonzero(g==grade);counts[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=50)
  weights=counts[:,ii]*counts[:,jj];den=weights.sum(1);vals.append((weights@correct)/den[:,None])
 vals=np.vstack(vals);names=list(R.columns)
 for j,m in enumerate(names):
  for k,b in [(-1,'')]+list(enumerate(names)):
   if k==j:continue
   z=vals[:,j] if k<0 else vals[:,j]-vals[:,k];lo,hi=np.nanquantile(z,[.025,.975]);out.append(dict(cohort=co,model=m,baseline=b,n_draws=2000,estimate=points[j] if k<0 else points[j]-points[k],lo=lo,hi=hi))
pd.DataFrame(out).to_csv(O/'CGGA693_whitespace_bootstrap.csv',index=False);print(pd.DataFrame(rows).query("policy=='Fixed TCGA' and subset=='All eligible'").to_string(index=False))
