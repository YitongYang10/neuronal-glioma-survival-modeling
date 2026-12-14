"""Post-run checks, paired patient bootstrap, and descriptive PH diagnostics."""
from extension import *
from cox_core import pairs,censor_survival
import scipy, sklearn, statsmodels

def bootstrap_fast():
 d=pd.read_csv(O/'external_predictions.csv');rng=np.random.default_rng(SEED+99);rows=[]
 for (co,pol,sub),g in d.groupby(['cohort','policy','subset']):
  meta=g.drop_duplicates('patient').set_index('patient')[['time','event','grade']];r=g.pivot(index='patient',columns='model',values='risk').reindex(meta.index);assert r.notna().all().all();t=meta.time.to_numpy();e=meta.event.to_numpy();gr=meta.grade.to_numpy();v=r.to_numpy();cols=list(r.columns);i,j=pairs(t,e);good=(v[i]>v[j]).astype(float)+.5*(v[i]==v[j]);pt=good.mean(0);counts=[]
  for _ in range(500):
   ix=np.concatenate([rng.choice(np.flatnonzero(gr==k),size=int((gr==k).sum()),replace=True) for k in np.unique(gr)]);counts.append(np.bincount(ix,minlength=len(t)))
  counts=np.array(counts);vals=[]
  for b in np.array_split(counts,10):
   weights=b[:,i]*b[:,j];vals.append((weights@good)/weights.sum(1)[:,None])
  vals=np.vstack(vals);assert np.isfinite(vals).all()
  # Compare first weighted bootstrap to actual repeated patient array.
  ix=np.repeat(np.arange(len(t)),counts[0]);np.testing.assert_allclose(vals[0],[concordance(t[ix],e[ix],v[ix,k])[0] for k in range(len(cols))])
  for j,n in enumerate(cols):
   for k,base in [(-1,'')]+list(enumerate(cols)):
    if k==j:continue
    a=vals[:,j] if k<0 else vals[:,j]-vals[:,k];lo,hi=np.quantile(a,[.025,.975]);rows.append(dict(cohort=co,policy=pol,subset=sub,model=n,baseline=base,estimate=pt[j] if k<0 else pt[j]-pt[k],lo=lo,hi=hi))
 save(rows,'external_bootstrap');print('paired bootstrap groups',d.groupby(['cohort','policy','subset']).ngroups,flush=True)

def metric_reference(train,test,r,tau=1095.):
 t=test.time.to_numpy();e=test.event.to_numpy();trt=train.time.to_numpy();tre=train.event.to_numpy();r=np.asarray(r)
 # Independently compute left-limit censoring KM product and IPCW pair sums.
 def G(x):
  out=1.
  for u in sorted(set(trt[trt<x])):out*=1-((trt==u)&(tre==0)).sum()/(trt>=u).sum()
  return out
 cases=np.where((t<=tau)&(e==1))[0];ctrl=np.where(t>tau)[0];num=den=an=ad=0.
 if any(G(t[i])<=.05 for i in cases):return np.nan,np.nan
 for i in cases:
  gi=G(t[i]);w=1/gi**2
  for j in range(len(t)):
   if t[i]<t[j] or (t[i]==t[j] and e[j]==0):num+=w*(float(r[i]>r[j])+.5*(r[i]==r[j]));den+=w
  for j in ctrl:an+=(float(r[i]>r[j])+.5*(r[i]==r[j]))/gi;ad+=1/gi
 return num/den if den else np.nan,an/ad if ad else np.nan

def audit():
 d,c=load();w=d[d.who.isin(WHO)].copy();rng=np.random.default_rng(SEED+123);checks=[]
 for z in range(12):
  tr=pd.DataFrame(dict(time=rng.integers(1,2200,60),event=rng.binomial(1,.6,60)));te=pd.DataFrame(dict(time=rng.integers(1,2200,35),event=rng.binomial(1,.6,35),grade_num=rng.integers(2,4,35)));r=rng.integers(0,8,len(te));m=metrics(tr,te,r);a,b=metric_reference(tr,te,r);np.testing.assert_allclose([m['ipcw_cindex'],m['auc_3y']],[a,b],atol=1e-10,equal_nan=True);checks.append(dict(case=z,ipcw=m['ipcw_cindex'],reference_ipcw=a,auc=m['auc_3y'],reference_auc=b))
 save(checks,'independent_metric_reference');print('12 independent IPCW/AUC checks passed',flush=True)
 f=pd.read_csv(O/'outer_folds.csv');p=pd.read_csv(O/'outer_predictions.csv');t=pd.read_csv(O/'inner_tuning.csv');assert len(f)==375 and not p.duplicated(['run','model','repeat','patient']).any();assert f.residual.max()<6e-6 and t.max_residual.max()<6e-6;assert np.isfinite(f.cindex).all()
 for (run,model,rep),g in p.groupby(['run','model','repeat']):
  n=int(pd.read_csv(O/'populations.csv').set_index('run').loc[run,'n']);assert len(g)==n
 for (run,rep,fold),g in p.groupby(['run','repeat','fold']):
  ids=g.groupby('model').patient.apply(lambda x:tuple(sorted(x)));assert len(set(ids))==1
 # PH exploratory on fitted score, development only; not formal testing of penalized individual coefficients.
 ph=[];local_tune=[]
 for s in [sp('WHO + Clinical','none','who'),sp('WHO + Ridge','ridge','who'),sp('WHO + Group Cox','group','who'),sp('WHO + context interaction','group','who',True)]:
  hp=tune(w,s,SEED+9000,dict(run='PH_exploratory',model=s[0],repeat=-1,fold=-1));p0=prep(w,w,s);_,risk,_=fit(p0,w,hp);ref=PHReg(w.time,risk[:,None],status=w.event,ties='breslow').fit(disp=0);res=np.asarray(ref.schoenfeld_residuals)[:,0];mask=w.event.eq(1).to_numpy()&np.isfinite(res);rho,pv=spearmanr(w.time.to_numpy()[mask],res[mask]);ph.append(dict(model=s[0],events=int(mask.sum()),rho=rho,p_descriptive=pv))
 save(ph,'exploratory_PH_score_diagnostic');save(T,'PH_tuning');print('PH exploratory complete',flush=True)
 # Paired internal repeat differences (descriptive, not independent CIs).
 rr=pd.read_csv(O/'repeat_metrics.csv');out=[]
 for run,g in rr.groupby('run'):
  pivot=g.pivot(index='repeat',columns='model',values='cindex');
  for a in pivot:
   for b in pivot:
    if a==b:continue
    dif=pivot[a]-pivot[b];out.append(dict(run=run,model=a,baseline=b,mean_delta=dif.mean(),min_delta=dif.min(),max_delta=dif.max()))
 save(out,'paired_internal_repeat_deltas')
 save([dict(file=x.name,sha256=hashlib.sha256(x.read_bytes()).hexdigest(),bytes=x.stat().st_size) for x in sorted(D.iterdir()) if x.is_file()],'input_hashes');(O/'run_metadata.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,statsmodels=statsmodels.__version__,seed=SEED,repeats=R,outer=K,inner=J,raw_CGGA325_available=(D/'CGGA.mRNAseq_325.RSEM-genes.20200506.txt.zip').is_file(),outer_fits=len(f),max_outer_residual=f.residual.max(),max_saved_inner_residual=t.max_residual.max(),status='computed; see replay and final audit documentation'),indent=2));print('audit checks passed',flush=True)
if __name__=='__main__':bootstrap_fast();audit()
