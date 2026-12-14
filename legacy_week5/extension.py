"""Retrospective molecular-context extension; independent from lab association analyses."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import check_grad
from scipy.stats import spearmanr
from statsmodels.duration.hazard_regression import PHReg
from threadpoolctl import threadpool_limits
from cox_core import CoxLoss,fit_cox,concordance,metrics,slow_concordance
threadpool_limits(1)
ROOT=Path(__file__).resolve().parent; D=ROOT/'inputs'; O=ROOT/'results'; O.mkdir(exist_ok=True)
SEED=4762; R=3; K=5; J=3
conf=json.loads((D/'signature_definition.json').read_text()); G=conf['signature']; GROUPS=list(conf['groups'].values()); BASE=['age','sex_num','grade_num']
WHO=['astrocytoma_IDHmut','glioblastoma_IDHwt','oligodendroglioma_IDHmut_1p19qcodel']
RIDGE=[.001,.01,.1,.5]; GRP=[0,.005,.02,.08]
F=[]; P=[]; T=[]; B=[]; E=[]; EP=[]; BOOT=[]; frozen={}; pops=[]
def save(x,name):pd.DataFrame(x).to_csv(O/(name+'.csv'),index=False)
def load():
 a=pd.read_csv(D/'LGG_model_data.csv');m=pd.read_csv(D/'tcga_molecular_matched_samples.csv');d=a.merge(m,on='patient',suffixes=('','_m'),validate='one_to_one');assert len(d)==len(a)==510
 for x,y in [('sample','sample_m'),('time','time_m'),('event','event_m'),('age','age_m'),('sex_num','sex_num_m'),('grade_num','grade')]:assert (d[x]==d[y]).all(),x
 c=pd.read_csv(D/'CGGA_model_data.csv');q=pd.read_csv(D/'cgga693_raw_count_sample_metrics.csv');c=c.merge(q[['sample','prior_59_cluster','qc_flag','time','event','age','sex_num','grade_num']],on='sample',suffixes=('','_q'),validate='one_to_one');assert len(c)==266
 for x in ['time','event','age','sex_num','grade_num','qc_flag']:assert (c[x]==c[x+'_q']).all(),x
 c['IDH_hotspot']=c.idh.map({'Mutant':1.,'Wildtype':0.});assert c.qc_flag.sum()==36 and c.prior_59_cluster.sum()==31
 return d,c
def sp(name,kind='none',ctx='none',inter=False):return (name,kind,ctx,inter)
def models(ctx='none',prefix=''):
 return [sp(prefix+n,k,ctx) for n,k in [('Clinical','none'),('Equal score','mean'),('Ridge','ridge'),('Group Cox','group')]]
def prep(a,b,s,adapt=None):
 name,kind,ctx,inter=s;cols=BASE+(['IDH_hotspot'] if ctx=='idh' else [])+(['purity'] if ctx in ['purity','who_purity'] else []);features=cols+(G if kind!='none' else []);mu=a[features].mean();sd=a[features].std(ddof=0);assert (sd>0).all()
 def make(d,test=False):
  z=(d[features]-mu)/sd
  if test and adapt is not None and kind!='none':z.loc[:,G]=(d[G]-adapt[G].mean())/adapt[G].std(ddof=0)
  X=z[cols].to_numpy();names=cols.copy();contexts=[]
  if ctx.startswith('who'):
   assert d.who.isin(WHO).all();contexts=[d.who.eq(w).to_numpy(float) for w in WHO[1:]];X=np.column_stack([X,*contexts]);names+=['WHO:'+w for w in WHO[1:]]
  nc=len(names);groups=[];ix=[]
  if kind=='mean':X=np.column_stack([X,z[G].mean(1)]);names+=['equal_score']
  elif kind in ['ridge','group']:
   X=np.column_stack([X,z[G]]);names+=G;groups=[[names.index(g) for g in gg] for gg in GROUPS] if kind=='group' else []
   if inter:
    for w,v in zip(WHO[1:],contexts):
     for j,gg in enumerate(GROUPS):
      ix.append(len(names));X=np.column_stack([X,z[gg].mean(1).to_numpy()*v]);names.append(f'WHO:{w}*mechanism{j+1}')
  return X,names,np.arange(len(names))>=nc,groups,ix
 A,names,mask,groups,ix=make(a);Z,*rest=make(b,True);assert rest[0]==names and np.isfinite(A).all() and np.isfinite(Z).all();return A,Z,names,mask,groups,ix,mu,sd
def grid(s):
 if s[1] in ['none','mean']:return [(0.,0.,0.)]
 if s[3]:return [(r,g,i) for r in RIDGE for g in [0,.02] for i in [.1,1.]]+[(r,g,np.inf) for r in RIDGE for g in GRP]
 return [(r,g,0.) for r in RIDGE for g in (GRP if s[1]=='group' else [0.])]
def fit(p,a,hp):
 A,Z,n,mask,groups,ix,mu,sd=p;r,g,i=hp;keep=np.ones(len(n),bool);weights=np.ones(len(n))
 if ix:
  if np.isinf(i):keep[ix]=False
  else:weights[ix]=i/r
 f=fit_cox(A[:,keep],a.time,a.event,mask[keep],groups,lr=r,lg=g,weights=weights[keep],max_iter=1500)
 if not f['converged']:f=fit_cox(A[:,keep],a.time,a.event,mask[keep],groups,lr=r,lg=g,weights=weights[keep],max_iter=6000)
 assert f['converged'],(hp,f['residual']);beta=np.zeros(len(n));beta[keep]=f['beta'];return beta,Z@beta,f

def splits(d,k,seed):
 st=d.grade_num.astype(int).astype(str)+'_'+d.event.astype(int).astype(str)
 if st.value_counts().min()<k:st=d.event.astype(int)
 return list(StratifiedKFold(k,shuffle=True,random_state=seed).split(d,st))
def tune(d,s,seed,key):
 hp=grid(s)
 if len(hp)==1:return hp[0]
 data=[(d.iloc[a],d.iloc[b],prep(d.iloc[a],d.iloc[b],s)) for a,b in splits(d,J,seed)];val=[]
 for h in hp:
  num=den=0.;res=0.
  for a,b,p in data:
   _,z,f=fit(p,a,h);c,n=concordance(b.time,b.event,z);assert n>0 and np.isfinite(c);num+=c*n;den+=n;res=max(res,f['residual'])
  val.append(num/den);T.append(dict(**key,ridge=h[0],group=h[1],interaction_ridge=h[2],inner_C=val[-1],max_residual=res))
 return hp[int(np.argmax(val))]
def persist():
 for x,n in [(F,'outer_folds'),(P,'outer_predictions'),(T,'inner_tuning'),(B,'outer_coefficients'),(pops,'populations')]:save(x,n)
 rows=[];f=pd.DataFrame(F)
 for (run,model,rep),d in f.groupby(['run','model','repeat']):
  row=dict(run=run,model=model,repeat=rep)
  for k,w in [('cindex','pairs'),('ipcw_cindex','ipcw_pairs'),('auc_3y','auc_cases')]+[(f'c_grade{g}',f'pairs_grade{g}') for g in [2,3]]+[(f'c_{w}',f'pairs_{w}') for w in WHO]:
   x=d[d[k].notna() & d[w].gt(0)];row[k]=np.average(x[k],weights=x[w]) if len(x) else np.nan;row[w]=x[w].sum()
  rows.append(row)
 save(rows,'repeat_metrics');r=pd.DataFrame(rows);cols=['cindex','ipcw_cindex','auc_3y','c_grade2','c_grade3']+['c_'+w for w in WHO];save(r.groupby(['run','model'])[cols].mean().reset_index().merge(r.groupby(['run','model']).cindex.agg(['min','max']).reset_index()),'summary')
def cv(d,ss,run,reps=R):
 print(run,len(d),int(d.event.sum()),flush=True)
 if not any(x['run']==run for x in pops):pops.append(dict(run=run,n=len(d),events=int(d.event.sum())))
 for rep in range(reps):
  if sum(x['run']==run and x['repeat']==rep for x in F)==len(ss)*K:continue
  for fold,(a,b) in enumerate(splits(d,K,SEED+rep)):
   tr=d.iloc[a];te=d.iloc[b];assert not set(tr.patient)&set(te.patient)
   for s in ss:
    key=dict(run=run,model=s[0],repeat=rep,fold=fold);hp=tune(tr,s,SEED+1000+rep*100+fold,key);p=prep(tr,te,s);beta,z,f=fit(p,tr,hp);row=dict(key,**metrics(tr,te,z),n=len(te),events=int(te.event.sum()),ridge=hp[0],group=hp[1],interaction_ridge=hp[2],residual=f['residual'])
    for w in WHO:
     ix=te.who.eq(w).to_numpy();row['c_'+w],row['pairs_'+w]=concordance(te.time.to_numpy()[ix],te.event.to_numpy()[ix],z[ix])
    F.append(row);P.extend(dict(key,patient=x,time=t,event=e,grade=g,who=w,risk=v) for x,t,e,g,w,v in zip(te.patient,te.time,te.event,te.grade_num,te.who,z));B.extend(dict(key,feature=n,beta=v) for n,v in zip(p[2],beta))
  persist();print('  repeat',rep+1,'done',flush=True)
def ext(tr,te,ss,label,adapt_only=False):
 for s in ss:
  hp=tune(tr,s,SEED+9000,dict(run=label,model=s[0],repeat=-1,fold=-1));p=prep(tr,te,s);beta,z,f=fit(p,tr,hp);frozen[label+'|'+s[0]]=dict(features=p[2],beta=beta.tolist(),mean=p[6].to_dict(),sd=p[7].to_dict(),hp=list(hp),spec=s)
  for pol in (['Adapted cohort expression'] if adapt_only else ['Fixed TCGA','Adapted cohort expression']):
   r=z if pol=='Fixed TCGA' else prep(tr,te,s,adapt=te)[1]@beta
   for sub in ['All eligible','Unflagged','Exclude 59-core'] if 'prior_59_cluster' in te else ['All eligible','Unflagged']:
    keep=np.ones(len(te),bool) if sub=='All eligible' else ~te.qc_flag.to_numpy() if sub=='Unflagged' else ~te.prior_59_cluster.to_numpy();d=te.loc[keep];v=r[keep];key=dict(cohort=label,model=s[0],policy=pol,subset=sub);E.append(dict(key,n=len(d),events=int(d.event.sum()),**metrics(d,d,v)));EP.extend(dict(key,patient=p,time=t,event=e,grade=g,risk=x) for p,t,e,g,x in zip(d.patient,d.time,d.event,d.grade_num,v))
 save(E,'external_metrics');save(EP,'external_predictions');(O/'frozen_models.json').write_text(json.dumps(frozen,indent=2));print(label,'done',flush=True)
def bootstrap():
 d=pd.DataFrame(EP);rng=np.random.default_rng(SEED+99)
 for (co,pol,sub),g in d.groupby(['cohort','policy','subset']):
  meta=g.drop_duplicates('patient').set_index('patient')[['time','event','grade']];r=g.pivot(index='patient',columns='model',values='risk').reindex(meta.index);assert r.notna().all().all();t=meta.time.to_numpy();e=meta.event.to_numpy();gr=meta.grade.to_numpy();v=r.to_numpy();cols=list(r.columns);vals=[]
  for _ in range(500):
   ix=np.concatenate([rng.choice(np.flatnonzero(gr==k),size=int((gr==k).sum()),replace=True) for k in np.unique(gr)]);vals.append([concordance(t[ix],e[ix],v[ix,j])[0] for j in range(v.shape[1])])
  vals=np.array(vals);pt=[concordance(t,e,v[:,j])[0] for j in range(v.shape[1])]
  for j,n in enumerate(cols):
   for k,base in [(-1,'')]+list(enumerate(cols)):
    if k==j:continue
    a=vals[:,j] if k<0 else vals[:,j]-vals[:,k];lo,hi=np.nanquantile(a,[.025,.975]);BOOT.append(dict(cohort=co,policy=pol,subset=sub,model=n,baseline=base,estimate=pt[j] if k<0 else pt[j]-pt[k],lo=lo,hi=hi))
 save(BOOT,'external_bootstrap')
def checks(w):
 rng=np.random.default_rng(SEED);X=rng.normal(size=(220,5));t=rng.integers(1,100,220);e=rng.binomial(1,.5,220);b=rng.normal(size=5);obj=CoxLoss(X,t,e);rr=np.array([0,.01,.1,1,.3]);err=check_grad(lambda b:obj.smooth(b,rr)[0],lambda b:obj.smooth(b,rr)[1],b);assert err<1e-5
 f=fit_cox(X,t,e,[False]*5);ref=PHReg(t,X,status=e,ties='breslow').fit(disp=0);diff=max(abs(f['beta']-ref.params));assert f['converged'] and diff<3e-5
 for _ in range(20):
  t=rng.integers(1,8,30);e=rng.integers(0,2,30);z=rng.integers(0,5,30);np.testing.assert_allclose(concordance(t,e,z),slow_concordance(t,e,z))
 a,b=splits(w,K,SEED)[0];tr=w.iloc[a];te=w.iloc[b].copy();s=sp('test','group','who',True);p=prep(tr,te,s);te[G]+=100;p2=prep(tr,te,s);np.testing.assert_allclose(p[0],p2[0]);np.testing.assert_allclose(p[6],p2[6]);assert not np.allclose(p[1],p2[1]);assert len(p[5])==8
 _,z,_=fit(p,tr,(.1,.02,np.inf));_,za,_=fit(prep(tr,w.iloc[b],sp('add','group','who')),tr,(.1,.02,0));np.testing.assert_allclose(z,za,atol=1e-9)
 save([dict(check='gradient finite difference',value=err),dict(check='reference Breslow coefficients',value=diff),dict(check='independent Harrell tie cases',value=20),dict(check='train-only transforms invariant',value=1),dict(check='disabled interaction equals additive',value=1)],'numerical_checks')
def load325():
 c325=pd.read_csv(D/'cgga325_primary_sample_analysis.csv'); assert c325['sample'].is_unique and len(c325)==229
 raw=D/'CGGA.mRNAseq_325.RSEM-genes.20200506.txt.zip';has_raw=raw.is_file()
 if has_raw:
  import zipfile
  assert hashlib.sha256(raw.read_bytes()).hexdigest()=='78f1549f5d369f2381fa11501855929d4b5e493a2d129a3c81af2f522afb186b'
  with zipfile.ZipFile(raw) as zz:
   names=[n for n in zz.namelist() if n.endswith('.txt') and not n.startswith('__MACOSX')]; assert len(names)==1
   with zz.open(names[0]) as f:x=pd.read_csv(f,sep='\t').set_index('Gene_Name')
  assert x.index.is_unique and x.columns.is_unique and len(x.columns)==325 and set(c325['sample'])<=set(x.columns) and set(G)<=set(x.index)
  assert np.isfinite(x.to_numpy()).all() and (x.to_numpy()>=0).all()
  z=np.log2(x.loc[G,c325['sample']].T+1); z.index=c325.index
  zz=(z-z.mean())/z.std(ddof=1);np.testing.assert_allclose(zz.to_numpy(),c325[[g+'_z' for g in G]].to_numpy(),atol=1e-10)
  c325[G]=z
  save([dict(check='archive_SHA256',status='pass',value=hashlib.sha256(raw.read_bytes()).hexdigest()),dict(check='raw_gene_rows',status='pass',value=len(x)),dict(check='raw_sample_columns',status='pass',value=len(x.columns)),dict(check='primary_samples_matched',status='pass',value=len(c325)),dict(check='signature_gene_coverage',status='pass',value=len(G)),dict(check='max_z_score_reconstruction_error',status='pass',value=np.max(np.abs(zz.to_numpy()-c325[[g+'_z' for g in G]].to_numpy())))],'cgga325_raw_audit')
 else:
  for g in G:c325[g]=c325[g+'_z']
 c325=c325[c325.grade.isin([2,3]) & c325.os_valid & c325.age.gt(0)].dropna(subset=['age','sex_num','grade','time','event']+G).copy();c325['patient']=c325['sample'];c325['grade_num']=c325.grade;c325['IDH_hotspot']=c325.idh
 return c325,has_raw

def external_runs(d,c,i):
 ext(d,c,models(),'CGGA693_all');ci=c[c.IDH_hotspot.notna()].copy();ext(i,ci,models()+models('idh','IDH + '),'CGGA693_IDH_matched')
 c325,has_raw=load325();ext(d,c325,models(),'CGGA325',not has_raw);j=c325[c325.IDH_hotspot.notna()].copy();ext(i,j,models()+models('idh','IDH + '),'CGGA325_IDH_matched',not has_raw)
 save([x for x in T if x['repeat']==-1],'external_tuning')

def main():
 d,c=load();w=d[d.who.isin(WHO)].copy();i=d[d.IDH_hotspot.notna()].copy();u=w[w.purity.notna()].copy();assert len(w)==478 and int(w.event.sum())==113;checks(w)
 cv(w,models()+models('who','WHO + ')+[sp('WHO + context interaction','group','who',True)],'WHO_matched')
 cv(i,models()+models('idh','IDH + '),'IDH_matched')
 cv(u,models('who','WHO + ')+models('who_purity','WHO + purity + '),'WHO_purity_matched')
 external_runs(d,c,i)
 assert not pd.DataFrame(P).duplicated(['run','model','repeat','patient']).any();assert np.isfinite(pd.DataFrame(F).cindex).all();save(T,'inner_tuning');save([dict(file=x.name,sha256=hashlib.sha256(x.read_bytes()).hexdigest(),bytes=x.stat().st_size) for x in sorted(D.iterdir()) if x.is_file()],'input_hashes');(O/'run_metadata.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,seed=SEED,repeats=R,outer=K,inner=J,raw_CGGA325_available=(D/'CGGA.mRNAseq_325.RSEM-genes.20200506.txt.zip').is_file(),outer_fits=len(F)),indent=2));print('FINISHED',len(F),'outer fits',flush=True)
def restore():
 for name,arr in [('outer_folds',F),('outer_predictions',P),('inner_tuning',T),('outer_coefficients',B),('populations',pops)]:
  f=O/(name+'.csv')
  if f.exists():arr.extend(pd.read_csv(f).to_dict('records'))
if __name__=='__main__':
 if '--resume' in sys.argv:restore()
 main()
