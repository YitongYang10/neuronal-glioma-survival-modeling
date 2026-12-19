"""Reconstruct exact ML inputs; retrospective matched immune / historical panel sensitivity.
Run: python upstream_and_new_models.py --bundle <ML4FG_Final_Week5> --raw <directory> --data <directory>
Raw files are organized by TCGA cohort. Results are written to a separate directory.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,sys,json,hashlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=Path,required=True);ap.add_argument('--raw',type=Path);ap.add_argument('--data',type=Path);ap.add_argument('--processed',type=Path,help='Repeat modeling from the processed extended matrix');ap.add_argument('--audit-only',action='store_true');ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()));import extension as ex,cox_core as core
O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True)
# Archived GBM_Gene_Audit.xlsx: 54 candidate symbols (order preserved); NTF4 is unavailable in CGGA.
H='NLGN3 NRXN1 NRXN2 NRXN3 NLGN1 NLGN2 NLGN4X LRRC4 CADM1 CADM2 NCAM1 CNTNAP2 PTPRD BDNF NTRK2 NTRK1 NTRK3 NGF NTF3 NTF4 GDNF GFRA1 RET CAMK2A CAMK2B CAMK2D SEMA4F FOS JUN EGR1 EGR2 ARC NPAS4 DUSP1 NR4A1 IER2 GRIA2 GRIA4 SLC12A2 GRIA1 GRIA3 GRIN1 GRIN2A GRIN2B GRIK1 GABRA1 GABRA2 GABRB2 GABRB3 GABRG2 SLC6A1 SLC17A7 GAD1 GAD2'.split();assert len(H)==54
H53=[g for g in H if g!='NTF4'];HG=[[g for g in H[:13]],[g for g in H[13:26] if g!='NTF4'],H[26:36],H[36:]];assert list(map(len,HG))==[13,12,10,18]
# Exploratory marker scores, NOT estimated cell fractions, fixed before this run.
IMM={'T_cell':['CD3D','CD3E','CD4','CD8A'],'myeloid':['ITGAM','CD68','AIF1','TYROBP'],'B_cell':['CD79A','CD19']}
CTRL={'neuronal':ex.conf['control_genes'][:2],'proliferation':ex.conf['control_genes'][2:]};G=ex.G;GC=ex.conf['control_genes'];ALL=list(dict.fromkeys(H53+G+GC+sum(IMM.values(),[])))
rawhash=[];aud=[];cov=[]
def record(f):rawhash.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size));return f
def zread(f):
 with zipfile.ZipFile(record(f)) as z:
  ns=[n for n in z.namelist() if n.endswith(('.txt','.tsv')) and not n.startswith('__MACOSX')];assert len(ns)==1,ns
  with z.open(ns[0]) as h:return pd.read_csv(h,sep='\t',low_memory=False)
def tcga(co):
 x=pd.read_csv(record(a.raw/f'{co}_expression.tsv.gz'),sep='\t',index_col=0);assert x.index.is_unique and x.columns.is_unique
 c=pd.read_csv(record(a.raw/f'{co}_clinical.tsv'),sep='\t',low_memory=False);s=pd.read_csv(record(a.raw/f'{co}_survival.tsv'),sep='\t',low_memory=False);assert c.sampleID.is_unique and s['sample'].is_unique
 old=pd.read_csv(a.bundle/'inputs'/f'{co.upper()}_model_data.csv');cols=G+GC
 y=x.loc[cols].T.rename_axis('sample').reset_index();m=y.merge(c[['sampleID','age_at_initial_pathologic_diagnosis','gender']+(['neoplasm_histologic_grade'] if co=='lgg' else [])],left_on='sample',right_on='sampleID',how='left',validate='one_to_one').merge(s[['sample','OS','OS.time']],on='sample',how='left',validate='one_to_one');m['patient']=m['sample'].str[:12];m['age']=pd.to_numeric(m.age_at_initial_pathologic_diagnosis,errors='coerce');m['sex_num']=m.gender.str.strip().map({'MALE':1,'FEMALE':0});m['grade_num']=m.neoplasm_histologic_grade.map({'G2':2,'G3':3}) if co=='lgg' else 4;m['time']=pd.to_numeric(m['OS.time'],errors='coerce');m['event']=pd.to_numeric(m.OS,errors='coerce');eligible=m['sample'].str.endswith('-01') & m.time.gt(0) & m.event.isin([0,1]) & m.age.gt(0)&m.sex_num.notna()&m.grade_num.notna()&np.isfinite(m[cols]).all(axis=1);reb=m.loc[eligible,old.columns].set_index('sample'); assert reb.index.is_unique and reb.patient.is_unique
 assert set(reb.index)==set(old['sample']),(co,len(reb),len(old),set(reb.index)^set(old['sample']))
 r=reb.loc[old['sample']];old=old.set_index('sample');assert r.patient.equals(old.patient);delta=np.max(abs(r.select_dtypes('number').to_numpy()-old.select_dtypes('number').to_numpy()));assert delta<1e-10,delta
 aud.append(dict(cohort=co,raw_genes=len(x),raw_samples=x.shape[1],eligible=len(r),events=int(r.event.sum()),matched_ids=len(r),max_abs_numeric_error=delta))
 m[['sample','patient']].assign(eligible=eligible).to_csv(O/f'{co}_reconstructed_inclusion.csv',index=False)
 for g in H+sum(IMM.values(),[]):cov.append(dict(cohort=co,gene=g,present=g in x.index))
 return x,r.reset_index()
if a.processed is None:
 assert a.raw and a.data, 'Provide --raw and --data or --processed'
 X,D0=tcga('lgg');Y,B0=tcga('gbm')
 for co,f in [('CGGA693',a.data/'expression_mrna_693.tsv.zip'),('CGGA325',a.data/'CGGA.mRNAseq_325.RSEM-genes.20200506.txt.zip')]:
  x=zread(f).set_index('Gene_Name');assert x.index.is_unique and x.columns.is_unique
  for g in H+sum(IMM.values(),[]):cov.append(dict(cohort=co,gene=g,present=g in x.index))
  if co=='CGGA325':
   clin=zread(a.raw/'CGGA.mRNAseq_325_clinical.20200506.txt.zip');assert clin.CGGA_ID.is_unique and set(clin.CGGA_ID)==set(x.columns)
   p=clin[clin.PRS_type.eq('Primary')].set_index('CGGA_ID');d=pd.read_csv(a.bundle/'inputs/cgga325_primary_sample_analysis.csv').set_index('sample');assert set(d.index)==set(p.index) and len(p)==229;p=p.loc[d.index];
   vals={'age':pd.to_numeric(p.Age,errors='coerce'),'sex_num':p.Gender.str.strip().map({'Male':1,'Female':0}),'time':pd.to_numeric(p.OS,errors='coerce'),'event':pd.to_numeric(p['Censor (alive=0; dead=1)'],errors='coerce'),'grade':p.Grade.str.extract(r'(II[I]?|IV)$')[0].map({'II':2,'III':3,'IV':4}),'idh':p.IDH_mutation_status.map({'Mutant':1,'Wildtype':0}),'codel':p['1p19q_codeletion_status'].map({'Codel':1,'Non-codel':0})}
   for k,v in vals.items():np.testing.assert_allclose(v,d[k],equal_nan=True)
   zz=np.log2(x.loc[G,d.index].T+1);zz=(zz-zz.mean())/zz.std(ddof=1);delta=np.max(abs(zz.to_numpy()-d[[g+'_z' for g in G]].to_numpy()));assert delta<1e-10
   aud.append(dict(cohort=co,raw_genes=len(x),raw_samples=x.shape[1],eligible=len(d),events=int(d.loc[d.os_valid,'event'].sum()),matched_ids=len(d),max_abs_numeric_error=delta))
  del x
 coverage=pd.DataFrame(cov);coverage.to_csv(O/'gene_coverage.csv',index=False);assert coverage[coverage.gene.isin(H53)].present.all();assert coverage[coverage.gene.isin(sum(IMM.values(),[])) & coverage.cohort.isin(['lgg','gbm'])].present.all()
 w=pd.read_csv(record(a.raw/'Matrix_WHO2021.csv')).set_index('Patient_ID');assert w.index.is_unique
 mol=pd.read_csv(a.bundle/'inputs/tcga_molecular_matched_samples.csv');known=mol.who.isin(ex.WHO);assert (mol.loc[known,'patient'].map(w['classification.2021_complete.labels'])==mol.loc[known,'who']).all();aud.append(dict(cohort='WHO2021 annotated TCGA',matched_ids=int(known.sum())))
 pd.DataFrame(aud).to_csv(O/'upstream_reconstruction.csv',index=False);pd.DataFrame(rawhash).drop_duplicates().to_csv(O/'raw_hashes.csv',index=False);print(pd.DataFrame(aud).to_string(index=False),flush=True)
 D,C=ex.load();new=[g for g in ALL if g not in D];D=D.merge(X.loc[new].T.rename_axis('sample').reset_index(),on='sample',validate='one_to_one');assert len(D)==510 and np.isfinite(D[ALL]).all().all();W=D[D.who.isin(ex.WHO)].copy();assert len(W)==478 and W.event.sum()==113
 W[['patient','sample','time','event','age','sex_num','grade_num','who']+ALL].to_csv(O/'WHO_extended_model_data.csv',index=False)
else:
 W=pd.read_csv(a.processed);assert W.patient.is_unique and len(W)==478 and W.event.sum()==113 and W.who.isin(ex.WHO).all() and np.isfinite(W[ALL]).all().all()
(O/'feature_spec.json').write_text(json.dumps({'historical_54':H,'historical_53':H53,'historical_groups':HG,'immune_marker_scores':IMM,'prior_controls':CTRL,'references':['https://pmc.ncbi.nlm.nih.gov/articles/PMC8828877/','https://pmc.ncbi.nlm.nih.gov/articles/PMC12153616/'],'note':'The 53-gene panel excludes NTF4 from the 54-candidate panel because NTF4 is unavailable in CGGA. Immune marker scores are expression proxies, not cell fractions. These are exploratory sensitivity analyses.'},indent=2))
# Equal-score and ridge, identical penalty grid; group Cox historical panel intentionally only if warranted, focus on panel-size comparison.
def spec(name,genes=(),kind='none',who=True,ctrl=()):return dict(name=name,genes=list(genes),kind=kind,who=who,ctrl=list(ctrl))
S=[spec('Clinical + 53 score',H53,'mean',False),spec('Clinical + 53 ridge',H53,'ridge',False),spec('WHO + 53 score',H53,'mean'),spec('WHO + 53 ridge',H53,'ridge'),spec('WHO + immune',ctrl=IMM),spec('WHO + immune + 14 score',G,'mean',ctrl=IMM),spec('WHO + immune + 14 ridge',G,'ridge',ctrl=IMM),spec('WHO + immune + 14 group',G,'group',ctrl=IMM),spec('WHO + all controls',ctrl=list(CTRL)+list(IMM)),spec('WHO + all controls + 14 ridge',G,'ridge',ctrl=list(CTRL)+list(IMM)),spec('WHO + all controls + 14 group',G,'group',ctrl=list(CTRL)+list(IMM)),spec('WHO + 53 group',H53,'group')]
CS={**CTRL,**IMM}
def prep(tr,te,s):
 gs=s['genes'];groups=HG if gs==H53 else ex.GROUPS;cols=list(dict.fromkeys(ex.BASE+gs+sum([CS[k] for k in s['ctrl']],[])));mu=tr[cols].mean();sd=tr[cols].std(ddof=0);assert sd.gt(0).all();names=ex.BASE.copy()
 if s['who']:names+=['WHO:'+w for w in ex.WHO[1:]]
 names+=s['ctrl'];nc=len(names);names+=['mean_score'] if s['kind']=='mean' else gs
 mask=np.arange(len(names))>=nc if s['kind'] in ('ridge','group') else np.zeros(len(names),bool);gidx=[[names.index(g) for g in gg] for gg in groups] if s['kind']=='group' else []
 def mk(d):
  z=(d[cols]-mu)/sd;parts=[z[ex.BASE].to_numpy()];
  if s['who']:parts.append(np.column_stack([d.who.eq(w).to_numpy(float) for w in ex.WHO[1:]]))
  for k in s['ctrl']:parts.append(z[CS[k]].mean(1).to_numpy()[:,None])
  if gs:parts.append(z[gs].mean(1).to_numpy()[:,None] if s['kind']=='mean' else z[gs].to_numpy())
  return np.column_stack(parts)
 return mk(tr),mk(te),mask,gidx,names

def fit(tr,p,h):
 A,B,mask,gidx,names=p;f=core.fit_cox(A,tr.time,tr.event,mask,gidx,lr=h[0],lg=h[1]);
 if not f['converged']:f=core.fit_cox(A,tr.time,tr.event,mask,gidx,lr=h[0],lg=h[1],max_iter=6000)
 assert f['converged'],(h,f['residual']);return B@f['beta'],f

def task(q):
 rep,fold,s=q;aa,bb=ex.splits(W,ex.K,ex.SEED+rep)[fold];tr,te=W.iloc[aa],W.iloc[bb];assert not set(tr.patient)&set(te.patient);grid=[(0.,0.)] if s['kind'] in ('none','mean') else [(r,g) for r in ex.RIDGE for g in (ex.GRP if s['kind']=='group' else [0.])];tuning=[]
 if len(grid)>1:
  inn=[(tr.iloc[i],tr.iloc[j],prep(tr.iloc[i],tr.iloc[j],s)) for i,j in ex.splits(tr,ex.J,ex.SEED+1000+rep*100+fold)];score=[]
  for h in grid:
   num=den=0
   for i,j,p in inn:
    z,f=fit(i,p,h);c,n=core.concordance(j.time,j.event,z);num+=c*n;den+=n
   score.append(num/den);tuning.append(dict(repeat=rep,fold=fold,model=s['name'],ridge=h[0],group=h[1],inner_C=score[-1]))
  hp=grid[int(np.argmax(score))]
 else:hp=grid[0]
 p=prep(tr,te,s);z,f=fit(tr,p,hp);c,n=core.concordance(te.time,te.event,z);key=dict(repeat=rep,fold=fold,model=s['name']);return dict(key,cindex=c,pairs=n,ridge=hp[0],group=hp[1],residual=f['residual']),tuning,[dict(key,feature=n,beta=v) for n,v in zip(p[4],f['beta'])],[dict(key,patient=p,risk=v,time=t,event=e) for p,v,t,e in zip(te.patient,z,te.time,te.event)]
if __name__=='__main__':
 if a.audit_only:sys.exit(0)
 rows=[];tu=[];be=[];pr=[];jobs=[(rep,fold,s) for rep in range(3) for fold in range(5) for s in S]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,(f,t,b,p) in enumerate(pool.map(task,jobs,chunksize=1)):
   rows.append(f);tu.extend(t);be.extend(b);pr.extend(p)
   if (i+1)%15==0:print('completed',i+1,'/',len(jobs),flush=True)
 for name,x in [('folds',rows),('tuning',tu),('coefficients',be),('predictions',pr)]:pd.DataFrame(x).to_csv(O/f'new_{name}.csv',index=False)
 rr=[]
 for (m,r),d in pd.DataFrame(rows).groupby(['model','repeat']):rr.append(dict(model=m,repeat=r,C=np.average(d.cindex,weights=d.pairs)))
 pd.DataFrame(rr).to_csv(O/'new_repeats.csv',index=False);print(pd.DataFrame(rr).groupby('model').C.agg(['mean','min','max']).to_string(),flush=True)
