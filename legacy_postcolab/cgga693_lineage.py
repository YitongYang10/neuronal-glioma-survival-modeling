"""Verify original CGGA693 FPKM/clinical inputs and reconstruct all modeling rows and QC flags."""
import argparse,hashlib,zipfile,json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import median_abs_deviation
p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--expression',type=Path,required=True);p.add_argument('--clinical',type=Path,required=True);a=p.parse_args();O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);D=a.bundle/'inputs'
def read(f):
 with zipfile.ZipFile(f) as z:
  n=[n for n in z.namelist() if n.endswith('.txt') and not n.startswith('__MACOSX')];assert len(n)==1
  with z.open(n[0]) as h:return pd.read_csv(h,sep='\t')
for f,sha in [(a.expression,'5c4971d75fd7121be73d6e91b334d5b9dd44f4b8d24b9b0ca80ac92ee623a08d'),(a.clinical,'4a587a484f2560232a887def1a99f908a7067ba300bf01a21b3cc65748e40268')]:assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
x=read(a.expression).set_index('Gene_Name');c=read(a.clinical);assert x.columns.is_unique and c.CGGA_ID.is_unique and set(x.columns)==set(c.CGGA_ID);x=x.groupby(level=0).mean();assert np.isfinite(x.to_numpy()).all();c=c[c.PRS_type=='Primary'].rename(columns={'CGGA_ID':'sample'}).copy();assert len(c)==422;v=np.log2(x[c['sample']].clip(lower=0)+1);q=pd.DataFrame({'sample':v.columns,'Median':v.median().to_numpy(),'IQR':(v.quantile(.75)-v.quantile(.25)).to_numpy(),'ZeroFraction':v.eq(0).mean().to_numpy()});flags=[]
for k in ['Median','IQR','ZeroFraction']:
 med=q[k].median();mad=median_abs_deviation(q[k],scale='normal');q[k+'_flag']=(q[k]-med).abs()>3.5*mad;flags.append(k+'_flag')
q['qc_flag']=q[flags].any(axis=1);assert q.qc_flag.sum()==68;c=c.merge(q[['sample','qc_flag']],on='sample',validate='one_to_one');c['grade_num']=c.Grade.map({'WHO II':2,'WHO III':3,'WHO IV':4});c['age']=pd.to_numeric(c.Age,errors='coerce');c['sex_num']=c.Gender.str.strip().map({'Male':1,'Female':0});c['legacy_sex_num']=c.Gender.map({'Male':1,'Female':0});c['time']=pd.to_numeric(c.OS,errors='coerce');c['event']=pd.to_numeric(c['Censor (alive=0; dead=1)'],errors='coerce');c['patient']=c['sample'];c['idh']=c.IDH_mutation_status
conf=json.loads((D/'signature_definition.json').read_text());G=conf['signature']+conf['control_genes'];assert set(G)<=set(v.index);c=c.merge(v.loc[G].T.reset_index(names='sample'),on='sample',validate='one_to_one');c=c[c.time.gt(0)&c.event.isin([0,1])&c.age.gt(0)].dropna(subset=['sex_num','grade_num']+G);rows=[]
for name,sub in [('CGGA_model_data.csv',c[c.grade_num.isin([2,3])]),('CGGA_IV_model_data.csv',c[c.grade_num.eq(4)])]:
 old=pd.read_csv(D/name);full=sub.copy();sub=sub[sub.legacy_sex_num.notna()];assert set(old['sample'])==set(sub['sample']);full[old.columns].to_csv(O/('whitespace_corrected_'+name),index=False);extra=full[~full['sample'].isin(old['sample'])][['sample','Gender','age','time','event','grade_num','qc_flag']];extra.to_csv(O/('whitespace_rescued_'+name),index=False);new=sub.set_index('sample').loc[old['sample']];dif=np.max(abs(new[G].to_numpy()-old[G].to_numpy()));assert dif<1e-10
 for k in ['age','sex_num','grade_num','time','event','qc_flag','patient']:assert np.array_equal(new[k].to_numpy(),old[k].to_numpy()),k
 rows.append(dict(dataset=name,n=len(old),events=int(old.event.sum()),expression_columns=len(G),max_abs_difference=dif,QC_flags=int(old.qc_flag.sum()),corrected_n=len(full),corrected_events=int(full.event.sum()),rescued_whitespace=len(extra),status='legacy matched; whitespace fix evaluated separately'))
pd.DataFrame(rows).to_csv(O/'CGGA693_raw_reconstruction.csv',index=False);q.to_csv(O/'CGGA693_raw_QC.csv',index=False);print(rows)
