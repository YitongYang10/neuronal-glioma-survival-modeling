"""Rebuild saved molecular fields using original Lab definitions, no outcome fitting."""
import argparse,hashlib
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);a=p.parse_args();O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True)
old=pd.read_csv(a.bundle/'inputs/tcga_molecular_matched_samples.csv');assert len(old)==670 and old['sample'].is_unique
files=[]
def rec(p):files.append(dict(file=str(p.relative_to(a.raw)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()));return p
def cases(p):return set(next(l.split(':',1)[1] for l in rec(p).read_text().splitlines() if l.startswith('case_list_ids:')).split())
pur=pd.read_csv(rec(a.raw/'TCGA_mastercalls.abs_tables_JSedit.fixed.txt'),sep='\t').set_index('array');assert pur.index.is_unique
G=['IDH1','IDH2','TP53','ATRX','EGFR','PTEN','CDKN2A','CDKN2B'];coding={'Missense_Mutation','Nonsense_Mutation','Frame_Shift_Del','Frame_Shift_Ins','Splice_Site','In_Frame_Del','In_Frame_Ins','Nonstop_Mutation','Translation_Start_Site'};rows=[]
for co,s in old.groupby('cohort'):
 s=s.set_index('sample');d=pd.DataFrame(index=s.index);d['purity']=pur.purity.reindex(s.index);d['purity_status']=pur['call status'].reindex(s.index);p=a.raw/'molecular'/co
 seq=cases(p/'cases_sequenced.txt');cn=cases(p/'cases_cna.txt');m=pd.read_csv(rec(p/'data_mutations.txt'),sep='\t',usecols=['Hugo_Symbol','Tumor_Sample_Barcode','Variant_Classification','HGVSp_Short'],low_memory=False);c=pd.read_csv(rec(p/'data_clinical_sample.txt'),sep='\t',comment='#',dtype=str);assert c.SAMPLE_ID.is_unique
 if (p/'data_gene_panel_matrix.txt').exists():
  panel=pd.read_csv(rec(p/'data_gene_panel_matrix.txt'),sep='\t',dtype=str);seq&=set(panel.loc[panel.mutations.eq('WXS'),'SAMPLE_ID'])
 d['mutation_assayed']=d.index.isin(seq);d['clinical_sample_matched']=d.index.isin(c.SAMPLE_ID);h=m[m.Variant_Classification.isin(coding)&m.Hugo_Symbol.isin(G)];hot=h[((h.Hugo_Symbol=='IDH1')&h.HGVSp_Short.str.match(r'p\.R132[A-Z]',na=False))|((h.Hugo_Symbol=='IDH2')&h.HGVSp_Short.str.match(r'p\.R172[A-Z]',na=False))];d['IDH_hotspot']=pd.Series(d.index.isin(hot.Tumor_Sample_Barcode).astype(float),index=d.index).where(d.mutation_assayed)
 for g in G:d[g+'_coding_mut']=pd.Series(d.index.isin(h.loc[h.Hugo_Symbol==g,'Tumor_Sample_Barcode']).astype(float),index=d.index).where(d.mutation_assayed)
 c=pd.read_csv(rec(p/'data_cna.txt'),sep='\t',low_memory=False);c=c[c.Hugo_Symbol.isin(G)].set_index('Hugo_Symbol');assert c.index.is_unique and set(c.index)==set(G);c=c.drop(columns='Entrez_Gene_Id').T.apply(pd.to_numeric,errors='coerce');c=c.loc[c.index.intersection(cn)];d['cna_assayed']=d.index.isin(c.index)
 for g in G:d[g+'_GISTIC']=c[g].reindex(d.index)
 for g,v in [('EGFR',2),('CDKN2A',-2),('CDKN2B',-2),('PTEN',-2)]:
  x=d[g+'_GISTIC'];d[g+('_amp' if v==2 else '_deep_del')]=x.eq(v).astype(float).where(x.notna())
 for k in d:
  v=d[k];b=s[k];assert v.isna().equals(b.isna()),(co,k,'missingness');keep=v.notna();assert (v[keep].to_numpy()==b[keep].to_numpy()).all(),(co,k);rows.append(dict(cohort=co,field=k,n=len(d),nonmissing=int(keep.sum()),matched=int(keep.sum()),status='pass'))
pd.DataFrame(rows).to_csv(O/'molecular_lineage.csv',index=False);pd.DataFrame(files).drop_duplicates().to_csv(O/'molecular_raw_hashes.csv',index=False);print('molecular lineage passed',len(rows),'cohort-field checks;',len(old),'records')
