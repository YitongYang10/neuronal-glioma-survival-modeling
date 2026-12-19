"""Reproduce paired 2,000-draw grade-stratified frozen-model intervals.
The two cohort families retain separate RNG streams from the reference analysis.
No predictor is fit or selected using target outcomes.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,sys
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'legacy_week5'))
from cox_core import pairs
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    c=ROOT/'current/results'
    pred=pd.read_csv(c/'current_external_predictions.csv').query("policy=='Fixed TCGA' and subset=='All eligible'")
    records=[]
    for family in ['CGGA325','CGGA693']:
        rng=np.random.default_rng(476299)
        for co,q in pred[pred.cohort.str.startswith(family)].groupby('cohort'):
            meta=q.drop_duplicates('patient').set_index('patient')[['time','event','grade']]
            R=q.pivot(index='patient',columns='model',values='risk').reindex(meta.index)
            assert R.notna().all().all()
            t,e,g=meta.time.to_numpy(),meta.event.to_numpy(),meta.grade.to_numpy()
            i,j=pairs(t,e);r=R.to_numpy()
            correctness=(r[i]>r[j]).astype(float)+.5*(r[i]==r[j])
            point=correctness.mean(0); values=[]
            for _ in range(40):
                counts=np.zeros((50,len(meta)))
                for grade in np.unique(g):
                    ix=np.flatnonzero(g==grade);counts[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=50)
                w=counts[:,i]*counts[:,j];den=w.sum(1)
                assert np.all(den>0)
                values.append((w@correctness)/den[:,None])
            vals=np.vstack(values);names=list(R.columns)
            for x,m in enumerate(names):
                for y,b in [(-1,'')]+list(enumerate(names)):
                    if x==y: continue
                    v=vals[:,x] if y<0 else vals[:,x]-vals[:,y];lo,hi=np.quantile(v,[.025,.975])
                    records.append(dict(cohort=co,model=m,baseline=b,n_draws=2000,estimate=point[x] if y<0 else point[x]-point[y],lo=lo,hi=hi))
    repl=pd.DataFrame(records);repl.to_csv(a.out/'bootstrap_replay.csv',index=False)
    ref=pd.read_csv(c/'current_bootstrap_2000.csv').fillna({'baseline':''})
    m=ref.merge(repl,on=['cohort','model','baseline','n_draws'],suffixes=('_ref','_replay'),validate='one_to_one')
    assert len(ref)==len(repl)==len(m)==160
    for k in ['estimate','lo','hi']:m[k+'_difference']=m[k+'_replay']-m[k+'_ref']
    m.to_csv(a.out/'bootstrap_replay_comparison.csv',index=False)
    print(m[['estimate_difference','lo_difference','hi_difference']].abs().max())
if __name__=='__main__':main()
