"""Re-fit all primary WHO-matched nested-CV models in an independent output directory.

This audit never overwrites archived results, and reports paired repeat-level
differences, tuning agreement and numerical discrepancies without interpreting
the dependent folds as independent replicates.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, concurrent.futures as cf, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'legacy_week5'))
import extension as ex
from cox_core import concordance, slow_concordance

def fold_task(pair):
    rep, fold = pair
    d,_ = ex.load(); d = d.loc[d.who.isin(ex.WHO)].copy()
    assert len(d)==478 and d.event.sum()==113 and d.patient.is_unique
    tr_ix, te_ix = ex.splits(d,5,ex.SEED+rep)[fold]
    tr,te = d.iloc[tr_ix],d.iloc[te_ix]
    assert not set(tr.patient)&set(te.patient)
    specs=ex.models()+ex.models('who','WHO + ')+[ex.sp('WHO + context interaction','group','who',True)]
    reference = ROOT/'legacy_week5'/'results'
    fs=pd.read_csv(reference/'outer_folds.csv').query('run=="WHO_matched" and repeat==@rep and fold==@fold')
    ps=pd.read_csv(reference/'outer_predictions.csv').query('run=="WHO_matched" and repeat==@rep and fold==@fold')
    xs=[]
    for s in specs:
        name=s[0]; key=dict(run='WHO_matched',model=name,repeat=rep,fold=fold)
        h=ex.tune(tr,s,ex.SEED+1000+rep*100+fold,key)
        prep=ex.prep(tr,te,s); beta,risk,f=ex.fit(prep,tr,h)
        c,n=concordance(te.time,te.event,risk)
        slow=slow_concordance(te.time.to_numpy(),te.event.to_numpy(),risk)
        np.testing.assert_allclose((c,n),slow,atol=1e-13,rtol=0)
        old=fs.loc[fs.model.eq(name)].iloc[0]
        pred=ps.loc[ps.model.eq(name)].set_index('patient')
        assert set(pred.index)==set(te.patient) and len(pred)==len(te) and int(te.event.sum())==int(old.events)
        assert np.array_equal(pred.loc[te.patient,'event'],te.event)
        hp_match=np.allclose(h,[old.ridge,old.group,old.interaction_ridge],equal_nan=True)
        xs.append(dict(**key,n=len(te),events=int(te.event.sum()),cindex=c,pairs=n,archived_cindex=old.cindex,cindex_delta=c-old.cindex,selected_ridge=h[0],selected_group=h[1],selected_interaction_ridge=h[2],hyperparameters_match=hp_match,max_risk_difference=float(np.max(np.abs(risk-pred.loc[te.patient,'risk'].to_numpy()))),optimizer_residual=f['residual'],inner_candidates=len(ex.grid(s)),inner_split_count=ex.J if len(ex.grid(s))>1 else 0))
    return xs

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    o=a.out; o.mkdir(parents=True,exist_ok=False)
    d,_=ex.load(); ex.O=o; ex.checks(d.loc[d.who.isin(ex.WHO)].copy())
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for items in pool.map(fold_task,[(r,f) for r in range(3) for f in range(5)]):
            rows.extend(items); print('Completed',len(rows),'of 135 outer fits',flush=True)
    fs=pd.DataFrame(rows); assert len(fs)==135 and not fs.duplicated(['repeat','fold','model']).any()
    fs.to_csv(o/'primary_replay_folds.csv',index=False)
    vals=[]
    for (model,rep),v in fs.groupby(['model','repeat']):
        vals.append(dict(model=model,repeat=rep,cindex=np.average(v.cindex,weights=v.pairs),archived_cindex=np.average(v.archived_cindex,weights=v.pairs)))
    r=pd.DataFrame(vals); r['difference_from_archived']=r.cindex-r.archived_cindex
    r.to_csv(o/'primary_replay_repeats.csv',index=False)
    s=r.groupby('model')[['cindex','archived_cindex']].mean();s['difference_from_archived']=s.cindex-s.archived_cindex
    s.to_csv(o/'primary_replay_summary.csv')
    ref=r.pivot(index='repeat',columns='model',values='archived_cindex')
    pairs=[]
    for name,base in [(m,'WHO + Clinical' if m.startswith('WHO + ') else 'Clinical') for m in ref.columns if m not in ['Clinical','WHO + Clinical']]:
        v=ref[name]-ref[base]; pairs.append(dict(model=name,baseline=base,mean=v.mean(),min=v.min(),max=v.max(),repeats_above=int((v>0).sum()),repeats_equal=int((v==0).sum()),repeats_below=int((v<0).sum())))
    pd.DataFrame(pairs).to_csv(o/'paired_repeat_differences.csv',index=False)
    meta=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,optimizer_checks=len(fs),hyperparameter_matches=int(fs.hyperparameters_match.sum()),max_abs_mean_c_difference=float(s.difference_from_archived.abs().max()),max_abs_repeat_c_difference=float(r.difference_from_archived.abs().max()),max_abs_fold_c_difference=float(fs.cindex_delta.abs().max()),max_risk_difference=float(fs.max_risk_difference.max()),max_optimizer_residual=float(fs.optimizer_residual.max()))
    (o/'primary_replay_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(s.to_string());print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
