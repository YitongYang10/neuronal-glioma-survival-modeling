"""Replay new analyses in a separate directory. Legacy stages remain auditable as separate scripts.
Usage: python run_current.py [--raw /path/to/recovered_raw --data /path/to/archives] [--workers 4]
No raw inputs needed for processed-data predictive replay. Raw inputs required for provenance audit.
"""
import argparse,shutil,subprocess,sys,os
from pathlib import Path
import pandas as pd,numpy as np
r=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('--raw',type=Path);p.add_argument('--data',type=Path);p.add_argument('--workers',default=4,type=int);p.add_argument('--output',type=Path,default=r/'replay_current');a=p.parse_args();O=a.output.resolve();assert not O.exists(),f'{O} already exists; choose a new --output';O.mkdir(parents=True);C=r/'current';B=r/'legacy_week5';P=r/'legacy_postcolab';
for f in C.glob('*.py'):shutil.copy2(f,O/f.name)
cmd=[sys.executable,str(O/'upstream_and_new_models.py'),'--bundle',str(B),'--workers',str(a.workers)]
if a.raw and a.data:cmd+=['--raw',str(a.raw.resolve()),'--data',str(a.data.resolve())]
else:cmd+=['--processed',str(C/'results/WHO_extended_model_data.csv')]
subprocess.run(cmd,check=True)
if a.raw and a.data:subprocess.run([sys.executable,str(O/'molecular_lineage.py'),'--bundle',str(B),'--raw',str(a.raw.resolve())],check=True)
subprocess.run([sys.executable,str(O/'current_external.py'),'--bundle',str(B),'--post',str(P)],check=True)
rows=[]
for n in ['new_folds','new_tuning','new_coefficients','new_predictions','new_repeats','current_external_metrics','current_external_predictions','current_binary_external','current_historical_external_metrics','current_historical_external_predictions','current_calibration_decomposition']:
 x=pd.read_csv(C/'results'/f'{n}.csv');y=pd.read_csv(O/'results'/f'{n}.csv');assert x.shape==y.shape,n;nums=x.select_dtypes('number').columns;others=x.columns.difference(nums);same=x[others].fillna('').equals(y[others].fillna(''));v=np.abs(x[nums]-y[nums]).to_numpy();diff=np.nanmax(v);ok=same and np.allclose(x[nums],y[nums],rtol=1e-7,atol=1e-8,equal_nan=True);rows.append(dict(file=n+'.csv',rows=len(x),max_abs_error=diff,within_tolerance=ok))
pd.DataFrame(rows).to_csv(O/'replay_comparison.csv',index=False);print(pd.DataFrame(rows).to_string(index=False));print('Near-tied group-penalty selections can vary across environments; investigate differences, do not discard them.')
