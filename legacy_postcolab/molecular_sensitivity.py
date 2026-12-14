"""Matched WHO nested CV on 13 sensitivity models plus 24 random partitions.
All 24 partitions evaluated in repeat 0, first 8 (not performance-selected) in repeats 1,2.
Run --batch 0..14 (one outer fold per batch), then --batch -1 to summarize.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
ap=argparse.ArgumentParser();ap.add_argument('--bundle',required=True,type=Path);ap.add_argument('--batch',required=True,type=int);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()))
import extension as ex,cox_core as core
threadpool_limits(1);O=Path(__file__).resolve().parent/'results';O.mkdir(exist_ok=True);ex.O=O
D,C=ex.load();W=D[D.who.isin(ex.WHO)].copy();genes=ex.G;groups=ex.GROUPS;gc=ex.conf['control_genes'];nc=gc[:2];pc=gc[2:];rng=np.random.default_rng(476277);random=[];seen={tuple(tuple(sorted(g)) for g in groups)}
while len(random)<24:
 p=rng.permutation(genes);gg=[x.tolist() for x in np.split(p,np.cumsum([len(g) for g in groups])[:-1])];key=tuple(tuple(sorted(g)) for g in gg)
 if key not in seen:seen.add(key);random.append(gg)
(O/'WHO_random_partitions.json').write_text(json.dumps(random,indent=2))
sc=pd.read_csv(a.bundle/'inputs/neftel_signature_detection_by_gene.csv');det=sc[sc.cell_assignment.eq('Malignant')].set_index('gene').detection_fraction.reindex(genes).to_numpy();v=1-det;weight=1+(v-v.mean())*.5/max(abs(v-v.mean()));shuf=rng.permutation(weight)
def sp(name,kind='group',gs=genes,gp=groups,controls=False,weights=None):return dict(name=name,kind=kind,genes=gs,groups=gp,controls=controls,weights=weights)
S=[sp('WHO + biological group'),sp('WHO + ridge','ridge'),sp('WHO + clinical','none',[],[]),sp('WHO + controls','none',[],[],True),sp('WHO + controls + ridge','ridge',controls=True),sp('WHO + controls + group','group',controls=True),sp('WHO + Neftel group',weights=dict(zip(genes,weight))),sp('WHO + shuffled Neftel group',weights=dict(zip(genes,shuf)))]
for j,g in enumerate(groups):S.append(sp('WHO + drop mechanism '+str(j+1),gs=[x for x in genes if x not in g],gp=[v for v in groups if v!=g]))
S.append(sp('WHO + reduced 11',gs=[x for x in genes if x not in ['GABRA1','GABRB2','GABRG2']],gp=[[x for x in g if x not in ['GABRA1','GABRB2','GABRG2']] for g in groups]))
RS=[sp(f'WHO + random {j+1:02}',gp=g) for j,g in enumerate(random)]
def prep(tr,te,s):
 cols=ex.BASE+s['genes']+(gc if s['controls'] else []);mu=tr[cols].mean();sd=tr[cols].std(ddof=0);assert sd.gt(0).all();names=ex.BASE+['WHO:'+x for x in ex.WHO[1:]]
 if s['controls']:names+=['neuronal_control','proliferation_control']
 names+=s['genes'];ng=len(s['genes']);mask=np.arange(len(names))>=len(names)-ng;gidx=[[names.index(x) for x in g] for g in s['groups'] if g] if s['kind']=='group' else [];rw=np.array([s['weights'].get(n,1.) if s['weights'] else 1. for n in names]);
 def make(d):
  z=(d[cols]-mu)/sd;pieces=[z[ex.BASE].to_numpy(),np.column_stack([d.who.eq(x).to_numpy(float) for x in ex.WHO[1:]])]
  if s['controls']:pieces.extend([z[nc].mean(axis=1).to_numpy()[:,None],z[pc].mean(axis=1).to_numpy()[:,None]])
  if ng:pieces.append(z[s['genes']].to_numpy())
  return np.column_stack(pieces)
 return make(tr),make(te),mask,gidx,rw,names

def fit(tr,p,h):
 A,B,mask,gidx,rw,names=p;f=core.fit_cox(A,tr.time,tr.event,mask,gidx,lr=h[0],lg=h[1],weights=rw)
 if not f['converged']:f=core.fit_cox(A,tr.time,tr.event,mask,gidx,lr=h[0],lg=h[1],weights=rw,max_iter=6000)
 assert f['converged'];return B@f['beta'],f

def task(x):
 rep,fold,s=x;aa,bb=ex.splits(W,ex.K,ex.SEED+rep)[fold];tr,te=W.iloc[aa],W.iloc[bb];assert not set(tr.patient)&set(te.patient);grid=[(0.,0.)] if s['kind']=='none' else [(r,g) for r in ex.RIDGE for g in (ex.GRP if s['kind']=='group' else [0.])];score=[];tuning=[]
 if len(grid)>1:
  inn=[(tr.iloc[i],tr.iloc[j],prep(tr.iloc[i],tr.iloc[j],s)) for i,j in ex.splits(tr,ex.J,ex.SEED+1000+rep*100+fold)]
  for hp in grid:
   num=den=0
   for i,j,p in inn:
    z,f=fit(i,p,hp);c,n=core.concordance(j.time,j.event,z);num+=c*n;den+=n
   score.append(num/den);tuning.append(dict(repeat=rep,fold=fold,model=s['name'],ridge=hp[0],group=hp[1],inner_C=score[-1]))
  hp=grid[int(np.argmax(score))]
 else:hp=grid[0]
 p=prep(tr,te,s);z,f=fit(tr,p,hp);c,n=core.concordance(te.time,te.event,z);key=dict(repeat=rep,fold=fold,model=s['name']);return dict(key,cindex=c,pairs=n,ridge=hp[0],group=hp[1],residual=f['residual']),tuning,[dict(key,feature=n,beta=v) for n,v in zip(p[5],f['beta'])],[dict(key,patient=p,risk=v,time=t,event=e) for p,v,t,e in zip(te.patient,z,te.time,te.event)]
if __name__=='__main__':
 if a.batch==-1:
  keys=['folds','tuning','coefficients','predictions']; dct={k:pd.concat([pd.read_csv(O/f'WHO_{k}_{i:02}.csv') for i in range(15)],ignore_index=True) for k in keys}
  for k,v in dct.items():v.to_csv(O/f'WHO_sensitivity_{k}.csv',index=False)
  r=dct['folds'];out=[]
  for k,g in r.groupby(['model','repeat']):out.append(dict(model=k[0],repeat=k[1],C=np.average(g.cindex,weights=g.pairs)))
  pd.DataFrame(out).to_csv(O/'WHO_sensitivity_repeats.csv',index=False);print('complete',len(r),'outer fits')
 else:
  rep,fold=divmod(a.batch,5);jobs=[(rep,fold,s) for s in (S+RS if rep==0 else S+RS[:8])];start=time.time();rows=[];tuning=[];coeff=[];pred=[]
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
   for x,y,z,p in pool.map(task,jobs,chunksize=1):rows.append(x);tuning.extend(y);coeff.extend(z);pred.extend(p)
  for v,k in [(rows,'folds'),(tuning,'tuning'),(coeff,'coefficients'),(pred,'predictions')]:pd.DataFrame(v).to_csv(O/f'WHO_{k}_{a.batch:02}.csv',index=False)
  print('batch',a.batch,len(rows),'fits; seconds',round(time.time()-start,2),flush=True)
