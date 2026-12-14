from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from matplotlib.patches import FancyBboxPatch
r=Path(__file__).resolve().parent;O=r/'current/results';F=r/'figures';F.mkdir(exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
 for e in ['pdf','png']:fig.savefig(F/f'{name}.{e}',dpi=240,bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(9,2.5));ax.set(xlim=(0,9),ylim=(0,2.5));ax.axis('off')
def box(x,y,w,h,title,body,col):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.08',fc=col,ec='#668092',lw=1));ax.text(x+w/2,y+h*.69,title,ha='center',va='center',weight='bold',fontsize=10);ax.text(x+w/2,y+h*.28,body,ha='center',va='center',fontsize=8.6)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':1.5,'color':'#456079'})
box(.05,1.35,2,1.02,'TCGA-LGG','510 patients / 125 deaths\n14 genes + clinical factors','#e3eef4');box(.05,.13,2,1.02,'Molecular context','WHO2021 / IDH / purity\nmatched patient subsets','#f1e7d8');box(2.53,.74,1.9,1.02,'Custom Cox','Gene ridge + groups\nmechanism × subtype','#e3eef4');box(4.91,1.35,1.9,1.02,'Nested CV','Matched baselines\nprior & control sensitivity','#e4eee7');box(4.91,.13,1.9,1.02,'Frozen TCGA','Training-only scaling\nno target outcome tuning','#e4eee7');box(7.19,.74,1.75,1.02,'CGGA 693 / 325','270 / 137 patients\nQC & transport tests','#e3eef4');arrow((2.05,1.86),(2.53,1.46));arrow((2.05,.64),(2.53,1.05));arrow((4.43,1.47),(4.91,1.86));arrow((4.43,1.05),(4.91,.64));arrow((6.81,.64),(7.19,1.25));save(fig,'Final_Fig1_workflow')
# Figure 3: Molecular prior and alternative panel/controls; identical matched data and outer splits.
a=pd.read_csv(r/'legacy_postcolab/results/WHO_sensitivity_repeats.csv');b=pd.read_csv(O/'new_repeats.csv');c=pd.read_csv(r/'legacy_week5/results/repeat_metrics.csv').query("run=='WHO_matched'").rename(columns={'cindex':'C'});ref=c[c.model.eq('WHO + Group Cox') & c.repeat.eq(0)].C.iloc[0];rd=c[c.model.eq('WHO + Ridge') & c.repeat.eq(0)].C.iloc[0];rnd=a[a.model.str.startswith('WHO + random')&a.repeat.eq(0)];fig,axs=plt.subplots(1,2,figsize=(9.2,3.15),gridspec_kw={'width_ratios':[1,1.4]});ax=axs[0];ax.hist(rnd.C,bins=8,color='#8daec1',edgecolor='white');ax.axvline(ref,color='#bb7743',lw=2,label='Biological groups');ax.axvline(rd,color='#334e69',ls='--',lw=1.5,label='Ridge');ax.set(xlabel='First-repeat C-index',ylabel='Random partitions',title='A  Molecular-adjusted grouping');ax.legend(fontsize=8)
models=[('WHO + Clinical','Clinical + WHO',c),('WHO + Ridge','+ 14-gene ridge',c),('WHO + 53 ridge','+ 53-gene ridge',b),('WHO + 53 group','+ 53-gene group',b),('WHO + all controls','+ all controls',b),('WHO + all controls + 14 ridge','Controls + 14 ridge',b)];vals=[]
for key,label,df in models:
 v=df[df.model.eq(key)].C;vals.append([label,v.mean(),v.min(),v.max()])
q=pd.DataFrame(vals,columns=['label','m','lo','hi']);ax=axs[1];y=np.arange(len(q));ax.errorbar(q.m,y,xerr=[q.m-q.lo,q.hi-q.m],fmt='o',capsize=3,color='#357fa3');ax.set_yticks(y,q.label);ax.invert_yaxis();ax.axvline(q.m.iloc[0],ls='--',color='#777',lw=1);ax.set(xlabel='C-index (mean and repeat range)',title='B  Panel and control sensitivity');ax.grid(axis='x',alpha=.2);ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4));ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'));fig.tight_layout();save(fig,'Final_Fig3_prior')
# Corrected external populations and 2,000 conditional paired bootstrap draws.
b=pd.read_csv(O/'current_bootstrap_2000.csv');mods=['Clinical','Equal score','Ridge','Group Cox'];fig,axs=plt.subplots(1,2,figsize=(8.1,2.75),sharex=True,sharey=True)
for ax,co,ttl in zip(axs,['CGGA693_all','CGGA325'],['CGGA693 (n=270)','CGGA325 (n=137)']):
 q=b[(b.cohort==co)&b.baseline.isna()].set_index('model').loc[mods];y=np.arange(4);ax.errorbar(q.estimate,y,xerr=[q.estimate-q.lo,q.hi-q.estimate],fmt='o',color='#357fa3',capsize=3);ax.set_yticks(y,['Clinical','+ equal score','+ ridge','+ group Cox']);ax.set_title(ttl,fontsize=11,weight='bold');ax.set_xlim(.53,.80);ax.grid(axis='x',alpha=.2);ax.set_xlabel('C-index (95% bootstrap CI)')
axs[0].invert_yaxis();fig.tight_layout();save(fig,'Final_Fig4_external')
q=pd.read_csv(O/'current_calibration_decomposition.csv');fig,ax=plt.subplots(figsize=(7.7,2.65));xs=np.arange(2);cols=['#64748b','#357fa3','#bb7743'];co=['CGGA693_all','CGGA325'];
for j,(m,pol,label) in enumerate([('Clinical','Fixed TCGA','Clinical'),('Ridge','Fixed TCGA','Frozen ridge'),('Ridge','Target mean centering (genes only)','Ridge, gene means centered')]):
 t=q[(q.model==m)&q.cohort.isin(co)&q.tau.eq(1095)&q.policy.eq(pol)].set_index('cohort').loc[co];ax.bar(xs+(j-1)*.22,t.mean_predicted_survival,width=.20,label=label,color=cols[j]);
for i,k in enumerate(co):
 y=q[(q.cohort==k)&q.tau.eq(1095)].observed_KM.iloc[0];ax.hlines(y,i-.35,i+.35,color='black',lw=2,ls='--',label='Observed KM' if i==0 else None)
ax.set_xticks(xs,['CGGA693','CGGA325']);ax.set(ylabel='3-year survival probability',ylim=(0,1.07));ax.legend(ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.25));fig.tight_layout();save(fig,'Final_Fig5_calibration')
