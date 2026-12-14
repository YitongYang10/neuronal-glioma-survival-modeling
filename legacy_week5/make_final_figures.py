from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.patches import FancyBboxPatch
r=Path(__file__).resolve().parent; F=r/'figures';O=r/'results';plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
 for ext in ['pdf','png','svg']:fig.savefig(F/f'{name}.{ext}',dpi=220,bbox_inches='tight',pad_inches=.08)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(9,2.8));ax.set(xlim=(0,9),ylim=(0,2.8));ax.axis('off')
def box(x,y,w,h,title,body,col):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.08',fc=col,ec='#668092',lw=1));ax.text(x+w/2,y+h*.69,title,ha='center',va='center',weight='bold',fontsize=10);ax.text(x+w/2,y+h*.28,body,ha='center',va='center',fontsize=8.8)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':1.5,'color':'#456079'})
box(.05,1.54,2.0,1.04,'TCGA-LGG','510 patients / 125 deaths\n14 genes + clinical factors','#e3eef4');box(.05,.20,2.0,1.04,'Molecular context','WHO2021 / IDH / purity\nmatched patient subsets','#f1e7d8');box(2.53,.88,1.9,1.04,'Custom Cox','Gene ridge + groups\nmechanism × subtype','#e3eef4');box(4.91,1.54,1.9,1.04,'Nested CV','Matched baselines\nprior ablation & calibration','#e4eee7');box(4.91,.20,1.9,1.04,'Frozen TCGA','Training-only scaling\nno target outcome tuning','#e4eee7');box(7.19,.88,1.75,1.04,'CGGA 693 / 325','266 / 137 patients\nQC & transport tests','#e3eef4');arrow((2.05,2.06),(2.53,1.61));arrow((2.05,.72),(2.53,1.19));arrow((4.43,1.60),(4.91,2.06));arrow((4.43,1.18),(4.91,.72));arrow((6.81,.72),(7.19,1.35));save(fig,'Final_Fig1_workflow')
# matched model CV (compact)
s=pd.read_csv(O/'summary.csv'); w=s.query("run=='WHO_matched'").set_index('model');mods=['Clinical','Equal score','Ridge','Group Cox','WHO + Clinical','WHO + Equal score','WHO + Ridge','WHO + Group Cox','WHO + context interaction'];labels=['Clinical','+ equal score','+ ridge','+ group Cox','Clinical + WHO','+ equal score','+ ridge','+ group Cox','+ interactions'];q=w.loc[mods];fig,ax=plt.subplots(figsize=(7.1,3.1));y=np.arange(9);ax.errorbar(q.cindex,y,xerr=[q.cindex-q['min'],q['max']-q.cindex],fmt='none',ecolor='#567086',capsize=3,lw=1.4);ax.scatter(q.cindex,y,c=['#357fa3']*4+['#bb7743']*5,s=34,zorder=3);ax.set_yticks(y,labels);ax.invert_yaxis();ax.axhline(3.5,color='#aaa',lw=.6);ax.set(xlabel='Held-out C-index (mean and range across 3 repeats)',xlim=(.78,.85));ax.grid(axis='x',alpha=.2);fig.tight_layout();save(fig,'Final_Fig2_matched')
# random grouping and within-subtype
import zipfile
with zipfile.ZipFile(r/'prior_reference/ML4FG_Course_Submission_Verified.zip') as zz:
 v=pd.read_csv(zz.open('ML4FG_Submission/reference_outputs/tables/repeat_level_metrics.csv'))
q=v.query("cohort=='LGG' and experiment=='random_groups'");b=float(v.query("cohort=='LGG' and model=='Biological Group Cox' and repeat==0").cindex.iloc[0]);rd=float(v.query("cohort=='LGG' and model=='Ridge' and repeat==0").cindex.iloc[0]);fig,ax=plt.subplots(figsize=(6.9,2.6));ax.hist(q.cindex,bins=9,color='#8daec1',edgecolor='white');ax.axvline(b,color='#bb7743',lw=2,label='Biological groups');ax.axvline(rd,color='#334e69',ls='--',lw=1.6,label='Ridge');ax.set(xlabel='First-repeat nested CV C-index',ylabel='Random partitions');ax.legend(fontsize=9);fig.tight_layout();save(fig,'Final_Fig3_prior')
# external discrimination
b=pd.read_csv(O/'external_bootstrap.csv');mods=['Clinical','Equal score','Ridge','Group Cox'];fig,axs=plt.subplots(1,2,figsize=(8.1,2.75),sharex=True,sharey=True)
for ax,co,ttl in zip(axs,['CGGA693_all','CGGA325'],['CGGA693 (n=266)','CGGA325 (n=137)']):
 q=b[(b.cohort==co)&(b.policy=='Fixed TCGA')&(b.subset=='All eligible')&b.baseline.isna()].set_index('model').loc[mods];y=np.arange(4);ax.errorbar(q.estimate,y,xerr=[q.estimate-q.lo,q.hi-q.estimate],fmt='o',color='#357fa3',capsize=3);ax.set_yticks(y,['Clinical','+ equal score','+ ridge','+ group Cox']);ax.set_title(ttl,fontsize=11,weight='bold');ax.set_xlim(.53,.80);ax.grid(axis='x',alpha=.2);ax.set_xlabel('C-index (95% bootstrap CI)')
axs[0].invert_yaxis();fig.tight_layout();save(fig,'Final_Fig4_external')
# external probability miscalibration
q=pd.read_csv(O/'external_fixed_calibration.csv');fig,ax=plt.subplots(figsize=(7.1,2.8));xs=np.arange(2);colors=['#64748b','#357fa3','#bb7743'];
for j,m in enumerate(['Clinical','Equal score','Ridge']):
 t=q[(q.model==m)&q.cohort.isin(['CGGA693_all','CGGA325'])&q.tau.eq(1095)].set_index('cohort').loc[['CGGA693_all','CGGA325']];ax.bar(xs+(j-1)*.21,t.predicted_survival,width=.19,label=m,color=colors[j]);
for i,co in enumerate(['CGGA693_all','CGGA325']):
 y=q[(q.cohort==co)&q.tau.eq(1095)].observed_KM.iloc[0];ax.hlines(y,i-.35,i+.35,color='black',lw=2,ls='--',label='Observed KM' if i==0 else None)
ax.set_xticks(xs,['CGGA693','CGGA325']);ax.set(ylabel='3-year survival probability',ylim=(0,1));ax.legend(ncol=4,fontsize=8,loc='upper center');fig.tight_layout();save(fig,'Final_Fig5_calibration')
