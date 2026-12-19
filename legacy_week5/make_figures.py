"""Generate publication-style vector and raster figures from computed results."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent; O=R/'results'; F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
def out(fig,name):fig.tight_layout();fig.savefig(F/(name+'.png'),dpi=250,bbox_inches='tight');fig.savefig(F/(name+'.svg'),bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
s=pd.read_csv(O/'summary.csv');w=s[s.run.eq('WHO_matched')].set_index('model');names=['Clinical','Equal score','Ridge','Group Cox','WHO + Clinical','WHO + Equal score','WHO + Ridge','WHO + Group Cox','WHO + context interaction'];q=w.loc[names];fig,ax=plt.subplots(figsize=(7.5,4.1));y=np.arange(len(q));ax.errorbar(q.cindex,y,xerr=[q.cindex-q['min'],q['max']-q.cindex],fmt='none',ecolor='#64748b',capsize=3,lw=1.5);ax.scatter(q.cindex,y,c=['#3b82a6']*4+['#ad7040']*5,s=43,zorder=3);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('Held-out Harrell C-index (mean; range of 3 repeats)');ax.set_title('Matched TCGA-LGG: molecular context and incremental prediction',loc='left',weight='bold',fontsize=11);ax.grid(axis='x',alpha=.18);out(fig,'Fig1_WHO_matched')
# All eligible primary vs QC sensitivity; bootstrap conditional on fitted model.
e=pd.read_csv(O/'external_metrics.csv');b=pd.read_csv(O/'external_bootstrap.csv');fig,ax=plt.subplots(figsize=(7.5,4.0));pols=['All eligible','Unflagged','Exclude 59-core'];mods=['Clinical','Equal score','Ridge','Group Cox'];for_colors=['#64748b','#3b82a6','#b5793f','#75569b'];
for j,m in enumerate(mods):
 q=b[(b.cohort=='CGGA693_all')&(b.policy=='Fixed TCGA')&(b.model==m)&b.baseline.isna()].set_index('subset').loc[pols];x=np.arange(3)+(j-1.5)*.12;ax.errorbar(x,q.estimate,yerr=[q.estimate-q.lo,q.hi-q.estimate],fmt='o',capsize=3,label=m,color=for_colors[j]);
ax.set_xticks(range(3),['All eligible\n(n=266)','Unflagged\n(n=230)','Exclude core\n(n=235)']);ax.axhline(.5,ls='--',lw=.8,color='gray');ax.set_ylabel('Frozen-model C-index (95% bootstrap CI)');ax.set_title('CGGA693: primary all-eligible evaluation and QC sensitivity',loc='left',weight='bold',fontsize=11);ax.legend(fontsize=8,loc='lower right');out(fig,'Fig2_CGGA693_QC')
# Three-year calibration, out-of-fold bins for first repeat.
cal=pd.read_csv(O/'calibration_bins.csv');fig,ax=plt.subplots(figsize=(5.5,4.7));ax.plot([0,1],[0,1],'--',color='gray',label='Ideal');
for m,c in [('WHO + Clinical','#ad7040'),('WHO + Ridge','#3b82a6'),('WHO + context interaction','#75569b')]:
 q=cal[(cal.run=='WHO_matched')&(cal.model==m)];ax.plot(q.predicted_survival,q.observed_KM,'o-',label=m,color=c)
ax.set(xlabel='Mean predicted 3-year survival',ylabel='Observed 3-year Kaplan-Meier survival',xlim=(0,1.03),ylim=(0,1.03));ax.set_title('TCGA-LGG: held-out calibration (first repeat)',loc='left',weight='bold',fontsize=11);ax.legend(fontsize=8);out(fig,'Fig3_internal_calibration')
q=pd.read_csv(O/'external_fixed_calibration.csv');q=q[(q.cohort=='CGGA693_all')&(q.tau==1095)].set_index('model').loc[mods];fig,ax=plt.subplots(figsize=(6.3,3.8));x=np.arange(len(q));ax.bar(x,q.predicted_survival,color=for_colors);ax.axhline(q.observed_KM.iloc[0],ls='--',color='#222',label='Observed Kaplan-Meier');ax.set_xticks(x,mods);ax.set_ylim(0,1);ax.set_ylabel('3-year survival probability');ax.set_title('Frozen TCGA survival probabilities do not transport to CGGA693',loc='left',weight='bold',fontsize=10);ax.legend(fontsize=8);out(fig,'Fig4_external_calibration')
# Main effects and interactions within subtypes.
cols=['c_astrocytoma_IDHmut','c_glioblastoma_IDHwt','c_oligodendroglioma_IDHmut_1p19qcodel'];names2=['WHO + Clinical','WHO + Ridge','WHO + Group Cox','WHO + context interaction'];fig,ax=plt.subplots(figsize=(7.4,3.7));x=np.arange(3);colors=['#ad7040','#3b82a6','#64748b','#75569b'];
for j,m in enumerate(names2):ax.bar(x+(j-1.5)*.18,w.loc[m,cols],width=.17,label=m,color=colors[j]);
ax.set_xticks(x,['IDH-mut astrocytoma\n(n=247; 52 events)','IDH-wt glioblastoma\n(n=65; 40 events)','IDH-mut/codeleted oligo.\n(n=166; 21 events)']);ax.set_ylim(.45,1);ax.set_ylabel('Within-subtype held-out C-index');ax.legend(fontsize=8,ncol=2);ax.set_title('Within-subtype discrimination (descriptive)',loc='left',weight='bold',fontsize=11);out(fig,'Fig5_within_subtype')
print('Figures generated')
