import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MultipleLocator
from common import BASE,OUT,table,progress

CONFIG=OUT/'figure_config.json'
F=json.loads((BASE/'figure_config.json').read_text(encoding='utf-8'))
if CONFIG.exists():F.update(json.loads(CONFIG.read_text(encoding='utf-8')))
C=F['colors']
plt.rcParams.update({'font.family':F['font_family'],'font.size':F['font_size'],'axes.labelsize':F['label_size'],'xtick.labelsize':F['tick_size'],'ytick.labelsize':F['tick_size'],'legend.fontsize':F['legend_size'],'axes.linewidth':F['axes_width'],'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':F['dpi'],'text.color':C['text'],'axes.labelcolor':C['text'],'xtick.color':C['text'],'ytick.color':C['text'],'lines.linewidth':F['line_width']})
def read(name):return pd.read_csv(OUT/'tables'/f'{name}.csv')
def save(fig,name,height):
    fig.set_size_inches(F['width_mm']/25.4,height/25.4)
    for suffix in ['pdf','png']:fig.savefig(OUT/'figures'/f'{name}.{suffix}',dpi=F['dpi'],facecolor='white')
    plt.close(fig)
def letter(ax,text):ax.text(-.14,1.065,text,transform=ax.transAxes,fontweight='bold',fontsize=F['panel_letter_size'],va='bottom')
def clean(ax):ax.tick_params(direction='out',length=3,width=.65);ax.grid(False)
def frac(ax):ax.set_xlim(0,1);ax.set_ylim(0,1);ax.xaxis.set_major_locator(MultipleLocator(.2));ax.yaxis.set_major_locator(MultipleLocator(.2));clean(ax)

def flow():
    audit=json.loads((OUT/'audit/preparation_summary.json').read_text(encoding='utf-8'));q=pd.read_parquet(OUT/'processed_private/charls_baseline_followup.parquet');baseline=q[q.baseline_eligible]
    dead=int(baseline.died20.eq(1).sum());notincluded=int(len(baseline)-baseline.primary_eligible.sum())
    fig,ax=plt.subplots();ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.012',lw=.9,edgecolor=color,facecolor='white'))
        ax.text(x+.015,y+h-.035,title,color=color,weight='bold',fontsize=F['title_size'],va='top')
        ax.text(x+.015,y+h-.11,body,va='top',fontsize=F['font_size'],linespacing=1.5)
    box(.015,.62,.95,.30,'Source development: BRFSS 2023',f"Age 65+; n={audit['n_source']:,}\n12 harmonized predictors; five geographic folds; three neural refits per fold\nTraining, epoch selection, temperature and thresholds use source data only",C['source'])
    box(.015,.18,.365,.29,'China baseline: CHARLS 2018',f"Eligible baseline n={audit['n_baseline']:,}\nAge 65+; existing survey records\nNo target-label neural fitting",C['external'])
    box(.60,.18,.365,.29,'Follow-up: CHARLS 2020',f"Evaluable n={audit['n_primary']:,}; falls n={audit['primary_events']:,}\nRecall start matches baseline visit\nMedian follow-up: 24 months",C['external'])
    ax.annotate('',xy=(.79,.49),xytext=(.79,.60),arrowprops={'arrowstyle':'->','color':C['source'],'lw':1.4})
    ax.text(.80,.545,'Frozen ensemble',fontsize=F['tick_size'],va='center')
    ax.annotate('',xy=(.59,.33),xytext=(.40,.33),arrowprops={'arrowstyle':'->','color':C['external'],'lw':1.4})
    ax.text(.495,.38,'Follow-up',ha='center',fontsize=F['tick_size'])
    ax.text(.495,.21,f"Not evaluated: {notincluded:,}\nDeaths: {dead:,}\nOther/unknown: {notincluded-dead:,}",ha='center',va='top',fontsize=F['tick_size'],linespacing=1.5)
    ax.text(.015,.045,'Scope: cross-country and cross-horizon transportability of common12; original 28-input model validation remains incomplete.',fontsize=F['tick_size'])
    fig.subplots_adjust(left=.025,right=.985,top=.98,bottom=.03);save(fig,'Fig1_cohort_and_validation_design',F['height_mm']['flow'])

def performance():
    perf=read('T08_model_performance').set_index('dataset');roc=read('plot_ROC');pr=read('plot_PR');cal=read('plot_calibration_smooth');bins=read('plot_calibration_bins')
    names=[('BRFSS_source_OOF','Source: 12-month history',C['source']),('CHARLS_2018_retrospective','CHARLS 2018: prior-visit history',C['retrospective']),('CHARLS_2018_to_2020_primary','CHARLS 2018-2020: follow-up',C['external'])]
    fig,axs=plt.subplots(2,2);fig.subplots_adjust(left=.09,right=.98,bottom=.115,top=.95,wspace=.29,hspace=.43)
    for name,label,color in names:
        r=perf.loc[name];a=roc[roc.dataset.eq(name)];b=pr[pr.dataset.eq(name)]
        axs[0,0].plot(a.fpr,a.tpr,color=color,label=f"{label}\nAUROC {r.AUROC:.3f} ({r.AUROC_lcl:.3f}-{r.AUROC_ucl:.3f})")
        axs[0,1].plot(b.recall,b.precision,color=color,label=f"{label}: AP {r.AUPRC:.3f}")
        axs[0,1].axhline(r.prevalence,color=color,lw=.65,ls=':',alpha=.7)
        bp=bins[bins.dataset.eq(name)]
        axs[1,0].plot(bp.predicted,bp.observed,'o',ms=F['marker_size'],color=color,label=label)
        ca=cal[cal.dataset.eq(name)]
        if len(ca):
            axs[1,0].plot(ca.predicted,ca.observed,color=color)
            axs[1,0].fill_between(ca.predicted,ca.lcl,ca.ucl,color=color,alpha=F['confidence_alpha'],lw=0)
        else:axs[1,0].plot(bp.predicted,bp.observed,color=color,alpha=.65)
    axs[0,0].plot([0,1],[0,1],ls='--',color=C['reference'],lw=.8)
    axs[0,0].set(xlabel='False-positive rate',ylabel='True-positive rate');axs[0,0].legend(loc='lower right',frameon=False,fontsize=F['legend_size'],labelspacing=.8,handlelength=2)
    axs[0,1].set(xlabel='Recall',ylabel='Precision');axs[0,1].legend(loc='upper right',frameon=False,fontsize=F['legend_size'])
    axs[1,0].plot([0,1],[0,1],ls='--',color=C['reference'],lw=.8);axs[1,0].set(xlabel='Frozen model probability',ylabel='Observed event fraction',xlim=(0,.85),ylim=(0,.85));axs[1,0].xaxis.set_major_locator(MultipleLocator(.2));axs[1,0].yaxis.set_major_locator(MultipleLocator(.2))
    q=pd.read_parquet(OUT/'predictions_private/charls_predictions.parquet');q=q[q.primary_eligible]
    for val,label,color in [(0,'No reported follow-up fall',C['source']),(1,'Reported follow-up fall',C['external'])]:
        axs[1,1].hist(q.loc[q.followup_fall.eq(val),'p'],bins=np.linspace(0,1,31),density=True,histtype='step',lw=1.5,color=color,label=label)
    axs[1,1].set(xlabel='Frozen model probability',ylabel='Density',xlim=(0,1));axs[1,1].legend(frameon=False,fontsize=F['legend_size'])
    frac(axs[0,0]);frac(axs[0,1])
    for ax,lab in zip(axs.flat,['a','b','c','d']):letter(ax,lab);clean(ax)
    fig.text(.09,.025,'Endpoints have different recall windows. Source probability is not a validated 2-year absolute risk. AP: average precision.',fontsize=F['note_size'])
    save(fig,'Fig2_discrimination_and_calibration',F['height_mm']['performance'])

def subgroups():
    q=read('T09_subgroup_performance');r=read('T08_model_performance').set_index('dataset').loc['CHARLS_2018_to_2020_primary']
    labels=[]
    for _,z in q.iterrows():
        if z.group=='sex':lab=str(z.level)
        elif z.group=='age_group':lab='Age '+str(z.level)
        elif z.group=='walk_difficulty':lab='Walking difficulty' if float(z.level)==1 else 'No walking difficulty'
        else:lab='Prior reported fall' if float(z.level)==1 else 'No prior reported fall'
        labels.append(lab)
    fig,axs=plt.subplots(1,2,sharey=True);fig.subplots_adjust(left=.28,right=.97,bottom=.16,top=.88,wspace=.19)
    y=np.arange(len(q))[::-1]
    for i,(metric,label,reference) in enumerate([('AUROC','AUROC',r.AUROC),('sensitivity','Sensitivity at frozen source threshold',r.sensitivity)]):
        ax=axs[i];v=q[metric].to_numpy();lo=q[metric+'_lcl'].to_numpy();hi=q[metric+'_ucl'].to_numpy()
        ax.errorbar(v,y,xerr=np.vstack([v-lo,hi-v]),fmt='o',ms=4,color=C['external'],ecolor=C['external'],elinewidth=1.15,capsize=2)
        ax.axvline(reference,color=C['reference'],lw=.8,ls='--')
        ax.set(xlabel=label,ylim=(-.65,len(q)-.25));ax.set_xlim((.45,.85) if metric=='AUROC' else (0,1));clean(ax);letter(ax,['a','b'][i])
        for j,yy in enumerate(y):
            if j%2==0:ax.axhspan(yy-.45,yy+.45,color=C['light'],zorder=-1)
    axs[0].set_yticks(y,labels=[f'{lab}  (n={int(n):,})' for lab,n in zip(labels,q.n)])
    fig.text(.28,.96,'CHARLS 2018-2020: subgroup transportability',weight='bold',fontsize=F['title_size'])
    fig.text(.28,.035,'Bars: 95% community-bootstrap intervals. Dashed line: overall estimate. Subgroup differences are exploratory.',fontsize=F['note_size'])
    save(fig,'Fig3_subgroup_transportability',F['height_mm']['subgroups'])

def recalibration():
    q=read('T10_exploratory_recalibration');cal=read('plot_recalibration');fig,axs=plt.subplots(1,2);fig.subplots_adjust(left=.095,right=.98,bottom=.20,top=.87,wspace=.36)
    for name,label,color in [('Frozen_source_model','Frozen source model',C['external']),('Target_intercept_updated','Target intercept updated',C['updated'])]:
        a=cal[cal.variant.eq(name)];axs[0].plot(a.predicted,a.observed,color=color,label=label);axs[0].fill_between(a.predicted,a.lcl,a.ucl,color=color,alpha=F['confidence_alpha'],lw=0)
    axs[0].plot([0,1],[0,1],ls='--',lw=.8,color=C['reference']);axs[0].set(xlim=(0,.85),ylim=(0,.85),xlabel='Predicted probability',ylabel='Observed event fraction');axs[0].legend(frameon=False,fontsize=F['legend_size'],loc='upper left')
    for j,(_,r) in enumerate(q.iterrows()):
        color=[C['external'],C['updated']][j]
        axs[1].bar(j,r.Brier,width=.5,color=color,alpha=.9)
        axs[1].errorbar(j,r.Brier,yerr=np.array([[r.Brier-r.Brier_lcl],[r.Brier_ucl-r.Brier]]),fmt='none',ecolor=C['text'],capsize=3,lw=.8)
        axs[1].text(j,r.Brier_ucl+.007,f'{r.Brier:.3f}',ha='center',fontsize=F['font_size'])
    axs[1].set_xticks([0,1],['Frozen source','Intercept updated']);axs[1].set(ylabel='Brier score (lower is better)',ylim=(0,float(q.Brier_ucl.max())+.06));axs[1].tick_params(axis='x',length=0)
    for ax,lab in zip(axs,['a','b']):letter(ax,lab);clean(ax)
    r=q.iloc[0];fig.text(.095,.96,f"Exploratory adaptation: calibration n={int(r.calibration_n):,}; disjoint-community test n={int(r.n):,}",weight='bold',fontsize=F['title_size'])
    fig.text(.095,.045,'Only an intercept is updated. Neural weights stay frozen. Both curves and scores use the same held-out target sample.',fontsize=F['note_size'])
    save(fig,'Fig4_separate_target_recalibration',F['height_mm']['recalibration'])

def main():
    for i,fun in enumerate([flow,performance,subgroups,recalibration],1):fun();progress('figures_generated',i,4,name=fun.__name__)
    (OUT/'figure_config.json').write_text(json.dumps(F,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
