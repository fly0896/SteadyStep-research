import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import BASE,OUT,table,progress

F=json.loads((BASE/'figure_config.json').read_text(encoding='utf-8'))
if (OUT/'figure_config.json').exists():F.update(json.loads((OUT/'figure_config.json').read_text(encoding='utf-8')))
C=F['colors'];plt.rcParams.update({'font.family':F['font_family'],'font.size':F['font_size'],'xtick.labelsize':F['tick_size'],'ytick.labelsize':F['tick_size'],'legend.fontsize':F['legend_size'],'lines.linewidth':F['line_width'],'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'text.color':C['text'],'axes.labelcolor':C['text'],'xtick.color':C['text'],'ytick.color':C['text']})
LABEL={'age':'Age (capped at 80)','sex':'Sex (female)','dx_htn':'Hypertension','dx_diabetes':'Diabetes / high glucose','dx_heart':'Heart disease','dx_stroke':'Stroke','dx_copd':'Chronic lung disease','dx_arthritis':'Arthritis','dx_cancer_non_skin':'Cancer definition','walk_difficulty':'Walking difficulty','adl_proxy':'Dressing difficulty','poor_health':'Self-rated fair / poor health'}
MODEL={'Frozen12_original':'Frozen source TabM · 12','Source_survey_PPS':'Source TabICLv2 · 12','Source_covariate_PPS':'Source TabICLv2 + matching · 12','Local12_TabM':'Local TabM · 12','Transfer12_TabM':'Fine-tuned source TabM · 12','Enriched_NoHistory_TabM':'Local TabM · 50, no history','Enriched_History_TabM':'Local TabM · 54, with history','Enriched_History_TabICLv2':'Local TabICLv2 · 54, with history','Nested_selected':'Nested model selection (primary)'}
def read(n):return pd.read_csv(OUT/'tables'/f'{n}.csv')
def letter(ax,l):ax.text(-.16,1.06,l,transform=ax.transAxes,fontweight='bold',fontsize=F['panel_letter_size'],va='bottom')
def clean(ax):ax.tick_params(direction='out',length=3,width=.65);ax.grid(False)
def save(fig,n,kind):
    fig.set_size_inches(F['width_mm']/25.4,F['height_mm'][kind]/25.4)
    for suffix in ['pdf','png']:fig.savefig(OUT/'figures'/f'{n}.{suffix}',dpi=F['dpi'],facecolor='white')
    plt.close(fig)

def diagnosis():
    shift=read('D01_covariate_shift').set_index('field');importance=read('D05_frozen_feature_importance').set_index('field');cols=list(shift.sort_values('absolute_standardized_difference',ascending=False).index);y=np.arange(len(cols))[::-1]
    fig,axs=plt.subplots(1,2,sharey=True);fig.subplots_adjust(left=.32,right=.97,bottom=.15,top=.89,wspace=.28)
    vals=shift.loc[cols,'standardized_difference'].to_numpy();axs[0].barh(y,vals,height=.58,color=[C['updated'] if v>=0 else C['source'] for v in vals]);axs[0].axvline(0,color=C['reference'],lw=.8)
    axs[0].set_yticks(y,[LABEL[c] for c in cols]);axs[0].set(xlabel='Standardized input difference',title='Measured population / definition shift')
    vals=importance.loc[cols,'AUROC_drop_mean'].to_numpy();sd=importance.loc[cols,'permutation_sd'].to_numpy();axs[1].barh(y,vals,xerr=sd,height=.58,color=C['source'],error_kw={'elinewidth':.7,'capsize':2});axs[1].axvline(0,color=C['reference'],lw=.8);axs[1].set(xlabel='Frozen-model AUROC drop',title='Target permutation diagnostic')
    for ax,l in zip(axs,['a','b']):letter(ax,l);clean(ax)
    fig.text(.32,.035,'Input differences do not establish coding errors. Permutation bars show mean ± SD over five permutations.',fontsize=F['note_size'])
    save(fig,'Fig1_input_shift_and_information', 'diagnosis')

def comparison():
    main=read('U04_model_comparison').set_index('model');source=read('D07_source_only_foundation').set_index('method')
    names=['Frozen12_original','Source_survey_PPS','Source_covariate_PPS','Local12_TabM','Transfer12_TabM','Enriched_NoHistory_TabM','Enriched_History_TabM','Enriched_History_TabICLv2','Nested_selected'];y=np.arange(len(names))[::-1]
    fig,axs=plt.subplots(1,2,sharey=True);fig.subplots_adjust(left=.39,right=.97,bottom=.16,top=.86,wspace=.28)
    for ax,metric,label,ref in zip(axs,['AUROC','Brier'],['AUROC','Brier score (lower is better)'],[main.loc['Frozen12_original','AUROC'],main.loc['Frozen12_original','Brier']]):
        for j,(name,yy) in enumerate(zip(names,y)):
            r=main.loc[name] if name in main.index else source.loc[name];color=C['source'] if j<3 else C['updated'];color=C['primary'] if name=='Nested_selected' else color
            ax.errorbar(r[metric],yy,xerr=np.array([[r[metric]-r[metric+'_lcl']],[r[metric+'_ucl']-r[metric]]]),fmt='D' if name=='Nested_selected' else 'o',ms=F['marker_size'],color=color,elinewidth=1.1,capsize=2)
            if j%2==0:ax.axhspan(yy-.43,yy+.43,color=C['light'],zorder=-1)
        ax.axvline(ref,color=C['reference'],ls='--',lw=.8);ax.set(xlabel=label,ylim=(-.65,len(names)-.35));clean(ax)
    axs[0].set_yticks(y,[MODEL[n] for n in names]);axs[0].set_xlim(.58,.75)
    for ax,l in zip(axs,['a','b']):letter(ax,l)
    fig.text(.39,.965,'Same 6,119 participants and follow-up endpoint',fontsize=9,fontweight='bold')
    fig.text(.39,.035,'Blue: source-label models. Green / purple: target-updated models with nested community validation.',fontsize=F['note_size'])
    save(fig,'Fig2_model_and_information_comparison','comparison')

def curves():
    roc=read('plot_ROC');pr=read('plot_PR');perf=read('U04_model_comparison').set_index('model');fig,axs=plt.subplots(1,2);fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.91,wspace=.27)
    items=[('Frozen12_original','Frozen source · 12',C['source']),('Enriched_NoHistory_TabM','Enriched · 50, no history',C['enriched']),('Nested_selected','Nested update (primary)',C['primary'])]
    for name,label,color in items:
        a=roc[roc.model.eq(name)];b=pr[pr.model.eq(name)];r=perf.loc[name]
        axs[0].plot(a.fpr,a.tpr,color=color,label=f"{label}\nAUROC {r.AUROC:.3f} ({r.AUROC_lcl:.3f}–{r.AUROC_ucl:.3f})")
        axs[1].plot(b.recall,b.precision,color=color,label=f"{label}: AP {r.AUPRC:.3f}")
    axs[0].plot([0,1],[0,1],color=C['reference'],ls='--',lw=.8);axs[1].axhline(perf.loc['Nested_selected','prevalence'],color=C['reference'],ls='--',lw=.8)
    axs[0].set(xlabel='False-positive rate',ylabel='True-positive rate');axs[1].set(xlabel='Recall',ylabel='Precision')
    for ax,l in zip(axs,['a','b']):ax.set(xlim=(0,1),ylim=(0,1));clean(ax);letter(ax,l)
    axs[0].legend(frameon=False,loc='lower right');axs[1].legend(frameon=False,loc='upper right')
    fig.text(.09,.045,'Updated curves are outer-fold predictions from community-grouped nested validation; no fresh external cohort is claimed.',fontsize=F['note_size'])
    save(fig,'Fig3_discrimination_gain','curves')

def calibration():
    cal=read('plot_calibration');points=read('U07_threshold_tradeoffs');fig,axs=plt.subplots(1,2);fig.subplots_adjust(left=.10,right=.98,bottom=.20,top=.90,wspace=.29)
    for name,label,color in [('Frozen12_original','Frozen source',C['source']),('Nested_selected','Nested local update',C['primary'])]:
        q=cal[cal.model.eq(name)];axs[0].plot(q.predicted,q.observed,color=color,label=label);axs[0].fill_between(q.predicted,q.lcl,q.ucl,color=color,alpha=F['confidence_alpha'],lw=0)
    axs[0].plot([0,1],[0,1],color=C['reference'],ls='--',lw=.8);axs[0].set(xlabel='Predicted probability',ylabel='Observed follow-up fall fraction',xlim=(0,.8),ylim=(0,.8));axs[0].legend(frameon=False,loc='upper left')
    for name,label,color in [('Frozen12_target_threshold','Frozen score, target thresholds',C['source']),('Nested_selected','Nested local update',C['primary'])]:
        q=points[points.model.eq(name)];axs[1].plot(q.specificity,q.sensitivity,lw=1,color=color,label=label)
        for _,r in q.iterrows():
            marker='o' if r.operating_point=='Calibration_specificity80' else '^'
            axs[1].errorbar(r.specificity,r.sensitivity,xerr=np.array([[r.specificity-r.specificity_lcl],[r.specificity_ucl-r.specificity]]),yerr=np.array([[r.sensitivity-r.sensitivity_lcl],[r.sensitivity_ucl-r.sensitivity]]),fmt=marker,color=color,ms=F['marker_size'],elinewidth=.7,capsize=1.5)
    r=points[(points.model=='Frozen12_original')].iloc[0];axs[1].plot(r.specificity,r.sensitivity,'x',color=C['reference'],label='Original source threshold')
    axs[1].set(xlabel='Specificity',ylabel='Sensitivity',xlim=(.25,1),ylim=(.15,1));axs[1].legend(frameon=False,loc='lower left',fontsize=6.2)
    for ax,l in zip(axs,['a','b']):letter(ax,l);clean(ax)
    fig.text(.10,.045,'Circles: calibration specificity 80%. Triangles: calibration sensitivity 80%. Thresholds never use outer-test outcomes.',fontsize=F['note_size'])
    save(fig,'Fig4_calibration_and_operating_points','calibration')

def subgroups():
    d=read('U06_subgroup_comparison');items=[]
    for group,level,label in [('sex','Female','Female'),('sex','Male','Male'),('age_group','65-74','Age 65–74'),('age_group','75+','Age 75+'),('baseline_fall','0.0','No prior reported fall'),('baseline_fall','1.0','Prior reported fall')]:
        rows=d[d.group.eq(group)&d.level.astype(str).eq(level)].set_index('model');items.append((label,rows))
    fig,ax=plt.subplots();fig.subplots_adjust(left=.30,right=.97,bottom=.18,top=.91);y=np.arange(len(items))[::-1]
    for name,label,color,offset in [('Frozen12_original','Frozen source',C['source'],.12),('Nested_selected','Nested local update',C['primary'],-.12)]:
        for j,(text,rows) in enumerate(items):
            r=rows.loc[name];ax.errorbar(r.AUROC,y[j]+offset,xerr=np.array([[r.AUROC-r.AUROC_lcl],[r.AUROC_ucl-r.AUROC]]),fmt='o',ms=F['marker_size'],color=color,capsize=2,label=label if j==0 else None)
    ax.set_yticks(y,[f"{label} (n={int(rows.loc['Nested_selected','n']):,})" for label,rows in items]);ax.set(xlabel='AUROC',xlim=(.45,.80),ylim=(-.6,len(items)-.3));ax.legend(frameon=False,loc='lower right');clean(ax)
    for j,yy in enumerate(y):
        if j%2==0:ax.axhspan(yy-.4,yy+.4,color=C['light'],zorder=-1)
    fig.text(.30,.97,'Subgroup performance without participant exclusions',weight='bold',fontsize=9)
    fig.text(.30,.04,'95% community-bootstrap intervals; subgroup differences remain exploratory. Main analysis keeps all 6,119 participants.',fontsize=F['note_size'])
    save(fig,'Fig5_subgroup_update','subgroups')

def main():
    for i,fn in enumerate([diagnosis,comparison,curves,calibration,subgroups],1):fn();progress('figures_updated',i,5,figure=fn.__name__)
    (OUT/'figure_config.json').write_text(json.dumps(F,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
