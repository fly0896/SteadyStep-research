import importlib.util,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from expand_common import OUT,PARENT,save_table,write_json,now
from common import CFG as ORIGINAL
F=ORIGINAL['figure'];C=F['palette']
def export(fig,name):
    for ext in F['formats']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=F['dpi'],facecolor='white')
    write_json(OUT/'figures'/f'{name}.json',{'width_mm':F['width_mm'],'dpi':F['dpi'],'font':F['font_family'],'created':now()});plt.close(fig)
def make(cols=1,height=120):return plt.subplots(1,cols,figsize=(F['width_mm']/25.4,height/25.4),squeeze=False)
def title(ax,letter,text):
    ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-17,12),textcoords='offset points',weight='bold',fontsize=12,annotation_clip=False);ax.set_title(text,loc='left',pad=12)
def main():
    plt.rcParams.update({'font.family':F['font_family'],'font.size':F['font_size'],'axes.labelsize':F['label_size'],'axes.titlesize':F['title_size'],'axes.linewidth':F['axis_width'],'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    messages=['Data-expansion exploratory experiment; '+now(),'Original R3/R4 results retained. New target/population results cannot replace the original estimand.','']
    p=OUT/'tables/R3_NYC_temporal_holdout_performance.csv'
    if p.exists():
        a=pd.read_csv(p);pred=pd.read_csv(OUT/'tables/R3_NYC_holdout_predictions.csv',parse_dates=['date']);fig,aa=make(2,120);ax=aa[0,0]
        for i,m in enumerate(['seasonal_baseline','local_heat_model']):
            q=pred[pred.model.eq(m)];ax.plot(q.date,q.predicted,color=C[i],label='Calendar only' if i==0 else 'Calendar + local heat',lw=1.)
        ax.plot(q.date,q.observed,color='#777777',alpha=.65,lw=.7,label='Observed');ax.set_ylabel('Heat-syndrome ED visits / day');ax.tick_params(axis='x',rotation=35,labelsize=6);ax.legend(fontsize=6);title(ax,'a','NYC2025: temporal hold-out')
        ax=aa[0,1];metrics=['MAE','RMSE','Poisson_deviance'];x=np.arange(3)
        for i,m in enumerate(['seasonal_baseline','local_heat_model']):ax.bar(x+(i-.5)*.33,a.set_index('model').loc[m,metrics].to_numpy(float),width=.30,color=C[i],label='Calendar only' if i==0 else 'Calendar + local heat')
        ax.set_xticks(x,['MAE','RMSE','Poisson deviance'],rotation=15,ha='right',fontsize=7);ax.set_ylabel('Error (lower is better)');ax.legend(fontsize=6);title(ax,'b','Different outcome and population')
        fig.subplots_adjust(left=.10,right=.98,top=.84,bottom=.27,wspace=.36);fig.text(.10,.04,'All-age suspected heat syndrome; not exercise-specific older-adult injury.\nFixed2021–2024 development,2025 evaluation; realized same-day heat index/temperature, not a forecast.',fontsize=6.1);export(fig,'ExpansionFig1_R3_local_heat_temporal_validation')
        old=a[a.model.eq('seasonal_baseline')].iloc[0];new=a[a.model.eq('local_heat_model')].iloc[0]
        messages.append(f'NYC2025 holdout n={int(new.n_test_days)} days: calendar MAE={old.MAE:.3f}, RMSE={old.RMSE:.3f}, deviance={old.Poisson_deviance:.3f}; local-weather MAE={new.MAE:.3f}, RMSE={new.RMSE:.3f}, deviance={new.Poisson_deviance:.3f}.')
        messages.append('This is a separate all-age heat-health question; no claim of improved national older-adult exercise-injury estimation.')
    p=OUT/'tables/R3_multi_year_contrasts.csv'
    if p.exists():
        a=pd.read_csv(p);q=a[a.exposure.eq('temp30')&a.reference_C.eq(20)&a.comparison_C.eq(30)];fig,aa=make(1,130);ax=aa[0,0];models=['development_2021_2024','replication_2025'];names=['2021–2024 development','2025 replication']
        for j,b in enumerate(['0','1','2+']):
            for i,m in enumerate(models):
                r=q[q.specification.eq(m)&q.burden.astype(str).eq(b)]
                if r.empty:continue
                r=r.iloc[0];ax.errorbar(r.OR,i+(j-1)*.18,xerr=[[r.OR-r.lcl],[r.ucl-r.OR]],fmt='o',capsize=2,color=C[j],label='Disease burden '+b if i==0 else None)
        ax.set_yticks([0,1],names);ax.invert_yaxis();ax.axvline(1,color='#888888',ls='--',lw=.7);ax.set_xlabel('Exercise-participation odds ratio:30°C vs20°C');ax.legend(fontsize=7);title(ax,'a','Repeated cross-section weather replication');fig.subplots_adjust(left=.30,right=.97,top=.85,bottom=.23);fig.text(.10,.04,'Seven harmonized conditions; prior30-day mean temperature; fixed temperature basis and state-by-month controls.\nSurvey-weighted, state-cluster intervals. Replication of association; no person-level follow-up or mediation inference.',fontsize=6.1);export(fig,'ExpansionFig2_R3_multi_year_replication')
        for r in q[q.specification.isin(models)].itertuples():messages.append(f'BRFSS {r.specification}, burden={r.burden},30vs20C: OR={r.OR:.4f} ({r.lcl:.4f}–{r.ucl:.4f}); n={r.n}.')
    p=OUT/'tables/R4_performance.csv'
    if p.exists():
        a=pd.read_csv(p);q=a[a.population.eq('age65plus')&a.variant.eq('Raw')];fig,aa=make(3,125)
        for j,outcome in enumerate(['any_fall','recurrent_fall','injurious_fall']):
            ax=aa[0,j];z=q[q.outcome.eq(outcome)]
            for i,features in enumerate(['clinical_detail','function23','extended28']):
                r=z[z.feature_set.eq(features)]
                if r.empty:continue
                r=r.iloc[0];ax.errorbar(r.AUROC,i,xerr=[[r.AUROC-r.AUROC_lcl],[r.AUROC_ucl-r.AUROC]],fmt='o',capsize=2,color=C[i])
            ax.set_yticks(range(3),['Original19','Function23','Extended28'] if j==0 else []);ax.invert_yaxis();ax.set_xlabel('AUROC');title(ax,chr(97+j),['Any fall','Recurrent fall','Injurious fall'][j]);ax.grid(axis='x',alpha=.15)
        fig.subplots_adjust(left=.17,right=.98,top=.84,bottom=.25,wspace=.32);fig.text(.10,.04,'Same-state hold-outs; compare feature sets within each outcome. Across-outcome AUROCs are different tasks.\nRecent health and current function may follow a fall; these are retrospective classifications, not future-risk validation.',fontsize=6.1);export(fig,'ExpansionFig3_R4_information_and_outcome')
        for r in q.itertuples():messages.append(f'R4 age65+/{r.outcome}/{r.feature_set}: AUROC={r.AUROC:.5f}, AUPRC={r.AUPRC:.5f}, prevalence={r.weighted_prevalence:.5f}, AUPRC lift={r.AUPRC_lift:.3f}, Brier skill={r.Brier_skill:.3f}.')
    messages+=['','All results exploratory after original findings. Independent prospective cohorts and expert ratings remain pending.','See amendment.txt, run_state.json and audit files for exact scope/completion/failures.'];(OUT/'comparison_summary.txt').write_text('\n'.join(messages)+'\n',encoding='utf-8')
if __name__=='__main__':main()
