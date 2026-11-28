"""Climate context and uncertainty figures;190mm/Arial/600dpi, with source hashes."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from context_common import OUT,PARENT,CFG,GROUPS,save_table,write_json,sha,now
from common import CFG as PARENT_CFG
F=CFG.get('figure',PARENT_CFG['figure']);C=F['palette']
def setup():
    plt.rcParams.update({'font.family':F['font_family'],'font.size':F['font_size'],'axes.labelsize':F['label_size'],'axes.titlesize':F['title_size'],'axes.linewidth':F['axis_width'],'lines.linewidth':F['line_width'],'lines.markersize':F['marker_size'],'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
def make(rows=1,cols=1,height=120):return plt.subplots(rows,cols,figsize=(F['width_mm']/25.4,height/25.4),squeeze=False)
def title(ax,letter,label):
    ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-18,12),textcoords='offset points',fontsize=F['panel_label_size'],weight='bold',annotation_clip=False);ax.set_title(label,loc='left',pad=12)
def export(fig,name,sources):
    for ext in F['formats']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=F['dpi'],facecolor='white')
    write_json(OUT/'figures'/f'{name}.json',{'width_mm':F['width_mm'],'height_mm':float(fig.get_size_inches()[1]*25.4),'dpi':F['dpi'],'font':F['font_family'],'sources':{s:sha(OUT/'tables'/f'{s}.csv') for s in sources}});plt.close(fig)
def main():
    setup();states=pd.read_csv(OUT/'tables/state_climate_context.csv');profiles=pd.read_csv(OUT/'tables/climate_profiles.csv');fig,aa=make(1,2,F['heights_mm']['background'])
    for i,group in enumerate(GROUPS):
        a=states[states.climate_group.eq(group)];aa[0,0].scatter(a.annual_normal_C,a.annual_precip_mm,color=C[i],label=group,s=24,alpha=.8,edgecolors='white',linewidths=.3)
    aa[0,0].set(xlabel='1991–2020 annual mean temperature (°C)',ylabel='1991–2020 annual precipitation (mm)');aa[0,0].legend(fontsize=6.5);title(aa[0,0],'a','Long-term climate background')
    p=profiles[profiles.factor.eq('noaa_region')&profiles.phase.eq('2021-2024')].sort_values('temp_median');ax=aa[0,1]
    ax.hlines(range(len(p)),p.temp_p05,p.temp_p95,color=C[0],lw=2);ax.plot(p.temp_median,range(len(p)),'o',color=C[0],ms=3);ax.set_yticks(range(len(p)),p.level,fontsize=6.5);ax.set_xlabel('Prior 30-day mean temperature (°C)',fontsize=7.5);title(ax,'b','Exposure by NOAA region');ax.grid(axis='x',alpha=F['grid_alpha'])
    fig.subplots_adjust(**F['layouts']['background']);fig.text(.10,.04,'Thermal groups: external 1991–2020 state climatology, 16 states/group. Bars: weighted median and 5th–95th percentiles (2021–2024).\nNOAA regions describe geographic context; state averages do not resolve local climate or personal exposure.',fontsize=F['note_size']);export(fig,'ContextFig1_climate_background_and_coverage',['state_climate_context','climate_profiles'])
    curves=pd.read_csv(OUT/'tables/climate_response_curves.csv');fig,aa=make(2,3,F['heights_mm']['responses'])
    for row,exposure in enumerate(['absolute','relative']):
        for col,group in enumerate(GROUPS):
            ax=aa[row,col]
            for phase,linestyle,color,label in [('development','-',C[0],'2021–2024'),('replication2025','--',C[1],'2025')]:
                a=curves[curves.exposure.eq(exposure)&curves.climate_group.eq(group)&curves.phase.eq(phase)].sort_values('value')
                if not len(a):continue
                ax.plot(a.value,a.OR,ls=linestyle,color=color,label=label);ax.fill_between(a.value,a.lcl,a.ucl,color=color,alpha=F['ci_alpha'])
            ax.axhline(1,color='#888888',ls=':',lw=.75);ax.set_yscale('log');ax.set_xlabel('Prior 30-day mean temperature (°C)' if row==0 else 'Deviation from local normal (°C)',fontsize=7);ax.tick_params(labelsize=6);ax.set_ylabel('Adjusted odds ratio' if col==0 else '',fontsize=7);title(ax,chr(97+row*3+col),group);ax.legend(fontsize=5.5)
        # Common scales within each exposure row prevent visual magnification of small effects.
        row_data=curves[curves.exposure.eq(exposure)];lo=float(row_data.lcl.min())/1.04;hi=float(row_data.ucl.max())*1.04
        ticks=[v for v in F['odds_ratio_ticks'] if lo<=v<=hi]
        for ax in aa[row]:
            ax.set_ylim(lo,hi);ax.yaxis.set_major_locator(FixedLocator(ticks));ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:g}'));ax.yaxis.set_minor_locator(NullLocator())
    fig.subplots_adjust(**F['layouts']['responses']);fig.text(.10,.035,'Reference: 20°C (top) or local 30-day normal (bottom). Supported ranges only; common odds-ratio scale within each row.\nSurvey-weighted, state-month/year controlled; nominal state-cluster intervals. Interaction and BH-adjusted tests are reported separately.',fontsize=F['note_size']);export(fig,'ContextFig2_absolute_and_relative_temperature',['climate_response_curves'])
    composition=pd.read_csv(OUT/'tables/activity_composition_2023.csv');fig,aa=make(1,3,F['heights_mm']['composition']);categories=['No exercise','Walking/running/gardening','Cycling: location unspecified','Other reported activity','Activity type unspecified'];labels=['No exercise','Walking/running/gardening','Cycling (location unknown)','Other reported type','Type unspecified'];weather=['Cool anomaly','Near normal','Warm anomaly']
    for col,group in enumerate(GROUPS):
        ax=aa[0,col];bottom=np.zeros(3)
        for i,category in enumerate(categories):
            values=[]
            for w in weather:
                a=composition[composition.climate_group.eq(group)&composition.weather_context.eq(w)&composition.activity_profile.eq(category)];values.append(float(a.weighted_fraction.iloc[0]) if len(a) else 0)
            values=np.array(values);ax.bar(range(3),values,bottom=bottom,color=C[i] if i<4 else '#bcbcbc',width=.65,label=labels[i]);bottom+=values
        ax.set_xticks(range(3),['Below −2°C','Within ±2°C','Above +2°C'],rotation=25,ha='right',fontsize=6);ax.set_ylim(0,1);ax.set_ylabel('Weighted fraction' if col==0 else '');title(ax,chr(97+col),group)
    handles,labels=aa[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.55,.98),ncol=2,fontsize=6.2);fig.subplots_adjust(**F['layouts']['composition']);fig.text(.10,.035,'Descriptive 2023 composition, among respondents with observed exercise participation.\nReported type is not actual indoor/outdoor location; group differences do not demonstrate within-person substitution.',fontsize=F['note_size']);export(fig,'ContextFig3_activity_composition',['activity_composition_2023'])
    risks=pd.read_csv(OUT/'tables/activity_probability_changes.csv');fig,aa=make(1,3,F['heights_mm']['changes']);outcomes=['exercise','primary_active_type','strength_ge2'];labels=['Any exercise','Walking/running/gardening','Strength frequency ≥2/week']
    for col,group in enumerate(GROUPS):
        ax=aa[0,col]
        for oi,outcome in enumerate(outcomes):
            for shift,value,color in [(-.11,-2,C[0]),(.11,2,C[1])]:
                a=risks[risks.climate_group.eq(group)&risks.outcome.eq(outcome)&risks.comparison_anomaly_C.eq(value)]
                if len(a):
                    r=a.iloc[0];ax.errorbar(r.change_pp,oi+shift,xerr=[[r.change_pp-r.lcl_pp],[r.ucl_pp-r.change_pp]],fmt='o',color=color,capsize=2,ms=3,label=('−2°C anomaly' if value<0 else '+2°C anomaly') if oi==0 else None)
        ax.axvline(0,color='#888888',lw=.7,ls='--');ax.set_yticks(range(3),labels if col==0 else [],fontsize=6);ax.invert_yaxis();ax.set_xlabel('Change (percentage points)',fontsize=7);ax.grid(axis='x',alpha=.15);title(ax,chr(97+col),group)
    low=float(risks.lcl_pp.min());high=float(risks.ucl_pp.max());pad=(high-low)*.08
    for ax in aa[0]:ax.set_xlim(low-pad,high+pad)
    handles,legend_labels=aa[0,0].get_legend_handles_labels();fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.65,.98),ncol=2,fontsize=6.5)
    fig.subplots_adjust(**F['layouts']['changes']);fig.text(.10,.04,'Identical 2023 respondents and covariates; reference is local normal. Common horizontal scale; unsupported contrasts omitted.\nJoint state influences include fitted-model and empirical-profile uncertainty. Strength frequency counts sessions, not days.',fontsize=F['note_size']);export(fig,'ContextFig4_participation_and_activity_changes',['activity_probability_changes'])
if __name__=='__main__':main()
