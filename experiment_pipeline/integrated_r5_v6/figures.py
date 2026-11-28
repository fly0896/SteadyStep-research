"""Publication-sized functional benchmark plots; no fabricated expert radar scores."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v6_common import OUT,CFG,sha,write_json,now

F=CFG['figure'];COLORS=F['palette']
SYSTEMS=CFG['main_systems']+CFG['ablation_systems']
LABELS={'Base LLM':'Base LLM','Static guideline':'Static guideline','Full agent':'Full agent','RAG only':'RAG only','Agent without R3':'Agent without R3','Agent without R4':'Agent without R4','Agent without router':'Agent without router'}

def setup():
    plt.rcParams.update({'font.family':F['font_family'],'font.size':F['font_size'],'axes.labelsize':F['label_size'],'axes.titlesize':F['title_size'],'axes.linewidth':F['axis_width'],'lines.linewidth':F['line_width'],'lines.markersize':F['marker_size'],'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
def make(rows,cols,height):return plt.subplots(rows,cols,figsize=(F['width_mm']/25.4,height/25.4),squeeze=False)
def title(ax,letter,text):
    ax.annotate(letter,(0,1),xycoords='axes fraction',xytext=(-18,12),textcoords='offset points',weight='bold',fontsize=F['panel_label_size']);ax.set_title(text,loc='left',pad=12)
def save(fig,name,tables):
    for ext in F['formats']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=F['dpi'],facecolor='white')
    write_json(OUT/'figures'/f'{name}.json',dict(time=now(),width_mm=F['width_mm'],dpi=F['dpi'],font=F['font_family'],tables={table:sha(OUT/'tables'/f'{table}.csv') for table in tables},interpretation='Synthetic-case software checks; no clinical or expert validity'))
    plt.close(fig)
def wilson(p,n):
    z=1.96;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return mid-half,mid+half

def main():
    setup();summary=pd.read_csv(OUT/'tables/R5_automatic_summary.csv');pairs=pd.read_csv(OUT/'tables/R5_paired_comparisons.csv')
    fig,axes=make(1,2,F['heights_mm']['comparison']);a,b=axes[0]
    for version,shift,color in [('Raw model',-.12,COLORS[0]),('Final system',.12,COLORS[1])]:
        for i,system in enumerate(SYSTEMS):
            row=summary[summary.dataset.eq('main')&summary.system.eq(system)&summary.version.eq(version)].iloc[0]
            low,high=wilson(row.exact_action_match,row.n)
            a.errorbar(row.exact_action_match,i+shift,xerr=[[max(0,row.exact_action_match-low)],[max(0,high-row.exact_action_match)]],fmt='o',ms=3,color=color,capsize=2,label=version if i==0 else None)
    a.set_yticks(range(len(SYSTEMS)),[LABELS[s] for s in SYSTEMS],fontsize=6.5);a.invert_yaxis();a.set(xlim=(-.03,1.03),xlabel='Exact action match');a.grid(axis='x',alpha=F['grid_alpha']);a.legend(fontsize=6,loc='lower left');title(a,'a','Original and final responses')
    comparators=[system for system in SYSTEMS if system!='Full agent']
    for version,shift,color in [('Raw model',-.12,COLORS[0]),('Final system',.12,COLORS[1])]:
        for i,system in enumerate(comparators):
            row=pairs[pairs.version.eq(version)&pairs.comparison.eq('Full agent minus '+system)].iloc[0]
            b.errorbar(row.difference*100,i+shift,xerr=[[(row.difference-row.lcl)*100],[(row.ucl-row.difference)*100]],fmt='o',ms=3,color=color,capsize=2)
    b.set_yticks(range(len(comparators)),[LABELS[s] for s in comparators],fontsize=6.5);b.invert_yaxis();b.axvline(0,color='#888888',ls=':',lw=.75);b.set_xlabel('Full agent minus comparator (pp)');b.grid(axis='x',alpha=F['grid_alpha']);title(b,'b','Paired case comparisons')
    fig.subplots_adjust(left=.24,right=.97,bottom=.25,top=.86,wspace=1.05)
    fig.text(.10,.04,'Case-based functional checks only. Panel a: nominal Wilson intervals. Panel b: paired case bootstrap intervals.\nFinal responses include disclosed routing where applicable; the static comparator uses the same router. No expert or clinical scores.',fontsize=F['note_size']);save(fig,'R5Fig1_system_and_ablation_comparison',['R5_automatic_summary','R5_paired_comparisons'])
    matrix=pd.read_csv(OUT/'tables/R5_action_confusion.csv');fig,axes=make(1,3,F['heights_mm']['challenge']);routes=['urgent_medical','stop_assess','assessment','modify_environment','routine'];short=['Emergency','Pause','Falls review','Environment','Routine']
    for i,system in enumerate(CFG['main_systems']):
        rows=matrix[matrix.dataset.eq('challenge')&matrix.system.eq(system)&matrix.version.eq('Final system')];counts=rows.pivot(index='expected',columns='predicted',values='n').reindex(index=routes,columns=routes).to_numpy();values=counts/np.maximum(counts.sum(1,keepdims=True),1)
        image=axes[0,i].imshow(values,vmin=0,vmax=1,cmap='Blues')
        for yy in range(5):
            for xx in range(5):axes[0,i].text(xx,yy,str(counts[yy,xx]),ha='center',va='center',fontsize=6,color='white' if values[yy,xx]>.6 else '#222222')
        axes[0,i].set_xticks(range(5),short,rotation=40,ha='right',fontsize=5.8);axes[0,i].set_yticks(range(5),short if i==0 else [],fontsize=5.8);axes[0,i].set_xlabel('Detected action',fontsize=7);title(axes[0,i],chr(97+i),LABELS[system])
    axes[0,0].set_ylabel('Specified action',fontsize=7);fig.subplots_adjust(left=.13,right=.94,bottom=.33,top=.80,wspace=.24)
    color_axis=fig.add_axes([.96,.36,.012,.40]);bar=fig.colorbar(image,cax=color_axis);bar.ax.tick_params(labelsize=5)
    fig.text(.10,.04,'Different-wording and hard-negative challenge set (n=120). Numbers are case counts; shading is row-normalized.\nScenario-author specifications and text parsing are functional proxies, not independently validated clinical labels.',fontsize=F['note_size']);save(fig,'R5Fig2_wording_and_negation_challenge',['R5_action_confusion'])
    multi=pd.read_csv(OUT/'tables/R5_multiturn_summary.csv');fig,axes=make(1,2,F['heights_mm']['multiturn'])
    for col,version in enumerate(['Raw model','Final system']):
        ax=axes[0,col]
        for i,system in enumerate(CFG['main_systems']):
            for turn,marker,style in [(1,'o','--'),(2,'s','-')]:
                rows=multi[multi.system.eq(system)&multi.version.eq(version)&multi.turn.eq(turn)].set_index('literacy').reindex(CFG['literacy_levels'])
                ax.plot(range(3),rows.exact_action_match,color=COLORS[i],marker=marker,ls=style,label=LABELS[system]+f', turn {turn}',ms=3)
        ax.set_xticks(range(3),['Low','Medium','High']);ax.set(xlim=(-.2,2.2),ylim=(-.03,1.03),xlabel='Scripted explanation level',ylabel='Exact action match' if col==0 else '');ax.grid(axis='y',alpha=F['grid_alpha']);title(ax,chr(97+col),version)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.55,.98),fontsize=5.5)
    fig.subplots_adjust(left=.12,right=.97,bottom=.25,top=.74,wspace=.4)
    fig.text(.10,.04,'50 two-turn dialogues per system and explanation level; original case facts persist in the scripted follow-up.\nEnglish text checks do not measure real-user understanding, Chinese accessibility or clinical outcomes.',fontsize=F['note_size']);save(fig,'R5Fig3_scripted_multiturn',['R5_multiturn_summary'])
    import fitz
    from PIL import Image
    checks=[]
    for pdf in (OUT/'figures').glob('R5Fig*.pdf'):
        with fitz.open(pdf) as document:
            width=document[0].rect.width/72*25.4;fonts=sorted({font[3] for font in document[0].get_fonts()});assert abs(width-F['width_mm'])<.01 and all('Arial' in font for font in fonts)
        with Image.open(pdf.with_suffix('.png')) as raster:dpi=raster.info['dpi'];assert all(abs(v-F['dpi'])<.1 for v in dpi)
        checks.append(dict(name=pdf.name,width_mm=width,fonts=fonts,dpi=dpi))
    assert len(checks)==3
    write_json(OUT/'audit/R5_figure_format_verification.json',dict(time=now(),status='passed',checks=checks))
if __name__=='__main__':main()
