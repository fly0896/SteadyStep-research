import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image

SCRIPT=Path(__file__).resolve()
ROOT=SCRIPT.parents[1]
BASE=Path(__file__).resolve().parent
FIG=ROOT/"build/figures"
CAPTURE=BASE/"phone_screens"
R5=ROOT/"results/R5"
REFERENCE={"paper":"#F7FAFC","blue_fill":"#A7C7E7","ice":"#CFEAF6","coral":"#F4A7AE","peach":"#FBD9C9","blue":"#5878A6","mint":"#A6D0C6","neutral":"#DADDE3"}
CONFIG={
    "dpi":600,"font":"Arial","widths_mm":{"large":190,"medium":140,"small":85},
    "height_mm":{"1":118,"2":138,"3":142,"4":151,"5":113,"S14":92},
    "font_size":{"base":8,"label":8.2,"title":9,"panel":10,"annot":7.2},
    "line_width":{"axis":.75,"data":1.7,"ci":1.15,"ref":.8,"grid":.45},
    "colors":{"blue":"#456690","teal":"#347569","coral":"#AA5667","plum":"#766086","ochre":"#926238","grey":"#687685","ink":"#24354A"},
    "band_alpha":.26,
}
C=CONFIG["colors"]
P=REFERENCE


def source_module():
    src=BASE/"legacy_figures.py"
    spec=importlib.util.spec_from_file_location("legacy_figures",src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONFIG["out_dir"]=str(FIG)
    recolor={"#1F6FB2":C["blue"],"#D55E00":C["coral"],"#1B9E77":C["teal"],"#A24C9E":C["plum"],"#B07A00":C["ochre"],"#4D4D4D":C["ink"],"#8C8C8C":C["grey"],"#BDBDBD":"#B5C3D0","#E8E8E8":P["ice"],"#222222":C["ink"],"#9A9A9A":"#8293A5"}
    for group in ("palette","colors"):
        for key,value in module.CONFIG[group].items():
            module.CONFIG[group][key]=recolor.get(value,value)
    module.ACT_COLORS.update({"No exercise":C["ink"],"Walking":C["blue"],"Gardening":C["teal"],"Cycling":C["ochre"],"Running":C["plum"],"Structured training*":C["coral"],"Household":"#8197AA","Other activity":C["grey"]})
    module.ACT_SHORT.update({"Cycling / stationary cycling":"Cycling / stationary","Yoga / Pilates / Tai Chi":"Yoga / Pilates / tai chi"})
    module.CONFIG["font_size"].update({k:v for k,v in CONFIG["font_size"].items()})
    module.CONFIG["line_width"].update(CONFIG["line_width"])
    module.CONFIG.update(band_alpha=CONFIG["band_alpha"],dpi=CONFIG["dpi"],font_family=CONFIG["font"],widths_mm=CONFIG["widths_mm"])
    for name,height in {"fig2":163,"fig3":145,"fig4":185,"fig5":146,"figS2":84,"figS3":80,"figS4":80,"figS6":86,"figS7":92,"figS8":90,"figS10":93}.items():
        module.CONFIG["figures"][name]["height_mm"]=height
    for path in Path("C:/Windows/Fonts").glob("arial*.ttf"):
        font_manager.fontManager.addfont(path)
    module.setup_style()
    plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":P["paper"]})
    module.panel=legacy_panel
    module.save=save
    return module


def legacy_panel(ax, letter, dx=-.16, dy=1.04, xfig=None):
    kwargs={"fontsize":9,"fontweight":"bold","color":"white","bbox":{"boxstyle":"round,pad=.25","facecolor":C["blue"],"edgecolor":"none"},"ha":"left","va":"bottom"}
    if xfig is None:
        ax.text(dx,dy,letter.upper(),transform=ax.transAxes,**kwargs)
    else:
        y=ax.get_position().y1+(dy-1)*ax.get_position().height
        ax.figure.text(xfig,y,letter.upper(),**kwargs)


def fit_legacy_canvas(fig,name):
    if "_S" not in name:
        return
    if name=="Figure_S1":
        ax=fig.axes[2]
        for label in ax.texts:
            if " condition" in label.get_text():
                label.set_text(label.get_text().split(" condition")[0])
        ax.set_title("Number of conditions",pad=14,fontsize=7.3)
        for ax in fig.axes[4:]:
            for label in ax.get_yticklabels():
                label.set_fontsize(6.7)
        ax=fig.axes[-1]
        labels=[lab.get_text().replace("Cycling / stationary","Cycling").replace("Yoga / Pilates / tai chi","Yoga / tai chi*") for lab in ax.get_yticklabels()]
        labels=[lab.replace("Yoga / tai chi*","Yoga/Pilates/tai chi") for lab in labels]
        ax.set_yticks(ax.get_yticks(),labels,fontsize=6.3)
        pos=ax.get_position()
        ax.set_position([pos.x0+.035,pos.y0,pos.width-.035,pos.height])
    elif name=="Figure_S5":
        ax=fig.axes[0]
        ax.set_xticks(range(4),["Historical\nfree","Matched\nfree","Schema","Schema +\nexcerpt"],fontsize=6.1)
        ax.set_ylabel("Format pass (%)")
        bars=[patch for patch in ax.patches if patch.get_height()>80]
        if bars:
            bars[-1].set_facecolor(P["blue_fill"])
        for patch in ax.patches:
            if patch.get_hatch():
                patch.set_edgecolor(C["coral"])
                patch.set_facecolor(P["peach"])
        for label in ax.texts:
            if "literal support" in label.get_text():
                label.set_position((3,46))
                label.set_text("72.2")
                label.set_ha("center")
                label.set_bbox({"facecolor":P["peach"],"edgecolor":"none","pad":.35})
    elif name=="Figure_S6":
        for idx,ax in enumerate(fig.axes[:6]):
            phase="2021–24" if idx<3 else "2025"
            group=["Cooler","Intermediate","Warmer"][idx%3]
            ax.set_title(f"{group} states · {phase}",loc="left",fontsize=7.9,pad=3)
        ax=fig.axes[6]
        shorter=[]
        for label in ax.get_yticklabels():
            value=label.get_text()
            for before,after in [("Development 2021–24","2021–24"),("Replication 2025","2025"),("absolute temperature","temp."),("climate background","climate"),("disease burden","burden"),("walking difficulty","walking"),(" (vulnerability model)"," · vuln."),("activity-type proxy","type proxy")]:
                value=value.replace(before,after)
            shorter.append(value)
        ax.set_yticks(ax.get_yticks(),shorter,fontsize=6.5)
    elif name=="Figure_S12":
        for ax in fig.axes:
            labels=[]
            for lab in ax.get_yticklabels():
                value=lab.get_text()
                for before,after in [("Frozen scores, local threshold","Frozen + local cutoff"),("Local common-12","Local 12"),("Fine-tuned common-12","Fine-tuned 12"),("Enriched-50 (no fall history)","Local 50"),("Enriched-54 (+fall history)","Local 54"),("Enriched-50","Local 50"),("Enriched-54","Local 54"),("Inner-selected update (main)","Local selected"),("Inner-selected update","Local selected"),("Original approximate mapping","Original mapping"),("Stricter poor-health mapping","Stricter health"),("Function severity aligned","Function aligned"),("Both mapping changes","Both changes"),("TabICLv2, source survey context","TabICL · source survey"),("TabICLv2, source covariate context","TabICL · source covariates")]:
                    value=value.replace(before,after)
                labels.append(value)
            ax.set_yticks(ax.get_yticks(),labels,fontsize=6.2)
    elif name=="Figure_S13":
        ax=fig.axes[0]
        labels=[lab.get_text().replace("Agent − safety router","No router") for lab in ax.get_yticklabels()]
        ax.set_yticks(ax.get_yticks(),labels,fontsize=7)
    fig.canvas.draw()
    bound=fig.get_tightbbox(fig.canvas.get_renderer())
    width,height=fig.get_size_inches()
    left,right=min(0,bound.x0/width-.012),max(1,bound.x1/width+.012)
    bottom,top=min(0,bound.y0/height-.012),max(1,bound.y1/height+.012)
    if (left,right,bottom,top)==(0,1,0,1):
        return
    for ax in fig.axes:
        pos=ax.get_position()
        ax.set_position([(pos.x0-left)/(right-left),(pos.y0-bottom)/(top-bottom),pos.width/(right-left),pos.height/(top-bottom)])
    for label in fig.texts:
        x,y=label.get_position()
        label.set_position(((x-left)/(right-left),(y-bottom)/(top-bottom)))


def save(fig,name):
    fit_legacy_canvas(fig,name)
    for ext in ("pdf","png"):
        fig.savefig(FIG/f"{name}.{ext}",dpi=CONFIG["dpi"],facecolor="white")
    plt.close(fig)
    print(name,flush=True)


def figure(num, layout=(1,1), width="large", ratios=None):
    w=CONFIG["widths_mm"][width]
    return plt.subplots(*layout,figsize=(w/25.4,CONFIG["height_mm"][num]/25.4),layout="constrained",gridspec_kw={"width_ratios":ratios} if ratios else {})


def header(ax,label,title):
    ax.set_title(f"{label}   {title}",loc="left",fontweight="bold",pad=9)
    ax.spines[["left","bottom"]].set_color("#a4b4c4")


def design():
    fig,ax=plt.subplots(figsize=(190/25.4,CONFIG["height_mm"]["1"]/25.4))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def box(x,y,w,h,title,body,fill,ink):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.011,rounding_size=.023",fc=fill,ec="none"))
        ax.text(x+.014,y+h-.032,title,va="top",color=ink,weight="bold",fontsize=8.4)
        ax.text(x+.014,y+h-.085,body,va="top",color=C["ink"],fontsize=7.2,linespacing=1.35)
    def link(a,b):
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",lw=1.3,color=C["grey"]))
    ax.text(.038,.945,"A   Population evidence",fontsize=12,weight="bold")
    box(.045,.72,.27,.155,"R1  Survey profiles","BRFSS 2023\nFunction, participation and falls",P["ice"],C["blue"])
    box(.365,.72,.27,.155,"R2  Injury surveillance","NEISS 2019–2025\nCandidate emergency visits",P["peach"],C["ochre"])
    box(.685,.72,.27,.155,"R3  Weather context","BRFSS–NOAA 2021–2025\nClimate and participation",P["mint"],C["teal"])
    ax.text(.038,.629,"B   Source model and offline assistant",fontsize=12,weight="bold")
    box(.045,.397,.39,.155,"R4  US fall classification","19, 23 and 28 inputs\nPast-year outcomes; state-held-out tests",P["blue_fill"],C["ink"])
    box(.56,.397,.395,.155,"R5  English synthetic benchmark","Scripted cases; rule and model comparisons\nRelative strata from the R4 28-input model",P["ice"],C["blue"])
    link((.45,.475),(.544,.475))
    link((.19,.70),(.19,.652));link((.81,.7),(.81,.652))
    ax.text(.038,.307,"C   Separate CHARLS evaluation",fontsize=12,weight="bold")
    box(.045,.056,.414,.176,"Frozen 12-input US score","Outcome window shifts from reported\npast-year falls to follow-up falls.\nRanking assessed on CHARLS 2018–2020.",P["blue_fill"],C["ink"])
    box(.535,.056,.42,.176,"Local development and coverage","Local labels; held-out communities.\nHypothetical assessment capacity.\nNo mobile or prospective service outcomes.",P["mint"],C["ink"])
    link((.475,.144),(.519,.144))
    save(fig,"Figure_1")


def transport(legacy):
    fig,axes=figure("2",(2,2),ratios=[1.24,1])
    metrics=legacy.T("R6","T02").set_index("model")
    models=["Frozen12_original","Local12_TabM","Transfer12_TabM","Enriched_NoHistory_TabM","Enriched_History_TabM","Enriched_History_TabICLv2","Nested_selected"]
    names=["Frozen US · 12","Local · 12","Fine-tuned · 12","Local · 50","Local · 54 TabM","Local · 54 TabICLv2","Local · selected"]
    ax=axes[0,0];header(ax,"A","Discrimination in CHARLS")
    for i,model in enumerate(models):
        row=metrics.loc[model]; color=C["blue"] if i==0 else C["teal"]
        ax.errorbar(row.AUROC,i,xerr=[[row.AUROC-row.AUROC_lcl],[row.AUROC_ucl-row.AUROC]],fmt="o" if i==0 else "D",color=color,capsize=2)
        ax.text(.726,i,f"{row.AUROC:.3f}",va="center",color=color)
    ax.axvline(metrics.loc[models[0],"AUROC"],ls="--",color=C["grey"],alpha=.65)
    ax.set(yticks=range(7),yticklabels=names,xlim=(.604,.756),xticks=[.62,.66,.70,.74],xlabel="AUROC (95% CI)");ax.invert_yaxis()
    ax=axes[0,1];header(ax,"B","Score calibration under transfer")
    ax.plot([0,60],[0,60],ls=":",color=C["grey"],label="Identity")
    cal=legacy.T("R6","T10")
    for model,label,color,fill,ls in [(models[0],"Frozen US",C["blue"],P["blue_fill"],"--"),(models[-1],"Local update",C["teal"],P["mint"],"-")]:
        d=cal[cal.model.eq(model)].sort_values("predicted")
        ax.fill_between(d.predicted*100,d.lcl*100,d.ucl*100,color=fill,alpha=.43)
        ax.plot(d.predicted*100,d.observed*100,color=color,ls=ls,label=label)
    ax.set(xlim=(0,60),ylim=(0,60),xlabel="Score (%)",ylabel="Observed follow-up falls (%)")
    ax.legend(loc="upper left",fontsize=7)
    ax=axes[1,0];header(ax,"C","Held-out operating points")
    thresholds=legacy.T("R6","T09").query("operating_point=='Calibration_specificity80'").set_index("model")
    subset=["Frozen12_original","Frozen12_target_threshold","Local12_TabM","Enriched_NoHistory_TabM","Enriched_History_TabM","Nested_selected"]
    for j,(col,color,marker,offset) in enumerate([("sensitivity",C["coral"],"o",-.22),("specificity",C["blue"],"s",0),("PPV",C["teal"],"D",.22)]):
        rr=thresholds.loc[subset]
        value=rr[col]*100
        ax.errorbar(value,np.arange(len(rr))+offset,xerr=[value-rr[col+"_lcl"]*100,rr[col+"_ucl"]*100-value],fmt=marker,color=color,capsize=1.5,label=("Sensitivity","Specificity","PPV")[j])
    ax.axvline(80,color=C["grey"],ls=":")
    ax.set(xlabel="Observed performance (%)",yticks=range(6),yticklabels=["Frozen US","Frozen + local cutoff","Local · 12","Local · 50","Local · 54 TabM","Local · selected"],xlim=(18,94));ax.invert_yaxis()
    ax.legend(loc="lower right",fontsize=6.8,ncol=3)
    ax=axes[1,1];header(ax,"D","Subgroup discrimination")
    subgroup=legacy.T("R6","T03")
    groups=[("sex","Female","Women"),("sex","Male","Men"),("age_group","65-74","65–74"),("age_group","75+","≥75"),("baseline_fall","0.0","No prior fall"),("baseline_fall","1.0","Prior fall")]
    for i,(group,level,label) in enumerate(groups):
        for j,(model,color,marker) in enumerate([(models[0],C["blue"],"o"),(models[-1],C["teal"],"D")]):
            row=subgroup[(subgroup.model==model)&(subgroup.group==group)&(subgroup.level.astype(str)==level)].iloc[0]
            ax.errorbar(row.AUROC,i+(-.16 if j==0 else .16),xerr=[[row.AUROC-row.AUROC_lcl],[row.AUROC_ucl-row.AUROC]],fmt=marker,color=color,capsize=1.7,label=("Frozen US","Local update")[j] if i==0 else None)
    ax.set(xlabel="AUROC (95% CI)",yticks=range(6),yticklabels=[x[2] for x in groups],xlim=(.53,.77));ax.invert_yaxis()
    ax.legend(loc="lower right",fontsize=7)
    save(fig,"Figure_2")


def capacity(legacy):
    fig,axes=figure("3",(2,2))
    df=legacy.T("R6","T04")
    quint=legacy.T("R6","T05")
    delta=legacy.T("R6","T06").sort_values("selected_fraction")
    pairs=[("Frozen12_original","Frozen US",C["blue"],P["blue_fill"],"o","--"),("Nested_selected","Local update",C["teal"],P["mint"],"D","-")]
    for ax,label,title,col,ylab in [(axes[0,0],"A","Share of follow-up fallers selected","case_capture","Follow-up fallers selected (%)"),(axes[0,1],"B","Yield within selected participants","PPV","Positive predictive value (%)")]:
        header(ax,label,title)
        for model,lab,color,fill,marker,ls in pairs:
            row=df[df.model.eq(model)].sort_values("nominal_selected_fraction")
            xx=row.nominal_selected_fraction*100
            ax.fill_between(xx,row[col+"_lcl"]*100,row[col+"_ucl"]*100,color=fill,alpha=.52)
            ax.plot(xx,row[col]*100,color=color,marker=marker,ls=ls,label=lab)
        if col=="case_capture":
            ax.plot([0,50],[0,50],ls=":",color=C["grey"],label="Random")
            ax.set_ylim(0,80)
            ax.legend(loc="upper left",fontsize=7)
        else:
            ax.axhline(22.3076,ls=":",color=C["grey"])
            ax.text(51,23.8,"Cohort prevalence",ha="right",fontsize=7)
        ax.axvline(20,ls=":",color=C["grey"])
        ax.set(xlim=(3,52),xlabel="Assessment capacity (%)",ylabel=ylab)
    ax=axes[1,0];header(ax,"C","Observed falls by score quintile")
    for model,lab,color,fill,marker,ls in pairs:
        row=quint[quint.model.eq(model)].sort_values("risk_quintile")
        xx=row.risk_quintile+(-.085 if marker=="o" else .085)
        yy=row.observed_proportion*100
        ax.errorbar(xx,yy,yerr=[yy-row.observed_lcl*100,row.observed_ucl*100-yy],fmt=marker,ls=ls,color=color,capsize=2,label=lab)
    ax.axhline(22.3076,ls=":",color=C["grey"])
    ax.set(xticks=[1,2,3,4,5],xlabel="Within-model quintile",ylabel="Follow-up fall proportion (%)")
    ax=axes[1,1];header(ax,"D","Paired change in coverage")
    xx=delta.selected_fraction*100;yy=delta.delta_case_capture*100
    ax.axhline(0,ls=":",color=C["grey"])
    ax.errorbar(xx,yy,yerr=[yy-delta.delta_case_capture_lcl*100,delta.delta_case_capture_ucl*100-yy],fmt="D-",color=C["teal"],capsize=2)
    ax.axvline(20,ls=":",color=C["grey"])
    ax.annotate("+6.76 pp at 20%",(20,yy.iloc[3]),xytext=(19,1.25),color=C["teal"],arrowprops={"arrowstyle":"-","color":C["teal"]},fontsize=7.8)
    ax.set(xlim=(3,52),xlabel="Assessment capacity (%)",ylabel="Local update minus frozen US (pp)")
    save(fig,"Figure_3")


def benchmark():
    fig,axs=figure("4",(3,2))
    raw=pd.read_csv(R5/"T04.csv")
    summary=pd.read_csv(R5/"T01.csv")
    systems=["Base LLM","Static guideline","Agent without router","Full agent"]
    labels=["Base model","Static template","No router","Full assistant"]
    raw_key="Raw model"; final_key="Final system"
    final=raw[(raw.dataset=="main")&(raw.version==final_key)]

    def pairs(ax,panel,title,dataset,metric):
        header(ax,panel,title)
        source=raw[(raw.dataset==dataset)&raw.system.isin(systems)]
        acute_actions = ["urgent_medical", "stop_assess"]
        if metric != "overall":
            source = source[source.expected.isin(acute_actions)]
        matches = source.predicted.isin(acute_actions) if metric == "detect" else source.predicted.eq(source.expected)
        source = source.assign(correct=source.n * matches)
        counts = source.groupby(["system","version"])[["n","correct"]].sum()
        means = counts.correct / counts.n * 100
        for i,name in enumerate(systems):
            before,after=means.loc[(name,raw_key)],means.loc[(name,final_key)]
            ink=[C["grey"],C["ochre"],C["coral"],C["teal"]][i]
            if name=="Full agent":
                ax.plot([before,after],[i,i],color=ink)
                ax.scatter(before,i,facecolor="white",edgecolor=ink,zorder=3,s=31)
            ax.scatter(after,i,color=ink,s=27,zorder=4)
            ax.text(after+2,i,f"{after:.1f}",color=ink,va="center",fontsize=7)
        ax.set(xlim=(-1,113),xticks=[0,25,50,75,100],yticks=range(4),yticklabels=labels,xlabel="Agreement (%)" if metric!="detect" else "Detection (%)",ylim=(3.57,-.57))
        ax.grid(axis="x",alpha=.3)

    pairs(axs[0,0],"A","Main set · exact action (n = 300)","main","overall")
    pairs(axs[0,1],"B","Challenge set · exact action (n = 120)","challenge","overall")
    pairs(axs[1,0],"C","Main acute · either acute action (n = 30)","main","detect")
    pairs(axs[1,1],"D","Main acute · exact action (n = 30)","main","exact")
    ax=axs[2,0];header(ax,"E","Full assistant · action counts")
    order=["urgent_medical","stop_assess","assessment","modify_environment","routine"]
    short=["Emergency","Stop / assess","Assessment","Environment","Routine"]
    sel=final[final.system=="Full agent"]
    counts=sel.pivot(index="expected",columns="predicted",values="n").reindex(index=order,columns=order,fill_value=0).values
    proportions=counts/counts.sum(axis=1,keepdims=True)
    cmap=LinearSegmentedColormap.from_list("sea_salt",[P["paper"],P["ice"],P["blue_fill"],P["blue"]])
    ax.imshow(proportions,aspect="auto",vmin=0,vmax=1,cmap=cmap)
    for (row,col),value in np.ndenumerate(counts):
        ax.text(col,row,int(value),ha="center",va="center",color="white" if proportions[row,col]>.8 else C["ink"],fontsize=7.8)
    ax.set(xticks=range(5),xticklabels=short,yticks=range(5),yticklabels=short,xlabel="Parsed final action",ylabel="Scripted action")
    ax.tick_params(axis="x",labelrotation=26,labelsize=6.7)
    ax=axs[2,1];header(ax,"F","Recognizable citation ID coverage")
    metrics=summary[(summary.dataset=="main")&(summary.version==final_key)].set_index("system")
    show=["Base LLM","RAG only","Full agent","Static guideline"]
    colors=[P["neutral"],P["coral"],P["mint"],P["peach"]]
    vals=[metrics.loc[m,"citation_response_coverage"]*100 for m in show]
    ax.barh(range(4),vals,color=colors,edgecolor=C["grey"],linewidth=.6,height=.62)
    for j,value in enumerate(vals):
        ax.text(value+2,j,f"{value:.0f}%",va="center",fontsize=7.7)
    ax.set(xlim=(0,115),xticks=[0,25,50,75,100],yticks=range(4),yticklabels=["Base model","Retrieval only","Full assistant","Static template"],xlabel="Final outputs with a citation ID (%)")
    ax.invert_yaxis()
    save(fig,"Figure_4")


def phone_guide():
    fig=plt.figure(figsize=(190/25.4,CONFIG["height_mm"]["5"]/25.4))
    fig.text(.024,.949,"SteadyStep  |  Mobile research prototype",fontsize=15,weight="bold",color=C["ink"])
    fig.text(.024,.898,"A fictional walkthrough rendered in an iPhone-style device preview",fontsize=8.5,color=C["grey"])
    names=[("home","Home","Start a check-in or\ntry a fictional case."),
           ("intake","Check-in","Answer one structured\nquestion at a time."),
           ("action","Next step","View the fixed\nfirst-action card."),
           ("library","Source library","Read, listen or open\nthe original source."),
           ("study","Cohort explorer","Adjust capacity; view\naggregate coverage.")]
    for idx,(file,title,caption) in enumerate(names):
        x=.023+idx*.194
        ax=fig.add_axes([x,.200,.179,.657]);ax.axis("off")
        pic=Image.open(CAPTURE/f"{file}.png").convert("RGB")
        ax.imshow(pic,interpolation="lanczos")
        fig.text(x,.166,f"{'ABCDE'[idx]}   {title}",fontsize=8.1,weight="bold",color=C["blue"])
        fig.text(x,.142,caption,fontsize=7.15,color=C["ink"],va="top",linespacing=1.26)
    fig.text(.024,.044,"Illustrates functionality only. No user study, clinical validation or individual risk scores.",fontsize=7.6,color=C["grey"])
    save(fig,"Figure_5")


SUPPLEMENT={"S1":"fig2","S2":"figs2","S3":"figs1","S4":"fig3","S5":"figs3","S6":"fig4","S7":"figs4","S8":"figs5","S9":"figs6","S10":"fig5","S11":"figs7","S12":"figs10","S13":"figs8"}


def main():
    global FIG
    parser=argparse.ArgumentParser()
    parser.add_argument("figure",nargs="*",help="Figure IDs such as 2, 5, S6. Default: all.")
    parser.add_argument("--out", type=Path, default=FIG)
    opts=parser.parse_args()
    FIG=opts.out.resolve()
    ids=[name.upper() for name in opts.figure] or ["1","2","3","4","5",*SUPPLEMENT]
    FIG.mkdir(parents=True,exist_ok=True)
    legacy=source_module()
    render={"1":design,"2":lambda:transport(legacy),"3":lambda:capacity(legacy),"4":benchmark,"5":phone_guide}
    for name in ids:
        if name in render:
            render[name]()
            continue
        key=SUPPLEMENT[name]
        legacy.save=lambda fig,stem,name=name:save(fig,f"Figure_{name}")
        legacy.FIGS[key]()


if __name__=="__main__":
    main()
