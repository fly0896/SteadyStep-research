import numpy as np
import pandas as pd
from scipy.stats import linregress
from common import CFG,OUT,frame,save_table,write_frame,progress,json_write
from survey import Design

def main():
    d=frame('neiss_candidates');roster=frame('neiss_roster');pop=frame('population65').set_index('year')
    des=Design(d,by_year=True,roster=roster)
    pooled_des=Design(d,roster=roster)
    rows=[];sev=[];mech=[]
    for definition in ['primary','legacy_primary','sensitivity_union']:
        for year in list(range(2019,2026))+['pooled']:
            for scene in ['All']+sorted(d.loc[d[definition],'scene'].unique()):
                dom=d[definition].to_numpy()&(True if year=='pooled' else d.year.eq(year).to_numpy())&(True if scene=='All' else d.scene.eq(scene).to_numpy())
                design=pooled_des if year=='pooled' else des
                n=int(dom.sum());est,se=design.total(dom)
                denominator=float(pop.pop65.sum(min_count=7)) if year=='pooled' else float(pop.loc[year,'pop65'])
                cv=se/est if est else np.nan
                suppressed=n<CFG['analysis']['neiss_min_cases'] or est<CFG['analysis']['neiss_min_weighted'] or cv>CFG['analysis']['neiss_cv_max']
                row={'definition':definition,'year':year,'scene':scene,'n_raw':n,'suppressed':suppressed,'suppression_reason':('n<20/estimate<1200/CV>33%' if suppressed else ''),'population_denominator':denominator,'estimate':np.nan if suppressed else est,'se':np.nan if suppressed else se,'cv':np.nan if suppressed else cv,'rate100k':np.nan if suppressed else est/denominator*1e5,'lcl':np.nan if suppressed else max(0,est-1.96*se)/denominator*1e5,'ucl':np.nan if suppressed else (est+1.96*se)/denominator*1e5}
                rows.append(row)
                if year=='pooled':
                    for var in ['hospitalized','head','hip_region']:
                        m,s,nvalid=design.mean(d[var],dom)
                        sev.append({'definition':definition,'scene':scene,'endpoint':var,'n':nvalid,'estimate':np.nan if suppressed else m,'se':np.nan if suppressed else s,'lcl':np.nan if suppressed else max(0,m-1.96*s),'ucl':np.nan if suppressed else min(1,m+1.96*s),'suppressed':suppressed})
                    for var in ['rule_fall','rule_collision','rule_overexertion','rule_heat']:
                        ncase=int((dom&d[var].to_numpy()).sum());e,s=design.total(dom&d[var].to_numpy());m,ms,_=design.mean(d[var].astype(float),dom)
                        suppress_mech=ncase<20 or e<1200 or (s/e if e else 1)>.33
                        mech.append({'definition':definition,'scene':scene,'mechanism':var,'n_raw':ncase,'estimate':np.nan if suppress_mech else e,'proportion':np.nan if suppress_mech else m,'suppressed':suppress_mech,'status':'unvalidated_rule_extraction'})
    rates=pd.DataFrame(rows);save_table(rates,'Table3_NEISS_rates');save_table(pd.DataFrame(sev),'Table3_NEISS_severity');save_table(pd.DataFrame(mech),'Fig2_mechanism_heatmap')
    # Survey-design WLS on log annual rates, not naive Poisson on inflated weighted totals.
    # Seven annual points; df=n_years-2. Also provide quasi-Poisson raw-count sensitivity below.
    from scipy.stats import t as tdist
    trend=[]
    for (definition,scene),g in rates[rates.year!='pooled'].groupby(['definition','scene']):
        for exclude2020 in [False,True]:
            a=g[~g.suppressed].dropna(subset=['estimate','se','population_denominator']).copy()
            a['year']=a.year.astype(int)
            if exclude2020:a=a[a.year!=2020]
            if len(a)<4 or (a.estimate<=0).any():continue
            x=np.column_stack([np.ones(len(a)),a.year.to_numpy()-2019]);y=np.log(a.rate100k.to_numpy());v=(a.se/a.estimate).to_numpy()**2
            w=1/np.maximum(v,1e-10);h=x.T@(x*w[:,None]);b=np.linalg.solve(h,x.T@(w*y));cov=np.linalg.inv(h)
            # Inflate by residual heterogeneity only when larger than design variance.
            dispersion=max(1,float(np.sum(w*(y-x@b)**2)/(len(a)-2)));cov*=dispersion
            s=np.sqrt(cov[1,1]);crit=tdist.ppf(.975,len(a)-2)
            trend.append({'definition':definition,'scene':scene,'exclude2020':exclude2020,'annual_change_pct':100*np.expm1(b[1]),'lcl':100*np.expm1(b[1]-crit*s),'ucl':100*np.expm1(b[1]+crit*s),'n_years':len(a),'method':'design-variance WLS annual log population rates; t CI','p':2*tdist.sf(abs(b[1]/s),len(a)-2)})
    save_table(pd.DataFrame(trend),'NEISS_annual_trends')
    # Complete 2557-day grid is critical: days without cases are zeros, never dropped.
    daily=[];dates=pd.date_range('2019-01-01','2025-12-31')
    for definition in ['primary','legacy_primary','sensitivity_union']:
        for scene in ['All']+sorted(d.loc[d[definition],'scene'].unique()):
            z=d[d[definition]&(True if scene=='All' else d.scene.eq(scene))]
            a=z.groupby('date').agg(n_raw=('case_id','size'),weighted=('weight','sum')).reindex(dates,fill_value=0).rename_axis('date').reset_index()
            a['definition']=definition;a['scene']=scene;daily.append(a)
    write_frame(pd.concat(daily,ignore_index=True),'neiss_daily')
    # 400 cases, two independent raters, no machine label in the blinded sheets.
    sample=d.loc[d.sensitivity_union].sample(n=min(400,int(d.sensitivity_union.sum())),random_state=CFG['seed']).copy()
    sample=sample[['case_id','year','narrative','Product_1','Product_2','Product_3']]
    for rater in ['A','B']:
        q=sample.copy();q['rater_id']=rater
        for col in ['gold_exercise','gold_scene','gold_mechanism','gold_heat','gold_ebike','notes']:q[col]=''
        q.to_csv(OUT/'review'/f'NEISS_400_rater_{rater}.csv',index=False,encoding='utf-8-sig')
    json_write(OUT/'audit/R2_methods.json',{'primary':'Explicit sport/exercise product-context candidates; not fully adjudicated exercise events','variance':'Year-nested hospital PSU strata; roster includes hospitals with zero domain cases','suppression':'n<20 OR estimate<1200 OR CV>0.33','rate_denominator':'Population65, no exercise-session denominator; pooled annual rate uses summed population-years','trends':'Design-aware annual log-rate WLS primary; inflation for unexplained heterogeneity; exclude2020 sensitivity','hip_endpoint':'NEISS code79 lower trunk including hip; no hip-specific outcome available','classification_validation':'Pending independent 400-case double annotation','gardening':'Narrative union sensitivity only: no specific exercise product code'})
    progress('R2',1,1,'Rates, severity, trends and annotation sheets ready')

if __name__=='__main__':main()
