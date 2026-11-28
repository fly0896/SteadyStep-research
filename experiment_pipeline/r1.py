import numpy as np
import pandas as pd
from common import frame,save_table,progress,json_write,OUT
from survey import Design,matrix,fit
from prepare import ACTIVITY

def main():
    d=frame('brfss_full_design');des=Design(d);elder=d.age65.to_numpy()
    rows=[]
    for group in ['ALL','0','1','2+']:
        dom=elder if group=='ALL' else elder&d.burden.eq(group).to_numpy()
        for var in ['fall','injury_fall','exercise','walk_difficulty','strength_ge2','minutes_week']:
            m,se,n=des.mean(d[var],dom)
            rows.append({'burden':group,'variable':var,'estimate':m,'se':se,'lcl':m-1.96*se,'ucl':m+1.96*se,'n':n})
        for var in ['age_group','sex','activity','bmi_group']:
            for lev in sorted(d.loc[elder,var].dropna().unique()):
                m,se,n=des.mean(d[var].eq(lev).astype(float),dom&d[var].notna().to_numpy())
                rows.append({'burden':group,'variable':f'{var}: {lev}','estimate':m,'se':se,'lcl':max(0,m-1.96*se),'ucl':min(1,m+1.96*se),'n':n})
    save_table(pd.DataFrame(rows),'Table1_weighted_characteristics')
    flows=d.loc[elder].dropna(subset=['burden','walk_difficulty','activity']).groupby(['burden','walk_difficulty','activity']).agg(weighted_population=('weight','sum'),n=('row_id','size')).reset_index()
    save_table(flows,'Fig1_alluvial_data')
    rows=[]
    for state in sorted(d.loc[elder,'state_fips'].unique()):
        dom=elder&d.state_fips.eq(state).to_numpy()
        for var,y,valid in [('strength_ge2',d.strength_ge2,d.strength_ge2.notna()),('multimorbidity',d.count_expanded10.ge(2).astype(float),d.count_expanded10.notna())]:
            m,se,n=des.mean(y,dom&valid.to_numpy())
            rows.append({'state_fips':state,'variable':var,'estimate':m,'se':se,'n':n})
    save_table(pd.DataFrame(rows),'FigS1_state_estimates')
    rows=[]
    activities=['No exercise']+list(ACTIVITY.values())
    for outcome in ['fall','injury_fall']:
        for a in activities:
            m,se,n=des.mean(d[outcome],elder&d.activity.eq(a).to_numpy())
            rows.append({'outcome':outcome,'activity':a,'prevalence':m,'se':se,'lcl':max(0,m-1.96*se),'ucl':min(1,m+1.96*se),'n':n})
    save_table(pd.DataFrame(rows),'activity_fall_prevalence')
    models=[]
    for outcome in ['fall','injury_fall']:
        for model in [1,2,3]:
            cats={'activity':activities,'age_group':['65–69','70–74','75–79','80+'],'sex':['Male','Female']}
            cont=[]
            if model>=2:
                cats.update(burden=['0','1','2+'],bmi_group=['Normal','Underweight','Overweight','Obesity'])
                cont+=['education','income']
            if model>=3:
                cont+=['walk_difficulty','poor_health','smoking','alcohol']
            x,names,valid=matrix(d,cont,cats)
            for family,effect in [('binomial','OR'),('poisson','PR')]:
                progress('R1_survey_models',len(models),12,f'{outcome}, Model {model}, {effect}')
                tab,*_=fit(des,x,d[outcome],elder&valid,family,names)
                tab['outcome']=outcome;tab['model']=model;tab['measure']=effect
                models.append(tab)
    save_table(pd.concat(models,ignore_index=True),'Table2_fall_PR_OR')
    json_write(OUT/'audit/R1_methods.json',{'variance':'Stratified PSU Taylor linearization, WR, full BRFSS sample retained for age65 domains','lonely_strata':des.lonely,'model1':'Activity + age + sex','model2':'Model1 + complete expanded10 burden + BMI + education + income','model3':'Model2 + DIFFWALK + self-rated health + smoking + alcohol','PR':'Modified Poisson with survey sandwich covariance','causal_interpretation':False,'strength':'Frequency >=2 times/week; BRFSS records frequency, not distinct days'})

if __name__=='__main__':main()
