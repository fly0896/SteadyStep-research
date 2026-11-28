"""Auditable harmonization. CHARLS outcomes are never predictor inputs."""
import json,re
import pandas as pd
import numpy as np
import pyreadstat
from common import ROOT,OUT,BASE,CFG,now,sha,write_json,progress,table,binary,difficulty

def read(year,name):
    d,_=pyreadstat.read_dta(str(ROOT/'2018-2020charls'/f'{year}charls'/f'{name}.dta'),apply_value_formats=False)
    if 'ID' in d:
        assert d.ID.notna().all() and not d.ID.duplicated().any(),(year,name,'nonuniqueID')
        d['ID']=d.ID.astype(str)
    return d
def valid(s,a,b):return pd.to_numeric(s,errors='coerce').where(lambda x:x.between(a,b))
def month_index(s):
    z=s.astype(str).str.extract(r'(\d{4}).*?(\d{1,2})')
    y=valid(z[0],1900,2030);m=valid(z[1],1,12)
    return y*12+m-1

def main():
    freeze=OUT/'audit/frozen_analysis_plan.json'
    if not freeze.exists():
        write_json(freeze,{'frozen_at':now(),'configuration':CFG,'config_sha256':sha(BASE/'config.json'),
                   'outcome_performance_seen':False,'original28_model_validation':False,
                   'mapping_basis':'Received questionnaires2018 pp70-74,81,95-97;2020 question DA022; source BRFSS transformations',
                   'privacy':'Raw IDs and individual predictions confined to folders marked private; shareable package excludes them.'})
    else:assert json.loads(freeze.read_text(encoding='utf-8'))['config_sha256']==sha(BASE/'config.json'),'Frozen config changed'
    b=read(2018,'Demographic_Background');h=read(2018,'Health_Status_and_Functioning')
    s=read(2018,'Sample_Infor');w=read(2018,'Weights')
    demo20=read(2020,'Demographic_Background');health20=read(2020,'Health_Status_and_Functioning');sample20=read(2020,'Sample_Infor')
    # Preserve source row order and put all transformations in a new derived frame.
    d=b[['ID','householdID','communityID']].copy()
    for col in ['iyear','imonth','died','crosssection']:d[col]=d.ID.map(s.set_index('ID')[col])
    d['weight']=d.ID.map(w.set_index('ID').INDV_weight_ad2)
    by=valid(b.ba002_1,1900,2018).fillna(valid(b.ba004_w3_1,1900,2018))
    bm=valid(b.ba002_2,1,12).where(valid(b.ba002_1,1900,2018).notna()).fillna(valid(b.ba004_w3_2,1,12))
    yr=valid(d.iyear,2018,2018);mo=valid(d.imonth,1,12)
    d['age_actual']=yr-by-((mo<bm)&bm.notna()).astype(float)
    d.loc[~d.age_actual.between(0,110),'age_actual']=np.nan
    d['age']=d.age_actual.clip(upper=80);d['sex']=b.ba000_w2_3.map({1:'Male',2:'Female'})
    d['baseline_month']=yr*12+mo-1;d['prior_month']=month_index(b.ziwtime)
    d['prior_window_months']=d.baseline_month-d.prior_month
    h=h.set_index('ID').reindex(d.ID).reset_index()
    repair=[]
    names={1:'htn',3:'diabetes',4:'cancer_non_skin',5:'copd',7:'heart',8:'stroke',13:'arthritis'}
    for i,name in names.items():
        direct=binary(h[f'da007_{i}_']);old=pd.to_numeric(h[f'zdisease_{i}_'],errors='coerce').eq(1)
        denial=pd.to_numeric(h.get(f'da010_w2_2_{i}_',pd.Series(np.nan,index=h.index)),errors='coerce').eq(99)
        # A documented correction of prior diagnosis takes precedence over carry-forward.
        carried=direct.isna()&old&~denial
        value=direct.mask(carried,1.).mask(direct.isna()&denial,0.)
        d['dx_'+name]=value.astype(float)
        repair.append({'field':'dx_'+name,'direct_missing':int(direct.isna().sum()),'restored_prior_yes':int(carried.sum()),'prior_denials':int(denial.sum()),'remaining_missing':int(value.isna().sum())})
    walk=difficulty(h.db003)
    skipwalk=walk.isna()&(h.db001.eq(1)|h.db002.eq(1))
    d['walk_difficulty']=walk.mask(skipwalk,0.)
    dress=difficulty(h.db010)
    skipdress=dress.isna()&h[['db001','db004','db005','db006','db007','db008','db009']].eq(1).all(axis=1)
    d['adl_proxy']=dress.mask(skipdress,0.)
    d['poor_health']=h.da002.map({1:0.,2:0.,3:1.,4:1.,5:1.})
    repair += [{'field':'walk_difficulty','restored_structural_no':int(skipwalk.sum()),'remaining_missing':int(d.walk_difficulty.isna().sum())},
               {'field':'adl_proxy','restored_structural_no':int(skipdress.sum()),'remaining_missing':int(d.adl_proxy.isna().sum())}]
    d['baseline_fall']=binary(h.da023_w4)  # DA023 is lifetime in NEWIW and not silently pooled.
    d['baseline_fall_lifetime_new']=binary(h.da023)
    d['has_health18']=d.ID.isin(read(2018,'Health_Status_and_Functioning').ID)
    d['has_health20']=d.ID.isin(health20.ID)
    z20=demo20.set_index('ID');hh20=health20.set_index('ID');ss20=sample20.set_index('ID')
    d['followup_month']=d.ID.map(ss20.iyear).pipe(pd.to_numeric,errors='coerce')*12+d.ID.map(ss20.imonth).pipe(pd.to_numeric,errors='coerce')-1
    d['followup_months']=d.followup_month-d.baseline_month
    d['last_visit20_month']=d.ID.map(month_index(demo20.ziwtime).set_axis(demo20.ID))
    d['window_matches_baseline']=d.last_visit20_month.eq(d.baseline_month)
    d['last_visit_baseline_delta_months']=d.last_visit20_month-d.baseline_month
    d['died20']=d.ID.map(ss20.died)
    d['followup_fall']=binary(d.ID.map(hh20.da022))
    d['followup_fall_new_lifetime']=binary(d.ID.map(hh20.da023))
    d['medical_fall_count']=valid(d.ID.map(hh20.da024),0,99)
    d['medical_fall']=np.select([d.followup_fall.eq(0),d.followup_fall.eq(1)&d.medical_fall_count.ge(1),d.followup_fall.eq(1)&d.medical_fall_count.eq(0)],[0.,1.,0.],default=np.nan)
    d['age_group']=pd.cut(d.age_actual,[64,74,110],labels=['65-74','75+']).astype('string')
    # Residential-address codes are retained for audit, not guessed as urban/rural.
    d['residence_original_code']=b.bb001_w3_2
    # Sequential mutually exclusive flow exclusions.
    flow=[{'step':'2018 demographic records','n':len(d),'excluded_from_previous':0}];mask=pd.Series(True,index=d.index)
    criteria=[('Age65+ with valid baseline age',d.age_actual.ge(65)),('2018 health questionnaire present',d.has_health18),
              ('Alive representative baseline sample',d.died.eq(0)&d.crosssection.eq(1)),('Positive baseline individual weight',d.weight.gt(0))]
    for label,criterion in criteria:
        before=int(mask.sum());mask&=criterion.fillna(False);flow.append({'step':label,'n':int(mask.sum()),'excluded_from_previous':before-int(mask.sum())})
    d['baseline_eligible']=mask
    for label,criterion in [('Alive at2020 with health response',d.has_health20&d.died20.eq(0)),
                            ('DA022 follow-up fall observed',d.followup_fall.notna()),
                            ('Recall start equals2018 baseline month',d.window_matches_baseline),
                            ('18-30month interview interval',d.followup_months.between(18,30))]:
        before=int(mask.sum());mask&=criterion.fillna(False);flow.append({'step':label,'n':int(mask.sum()),'excluded_from_previous':before-int(mask.sum())})
    d['primary_eligible']=mask
    d['broader_eligible']=d.baseline_eligible&d.has_health20&d.died20.eq(0)&d.followup_fall.notna()&d.last_visit_baseline_delta_months.abs().le(1)&d.followup_months.between(18,30)
    d['retrospective_eligible']=d.baseline_eligible&d.baseline_fall.notna()&d.prior_window_months.between(1,120)
    assert d.ID.is_unique and d.primary_eligible.sum()>0
    d.to_parquet(OUT/'processed_private/charls_baseline_followup.parquet',index=False)
    source=pd.read_parquet(ROOT/'experiment_pipeline/outputs/data_expansion_v4/processed/brfss45_extended.parquet')
    source=source[source.age65&source.any_fall.notna()].copy().reset_index(drop=True)
    source['dx_cancer_non_skin']=binary(source.CHCOCNC1)
    source['y']=source.any_fall.astype(float)
    source.to_parquet(OUT/'processed_private/source_brfss_common12.parquet',index=False)
    table(pd.DataFrame(flow),'T01_cohort_flow');table(pd.DataFrame(repair),'T02_skip_logic_repairs')
    mapping=[('age','_AGE80 (topcoded80)','2018 birth year/month and interview year/month; topcoded80','topcoding preserved'),
             ('sex','SEXVAR','BA000_W2_3','binary source codes'),
             ('dx_htn','BPHIGH6','DA007_1 + ZDISEASE_1; correction99 honored','doctor diagnosis; recall and access differ'),
             ('dx_diabetes','DIABETE4','DA007_3 + ZDISEASE_3','CHARLS additionally includes high glucose/prediabetes; broader'),
             ('dx_heart','CVDINFR4 or CVDCRHD4','DA007_7 + ZDISEASE_7','CHARLS additionally includes heart failure/other heart problems; broader'),
             ('dx_stroke','CVDSTRK3','DA007_8 + ZDISEASE_8','doctor diagnosis'),
             ('dx_copd','CHCCOPD3','DA007_5 + ZDISEASE_5','CHARLS chronic lung disease approximates source COPD/bronchitis/emphysema'),
             ('dx_arthritis','HAVARTH4','DA007_13 + ZDISEASE_13','arthritis/rheumatism broad construct'),
             ('dx_cancer_non_skin','CHCOCNC1 only; skin cancer removed','DA007_4 + ZDISEASE_4','new harmonized version; not original cancer predictor'),
             ('walk_difficulty','DIFFWALK serious walking/climbing difficulty','DB003>=2; structuralno from DB001=1 or DB002=1','distance and severity differ; approximate'),
             ('adl_proxy','DIFFDRES serious dressing/bathing difficulty','DB010>=2; structuralno when all seven asked mobility tasks=1','dressing-only vs dressing/bathing; severity differs'),
             ('poor_health','GENHLTH4/5 (fair/poor)','DA0023/4/5 (fair/poor/verypoor)','dichotomized labels; country response styles can differ')]
    table(pd.DataFrame(mapping,columns=['field','BRFSS_definition','CHARLS_definition','comparability_notes']),'T03_predictor_mapping')
    excluded=['bmi','frequency_week','minutes_week','strength_frequency','count_shared8','exercise','GENHLTH','dx_cancer','dx_depression','hearing_difficulty','vision_difficulty','cognitive_difficulty','alone_difficulty','physical_unhealthy_days','mental_unhealthy_days','education','income','marital_category']
    table(pd.DataFrame({'excluded_original_input':excluded,'reason':'Not retained in common12: absent, mismatched construct/time window, or replaced with explicitly harmonized field; no zero-filled whole columns'}),'T04_original28_unvalidated_inputs')
    rows=[]
    for name,q in [('BRFSS65_source',source),('CHARLS18_eligible',d[d.baseline_eligible]),('CHARLS18_to20_primary',d[d.primary_eligible])]:
        for c in CFG['numeric']+CFG['categorical']:
            rows.append({'cohort':name,'field':c,'n':len(q),'missing_n':int(q[c].isna().sum()),'missing_fraction':q[c].isna().mean()})
    table(pd.DataFrame(rows),'T05_predictor_missingness')
    audit={'created':now(),'n_source':len(source),'n_baseline':int(d.baseline_eligible.sum()),'n_primary':int(d.primary_eligible.sum()),
           'primary_events':int(d.loc[d.primary_eligible,'followup_fall'].sum()),'n_retrospective':int(d.retrospective_eligible.sum()),
           'baseline_sex_unknown':int(d.loc[d.baseline_eligible,'sex'].isna().sum()),
           'followup_months':d.loc[d.primary_eligible,'followup_months'].describe().to_dict(),
           'baseline_2020_status':d[d.baseline_eligible].groupby(['died20','has_health20'],dropna=False).size().astype(int).to_dict().__str__(),
           'source_input':str(ROOT/'experiment_pipeline/outputs/data_expansion_v4/processed/brfss45_extended.parquet'),
           'outcomes_not_predictors':True,'original28_direct_validation':False}
    write_json(OUT/'audit/preparation_summary.json',audit)
    progress('data_prepared',1,1,source_n=len(source),external_n=audit['n_primary'],external_events=audit['primary_events'])

if __name__=='__main__':main()
