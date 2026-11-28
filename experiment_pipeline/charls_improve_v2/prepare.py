"""Diagnose without changing the cohort; add only baseline2018 predictors."""
import json
import numpy as np
import pandas as pd
import pyreadstat
from sklearn.model_selection import StratifiedGroupKFold,GroupShuffleSplit
from common import BASE,ROOT,V1,OUT,CFG,now,write_json,sha,valid,table,progress

def raw(name,ids):
    d,meta=pyreadstat.read_dta(str(ROOT/'2018-2020charls/2018charls'/f'{name}.dta'),apply_value_formats=False)
    assert d.ID.is_unique
    return d.set_index('ID').reindex(ids).reset_index(),meta
def binary(s):return pd.to_numeric(s,errors='coerce').map({1:1.,2:0.})

def main():
    old=pd.read_parquet(V1/'predictions_private/charls_predictions.parquet');d=old[old.primary_eligible].copy().reset_index(drop=True)
    freeze=OUT/'audit/frozen_update_plan.json'
    if freeze.exists():assert json.loads(freeze.read_text(encoding='utf-8'))['config_sha256']==sha(BASE/'config.json')
    else:write_json(freeze,{'time':now(),'config':CFG,'config_sha256':sha(BASE/'config.json'),'prior_external_AUROC_seen':0.6339147600401281,'all6119_original_external_results_already_observed':True,'claim':'Exploratory updating; no new untouched external test','v1_prediction_sha256':sha(V1/'predictions_private/charls_predictions.parquet')})
    h,hm=raw('Health_Status_and_Functioning',d.ID);c,cm=raw('Cognition',d.ID);b,bm=raw('Demographic_Background',d.ID)
    spec12=json.loads((ROOT/'experiment_pipeline/charls_external_v1/config.json').read_text(encoding='utf-8'))
    # Keep the original harmonized12 inputs for local retraining and transfer controls.
    for col in ['da002','da033','da034','da039','da041_w4']:
        d['raw18_'+col]=valid(h[col],1,5)
    d['sleep_hours']=valid(h.da049,0,24)
    mobility=[f'db{i:03d}' for i in range(1,10)];adl=[f'db{i:03d}' for i in range(10,16)];iadl=['db016','db017','db018','db035','db020','db019']
    structural_all=h[['db001','db004','db005','db006','db007','db008','db009']].eq(1).all(axis=1)
    for col in mobility+adl+iadl:
        x=valid(h[col],1,4)
        if col=='db002':x=x.mask(x.isna()&h.db001.eq(1),1.)
        if col=='db003':x=x.mask(x.isna()&(h.db001.eq(1)|h.db002.eq(1)),1.)
        if col in adl:x=x.mask(x.isna()&structural_all,1.)
        d['severity18_'+col]=x-1
    for name,cols in [('mobility_count',mobility),('adl_count',adl),('iadl_count',iadl)]:
        x=d[['severity18_'+v for v in cols]]
        d[name]=x.gt(0).sum(1).where(x.notna().all(axis=1))
    for i in range(1,4):
        yes=binary(h[f'da051_{i}_']);days=valid(h[f'da052_{i}_'],0,7).mask(yes.eq(0),0.)
        d[f'activity18_{i}']=yes;d[f'activity_days18_{i}']=days
    depression=[]
    for i in range(9,19):
        col=f'dc{i:03d}';x=valid(c[col],1,4)
        depression.append((4-x) if i in [13,16] else (x-1))
    cesd=pd.concat(depression,axis=1);d['cesd10_2018']=cesd.sum(1).where(cesd.notna().all(axis=1))
    d['self_rated_memory18']=valid(c.dc004,1,5)
    orientation=pd.DataFrame({v:pd.to_numeric(c[v],errors='coerce').map({1:1.,5:0.}) for v in ['dc001_w4','dc002_w4','dc003_w4','dc005_w4','dc006_w4']})
    d['orientation5_2018']=orientation.sum(1).where(orientation.notna().all(axis=1))
    d['education18']=valid(b.bd001_w2_4,1,11);d['marital18']=valid(b.be001,1,6)
    d['prior_interval_fall']=d.baseline_fall
    d['prior_medical_fall_count']=valid(h.da024,0,99).mask(d.baseline_fall.eq(0),0.).where(d.baseline_fall.notna())
    d['prior_hip_fracture']=binary(h.da025_w4)
    d['y']=d.followup_fall.astype(float)
    numeric=['age_actual','raw18_da002','raw18_da033','raw18_da034','raw18_da039','raw18_da041_w4','sleep_hours','cesd10_2018','self_rated_memory18','orientation5_2018','mobility_count','adl_count','iadl_count']+['severity18_'+v for v in mobility+adl+iadl]+[f'activity_days18_{i}' for i in range(1,4)]
    categorical=['sex','dx_htn','dx_diabetes','dx_heart','dx_stroke','dx_copd','dx_arthritis','dx_cancer_non_skin','education18','marital18']+[f'activity18_{i}' for i in range(1,4)]
    spec={'common12':{'numeric':spec12['numeric'],'categorical':spec12['categorical']},
          'enriched_no_history':{'numeric':numeric,'categorical':categorical},
          'enriched_history':{'numeric':numeric+['prior_medical_fall_count','prior_window_months'],'categorical':categorical+['prior_interval_fall','prior_hip_fracture']}}
    write_json(OUT/'audit/feature_sets.json',spec)
    d.to_parquet(OUT/'processed_private/update_cohort.parquet',index=False)
    skf=StratifiedGroupKFold(n_splits=CFG['outer_folds'],shuffle=True,random_state=CFG['seed']);roles={};flow=[];membership=[]
    for fold,(train,test) in enumerate(skf.split(d,d.y,groups=d.communityID),1):
        fitval,cal=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=CFG['seed']+fold).split(train,groups=d.iloc[train].communityID))
        fitval=train[fitval];cal=train[cal]
        fit,val=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=CFG['seed']+100+fold).split(fitval,groups=d.iloc[fitval].communityID))
        rr={'fit':fitval[fit],'validation':fitval[val],'refit':fitval,'calibration':cal,'test':test};roles[str(fold)]={k:v.tolist() for k,v in rr.items()}
        sets=[set(d.iloc[rr[k]].communityID) for k in ['fit','validation','calibration','test']]
        assert all(not sets[i]&sets[j] for i in range(4) for j in range(i+1,4))
        for name,ix in rr.items():flow.append({'fold':fold,'role':name,'n':len(ix),'events':int(d.iloc[ix].y.sum()),'communities':d.iloc[ix].communityID.nunique()})
        membership += [{'ID':d.iloc[i].ID,'communityID':d.iloc[i].communityID,'outer_fold':fold} for i in test]
    write_json(OUT/'processed_private/fold_roles.json',roles);pd.DataFrame(membership).to_parquet(OUT/'processed_private/outer_membership.parquet',index=False);table(pd.DataFrame(flow),'U01_nested_split_audit')
    rows=[]
    for family,ss in spec.items():
        for col in ss['numeric']+ss['categorical']:rows.append({'family':family,'field':col,'observed':int(d[col].notna().sum()),'missing':int(d[col].isna().sum()),'missing_fraction':d[col].isna().mean(),'measurement_time':'2018 baseline only'})
    table(pd.DataFrame(rows),'U02_predictor_dictionary')
    # Input-unit and crosswalk diagnostics are kept separate from model updating.
    src=pd.read_parquet(V1/'processed_private/source_brfss_common12.parquet');shift=[]
    for col in spec12['numeric']+spec12['categorical']:
        if col=='sex':x=src[col].map({'Female':1.,'Male':0.});z=d[col].map({'Female':1.,'Male':0.})
        else:x=pd.to_numeric(src[col],errors='coerce');z=pd.to_numeric(d[col],errors='coerce')
        xx=x.dropna();ww=src.loc[x.notna(),'weight'].to_numpy();zz=z.dropna();mu=np.average(xx,weights=ww);var=np.average((xx-mu)**2,weights=ww)
        smd=(zz.mean()-mu)/np.sqrt((var+zz.var(ddof=0))/2)
        shift.append({'field':col,'BRFSS_weighted_mean':mu,'CHARLS_mean':zz.mean(),'standardized_difference':smd,'absolute_standardized_difference':abs(smd),'CHARLS_min':zz.min(),'CHARLS_max':zz.max(),'CHARLS_missing':int(z.isna().sum())})
    table(pd.DataFrame(shift),'D01_covariate_shift')
    quality=[{'item':'Same original evaluation cohort','result':str(len(d)),'interpretation':'No exclusion of women, difficult cases or low-performing subgroups'},
             {'item':'Numeric predictor units in original common12','result':'Age in years only; remaining variables categorical/binary','interpretation':'No BMI/centimeter/kg/minute conversion enters original12 model'},
             {'item':'Uncapped age above80','result':str(int(d.age_actual.gt(80).sum())),'interpretation':'Source topcoding removes age detail; rich native models retain actual baseline age'},
             {'item':'Original poor-health crosswalk','result':str(d.poor_health.mean()),'interpretation':'Fair/poor label equivalence does not establish cross-country measurement invariance'},
             {'item':'Missing outcome, deaths, and invalid timing','result':'Excluded under original prespecified cohort flow','interpretation':'Not reassigned as nonfallers; no change in current primary population'}]
    table(pd.DataFrame(quality),'D02_quality_and_units')
    # Predeclared mapping sensitivities use the exact same source models and subjects.
    walk_km=valid(h.db002,1,4).mask(h.db002.isna()&h.db001.eq(1),1.)
    stairs=valid(h.db005,1,4);bath=valid(h.db011,1,4).mask(h.db011.isna()&structural_all,1.)
    dress=valid(h.db010,1,4).mask(h.db010.isna()&structural_all,1.)
    def severe_union(a,b):return pd.Series(np.select([a.ge(3)|b.ge(3),a.between(1,2)&b.between(1,2)],[1.,0.],default=np.nan))
    mapping=d[['ID']+spec12['numeric']+spec12['categorical']].copy();mapping['poor_health_strict']=valid(h.da002,1,5).map({1:0.,2:0.,3:0.,4:1.,5:1.})
    mapping['walk_source_construct']=severe_union(walk_km,stairs);mapping['adl_source_construct']=severe_union(dress,bath)
    mapping.to_parquet(OUT/'processed_private/mapping_alternatives.parquet',index=False)
    # Independence/units audit of native scores.
    assert d.ID.is_unique and len(d)==6119 and int(d.y.sum())==1365
    assert d.cesd10_2018.dropna().between(0,30).all() and d.orientation5_2018.dropna().between(0,5).all()
    write_json(OUT/'audit/preparation.json',{'time':now(),'n':len(d),'events':int(d.y.sum()),'feature_counts':{k:len(v['numeric'])+len(v['categorical']) for k,v in spec.items()},'baseline_only':True,'v1_cohort_preserved':True,'no_performance_based_exclusions':True})
    progress('prepared_update_cohort',1,1,n=len(d),events=int(d.y.sum()))

if __name__=='__main__':main()
