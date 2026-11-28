"""Rebuild analysis-ready inputs from raw fields; preserve full BRFSS design for domains."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import pyreadstat
from common import DATA, OUT, CFG, write_frame, save_table, json_write, progress

ACTIVITY = {1:'Walking',2:'Running',3:'Gardening',4:'Cycling / stationary cycling',5:'Aerobics',6:'Calisthenics',7:'Elliptical',8:'Household',9:'Weights',10:'Yoga / Pilates / Tai Chi',11:'Other activity'}
BASECOLS = ['_STATE','IDATE','IMONTH','IYEAR','_PSU','_STSTR','_LLCPWT','_AGEG5YR','_AGE80','SEXVAR','EXRACT12','EXRACT22','EXEROFT1','EXEROFT2','EXERHMM1','EXERHMM2','STRENGTH','EXERANY2','BPHIGH6','CVDINFR4','CVDCRHD4','CVDSTRK3','DIABETE4','CHCCOPD3','CHCKDNY2','HAVARTH4','CHCOCNC1','CHCSCNC1','ASTHMA3','ADDEPEV3','DIFFWALK','DIFFDRES','DIFFALON','FALL12MN','FALLINJ5','GENHLTH','EDUCA','INCOME3','_BMI5','_BMI5CAT','_RFHLTH','_SMOKER3','DRNKANY6','_PAINDX3','_PACAT3','_METVL11','_METVL21']

def binary(s, yes=(1,), no=(2,)):
    return pd.Series(np.select([s.isin(yes),s.isin(no)], [1.,0.], default=np.nan),index=s.index)

def either(a,b):
    return pd.Series(np.select([(a==1)|(b==1),(a==0)&(b==0)],[1.,0.],default=np.nan),index=a.index)

def frequency(s):
    return pd.Series(np.select([s.between(101,199),s.between(201,299),s.eq(888)], [s-100,(s-200)*7/30,0.], default=np.nan), index=s.index)

def duration(s):
    v=(s//100)*60+s%100
    return v.where(s.notna()&~s.isin([777,999])&(s%100<60))

def brfss():
    progress('prepare_brfss',message='Read raw XPT with selected columns; retain all sampling units')
    xpt=DATA/'processed/LLCP2023.XPT'
    _,meta=pyreadstat.read_xport(str(xpt),metadataonly=True,encoding='latin1')
    cols=[c for c in BASECOLS if c in meta.column_names]
    d,_=pyreadstat.read_xport(str(xpt),usecols=cols,encoding='latin1')
    d=d.loc[(d._LLCPWT>0)&d._PSU.notna()&d._STSTR.notna()].reset_index(drop=True)
    d['row_id']=np.arange(len(d))
    d['age65']=d._AGEG5YR.isin([10,11,12,13])
    d['age']=d._AGE80.where(d._AGE80.between(18,80))
    d['age_group']=d._AGEG5YR.map({10:'65–69',11:'70–74',12:'75–79',13:'80+'})
    d['sex']=d.SEXVAR.map({1:'Male',2:'Female'})
    d['state_fips']=d._STATE.astype(int).astype(str).str.zfill(2)
    d['interview_date']=pd.to_datetime(d.IDATE.astype(str).str.replace(r'\D','',regex=True).str.zfill(8),format='%m%d%Y',errors='coerce')
    d['year']=d.interview_date.dt.year
    d['month']=d.interview_date.dt.month
    d['fall']=np.select([d.FALL12MN.eq(88),d.FALL12MN.between(1,76)],[0.,1.],default=np.nan)
    d['injury_fall']=np.select([d.fall.eq(0),d.fall.eq(1)&d.FALLINJ5.eq(88),d.fall.eq(1)&d.FALLINJ5.between(1,76)],[0.,0.,1.],default=np.nan)
    diseases={'htn':('BPHIGH6',(2,3,4)), 'diabetes':('DIABETE4',(2,3,4)), 'stroke':('CVDSTRK3',(2,)), 'copd':('CHCCOPD3',(2,)), 'arthritis':('HAVARTH4',(2,)), 'depression':('ADDEPEV3',(2,)), 'kidney':('CHCKDNY2',(2,)), 'asthma':('ASTHMA3',(2,))}
    for name,(col,no) in diseases.items():
        d['dx_'+name]=binary(d[col],no=no)
    d['dx_heart']=either(binary(d.CVDINFR4),binary(d.CVDCRHD4))
    d['dx_cancer']=either(binary(d.CHCOCNC1),binary(d.CHCSCNC1))
    shared=['htn','diabetes','heart','stroke','copd','arthritis','cancer','depression']
    for name,dx in [('shared8',shared),('expanded10',shared+['kidney','asthma'])]:
        mat=d[['dx_'+x for x in dx]]
        d['missing_'+name]=mat.isna().sum(axis=1)
        d['count_'+name]=mat.sum(axis=1).where(mat.notna().all(axis=1))
        d['lower_bound_'+name]=mat.sum(axis=1)
    d['burden']=d.count_expanded10.map(lambda x:'0' if x==0 else ('1' if x==1 else ('2+' if pd.notna(x) else None)))
    d['walk_difficulty']=binary(d.DIFFWALK)
    d['dress_difficulty']=binary(d.DIFFDRES)
    d['alone_difficulty']=binary(d.DIFFALON)
    # DIFFALON is instrumental daily activity; not a complete ADL count.
    d['adl_proxy']=d.dress_difficulty
    d['exercise']=binary(d.EXERANY2)
    d['activity']=d.EXRACT12.map(ACTIVITY)
    d.loc[d.exercise.eq(0),'activity']='No exercise'
    d['outdoor_proxy']=np.select([d.EXRACT12.isin([1,2,3]),d.EXRACT12.isin([5,6,7,8,9,10])],[1.,0.],default=np.nan)
    d['outdoor_proxy_including_cycling']=np.select([d.EXRACT12.isin([1,2,3,4]),d.EXRACT12.isin([5,6,7,8,9,10])],[1.,0.],default=np.nan)
    for i in [1,2]:
        d[f'freq{i}']=frequency(d[f'EXEROFT{i}'])
        d[f'minutes{i}']=duration(d[f'EXERHMM{i}'])
    d.loc[d.exercise.eq(0),['freq1','freq2','minutes1','minutes2']]=0
    # A missing second activity is structural zero only if first activity is reported.
    d.loc[d.EXRACT12.between(1,11)&d.EXRACT22.isna(),['freq2','minutes2']]=0
    d['frequency_week']=d.freq1+d.freq2
    d['minutes_week']=d.freq1*d.minutes1+d.freq2*d.minutes2
    d['frequency_ge1']=np.where(d.frequency_week.notna(),(d.frequency_week>=1).astype(float),np.nan)
    d['frequency_ge3']=np.where(d.frequency_week.notna(),(d.frequency_week>=3).astype(float),np.nan)
    d['strength_frequency']=frequency(d.STRENGTH)
    d['strength_ge2']=np.where(d.strength_frequency.notna(),(d.strength_frequency>=2).astype(float),np.nan)
    d['bmi']=d._BMI5.div(100).where(d._BMI5.between(1200,8000))
    d['bmi_group']=d._BMI5CAT.map({1:'Underweight',2:'Normal',3:'Overweight',4:'Obesity'})
    d['poor_health']=np.select([d.GENHLTH.isin([4,5]),d.GENHLTH.isin([1,2,3])],[1.,0.],default=np.nan)
    d['education']=d.EDUCA.where(d.EDUCA.between(1,6))
    d['income']=d.INCOME3.where(d.INCOME3.between(1,11))
    d['smoking']=d._SMOKER3.where(d._SMOKER3.between(1,4))
    d['alcohol']=binary(d.DRNKANY6)
    d['married']=np.nan
    d['weight']=d._LLCPWT
    d['stratum']=d._STSTR.astype(int).astype(str)
    d['psu']=d._PSU.astype(int).astype(str)
    write_frame(d,'brfss_full_design')
    elderly=d.loc[d.age65].copy()
    write_frame(elderly,'brfss65')
    save_table(pd.DataFrame([{'step':'all_valid_design','n':len(d)},{'step':'age65','n':len(elderly)},{'step':'age65_fall_observed','n':int(elderly.fall.notna().sum())},{'step':'age65_disease_complete','n':int(elderly.burden.notna().sum())}]),'brfss_sample_flow')
    save_table(pd.DataFrame({'variable':elderly.columns,'missing_n':elderly.isna().sum().values,'missing_fraction':elderly.isna().mean().values}),'brfss_missingness')
    json_write(OUT/'audit'/'brfss_encoding.json',{'n_all':len(d),'n65':len(elderly),'disease_primary':'10 distinct conditions; MI/CHD collapsed, skin/other cancer collapsed; complete disease responses required','shared8':shared,'adl_limitation':'DIFFDRES proxy only; DIFFALON is IADL, full ADL unavailable','outdoor_limitation':'Type-based proxy; cycling includes stationary exercise; actual location not observed','frequency_limitation':'Activity frequency is not necessarily MVPA; no MVPA label used','plan_n_conflict':'v2.0 states both 155825 and 163044; actual sample flow governs'})

def neiss():
    progress('prepare_neiss',message='Verify product candidates, dates and unique case IDs')
    d=pd.read_parquet(DATA/'processed/neiss_older_candidate_events.parquet')
    d['date']=pd.to_datetime(d.Treatment_Date.astype(str),format='mixed',errors='coerce')
    d['case_id']=d.CPSC_Case_Number.astype(str)
    d['year']=pd.to_numeric(d.source_year).astype(int)
    for c in ['Age','Weight','Disposition','Body_Part','Body_Part_2','Sex','Product_1','Product_2','Product_3','PSU']:
        if c in d:
            d[c]=pd.to_numeric(d[c],errors='coerce')
    assert d.date.notna().all(), 'Invalid NEISS treatment dates'
    assert not d.duplicated(['year','case_id']).any(), 'Duplicate NEISS case IDs'
    assert (d.Age.between(65,115)).all(), 'Age coding error'
    assert (d.Weight>0).all()
    assert (d.year==d.date.dt.year).all(), 'Treatment year mismatch'
    d['weight']=d.Weight
    d['stratum']=d.Stratum.astype(str)
    d['psu']=d.PSU.astype(int).astype(str)
    d['hospitalized']=np.where(d.Disposition.isin([0,9])|d.Disposition.isna(),np.nan,d.Disposition.isin([2,4]).astype(float))
    d['head']=((d.Body_Part==75)|(d.get('Body_Part_2',0)==75)).astype(float)
    d['hip_region']=((d.Body_Part==79)|(d.get('Body_Part_2',0)==79)).astype(float)
    d['narrative']=d.Narrative_1.fillna('').astype(str)
    # Broad original range includes non-exercise transport and recreation; keep candidate status explicit.
    codes=pd.concat([d.Product_1,d.Product_2,d.Product_3]).dropna().astype(int).value_counts()
    save_table(codes.rename_axis('product_code').reset_index(name='occurrences'),'neiss_product_inventory')
    write_frame(d,'neiss_candidates')
    save_table(d.groupby('year').agg(n=('case_id','size'),estimate=('weight','sum'),date_min=('date','min'),date_max=('date','max')).reset_index(),'neiss_year_qa')

def national_weather():
    w=pd.read_csv(DATA/'processed/weather_us_daily_popweighted.csv',parse_dates=['date'])
    assert len(w)==len(pd.date_range('2019-01-01','2025-12-31'))
    assert not w.date.duplicated().any()
    write_frame(w,'weather_daily')
    save_table(w.isna().mean().rename('missing_fraction').rename_axis('field').reset_index(),'weather_missingness')

def state_month_weather():
    c=pd.read_parquet(DATA/'processed/climdiv_state_month.parquet')
    c['state_fips']=c.state_fips.astype(str).str.zfill(2)
    c=c.rename(columns={'tmpc':'temperature_f','pcpn':'precipitation_in'})
    assert not c.duplicated(['state_fips','year','month']).any()
    write_frame(c,'state_month_climate')

def population():
    src=OUT/'downloads/nc-est2025-agesex-res.csv'
    rows=[]
    older=pd.read_csv(DATA/'raw/census/nc-est2020-agesex-res.csv')
    keep=(older.SEX==0)&older.AGE.between(65,100)
    rows.append({'year':2019,'pop65':int(older.loc[keep,'POPESTIMATE2019'].sum()),'status':'official_vintage2020'})
    newer=pd.read_csv(src if src.exists() else DATA/'raw/census/nc-est2024-agesex-res.csv')
    keep=(newer.SEX==0)&newer.AGE.between(65,100)
    for y in range(2020,2026):
        key=f'POPESTIMATE{y}'
        rows.append({'year':y,'pop65':int(newer.loc[keep,key].sum()) if key in newer else np.nan,'status':('official_vintage2025' if src.exists() else 'official_vintage2024') if key in newer else 'missing_no_extrapolation'})
    save_table(pd.DataFrame(rows),'population65')
    write_frame(pd.DataFrame(rows),'population65')

def main():
    brfss()
    from neiss_raw import main as rebuild_neiss
    rebuild_neiss()
    national_weather()
    state_month_weather()
    population()
    progress('prepare',1,1,'Rebuilt Parquet data, sample flows, missingness and coding audit')

if __name__=='__main__':
    main()
