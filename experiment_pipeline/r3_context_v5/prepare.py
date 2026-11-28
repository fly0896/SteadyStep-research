"""State climate context independent of outcomes; exact recall-window normal matching."""
import csv,calendar
import numpy as np
import pandas as pd
from context_common import OUT,PARENT,CFG,GROUPS,save_table,write_json,progress,now
from r3_weather import FIPS

REGIONS={
 'Northeast':['09','10','23','24','25','33','34','36','42','44','50'],
 'East North Central':['19','26','27','55'],
 'Central':['17','18','21','29','39','47','54'],
 'Southeast':['01','12','13','37','45','51'],
 'West North Central':['30','31','38','46','56'],
 'South':['05','20','22','28','40','48'],
 'Southwest':['04','08','35','49'],
 'Northwest':['16','41','53'],
 'West':['06','32']}
REGION_MAP={state:name for name,states in REGIONS.items() for state in states}
assert len(REGION_MAP)==48 and sum(map(len,REGIONS.values()))==48
def parse_files(paths):
    rows=[]
    for p in paths:
        with p.open(newline='',encoding='utf-8') as f:
            for r in csv.reader(f):
                state=FIPS.get(r[2].strip());year,month=int(r[3]),int(r[4]);v=r[5].strip().lower()
                if state is None:raise ValueError('Unexpected state name')
                for day,value in enumerate(r[6:6+calendar.monthrange(year,month)[1]],1):
                    value=float(value);rows.append((state,pd.Timestamp(year,month,day),v,np.nan if abs(value)>999 else value))
    d=pd.DataFrame(rows,columns=['state_fips','date','variable','value']);assert not d.duplicated(['state_fips','date','variable']).any()
    return d.pivot(index=['state_fips','date'],columns='variable',values='value').reset_index()
def make_normals():
    paths=sorted((OUT/'downloads').glob('*-ste-scaled.csv'));assert len(paths)==720
    a=parse_files(paths);a['year']=a.date.dt.year;a['md']=a.date.dt.strftime('%m-%d')
    assert a.tavg.notna().all() and a.prcp.ge(0).all()
    byyear=a.groupby(['state_fips','year']).agg(mean_temp_C=('tavg','mean'),precip_mm=('prcp','sum'),n_days=('date','size')).reset_index();assert byyear.groupby('state_fips').size().eq(30).all()
    states=byyear.groupby('state_fips').agg(annual_normal_C=('mean_temp_C','mean'),annual_precip_mm=('precip_mm','mean')).reset_index()
    states['climate_group']=pd.qcut(states.annual_normal_C.rank(method='first'),3,labels=GROUPS).astype(str)
    states['noaa_region']=states.state_fips.map(REGION_MAP);states['state_name']=states.state_fips.map({v:k for k,v in FIPS.items()});states['wet_background']=states.annual_precip_mm.ge(states.annual_precip_mm.median())
    assert states.climate_group.value_counts().eq(16).all() and states.noaa_region.notna().all()
    normals=a.groupby(['state_fips','md']).agg(normal_tavg_C=('tavg','mean'),normal_prcp_mm=('prcp','mean'),n_reference_days=('date','size')).reset_index()
    for state in states.state_fips:
        ii=normals.state_fips.eq(state)
        for col in ['normal_tavg_C','normal_prcp_mm']:
            z=normals.loc[ii].set_index('md')[col];normals.loc[ii&normals.md.eq('02-29'),col]=(z['02-28']+z['03-01'])/2
    assert normals.loc[normals.md.ne('02-29'),'n_reference_days'].eq(30).all()
    normals.to_parquet(OUT/'processed/daily_climatology_1991_2020.parquet',index=False);save_table(states,'state_climate_context');save_table(byyear,'climate_reference_annual_values')
    write_json(OUT/'audit/climate_group_rules.json',{'source':'NOAA nClimGrid-Daily state area-average CSVs','reference_years':[1991,2020],'study_derived_not_official_station_normals':True,'groups':'48states ranked by baseline annual mean temperature;3groups of16states; no outcome use','group_ranges':states.groupby('climate_group').annual_normal_C.agg(['min','max']).to_dict(),'NOAA_region_source':'https://psl.noaa.gov/data/usclimdivs/data/','noaa_regions_not_Census_divisions':True,'leapday':'Feb29 climatology interpolated from Feb28/Mar1; all actual dates retained'})
    return normals,states
def prepare_windows(normals):
    source=PARENT/'outputs/data_expansion_v4/downloads';paths=sorted([p for p in source.glob('*-ste-scaled.csv') if p.name.startswith(('tavg-','prcp-'))]);a=parse_files(paths);parts=[]
    for state,g in a.groupby('state_fips'):
        g=g.set_index('date').sort_index().asfreq('D');g['state_fips']=state;g['md']=g.index.strftime('%m-%d');g=g.reset_index().merge(normals[normals.state_fips.eq(state)].drop(columns='state_fips'),on='md',how='left',validate='many_to_one').set_index('date')
        g['normal30_C']=g.normal_tavg_C.shift(1).rolling(30,min_periods=30).mean();g['normal30_rain_mm']=g.normal_prcp_mm.shift(1).rolling(30,min_periods=30).sum();g['computed_temp30']=g.tavg.shift(1).rolling(30,min_periods=30).mean();g['computed_rain30']=g.prcp.shift(1).rolling(30,min_periods=30).sum()
        parts.append(g[['state_fips','normal30_C','normal30_rain_mm','computed_temp30','computed_rain30']].reset_index())
    w=pd.concat(parts,ignore_index=True);w.to_parquet(OUT/'processed/climate_recall_windows.parquet',index=False);return w
def join_context(d,w,states):
    d=d.merge(w,left_on=['state_fips','interview_date'],right_on=['state_fips','date'],how='left',suffixes=('','_window'),validate='many_to_one').merge(states,on='state_fips',how='left',validate='many_to_one')
    if 'temp30' not in d:d['temp30']=d.computed_temp30
    if 'rain30' not in d:d['rain30']=d.computed_rain30
    use=d.temp30.notna()&d.computed_temp30.notna();assert np.max(np.abs(d.loc[use,'temp30']-d.loc[use,'computed_temp30']))<1e-8
    d['anomaly30_C']=d.temp30-d.normal30_C;d['rain_anomaly100']=((d.rain30-d.normal30_rain_mm)/100)
    d['weather_context']=pd.cut(d.anomaly30_C,[-np.inf,-2,2,np.inf],labels=['Cool anomaly','Near normal','Warm anomaly'],right=False).astype(object)
    return d
def main():
    normals,states=make_normals();w=prepare_windows(normals)
    d=pd.read_parquet(PARENT/'outputs/data_expansion_v4/processed/brfss_multi_weather.parquet');d=join_context(d,w,states);d.to_parquet(OUT/'processed/multi_year_context.parquet',index=False)
    save_table(d.groupby(['survey_year','climate_group'],dropna=False).agg(n=('weight','size'),weather_matched=('anomaly30_C','count'),n_states=('state_fips','nunique')).reset_index(),'sample_context_coverage')
    q=pd.read_parquet(PARENT/'outputs/upgrade_v3/processed/brfss_weather_windows.parquet');q=q[q.age65].copy();q['survey_year']=2023
    dx=q[['dx_diabetes','dx_heart','dx_stroke','dx_copd','dx_arthritis','dx_cancer','dx_depression']];q['count_common7']=dx.sum(axis=1).where(dx.notna().all(axis=1));q['burden']=q.count_common7.map(lambda v:'0' if v==0 else ('1' if v==1 else ('2+' if pd.notna(v) else None)));q['month']=q.interview_date.dt.month
    q=join_context(q,w,states)
    q['primary_active_type']=np.select([q.exercise.eq(0),q.exercise.eq(1)&q.EXRACT12.isin([1,2,3]),q.exercise.eq(1)&q.EXRACT12.between(4,11)],[0.,1.,0.],default=np.nan)
    q['activity_profile']=np.select([q.exercise.eq(0),q.exercise.eq(1)&q.EXRACT12.isin([1,2,3]),q.exercise.eq(1)&q.EXRACT12.eq(4),q.exercise.eq(1)&q.EXRACT12.between(5,11),q.exercise.eq(1)],['No exercise','Walking/running/gardening','Cycling: location unspecified','Other reported activity','Activity type unspecified'],default='Exercise response missing')
    q.to_parquet(OUT/'processed/activity2023_context.parquet',index=False)
    write_json(OUT/'audit/prepare_complete.json',{'time':now(),'multi_year_n':len(d),'multi_weather_matched':int(d.anomaly30_C.notna().sum()),'n2023':len(q),'new_outdoor_measure':'Primary type proxy only; actual indoor/outdoor location unavailable','common_condition_count':7});progress('context_data_ready',1,1,n=len(d))
if __name__=='__main__':main()
