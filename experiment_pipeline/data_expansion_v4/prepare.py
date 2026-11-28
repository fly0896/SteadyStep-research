"""Additional predictor information and genuinely distinct, explicitly labelled targets."""
import gc,json
from pathlib import Path
import numpy as np
import pandas as pd
import pyreadstat
from expand_common import OUT,PARENT,CFG,progress,save_table,write_json
from common import DATA,frame
def binary(s):return pd.Series(np.select([s.eq(1),s.eq(2)],[1.,0.],default=np.nan),index=s.index)
def days(s):return s.where(s.between(0,30)).mask(s.eq(88),0.)
def either(a,b):return pd.Series(np.select([(a==1)|(b==1),(a==0)&(b==0)],[1.,0.],default=np.nan),index=a.index)
def read_xpt(year,cols):
    p=DATA/'processed/LLCP2023.XPT' if year==2023 else OUT/'downloads'/f'LLCP{year}.XPT'
    _,meta=pyreadstat.read_xport(str(p),metadataonly=True,encoding='latin1')
    aliases={'HAVARTH4':'HAVARTH5','CHCOCNC1':'CHCOCNCR','CHCSCNC1':'CHCSCNCR'} if year==2021 else {}
    mapping={c:(aliases[c] if c not in meta.column_names and c in aliases else c) for c in cols};use=[v for v in mapping.values() if v in meta.column_names]
    d,_=pyreadstat.read_xport(str(p),usecols=use,encoding='latin1')
    d=d.rename(columns={v:k for k,v in mapping.items() if k!=v})
    for col in cols:
        if col not in d:d[col]=np.nan
    write_json(OUT/'audit'/f'columns_{year}.json',{'selected':use,'aliases':{k:v for k,v in mapping.items() if k!=v},'source_labels':{v:meta.column_names_to_labels.get(v) for v in use},'absent':[c for c in cols if mapping[c] not in use],'file':str(p),'total_variables':len(meta.column_names)})
    return d
def r4():
    d=frame('brfss_full_design');cols=['_STATE','_PSU','_LLCPWT','_STSTR','DEAF','BLIND','DECIDE','PHYSHLTH','MENTHLTH','MARITAL']
    raw=read_xpt(2023,cols);raw=raw.loc[(raw._LLCPWT>0)&raw._PSU.notna()&raw._STSTR.notna()].reset_index(drop=True)
    assert len(raw)==len(d) and np.array_equal(raw._PSU,d._PSU) and np.array_equal(raw._STATE,d._STATE)
    for col,out in [('DEAF','hearing_difficulty'),('BLIND','vision_difficulty'),('DECIDE','cognitive_difficulty')]:d[out]=binary(raw[col])
    d['physical_unhealthy_days']=days(raw.PHYSHLTH);d['mental_unhealthy_days']=days(raw.MENTHLTH);d['marital_category']=raw.MARITAL.where(raw.MARITAL.between(1,6))
    d['GENHLTH']=d.GENHLTH.where(d.GENHLTH.between(1,5));d['minutes_week']=d.minutes_week.where(d.minutes_week.between(0,10080))
    d['any_fall']=d.fall;d['recurrent_fall']=np.select([d.FALL12MN.eq(88)|d.FALL12MN.eq(1),d.FALL12MN.between(2,76)],[0.,1.],default=np.nan);d['injurious_fall']=d.injury_fall
    d['age45']=d._AGEG5YR.between(6,13);d['age_group']=d._AGEG5YR.map({6:'45–49',7:'50–54',8:'55–59',9:'60–64',10:'65–69',11:'70–74',12:'75–79',13:'80+'});d=d[d.age45].copy();d.to_parquet(OUT/'processed/brfss45_extended.parquet',index=False)
    audit=[]
    for pop,mask in [('age65plus',d.age65),('age45plus',d.age45),('age75plus',d._AGEG5YR.ge(12))]:
        for target in CFG['r4']['outcomes']:
            q=d[mask&d[target].notna()];audit.append({'population':pop,'outcome':target,'n':len(q),'events':int(q[target].sum()),'weighted_prevalence':np.average(q[target],weights=q.weight)})
    save_table(pd.DataFrame(audit),'R4_target_population_audit')
    save_table(pd.DataFrame({'field':['hearing_difficulty','vision_difficulty','cognitive_difficulty','alone_difficulty','physical_unhealthy_days','mental_unhealthy_days','marital_category'],'missing_fraction':[d[c].isna().mean() for c in ['hearing_difficulty','vision_difficulty','cognitive_difficulty','alone_difficulty','physical_unhealthy_days','mental_unhealthy_days','marital_category']]}),'R4_added_field_missingness')
    write_json(OUT/'audit/R4_target_definitions.json',{'any_fall':'FALL12MN1–76 yes;88 no;77/99/missing unknown','recurrent_fall':'FALL12MN2–76 yes;1 or88 no;77/99/missing unknown','injurious_fall':'All known nonfallers are negative, fallers with FALLINJ5=88 negative,1–76 positive; fallers with invalid injury response excluded','not_inputs':['FALL12MN','FALLINJ5','fall','injury_fall','any_fall','recurrent_fall','injurious_fall'],'population_change':'45+ is sensitivity; also evaluate that model in identical65+ test subset; no claim of improved65+ prediction from full45+ AUROC','reverse_causality':'Recent30d health and present function can be consequences of previous12mo falls; retrospective classification, not validated future risk'})
    progress('r4_data_ready',1,1,n45=len(d))
def r3():
    cols=['_STATE','IDATE','_AGEG5YR','_AGE80','SEXVAR','_LLCPWT','EXERANY2','DIABETE4','CVDINFR4','CVDCRHD4','CVDSTRK3','CHCCOPD3','HAVARTH4','CHCOCNC1','CHCSCNC1','ADDEPEV3','DIFFWALK','GENHLTH','EDUCA','INCOME3']
    parts=[];audit=[]
    for year in CFG['brfss_years']:
        d=read_xpt(year,cols);d=d[d._AGEG5YR.isin([10,11,12,13])&d._LLCPWT.gt(0)].copy()
        d['survey_year']=year;d['state_fips']=d._STATE.astype(int).astype(str).str.zfill(2);d['weight']=d._LLCPWT;d['age']=d._AGE80.where(d._AGE80.between(65,80));d['sex']=d.SEXVAR.map({1:'Male',2:'Female'});d['exercise']=binary(d.EXERANY2);d['walk_difficulty']=binary(d.DIFFWALK);d['poor_health']=np.select([d.GENHLTH.isin([4,5]),d.GENHLTH.isin([1,2,3])],[1.,0.],default=np.nan);d['education']=d.EDUCA.where(d.EDUCA.between(1,6));d['income']=d.INCOME3.where(d.INCOME3.between(1,11))
        d['interview_date']=pd.to_datetime(d.IDATE.astype(str).str.replace(r'\.0$','',regex=True).str.replace(r'\D','',regex=True).str.zfill(8),format='%m%d%Y',errors='coerce');d['month']=d.interview_date.dt.month
        dx=pd.DataFrame({'diabetes':np.select([d.DIABETE4.eq(1),d.DIABETE4.isin([2,3,4])],[1.,0.],default=np.nan),'heart':either(binary(d.CVDINFR4),binary(d.CVDCRHD4)),'stroke':binary(d.CVDSTRK3),'copd':binary(d.CHCCOPD3),'arthritis':binary(d.HAVARTH4),'cancer':either(binary(d.CHCOCNC1),binary(d.CHCSCNC1)),'depression':binary(d.ADDEPEV3)},index=d.index)
        d['count_common7']=dx.sum(1).where(dx.notna().all(1));d['burden']=d.count_common7.map(lambda v:'0' if v==0 else ('1' if v==1 else ('2+' if pd.notna(v) else None)))
        keep=['survey_year','state_fips','weight','age','sex','exercise','walk_difficulty','poor_health','education','income','interview_date','month','count_common7','burden'];parts.append(d[keep]);audit.append({'survey_year':year,'n65':len(d),'dates_missing':int(d.interview_date.isna().sum()),'earliest_interview':str(d.interview_date.min()),'latest_interview':str(d.interview_date.max()),'disease_complete':int(d.count_common7.notna().sum())});progress('r3_annual_prepare',len(parts),len(CFG['brfss_years']),year=year)
        del d;gc.collect()
    a=pd.concat(parts,ignore_index=True)
    from r3_weather import FIPS
    weather=[]
    import csv,calendar
    for p in sorted((OUT/'downloads').glob('*-ste-scaled.csv')):
        if p.name.startswith('tmin-'):continue
        with p.open(newline='',encoding='utf-8') as f:
            for row in csv.reader(f):
                state=FIPS.get(row[2].strip());year,month=int(row[3]),int(row[4]);element=row[5].strip().lower()
                if state is None:continue
                for day,value in enumerate(row[6:6+calendar.monthrange(year,month)[1]],1):
                    v=float(value);weather.append((state,pd.Timestamp(year,month,day),element,np.nan if abs(v)>999 else v))
    w=pd.DataFrame(weather,columns=['state_fips','date','variable','value']).pivot(index=['state_fips','date'],columns='variable',values='value').reset_index();ww=[]
    for state,g in w.groupby('state_fips'):
        g=g.set_index('date').sort_index().asfreq('D');g['state_fips']=state
        g['temp30']=g.tavg.shift(1).rolling(30,min_periods=30).mean();g['rain30']=g.prcp.shift(1).rolling(30,min_periods=30).sum();g['hotdays30']=g.tmax.gt(32).where(g.tmax.notna()).astype(float).shift(1).rolling(30,min_periods=30).sum();ww.append(g[['state_fips','temp30','rain30','hotdays30']].reset_index())
    w=pd.concat(ww,ignore_index=True);a=a.merge(w,left_on=['state_fips','interview_date'],right_on=['state_fips','date'],how='left',validate='many_to_one');a.to_parquet(OUT/'processed/brfss_multi_weather.parquet',index=False)
    save_table(pd.DataFrame(audit),'R3_annual_data_audit');save_table(a.groupby(['survey_year','state_fips']).agg(n=('weight','size'),matched=('temp30','count')).reset_index(),'R3_weather_coverage')
    progress('r3_multi_data_ready',1,1,n=len(a),matched=int(a.temp30.notna().sum()))
def main():
    if not (OUT/'processed/brfss45_extended.parquet').exists():r4()
    if not (OUT/'processed/brfss_multi_weather.parquet').exists():r3()
    write_json(OUT/'audit/prepare_complete.json',{'time':__import__('expand_common').now()})
if __name__=='__main__':main()
