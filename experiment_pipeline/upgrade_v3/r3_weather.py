"""NOAA state daily windows, paired exposure comparisons and environmental sensitivities."""
import calendar,csv,json
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.stats import norm
from patsy import dmatrix
from up_common import CFG,OUT,PARENT,progress,save_table,write_json
from common import frame
from survey import Design,fit,matrix
from r3 import crossbasis,cumulative_curve

# NOAA STE IDs are climate-state codes, NOT FIPS. Match names explicitly.
STATES='Alabama:01,Arizona:04,Arkansas:05,California:06,Colorado:08,Connecticut:09,Delaware:10,Florida:12,Georgia:13,Idaho:16,Illinois:17,Indiana:18,Iowa:19,Kansas:20,Kentucky:21,Louisiana:22,Maine:23,Maryland:24,Massachusetts:25,Michigan:26,Minnesota:27,Mississippi:28,Missouri:29,Montana:30,Nebraska:31,Nevada:32,New Hampshire:33,New Jersey:34,New Mexico:35,New York:36,North Carolina:37,North Dakota:38,Ohio:39,Oklahoma:40,Oregon:41,Pennsylvania:42,Rhode Island:44,South Carolina:45,South Dakota:46,Tennessee:47,Texas:48,Utah:49,Vermont:50,Virginia:51,Washington:53,West Virginia:54,Wisconsin:55,Wyoming:56'
FIPS=dict(v.split(':') for v in STATES.split(','))
def prepare_daily():
    rows=[]
    for p in sorted((OUT/'downloads').glob('*-ste-scaled.csv')):
        with p.open(newline='',encoding='utf-8') as f:
            for row in csv.reader(f):
                state=FIPS.get(row[2].strip())
                if state is None:raise ValueError('Unknown NOAA state name: '+row[2])
                year,month=int(row[3]),int(row[4]);element=row[5].strip().lower()
                for day,value in enumerate(row[6:6+calendar.monthrange(year,month)[1]],1):
                    v=float(value);rows.append((state,pd.Timestamp(year,month,day),element,np.nan if abs(v)>999 else v))
    a=pd.DataFrame(rows,columns=['state_fips','date','variable','value']).pivot(index=['state_fips','date'],columns='variable',values='value').reset_index()
    a=a.sort_values(['state_fips','date']);assert not a.duplicated(['state_fips','date']).any()
    # Official scaled CSV values are already degrees Celsius / millimetres.
    assert a.tavg.between(-70,60).all() and a.prcp.ge(0).all()
    parts=[]
    for state,g in a.groupby('state_fips'):
        g=g.set_index('date').asfreq('D');g['state_fips']=state
        for window in CFG['r3']['windows']:
            g[f'temp_{window}']=g.tavg.shift(1).rolling(window,min_periods=window).mean()*9/5+32
            g[f'precip_{window}']=g.prcp.shift(1).rolling(window,min_periods=window).sum()/25.4
            g[f'hotdays_{window}']=g.tmax.gt(32).astype(float).where(g.tmax.notna()).shift(1).rolling(window,min_periods=window).sum()
        g['year']=g.index.year;g['month']=g.index.month
        g['daily_source_month_temperature']=g.groupby(['year','month']).tavg.transform('mean')*9/5+32
        g['daily_source_month_precipitation']=g.groupby(['year','month']).prcp.transform('sum')/25.4
        parts.append(g.reset_index())
    a=pd.concat(parts,ignore_index=True);a.to_parquet(OUT/'processed/state_daily_windows.parquet',index=False)
    d=frame('brfss_full_design');keep=['state_fips','date']+[c for c in a if c.startswith(('temp_','precip_','hotdays_','daily_source_'))]
    d=d.merge(a[keep],left_on=['state_fips','interview_date'],right_on=['state_fips','date'],how='left',validate='many_to_one')
    old=frame('state_month_climate')[['state_fips','year','month','temperature_f','precipitation_in']]
    d=d.merge(old,on=['state_fips','year','month'],how='left',validate='many_to_one')
    d.to_parquet(OUT/'processed/brfss_weather_windows.parquet',index=False)
    audit=d.loc[d.age65].groupby('state_fips').agg(n=('row_id','size'),matched30=('temp_30','count'),matched28=('temp_28','count'),matched31=('temp_31','count'),original_monthly=('temperature_f','count')).reset_index();save_table(audit,'R3_weather_window_coverage')
    write_json(OUT/'audit/weather_windows.json',{'states':len(FIPS),'start':str(a.date.min()),'end':str(a.date.max()),'units':'Input CSV already scaled: C and mm; model predictors F/10 and inches','window':'Interview date minus window through minus1; interview day excluded','noaa_state_codes_not_fips':True,'n65':int(d.age65.sum()),'n65_matched30':int((d.age65&d.temp_30.notna()).sum()),'coverage_limitation':'CONUS48; no DC/AK/HI/territories, no inferred local residential location','source_and_window_comparison':'Daily-source calendar-month mean isolates window differences from changes of weather source'})
    return d
def layer2(d):
    des=Design(d);common=d.age65 & d.temperature_f.notna() & d.temp_30.notna() & d.temp_28.notna() & d.temp_31.notna()
    cats={'age_group':['65–69','70–74','75–79','80+'],'sex':['Male','Female'],'burden':['0','1','2+'],'state_fips':sorted(d.loc[common,'state_fips'].unique())}
    specs=[('Original_monthly','temperature_f','precipitation_in',False),('Daily_source_calendar_month','daily_source_month_temperature','daily_source_month_precipitation',False),('Prior30d','temp_30','precip_30',False),('Prior30d_monthFE','temp_30','precip_30',True),('Prior28d_monthFE','temp_28','precip_28',True),('Prior31d_monthFE','temp_31','precip_31',True)]
    tables=[];counts=[]
    for si,(tag,temp,prcp,monthfe) in enumerate(specs):
        q=d.copy();q['temperature10f']=q[temp]/10;q['rain']=q[prcp]
        cat=dict(cats)
        if monthfe:cat['month']=sorted(q.loc[common,'month'].dropna().unique())
        x,names,valid=matrix(q,['temperature10f','rain','walk_difficulty','education','income','poor_health'],cat)
        for b in ['1','2+']:x=np.column_stack([x,q.burden.eq(b).astype(float)*q.temperature10f.fillna(0)]);names.append(f'temperature10f:burden[{b}]')
        rank=np.linalg.matrix_rank(x[common.to_numpy()&valid]);assert rank==x.shape[1],(tag,rank,x.shape[1])
        for outcome in ['exercise','outdoor_proxy','minutes_week']:
            if tag.startswith(('Prior28','Prior31')) and outcome=='minutes_week':continue
            mask=common.to_numpy()&valid
            if outcome!='exercise':mask &= q.exercise.eq(1).to_numpy()
            yy=np.log1p(q.minutes_week) if outcome=='minutes_week' else q[outcome]
            tab,_,_,used=fit(des,x,yy,mask,'gaussian' if outcome=='minutes_week' else 'binomial',names,extra_cluster=q.state_fips)
            if not tab.converged.all():raise RuntimeError('Weather-behaviour fit did not converge: '+tag+outcome)
            tab['specification']=tag;tab['outcome']=outcome;tab['covariance']='state_cluster';tab['common_weather_sample']=True;tables.append(tab)
            counts.append({'specification':tag,'outcome':outcome,'n':int(used.sum()),'rank':rank,'n_states':q.loc[used,'state_fips'].nunique()})
            save_table(pd.concat(tables,ignore_index=True),'R3_window_comparison_coefficients');save_table(pd.DataFrame(counts),'R3_window_comparison_samples');progress('r3_window_models',si+1,len(specs),specification=tag,outcome=outcome,n=int(used.sum()))
    concise=pd.concat(tables,ignore_index=True);concise=concise[concise.term.str.startswith('temperature10f')];save_table(concise,'R3_window_temperature_comparison')

def penalized_poisson(x,y,penalty,groups=None):
    """Penalized Poisson mean, quasi/HAC covariances; no pseudo-independent people."""
    b=np.zeros(x.shape[1]);b[0]=np.log(max(np.mean(y),1e-4));converged=False
    for _ in range(100):
        eta=np.clip(x@b,-30,30);mu=np.exp(eta);h=x.T@(x*mu[:,None])+penalty;g=x.T@(y-mu)-penalty@b;step=np.linalg.solve(h+np.eye(len(b))*1e-9,g)
        old=np.sum(mu-y*eta)+.5*b@penalty@b;scale=1.
        while scale>1/1024:
            nb=b+scale*step;ne=np.clip(x@nb,-30,30);value=np.sum(np.exp(ne)-y*ne)+.5*nb@penalty@nb
            if value<=old+1e-7:break
            scale/=2
        b+=scale*step
        if np.max(np.abs(scale*step))<1e-7:converged=True;break
    mu=np.exp(np.clip(x@b,-30,30));bread=np.linalg.pinv(x.T@(x*mu[:,None])+penalty);score=x*(y-mu)[:,None];meat=score.T@score
    for k in range(1,8):
        a=score[k:].T@score[:-k];meat+=(1-k/8)*(a+a.T)
    return b,bread@meat@bread,float(np.mean((y-mu)**2)),converged

def conditional_poisson(x,y,penalty,groups):
    """Profile out year-month-weekday intercepts, preserving overdispersion/HAC inference."""
    gid=pd.factorize(groups)[0];ng=gid.max()+1;totals=np.bincount(gid,weights=y,minlength=ng)
    def values(b):
        eta=np.clip(x@b,-25,25);ee=np.exp(eta);den=np.bincount(gid,weights=ee,minlength=ng);mu=ee*totals[gid]/den[gid]
        obj=-y@eta+np.sum(totals*np.log(den))+.5*b@penalty@b
        return mu,obj
    b=np.zeros(x.shape[1]);ok=False
    for _ in range(100):
        mu,obj=values(b);mass=np.bincount(gid,weights=mu,minlength=ng);sx=np.zeros((ng,x.shape[1]));np.add.at(sx,gid,x*mu[:,None]);centered=x-sx[gid]/np.maximum(mass[gid,None],1e-12)
        h=centered.T@(centered*mu[:,None])+penalty;g=x.T@(y-mu)-penalty@b;step=np.linalg.lstsq(h,g,rcond=1e-12)[0];scale=1.
        while scale>1/1024 and values(b+scale*step)[1]>obj+1e-7:scale/=2
        b+=scale*step
        if np.max(np.abs(scale*step))<1e-7:ok=True;break
    mu,_=values(b);mass=np.bincount(gid,weights=mu,minlength=ng);sx=np.zeros((ng,x.shape[1]));np.add.at(sx,gid,x*mu[:,None]);xx=x-sx[gid]/np.maximum(mass[gid,None],1e-12)
    bread=np.linalg.pinv(xx.T@(xx*mu[:,None])+penalty);score=xx*(y-mu)[:,None];meat=score.T@score
    for k in range(1,8):
        z=score[k:].T@score[:-k];meat+=(1-k/8)*(z+z.T)
    return b,bread@meat@bread,float(np.mean((y-mu)**2)),ok,bread,xx

def design_covariance(bread,effective_x,dates,include_days):
    """Linearized coefficient variance for the actual hospital probability sample.

    Derivative of a fitted coefficient to a domain case's weighted daily total is
    bread @ effective_x[day]. Non-domain/zero-domain hospitals remain in roster.
    Report separately from temporal-model variance; never sum the two blindly.
    """
    d=frame('neiss_candidates');roster=frame('neiss_roster');lookup=pd.Index(dates[include_days]);idx=lookup.get_indexer(d.date)
    influence=np.zeros((len(d),bread.shape[0]));use=d.primary.to_numpy()&(idx>=0)
    influence[use]=(effective_x[idx[use]]@bread)*d.loc[use,'weight'].to_numpy()[:,None]
    out=[]
    for byyear,label in [(False,'hospital_shared_across_years'),(True,'year_nested_hospital_sensitivity')]:
        des=Design(d,by_year=byyear,roster=roster);out.append((label,des.vcov(influence)))
    return out
def layer1():
    weather=frame('weather_daily');daily=frame('neiss_daily');a=weather.merge(daily[daily.definition.eq('primary')&daily.scene.eq('All')][['date','weighted','n_raw']],on='date',validate='one_to_one').sort_values('date').reset_index(drop=True)
    curves=[];fitrows=[];controls=a[['prcp_mm','snow_mm','aqi_pw','federal_holiday','covid_phe']].to_numpy(float)
    for lag in CFG['r3']['lag_days']:
        cb,info,lb=crossbasis(a.tmax_c,lag);valid=np.isfinite(cb).all(1);m=cb.shape[1]
        # Ridge on the exposure coefficients and first-difference penalty across lag coefficients.
        # This is a transparent penalized crossbasis adaptation, not a verbatim mgcv reproduction.
        exposure_ridge=np.eye(m);lagdiff=np.kron(np.eye(m//2),np.array([[1.,-1.],[-1.,1.]]))
        for seasonal in ['smooth_time','time_stratified']:
            if seasonal=='smooth_time':
                time=np.asarray(dmatrix('cr(t,df=49,constraints="center")-1',{'t':np.arange(len(a))}));dow=pd.get_dummies(a.date.dt.dayofweek,drop_first=True,dtype=float).to_numpy();base=np.column_stack([np.ones(len(a)),time,dow,controls])
            else:
                strata=a.date.dt.strftime('%Y-%m')+'_'+a.date.dt.dayofweek.astype(str);base=controls
            x=np.column_stack([base,cb]);xx=x[valid];y=a.loc[valid,'weighted'].to_numpy();offset=base.shape[1]
            # Lambda is explicitly scaled by information per event; all fixed choices reported.
            for lam in CFG['r3']['penalties']:
                penalty=np.zeros((x.shape[1],x.shape[1]));penalty[offset:,offset:]=lam*np.mean(y)*(exposure_ridge+lagdiff)
                if seasonal=='time_stratified':b,cov,mse,ok,bread,effective_x=conditional_poisson(xx,y,penalty,strata[valid])
                else:
                    b,cov,mse,ok=penalized_poisson(xx,y,penalty)
                    mu=np.exp(np.clip(xx@b,-30,30));bread=np.linalg.pinv(xx.T@(xx*mu[:,None])+penalty);effective_x=xx
                if not ok:raise RuntimeError('Penalized ecological fit failed')
                grid=np.linspace(a.tmax_c.quantile(.01),a.tmax_c.quantile(.99),120)
                cv=cumulative_curve(grid,float(a.tmax_c.median()),info,lb,b[offset:],cov[offset:,offset:],'HAC_penalized_model')
                cv['model']=seasonal;cv['lag_days']=lag;cv['lambda']=lam;cv['sampling_design_propagated']=False;curves.append(cv)
                if lag==3 and lam==1.:
                    for label,dcov in design_covariance(bread,effective_x,a.date.to_numpy(),valid):
                        designcv=cumulative_curve(grid,float(a.tmax_c.median()),info,lb,b[offset:],dcov[offset:,offset:],label)
                        designcv['model']=seasonal;designcv['lag_days']=lag;designcv['lambda']=lam;designcv['sampling_design_propagated']=True;curves.append(designcv)
                fitrows.append({'model':seasonal,'lag_days':lag,'lambda':lam,'n_days':int(valid.sum()),'converged':ok,'in_sample_mse_not_selection':mse})
                save_table(pd.concat(curves,ignore_index=True),'R3_penalized_national_curves');save_table(pd.DataFrame(fitrows),'R3_penalized_national_fits');progress('r3_penalized_dlnm',len(fitrows),12,model=seasonal,lag=lag,penalty=lam)
    write_json(OUT/'audit/R3_upgrade_methods.json',{'layer2':'Paired common samples; same daily NOAA source permits calendar-month vs prior30d isolation; state-cluster covariance; 28/31d sensitivity','layer1':'Study adaptation: ridge exposure + first difference of linear-lag crossbasis coefficients, fixed penalties, HAC covariance. Time-stratified model profiles year-month-weekday nuisance intercepts analytically.','not_claimed':'No literal reproduction of full mgcv penalized-spline implementation; no causal mediation; no local injury-weather linkage; no significant-effect selection','sampling_uncertainty':'Hospital-PSU design-linearized coefficient covariance on prespecified lag3/lambda1 models, pooled hospital IDs and year-nested sensitivity, zero-domain roster retained. Design-only and temporal-model intervals reported separately, not combined. No case-level independent bootstrap.'})
def main():
    p=OUT/'processed/brfss_weather_windows.parquet';d=pd.read_parquet(p) if p.exists() else prepare_daily()
    layer2(d);layer1()
if __name__=='__main__':main()
