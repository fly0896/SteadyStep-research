"""National ecological distributed-lag nonlinear models and survey weather-behaviour models."""
import numpy as np
import pandas as pd
from patsy import dmatrix,build_design_matrices
from scipy.special import expit
from scipy.stats import norm
from common import CFG,OUT,frame,write_frame,save_table,progress,json_write
from survey import Design,fit,matrix

def crossbasis(temperature,lagmax):
    tb=dmatrix('cr(x, df=3, constraints="center") - 1',{'x':np.asarray(temperature)},return_type='dataframe')
    lb=np.column_stack([np.ones(lagmax+1),np.linspace(0,1,lagmax+1)])
    tbv=np.asarray(tb); cb=np.zeros((len(tbv),tbv.shape[1]*lb.shape[1]))
    cb[:lagmax]=np.nan
    for lag in range(lagmax+1):
        src=np.roll(tbv,lag,axis=0)
        cb+=np.einsum('ni,j->nij',src,lb[lag]).reshape(len(tbv),-1)
    return cb,tb.design_info,lb

def cumulative_curve(grid,reference,info,lb,beta,cov,prefix):
    b=np.asarray(build_design_matrices([info],{'x':grid})[0]);ref=np.asarray(build_design_matrices([info],{'x':[reference]})[0])[0]
    xx=np.einsum('ni,j->nij',b-ref,lb.sum(axis=0)).reshape(len(grid),-1)
    eta=xx@beta[:xx.shape[1]];se=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',xx,cov[:xx.shape[1],:xx.shape[1]],xx),0))
    return pd.DataFrame({'temperature':grid,'reference':reference,'RR':np.exp(eta),'lcl':np.exp(eta-1.96*se),'ucl':np.exp(eta+1.96*se),'covariance':prefix})

def time_fit(a,tag,exposure='tmax_c',weekly=False):
    lag=2 if weekly else CFG['analysis']['dlnm_lag_days']
    cb,info,lb=crossbasis(a[exposure],lag)
    time=np.arange(len(a))
    df=max(4,round((4 if weekly else CFG['analysis']['dlnm_time_df_per_year'])*len(a)/(52.18 if weekly else 365.25)))
    ts=np.asarray(dmatrix(f'cr(t,df={df},constraints="center")-1',{'t':time}))
    controls=['prcp_mm','snow_mm','aqi_pw','federal_holiday','covid_phe']
    c=a[controls].to_numpy(float)
    dow=np.empty((len(a),0)) if weekly else pd.get_dummies(a.date.dt.dayofweek,drop_first=True,dtype=float).to_numpy()
    x=np.column_stack([cb,np.ones(len(a)),ts,dow,c])
    names=[f'crossbasis{i}' for i in range(cb.shape[1])]+['Intercept']+[f'time{i}' for i in range(ts.shape[1])]+[f'dow{i}' for i in range(dow.shape[1])]+controls
    valid=np.isfinite(x).all(axis=1)
    # fit() initializes column0 as an intercept; here intercept is later, so initialize
    # using a leading intercept and restore coefficient order after fitting.
    order=[cb.shape[1]]+[i for i in range(x.shape[1]) if i!=cb.shape[1]]
    inv=np.argsort(order)
    des=Design(pd.DataFrame({'weight':np.ones(len(a)),'stratum':['days']*len(a),'psu':np.arange(len(a)).astype(str)}))
    out=[];curves=[]
    grid=np.linspace(a[exposure].quantile(.01),a[exposure].quantile(.99),120);reference=float(a[exposure].median())
    for outcome in ['weighted','n_raw']:
        tab,bb,_,mask=fit(des,x[:,order],a[outcome],valid,'poisson',[names[i] for i in order])
        beta=bb[inv];xx=x[mask];y=a.loc[mask,outcome].to_numpy();mu=np.exp(np.clip(xx@beta,-30,30))
        h=xx.T@(xx*mu[:,None]);hi=np.linalg.pinv(h)
        phi=float(np.sum((y-mu)**2/np.maximum(mu,1e-8))/max(1,len(y)-np.linalg.matrix_rank(xx)))
        quasi=hi*phi
        score=xx*(y-mu)[:,None];meat=score.T@score
        for k in range(1,8 if not weekly else 4):
            z=score[k:].T@score[:-k];meat+=(1-k/(8 if not weekly else 4))*(z+z.T)
        hac=hi@meat@hi
        tab=tab.set_index('term').loc[names].reset_index();tab['quasi_se']=np.sqrt(np.maximum(np.diag(quasi),0));tab['hac_se']=np.sqrt(np.maximum(np.diag(hac),0));tab['dispersion']=phi;tab['outcome']=outcome;tab['model']=tag;out.append(tab)
        for cov,covtag in [(quasi,'quasi_poisson'),(hac,'HAC_sensitivity')]:
            q=cumulative_curve(grid,reference,info,lb,beta,cov,covtag);q['model']=tag;q['outcome']=outcome;q['exposure']=exposure;q['lag_unit']='week' if weekly else 'day';curves.append(q)
    return out,curves

def layer1():
    wx=frame('weather_daily');daily=frame('neiss_daily');coefs=[];curves=[];decisions=[]
    primary=daily[daily.definition.eq('primary')]
    for scene in ['All']+sorted(set(primary.scene)-{'All'}):
        a=wx.merge(primary[primary.scene.eq(scene)][['date','n_raw','weighted']],on='date',how='left')
        a[['n_raw','weighted']]=a[['n_raw','weighted']].fillna(0)
        sparse=a.n_raw.mean()<CFG['analysis']['sparse_daily_threshold']
        decisions.append({'scene':scene,'mean_raw':a.n_raw.mean(),'zero_days':int(a.n_raw.eq(0).sum()),'primary_resolution':'weekly' if sparse else 'daily','rule':'mean daily raw count <5 -> weekly primary'})
        if a.n_raw.sum()<CFG['analysis']['dlnm_min_total_cases']:
            decisions[-1]['fit_status']='insufficient_total_cases_after_weekly_aggregation'
            decisions[-1]['diagnostic']='Fewer than200 raw events over7years; spline model unstable. No curve reported.'
            continue
        decisions[-1]['fit_status']='fitted'
        progress('R3_L1',len(decisions),len(set(primary.scene)),f'{scene}: '+('weekly' if sparse else 'daily'))
        if sparse:
            a=a.set_index('date').resample('W-MON',closed='left',label='left').agg({'n_raw':'sum','weighted':'sum','tmax_c':'mean','prcp_mm':'mean','snow_mm':'mean','aqi_pw':'mean','federal_holiday':'max','covid_phe':'max','dow':'count'}).reset_index()
            a=a[a.dow.eq(7)].reset_index(drop=True)
        cc,cv=time_fit(a,scene,weekly=sparse)
        if not all(tab.converged.all() for tab in cc):
            decisions[-1]['fit_status']='nonconverged_not_reported'
            pd.concat(cc,ignore_index=True).to_csv(OUT/'audit'/f'DLNM_nonconverged_{scene.replace("/","_")}.csv',index=False)
            continue
        coefs+=cc;curves+=cv
    # Pre-specified overall apparent-temperature, legacy and keyword-definition sensitivity.
    for definition,exposure in [('primary','om_apparent_max'),('legacy_primary','tmax_c'),('sensitivity_union','tmax_c')]:
        a=wx.merge(daily[(daily.definition==definition)&daily.scene.eq('All')][['date','n_raw','weighted']],on='date',how='left')
        cc,cv=time_fit(a,f'All_{definition}_{exposure}',exposure);coefs+=cc;curves+=cv
    save_table(pd.concat(coefs,ignore_index=True),'TableS3_D L N M_coefficients'.replace(' ',''))
    save_table(pd.concat(curves,ignore_index=True),'Fig3_DLNM_curves');save_table(pd.DataFrame(decisions),'DLNM_sparsity_decisions')

def layer2():
    d=frame('brfss_full_design');clim=frame('state_month_climate')
    d=d.merge(clim[['state_fips','year','month','temperature_f','precipitation_in']],on=['state_fips','year','month'],how='left',validate='many_to_one')
    des=Design(d);d['temperature10f']=d.temperature_f/10
    rows=[];prob=[]
    cats={'age_group':['65–69','70–74','75–79','80+'],'sex':['Male','Female'],'burden':['0','1','2+'],'state_fips':sorted(d.loc[d.age65&d.temperature_f.notna(),'state_fips'].unique())}
    continuous=['temperature10f','precipitation_in','walk_difficulty','education','income','poor_health']
    x,names,valid=matrix(d,continuous,cats)
    for burden in ['1','2+']:
        x=np.column_stack([x,d.burden.eq(burden).astype(float)*d.temperature10f.fillna(0)])
        names.append(f'temperature10f:burden[{burden}]')
    for outcome in ['exercise','outdoor_proxy','outdoor_proxy_including_cycling','minutes_week']:
        mask=d.age65.to_numpy()&valid
        if outcome.startswith('outdoor') or outcome=='minutes_week':mask &= d.exercise.eq(1).to_numpy()
        if outcome=='minutes_week':
            # Minutes are skewed; log1p-Gaussian associations are a labelled sensitivity.
            yy=np.log1p(d.minutes_week);family='gaussian'
        else:yy=d[outcome];family='binomial'
        progress('R3_L2',len(rows),8,outcome)
        for covariance in ['survey_Taylor','state_cluster']:
            tab,beta,v,used=fit(des,x,yy,mask,family,names,extra_cluster=d.state_fips if covariance=='state_cluster' else None)
            tab['outcome']=outcome;tab['covariance']=covariance;rows.append(tab)
            if outcome=='outdoor_proxy' and covariance=='state_cluster':
                # Marginal standardized curves retain observed state and covariate mix.
                xx=x[used];ww=d.weight.to_numpy()[used];ww=ww/ww.sum();idx=names.index('temperature10f')
                refw=xx.copy()
                bidx=[names.index(f'burden[{b}]') for b in ['1','2+']]
                iidx=[names.index(f'temperature10f:burden[{b}]') for b in ['1','2+']]
                for burden in ['0','1','2+']:
                    for temp in np.linspace(d.loc[used,'temperature_f'].quantile(.05),d.loc[used,'temperature_f'].quantile(.95),80):
                        xx=refw.copy();xx[:,idx]=temp/10
                        for b,bi,ii in zip(['1','2+'],bidx,iidx):xx[:,bi]=float(burden==b);xx[:,ii]=temp/10*float(burden==b)
                        pp=expit(xx@beta);mean=float(ww@pp);grad=np.sum(xx*(ww*pp*(1-pp))[:,None],axis=0);se=np.sqrt(max(0,grad@v@grad))
                        prob.append({'burden':burden,'temperature_f':temp,'probability':mean,'lcl':max(0,mean-1.96*se),'ucl':min(1,mean+1.96*se),'outcome':'outdoor-type proxy among exercisers'})
    save_table(pd.concat(rows,ignore_index=True),'TableS3_weather_behaviour');save_table(pd.DataFrame(prob),'Fig3b_weather_probabilities')
    save_table(d.loc[d.age65].groupby(['state_fips','year','month'],dropna=False).agg(n=('row_id','size'),temperature_f=('temperature_f','first')).reset_index(),'climate_linkage_qa')
    json_write(OUT/'audit/R3_methods.json',{'layer1':'National temporal count associations, quasi-Poisson tensor crossbasis natural cubic exposure df3 x linear lag basis df2, lag0–3 days; sparse scenes weekly0–2 weeks','uncertainty':'Quasi-Poisson model covariance; Newey-West HAC sensitivity; NEISS sampling weights not treated as independent person counts','layer1_limitation':'No local geography; national weather index creates exposure misclassification. Ecological count association cannot establish whether exposure volume mediates the association.','layer2':'Survey-weighted state fixed-effects, burden x temperature, Taylor and state-cluster SE reported separately; actual outdoor location unobserved','plan_amendment':'No supported individual weather event linkage, no causal mediation claim, cycling-excluded main proxy, coding of full10 burden complete responses','layer2_temporal_limitation':'Interview-month average differs from the preceding 30-day activity recall window'})

def main():layer1();layer2()
if __name__=='__main__':main()
