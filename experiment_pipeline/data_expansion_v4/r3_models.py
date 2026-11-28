"""Prespecified repeated-cross-section replication plus separate local heat-health study."""
import json,gc
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit,gammaln
from scipy.stats import t as tdist
from expand_common import OUT,CFG,save_table,write_json,progress
from r3_weather import penalized_poisson
def sparse_dummies(values):
    codes,levels=pd.factorize(values,sort=True);assert codes.min()>=0;n=len(values);k=len(levels)
    mat=sparse.csr_matrix((np.ones(n),(np.arange(n),codes)),shape=(n,k))[:,1:]
    return mat,list(levels[1:])
def basis(t):return np.column_stack([t/5,np.maximum(t-10,0)/5,np.maximum(t-25,0)/5])
def design(d,exposure='temp30'):
    variables=['temp30','rain30','hotdays30','exercise','age','sex','burden','education','income','walk_difficulty','poor_health','state_fips','month','survey_year']
    q=d.dropna(subset=variables).copy();q=q[q.temp30.between(-40,50)]
    b=basis(q.temp30.to_numpy()) if exposure=='temp30' else q.hotdays30.to_numpy()[:,None]/5
    cols=['temp_linear','temp_hinge10','temp_hinge25'] if exposure=='temp30' else ['hotdays_per5']
    bm=np.column_stack([b,b*q.burden.eq('1').to_numpy()[:,None],b*q.burden.eq('2+').to_numpy()[:,None]])
    terms=['Intercept']+cols+[c+':burden1' for c in cols]+[c+':burden2+' for c in cols]+['age_per10','rain_per100mm','walk_difficulty','poor_health','education','income']
    x=sparse.csr_matrix(np.column_stack([np.ones(len(q)),bm,q.age.to_numpy()/10,q.rain30.to_numpy()/100,q.walk_difficulty,q.poor_health,q.education,q.income]))
    for col in ['sex','burden','state_month','survey_year']:
        values=q.state_fips+'_'+q.month.astype(int).astype(str) if col=='state_month' else q[col]
        dummy,levels=sparse_dummies(values);x=sparse.hstack([x,dummy],format='csr');terms += [col+'['+str(v)+']' for v in levels]
    return q,x,terms,b.shape[1]
def logistic(x,y,w,clusters):
    w=np.asarray(w,float);w=w/w.mean();y=np.asarray(y,float);scale=w.sum();b=np.zeros(x.shape[1]);b[0]=np.log(np.average(y,weights=w)/(1-np.average(y,weights=w)))
    def objective(b):
        eta=x@b;mu=expit(eta);loss=np.sum(w*(np.logaddexp(0,eta)-y*eta))/scale;g=np.asarray(x.T@(w*(mu-y))).ravel()/scale
        return loss,g
    # Exact sparse Newton steps avoid slow quasi-Newton convergence with hundreds
    # of state-month nuisance intercepts. Tiny diagonal is numerical stabilization.
    from scipy.sparse.linalg import spsolve
    converged=False
    for iteration in range(60):
        eta=x@b;mu=expit(eta);h=x.T@x.multiply((w*mu*(1-mu))[:,None]);score=np.asarray(x.T@(w*(y-mu))).ravel();step=spsolve(h.tocsc()+sparse.eye(x.shape[1],format='csc')*1e-8,score)
        if not np.isfinite(step).all():raise RuntimeError('Nonfinite sparse Newton step')
        value,_=objective(b);factor=1.
        while factor>1/4096 and objective(b+factor*step)[0]>value+1e-12:factor/=2
        b+=factor*step
        if np.max(np.abs(factor*step))<1e-6:converged=True;break
    gradient=float(np.max(np.abs(objective(b)[1])))
    if not converged and gradient>2e-7:raise RuntimeError('Sparse Newton logistic not converged')
    mu=expit(x@b);h=(x.T@x.multiply((w*mu*(1-mu))[:,None])).toarray();bread=np.linalg.pinv(h,rcond=1e-10)
    gids=pd.factorize(clusters)[0];n=gids.max()+1;agg=sparse.csr_matrix((np.ones(len(gids)),(gids,np.arange(len(gids)))),shape=(n,len(gids)))
    scores=(agg@x.multiply((w*(y-mu))[:,None])).toarray();cov=bread@(scores.T@scores)@bread*n/(n-1)
    return b,cov,{'iterations':iteration+1,'converged':bool(converged or gradient<=2e-7),'gradient_max':gradient,'n_states':int(n)}
def brfss():
    d=pd.read_parquet(OUT/'processed/brfss_multi_weather.parquet');rows=[];models=[]
    # Shape/knots/contrasts are fixed in code before this new dataset is analyzed.
    specifications=[('development_2021_2024',d.survey_year.isin(CFG['r3']['development_years']),'temp30'),('replication_2025',d.survey_year.eq(2025),'temp30'),('development_hotdays',d.survey_year.isin(CFG['r3']['development_years']),'hotdays30'),('replication_hotdays',d.survey_year.eq(2025),'hotdays30')]+[(f'annual_{year}',d.survey_year.eq(year),'temp30') for year in CFG['brfss_years']]
    for i,(tag,mask,exposure) in enumerate(specifications):
        q,x,names,width=design(d[mask],exposure);weights=q.weight.to_numpy(float)
        # Equal total mass per survey year, still respecting relative survey weights within years.
        year_mass=q.groupby('survey_year').weight.transform('sum').to_numpy();weights=weights/year_mass
        b,cov,diag=logistic(x,q.exercise.to_numpy(),weights,q.state_fips);crit=tdist.ppf(.975,diag['n_states']-1)
        models.append({'specification':tag,'n':len(q),'events':int(q.exercise.sum()),'years':','.join(map(str,sorted(q.survey_year.unique()))),'exposure':exposure,**diag})
        if exposure=='temp30':
            for cold,hot in [(20,25),(20,30),(20,10)]:
                delta=basis(np.array([hot]))[0]-basis(np.array([cold]))[0]
                for burden in ['0','1','2+']:
                    v=np.zeros(len(b));v[1:1+width]=delta
                    if burden!='0':v[1+width*(1 if burden=='1' else 2):1+width*(2 if burden=='1' else 3)]=delta
                    eta=v@b;se=np.sqrt(max(v@cov@v,0));rows.append({'specification':tag,'exposure':exposure,'burden':burden,'reference_C':cold,'comparison_C':hot,'OR':np.exp(eta),'lcl':np.exp(eta-crit*se),'ucl':np.exp(eta+crit*se),'n':len(q),'interpretation':'General exercise participation, cross-sectional; not injury or causal mediation'})
        else:
            for burden in ['0','1','2+']:
                v=np.zeros(len(b));v[1]=1
                if burden!='0':v[2 if burden=='1' else 3]=1
                eta=v@b;se=np.sqrt(max(v@cov@v,0));rows.append({'specification':tag,'exposure':exposure,'burden':burden,'OR':np.exp(eta),'lcl':np.exp(eta-crit*se),'ucl':np.exp(eta+crit*se),'n':len(q),'interpretation':'5 extra days Tmax>32C in prior30 days; not person-level heat exposure'})
        save_table(pd.DataFrame(rows),'R3_multi_year_contrasts');save_table(pd.DataFrame(models),'R3_multi_year_models');progress('r3_multi_year_models',i+1,len(specifications),model=tag,n=len(q));del q,x;gc.collect()
    write_json(OUT/'audit/R3_multi_year_complete.json',{'status':'completed','fixed_contrasts_C':['25vs20','30vs20','10vs20'],'temperature_basis':'Piecewise linear fixed knots10 and25C; same basis in development and replication','controls':'State-by-month fixed effects, survey year, age, sex, common7 burden, education, income, walk difficulty, self-rated health; state-cluster SE','boundary':'Repeated independent cross sections; 2025 is a held-out survey year for effect replication. No individual followup or injury mechanism inference. Common7 differs from original10-condition burden.'})
def nyc():
    pieces=[]
    for year in CFG['r3']['nyc_years']:
        a=pd.read_csv(OUT/'downloads'/f'nyc_edheat{year}_live.csv');a['date']=pd.to_datetime(a.END_DATE);a['year']=year;a['count']=pd.to_numeric(a.HEAT_ED_VISIT_COUNT,errors='coerce');a['temperature_index_F']=pd.to_numeric(a.MAX_DAILY_TEMP,errors='coerce');pieces.append(a)
    d=pd.concat(pieces,ignore_index=True).sort_values('date');assert not d.date.duplicated().any();d=d.dropna(subset=['count','temperature_index_F']);assert d['count'].ge(0).all()
    d=d[d.date.dt.month.between(5,9)].reset_index(drop=True);d['doy']=d.date.dt.dayofyear;d['dow']=d.date.dt.dayofweek
    # Preserve summer segments: May1 cannot borrow a lag from the prior September.
    for lag in range(1,4):
        source=d.set_index('date').temperature_index_F;d[f'lag{lag}']=source.reindex(d.date-pd.Timedelta(days=lag)).to_numpy()
    valid=d[['lag1','lag2','lag3']].notna().all(1);d=d[valid].reset_index(drop=True)
    season=np.column_stack([np.sin(2*np.pi*d.doy/365.25),np.cos(2*np.pi*d.doy/365.25),np.sin(4*np.pi*d.doy/365.25),np.cos(4*np.pi*d.doy/365.25)])
    base=np.column_stack([np.ones(len(d)),(d.year-2021).to_numpy(),season,pd.get_dummies(d.dow,drop_first=True,dtype=float).to_numpy()]);t=d.temperature_index_F.to_numpy();lag=d[['lag1','lag2','lag3']].mean(1).to_numpy()
    weather=np.column_stack([(t-80)/10,np.maximum(t-80,0)/10,np.maximum(t-90,0)/10,(lag-80)/10]);x=np.column_stack([base,weather]);tr=d.year.lt(2025).to_numpy();te=d.year.eq(2025).to_numpy();y=d['count'].to_numpy();perf=[];coefs=[];pred=[]
    for name,xx in [('seasonal_baseline',base),('local_heat_model',x)]:
        b,cov,mse,ok=penalized_poisson(xx[tr],y[tr],np.zeros((xx.shape[1],xx.shape[1])))
        if not ok:raise RuntimeError('NYC count model did not converge')
        mu=np.exp(np.clip(xx[te]@b,-30,30));yy=y[te];deviance=2*np.mean(np.where(yy>0,yy*np.log(np.maximum(yy,1e-12)/mu),0)-(yy-mu))
        perf.append({'model':name,'train_years':'2021-2024','test_year':2025,'n_train_days':int(tr.sum()),'n_test_days':int(te.sum()),'MAE':float(np.mean(abs(yy-mu))),'RMSE':float(np.sqrt(np.mean((yy-mu)**2))),'Poisson_deviance':float(deviance),'observed_weather_not_forecasts':True,'population':'NYC all ages, heat syndrome ED visits, not exercise-specific'})
        pred.extend([{'model':name,'date':date,'observed':float(obs),'predicted':float(pp),'temperature_index_F':float(tt)} for date,obs,pp,tt in zip(d.loc[te,'date'],yy,mu,t[te])])
        if name=='local_heat_model':
            for tf in [85,90,95,100]:
                delta=np.array([(tf-80)/10,max(tf-80,0)/10,max(tf-90,0)/10,0.]);eta=delta@b[-4:];se=np.sqrt(max(delta@cov[-4:,-4:]@delta,0));coefs.append({'temperature_index_F':tf,'reference_F':80,'RR_same_day_holding_prior3d_constant':np.exp(eta),'lcl':np.exp(eta-1.96*se),'ucl':np.exp(eta+1.96*se),'data':'2021-2024 development, model-HAC uncertainty'})
    pred_df=pd.DataFrame(pred);save_table(pd.DataFrame(perf),'R3_NYC_temporal_holdout_performance');save_table(pred_df,'R3_NYC_holdout_predictions');save_table(pd.DataFrame(coefs),'R3_NYC_temperature_response');d.to_parquet(OUT/'processed/nyc_heat_daily.parquet',index=False)
    q=pred_df[pred_df.model.eq('seasonal_baseline')].sort_values('date');r=pred_df[pred_df.model.eq('local_heat_model')].sort_values('date');assert np.array_equal(q.date,r.date)
    yy=q.observed.to_numpy();p0=q.predicted.to_numpy();p1=r.predicted.to_numpy();dates=pd.to_datetime(q.date).to_numpy();block=7
    starts=[i for i in range(len(q)-block+1) if np.all(np.diff(dates[i:i+block])==np.timedelta64(1,'D'))];assert starts
    rng=np.random.default_rng(CFG['seed']);samples=[]
    for _ in range(2000):
        ix=np.concatenate([np.arange(i,i+block) for i in rng.choice(starts,int(np.ceil(len(q)/block)),replace=True)])[:len(q)]
        samples.append([np.mean(abs(yy[ix]-p1[ix]))-np.mean(abs(yy[ix]-p0[ix])),np.sqrt(np.mean((yy[ix]-p1[ix])**2))-np.sqrt(np.mean((yy[ix]-p0[ix])**2))])
    samples=np.array(samples);comparisons=[]
    for j,metric in enumerate(['MAE','RMSE']):
        a0=next(v[metric] for v in perf if v['model']=='seasonal_baseline');a1=next(v[metric] for v in perf if v['model']=='local_heat_model');l,u=np.quantile(samples[:,j],[.025,.975]);comparisons.append({'metric':metric,'delta_weather_minus_calendar':a1-a0,'lcl':l,'ucl':u,'point_error_reduction_percent':100*(1-a1/a0),'bootstrap':'Paired7-consecutive-day moving blocks,2000replicates; conditional on fitted models'})
    save_table(pd.DataFrame(comparisons),'R3_NYC_paired_error_changes')
    coverage=d.groupby('year').agg(n_days=('date','size'),start=('date','min'),end=('date','max'),observed_total=('count','sum')).reset_index();save_table(coverage,'R3_NYC_date_coverage')
    write_json(OUT/'audit/R3_NYC_complete.json',{'status':'completed','population':'All-age NYC suspected heat syndrome, not exercise-related older adults','period':'May-Sept2021-2025; first3 observed summer days excluded for unavailable lag; missing dates not assumed zero','exposure':'Official MAX_DAILY_TEMP=max(maximum temperature, maximum heat index), F; same-day and prior3d mean','holdout':'2025 not used for model fitting or tuning; temperature terms fixed','limitations':'Suspected syndrome, coding changes, provisional revisions; local station exposure; no ED-volume denominator; temporal evaluation uses realized weather, not forecasts; cannot be compared to old national NEISS RR as same estimand'})
    progress('nyc_heat_study_complete',1,1)
def main():
    if not (OUT/'audit/R3_NYC_complete.json').exists():nyc()
    if not (OUT/'audit/R3_multi_year_complete.json').exists():brfss()
if __name__=='__main__':main()
