"""Climate interaction and correlated activity-outcome contrasts; all hypotheses retained."""
import gc,json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import expit
from scipy.stats import t as tdist,f as fdist
from context_common import CFG,OUT,GROUPS,save_table,write_json,progress,now

def weighted_quantile(x,q,w):
    x=np.asarray(x,float);w=np.asarray(w,float);ix=np.isfinite(x)&np.isfinite(w)&(w>0);x=x[ix];w=w[ix];order=np.argsort(x);x=x[order];w=w[order];return np.interp(q,(np.cumsum(w)-w/2)/w.sum(),x)
def weighted_mean_se(y,w,state):
    y=np.asarray(y,float);w=np.asarray(w,float);v=np.isfinite(y);y=y[v];w=w[v];s=np.asarray(state)[v];mu=float(np.average(y,weights=w));gids,idx=np.unique(s,return_inverse=True);u=np.bincount(idx,weights=w*(y-mu)/w.sum(),minlength=len(gids));se=np.sqrt(np.sum((u-u.mean())**2)*len(gids)/max(len(gids)-1,1));return mu,se,len(y),len(gids)
def dummy(values):
    codes,levels=pd.factorize(values,sort=True);assert (codes>=0).all();m=sparse.csr_matrix((np.ones(len(values)),(np.arange(len(values)),codes)),shape=(len(values),len(levels)))[:,1:];return m,list(levels[1:])
def basis(a,exposure):
    a=np.atleast_1d(np.asarray(a,float))
    return np.column_stack([np.minimum(a,0)/2,np.maximum(a,0)/2]) if exposure=='relative' else np.column_stack([a/5,np.maximum(a-10,0)/5,np.maximum(a-25,0)/5])
def block(q,exposure,variant,value=None):
    a=q.anomaly30_C.to_numpy() if exposure=='relative' else q.temp30.to_numpy();a=a if value is None else np.full(len(q),value);b=basis(a,exposure);names=['cold_anomaly','warm_anomaly'] if exposure=='relative' else ['temperature','hinge10','hinge25'];pieces=[b];terms=list(names);modifier_terms={}
    for name,mask in [('climate_Intermediate',q.climate_group.eq('Intermediate')),('climate_Warmer',q.climate_group.eq('Warmer'))]+([('burden1',q.burden.eq('1')),('burden2+',q.burden.eq('2+')),('walk',q.walk_difficulty.eq(1))] if variant=='vulnerability' else []):
        start=sum(p.shape[1] for p in pieces);pieces.append(b*np.asarray(mask)[:,None]);modifier_terms[name]=list(range(1+start,1+start+b.shape[1]));terms += [s+':'+name for s in names]
    return np.column_stack(pieces),terms,modifier_terms
def design(d,exposure='relative',variant='climate',outcomes=('exercise',)):
    required=['temp30','anomaly30_C','normal30_C','rain_anomaly100','age','sex','burden','walk_difficulty','poor_health','education','income','state_fips','month','survey_year','climate_group',*outcomes]
    q=d.dropna(subset=required).copy().reset_index(drop=True);wb,terms,mods=block(q,exposure,variant);names=['Intercept']+terms+['normal30_per10C','rain_anomaly_per100mm','age_per10','walk_difficulty','poor_health','education','income']
    z=np.column_stack([np.ones(len(q)),wb,q.normal30_C.to_numpy()/10,q.rain_anomaly100,q.age.to_numpy()/10,q.walk_difficulty,q.poor_health,q.education,q.income]);x=sparse.csr_matrix(z)
    for col in ['sex','burden','state_month','survey_year']:
        values=q.state_fips+'_'+q.month.astype(int).astype(str) if col=='state_month' else q[col];a,levels=dummy(values);x=sparse.hstack([x,a],format='csr');names += [col+'['+str(v)+']' for v in levels]
    return q,x,{'names':names,'n_weather':wb.shape[1],'mods':mods,'exposure':exposure,'variant':variant}
def weights_for(q):return (q.weight/q.groupby('survey_year').weight.transform('sum')).to_numpy(float)
def fit(x,y,w,state):
    y=np.asarray(y,float);w=np.asarray(w,float);w=w/w.mean();b=np.zeros(x.shape[1]);mu0=np.average(y,weights=w);b[0]=np.log(mu0/(1-mu0))
    def objective(b):
        eta=x@b;return np.sum(w*(np.logaddexp(0,eta)-y*eta))/w.sum()
    for iteration in range(60):
        mu=expit(x@b);h=x.T@x.multiply((w*mu*(1-mu))[:,None]);score=np.asarray(x.T@(w*(y-mu))).ravel();grad=np.max(abs(score))/w.sum()
        if grad<1e-9:break
        step=spsolve(h.tocsc()+sparse.eye(x.shape[1],format='csc')*1e-8,score)
        if not np.isfinite(step).all():raise RuntimeError('Nonfinite Newton step')
        old=objective(b);scale=1.
        while scale>1/4096 and objective(b+scale*step)>old+1e-12:scale/=2
        b+=scale*step
    mu=expit(x@b);score=np.asarray(x.T@(w*(y-mu))).ravel();gradient=float(np.max(abs(score))/w.sum())
    if gradient>2e-7:raise RuntimeError('Context model not converged')
    h=(x.T@x.multiply((w*mu*(1-mu))[:,None])).toarray();bread=np.linalg.pinv(h,rcond=1e-10)
    states,gid=np.unique(state,return_inverse=True);agg=sparse.csr_matrix((np.ones(len(gid)),(gid,np.arange(len(gid)))),shape=(len(states),len(gid)));scores=(agg@x.multiply((w*(y-mu))[:,None])).toarray();influence=scores@bread;influence-=influence.mean(0);cov=influence.T@influence*len(states)/(len(states)-1)
    return {'beta':b,'cov':cov,'influence':influence,'states':states,'iterations':iteration+1,'gradient':gradient,'n':len(y),'n_states':len(states)}
def wald(fitted,indices):
    if not indices:return np.nan,0
    ix=np.array(indices);b=fitted['beta'][ix];v=fitted['cov'][np.ix_(ix,ix)];rank=np.linalg.matrix_rank(v)
    if not rank:return np.nan,0
    stat=float(b@np.linalg.pinv(v)@b/rank);return float(fdist.sf(stat,rank,fitted['n_states']-1)),int(rank)
def bh(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);ix=np.flatnonzero(np.isfinite(p));order=ix[np.argsort(p[ix])]
    if len(order):out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return out
def supported(q,exposure,value):
    col='anomaly30_C' if exposure=='relative' else 'temp30';v=q[col].to_numpy();w=weights_for(q);lo,hi=weighted_quantile(v,CFG['support_quantiles'],w);close=np.abs(v-value)<=CFG['support_neighbourhood_C'];n=int(close.sum());states=q.loc[close,'state_fips'].nunique();ok=lo<=value<=hi and n>=CFG['support_min_n'] and states>=CFG['support_min_states'];return bool(ok),{'support_lcl':float(lo),'support_ucl':float(hi),'nearby_n':n,'nearby_states':int(states)}
def weather_vector(value,group,exposure,variant,burden='0',walk=0):
    q=pd.DataFrame({'climate_group':[group],'burden':[burden],'walk_difficulty':[walk],'temp30':[value],'anomaly30_C':[value]});return block(q,exposure,variant,value)[0][0]
def or_contrast(fitted,meta,group,reference,value,df,burden='0',walk=0):
    v=np.zeros(len(fitted['beta']));v[1:1+meta['n_weather']]=weather_vector(value,group,meta['exposure'],meta['variant'],burden,walk)-weather_vector(reference,group,meta['exposure'],meta['variant'],burden,walk);eta=float(v@fitted['beta']);se=np.sqrt(max(v@fitted['cov']@v,0));critical=tdist.ppf(.975,max(df,1));return {'OR':float(np.exp(eta)),'lcl':float(np.exp(eta-critical*se)),'ucl':float(np.exp(eta+critical*se)),'p':float(2*tdist.sf(abs(eta)/max(se,1e-15),max(df,1)))}
def standardized_change(q,x,fit0,meta,reference,value):
    w=weights_for(q);w=w/w.sum();wb0=block(q,meta['exposure'],meta['variant'],reference)[0];wb1=block(q,meta['exposure'],meta['variant'],value)[0];k=meta['n_weather'];xx0=sparse.hstack([x[:,:1],sparse.csr_matrix(wb0),x[:,1+k:]],format='csr');xx1=sparse.hstack([x[:,:1],sparse.csr_matrix(wb1),x[:,1+k:]],format='csr');p0=expit(xx0@fit0['beta']);p1=expit(xx1@fit0['beta']);grad=np.asarray(xx1.T@(w*p1*(1-p1))-xx0.T@(w*p0*(1-p0))).ravel();influence=fit0['influence']@grad;g=len(influence);rd=float(w@(p1-p0))
    # Include uncertainty in the empirical standardization distribution as well
    # as fitted coefficients, with their covariance retained through shared states.
    state_ids=pd.Index(fit0['states']).get_indexer(q.state_fips);assert (state_ids>=0).all()
    influence+=np.bincount(state_ids,weights=w*(p1-p0-rd),minlength=g);influence-=influence.mean()
    se=np.sqrt(influence@influence*g/(g-1));df=q.state_fips.nunique()-1;crit=tdist.ppf(.975,df);return {'reference_probability':float(w@p0),'comparison_probability':float(w@p1),'change_pp':rd*100,'lcl_pp':(rd-crit*se)*100,'ucl_pp':(rd+crit*se)*100,'state_influence':influence*100}
def descriptives(d,a2023):
    rows=[];support=[];modes=[];meaning=[]
    for phase,mask in [('2021-2024',d.survey_year.isin(CFG['development_years'])),('2025',d.survey_year.eq(2025))]:
        a=d[mask&d.anomaly30_C.notna()].copy();a['analysis_weight']=weights_for(a)
        for factor in ['climate_group','noaa_region']:
            for level,q in a.groupby(factor):
                valid=q.exercise.notna();mu,se,n,ns=weighted_mean_se(q.exercise,q.analysis_weight,q.state_fips);temp=weighted_quantile(q.temp30,[.05,.5,.95],q.analysis_weight);anomaly=weighted_quantile(q.anomaly30_C,[.05,.5,.95],q.analysis_weight)
                rows.append({'phase':phase,'factor':factor,'level':level,'n':len(q),'outcome_valid_n':n,'n_states':ns,'weighted_exercise':mu,'exercise_state_se':se,'temp_p05':temp[0],'temp_median':temp[1],'temp_p95':temp[2],'anomaly_p05':anomaly[0],'anomaly_median':anomaly[1],'anomaly_p95':anomaly[2]})
                if factor=='climate_group':
                    for exposure,values in [('relative',[-2,0,2]),('absolute',[10,20,25,30])]:
                        for value in values:ok,info=supported(q,exposure,value);support.append({'phase':phase,'climate_group':level,'exposure':exposure,'value_C':value,'supported':ok,**info})
                    for value in [10,20,25,30]:
                        h=q[np.abs(q.temp30-value)<=.5]
                        if len(h):
                            median=weighted_quantile(h.anomaly30_C,[.25,.5,.75],h.analysis_weight);meaning.append({'phase':phase,'climate_group':level,'absolute30d_temperature_C':value,'window_halfwidth_C':.5,'n':len(h),'n_states':h.state_fips.nunique(),'anomaly_q25_C':median[0],'anomaly_median_C':median[1],'anomaly_q75_C':median[2]})
    q=a2023[a2023.anomaly30_C.notna()&a2023.exercise.notna()].copy()
    for (climate,weather),g in q.groupby(['climate_group','weather_context']):
        for activity,h in g.groupby('activity_profile'):modes.append({'climate_group':climate,'weather_context':weather,'activity_profile':activity,'n':len(h),'cell_n':len(g),'weighted_fraction':h.weight.sum()/g.weight.sum()})
    vulnerability=[]
    for (climate,burden,walk),g in q.dropna(subset=['burden','walk_difficulty']).groupby(['climate_group','burden','walk_difficulty']):
        for outcome in ['exercise','primary_active_type','strength_ge2']:
            mu,se,n,ns=weighted_mean_se(g[outcome],g.weight,g.state_fips);crit=tdist.ppf(.975,max(ns-1,1));vulnerability.append({'climate_group':climate,'burden':burden,'walking_difficulty':walk,'outcome':outcome,'n':n,'n_states':ns,'weighted_probability':mu,'lcl':max(0,mu-crit*se),'ucl':min(1,mu+crit*se),'adjusted':False})
    save_table(pd.DataFrame(rows),'climate_profiles');save_table(pd.DataFrame(support),'exposure_support');save_table(pd.DataFrame(modes),'activity_composition_2023');save_table(pd.DataFrame(vulnerability),'vulnerability_profiles_2023');save_table(pd.DataFrame(meaning),'same_temperature_different_context')
def main():
    d=pd.read_parquet(OUT/'processed/multi_year_context.parquet');a2023=pd.read_parquet(OUT/'processed/activity2023_context.parquet');descriptives(d,a2023);rows=[];curves=[];models=[];tests=[];paired=[];risks=[];vulnerability=[]
    jobs=[(phase,mask,exposure,variant) for phase,mask in [('development',d.survey_year.isin(CFG['development_years'])),('replication2025',d.survey_year.eq(2025))] for exposure,variant in [('relative','climate'),('absolute','climate'),('relative','vulnerability')]]
    for ji,(phase,mask,exposure,variant) in enumerate(jobs):
        tag=f'{phase}_{exposure}_{variant}';q,x,meta=design(d[mask],exposure,variant);fitted=fit(x,q.exercise,weights_for(q),q.state_fips);models.append({'model':tag,'n':len(q),'states':fitted['n_states'],'iterations':fitted['iterations'],'gradient':fitted['gradient'],'converged':True})
        np.savez_compressed(OUT/'models'/f'{tag}.npz',beta=fitted['beta'],cov=fitted['cov'],influence=fitted['influence'],states=fitted['states']);write_json(OUT/'models'/f'{tag}.json',meta)
        for family,idx in [('climate',[i for key,ii in meta['mods'].items() if key.startswith('climate') for i in ii])]+([('burden',[i for key,ii in meta['mods'].items() if key.startswith('burden') for i in ii]),('walking',meta['mods'].get('walk',[]))] if variant=='vulnerability' else []):
            pv,rank=wald(fitted,idx);tests.append({'model':tag,'phase':phase,'exposure':exposure,'modifier':family,'p':pv,'rank':rank,'n_states':fitted['n_states'],'family':'multiyear_interaction_tests'})
        if variant=='climate':
            for group in GROUPS:
                sub=q[q.climate_group.eq(group)];df=sub.state_fips.nunique()-1;ref=0 if exposure=='relative' else 20
                contrasts=[(0,v) for v in CFG['anomaly_contrasts_C']] if exposure=='relative' else [(a,b) for a,b in CFG['absolute_contrasts_C']]
                for reference,value in contrasts:
                    ok0,s0=supported(sub,exposure,reference);ok1,s1=supported(sub,exposure,value);r={'model':tag,'phase':phase,'climate_group':group,'exposure':exposure,'reference':reference,'value':value,'n':len(sub),'n_states':sub.state_fips.nunique(),'supported':ok0 and ok1,'near_reference_n':s0['nearby_n'],'near_value_n':s1['nearby_n'],'near_value_states':s1['nearby_states']}
                    if ok0 and ok1:r.update(or_contrast(fitted,meta,group,reference,value,df))
                    rows.append(r)
                lo,hi=weighted_quantile(sub.anomaly30_C if exposure=='relative' else sub.temp30,CFG['support_quantiles'],weights_for(sub));okref,_=supported(sub,exposure,ref)
                if okref:
                    for value in np.linspace(lo,hi,61):
                        ok,_=supported(sub,exposure,value)
                        if ok:curves.append({'model':tag,'phase':phase,'climate_group':group,'exposure':exposure,'value':value,'reference':ref,**or_contrast(fitted,meta,group,ref,value,df)})
        if variant=='vulnerability':
            for group in GROUPS:
                for burden in ['0','1','2+']:
                    for walk in [0,1]:
                        sub=q[q.climate_group.eq(group)&q.burden.eq(burden)&q.walk_difficulty.eq(walk)];df=sub.state_fips.nunique()-1
                        if len(sub)<CFG['support_min_n']:continue
                        for value in CFG['anomaly_contrasts_C']:
                            ok0,_=supported(sub,'relative',0);ok1,_=supported(sub,'relative',value);r={'phase':phase,'climate_group':group,'burden':burden,'walking_difficulty':walk,'comparison_anomaly_C':value,'n':len(sub),'n_states':sub.state_fips.nunique(),'supported':ok0 and ok1}
                            if ok0 and ok1:r.update(or_contrast(fitted,meta,group,0,value,df,burden,walk))
                            vulnerability.append(r)
        save_table(pd.DataFrame(models),'model_diagnostics');save_table(pd.DataFrame(rows),'climate_temperature_contrasts');save_table(pd.DataFrame(curves),'climate_response_curves');save_table(pd.DataFrame(tests),'interaction_tests');save_table(pd.DataFrame(vulnerability),'health_modifier_contrasts');progress('climate_models',ji+1,len(jobs),model=tag,n=len(q));del q,x,fitted;gc.collect()
    # Same respondents and covariates for a valid cross-outcome comparison.
    q,x,meta=design(a2023,'relative','climate',('exercise','primary_active_type','strength_ge2'));fits={}
    for oi,outcome in enumerate(['exercise','primary_active_type','strength_ge2']):
        fitted=fit(x,q[outcome],weights_for(q),q.state_fips);fits[outcome]=fitted;pv,rank=wald(fitted,[i for key,ii in meta['mods'].items() if key.startswith('climate') for i in ii]);tests.append({'model':'activity2023_'+outcome,'phase':'2023_same_respondents','exposure':'relative','modifier':'climate','p':pv,'rank':rank,'n_states':fitted['n_states'],'family':'activity_climate_interaction_tests'});progress('activity_common_sample',oi+1,3,outcome=outcome,n=len(q))
    for group in GROUPS:
        ix=np.flatnonzero(q.climate_group.eq(group));sub=q.iloc[ix].reset_index(drop=True);xx=x[ix];df=sub.state_fips.nunique()-1;values={}
        for value in CFG['anomaly_contrasts_C']:
            ok0,_=supported(sub,'relative',0);ok1,_=supported(sub,'relative',value)
            if not (ok0 and ok1):continue
            for outcome,fitted in fits.items():
                r=standardized_change(sub,xx,fitted,meta,0,value);values[(outcome,value)]=r;risks.append({'outcome':outcome,'climate_group':group,'reference_anomaly_C':0,'comparison_anomaly_C':value,'common_n':len(sub),'n_states':sub.state_fips.nunique(),**{k:v for k,v in r.items() if k!='state_influence'}})
            for outcome in ['primary_active_type','strength_ge2']:
                a=values[(outcome,value)];b=values[('exercise',value)];assert np.array_equal(fits[outcome]['states'],fits['exercise']['states']);u=a['state_influence']-b['state_influence'];g=len(u);se=np.sqrt(u@u*g/(g-1));delta=a['change_pp']-b['change_pp'];crit=tdist.ppf(.975,df);pv=2*tdist.sf(abs(delta)/max(se,1e-15),df);paired.append({'climate_group':group,'comparison_anomaly_C':value,'contrast':outcome+' minus exercise','difference_in_changes_pp':delta,'lcl_pp':delta-crit*se,'ucl_pp':delta+crit*se,'p':pv,'common_n':len(sub),'covariance':'Joint delta method using matched state influences; no independent-outcome assumption'})
    tests=pd.DataFrame(tests)
    for family,ix in tests.groupby('family').groups.items():tests.loc[ix,'q_BH']=bh(tests.loc[ix,'p'])
    save_table(tests,'interaction_tests');save_table(pd.DataFrame(risks),'activity_probability_changes');paired=pd.DataFrame(paired)
    if len(paired):paired['q_BH']=bh(paired.p)
    save_table(paired,'activity_vs_participation_joint_tests');write_json(OUT/'audit/models_complete.json',{'time':now(),'status':'completed','multiyear_models':len(jobs),'activity_common_n':len(q),'outcomes':['exercise','primary_active_type','strength_ge2'],'CI':'Nominal state-cluster delta-method intervals; climate-specific contrasts use observed climate-group state-count minus1 degrees of freedom; overall interaction tests use pooled state-cluster F approximation','multiplicity':'BH q values within defined multiyear interaction, activity interaction, and joint-outcome-comparison families','not_claimed':'No individual adaptation, indoor substitution, causal mediation, or clinical safety threshold.'})
if __name__=='__main__':main()
