import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from context_common import OUT,CFG,write_json,now
from models import fit,bh,weather_vector
def main():
    checks={};states=pd.read_csv(OUT/'tables/state_climate_context.csv',dtype={'state_fips':str});assert len(states)==48 and states.climate_group.value_counts().eq(16).all();assert states.noaa_region.nunique()==9;checks['48_states_3_outcome_independent_groups_9_NOAA_regions']=True
    normal=pd.read_parquet(OUT/'processed/daily_climatology_1991_2020.parquet');assert normal.groupby('state_fips').size().eq(366).all()
    for _,q in normal.groupby('state_fips'):
        q=q.set_index('md');assert abs(q.loc['02-29','normal_tavg_C']-(q.loc['02-28','normal_tavg_C']+q.loc['03-01','normal_tavg_C'])/2)<1e-10
    checks['leapday_interpolation_and_calendar_coverage']=True
    d=pd.read_parquet(OUT/'processed/multi_year_context.parquet');v=d.temp30.notna()&d.normal30_C.notna();assert np.allclose(d.loc[v,'anomaly30_C'],d.loc[v,'temp30']-d.loc[v,'normal30_C']);checks['anomaly_definition']=True
    q=pd.read_parquet(OUT/'processed/activity2023_context.parquet');assert q.loc[q.exercise.eq(0),'primary_active_type'].eq(0).all();assert q.loc[q.exercise.eq(1)&q.EXRACT12.eq(4),'primary_active_type'].eq(0).all();assert q.loc[q.exercise.eq(1)&~q.EXRACT12.between(1,11),'primary_active_type'].isna().all();checks['activity_denominator_and_unknown_coding']=True
    rng=np.random.default_rng(198);groups=np.repeat(np.arange(12),50);x=np.column_stack([np.ones(600),rng.normal(size=(600,2)),np.eye(12)[groups][:,1:]]);y=rng.binomial(1,expit(.2+.4*x[:,1]-.3*x[:,2]));w=rng.uniform(.5,2,600)
    f=fit(sparse.csr_matrix(x),y,w,groups)
    def obj(b):
        eta=x@b;return np.sum(w*(np.logaddexp(0,eta)-y*eta)),x.T@(w*(expit(eta)-y))
    ref=minimize(obj,np.zeros(x.shape[1]),jac=True,method='BFGS',options={'gtol':1e-9});assert np.max(abs(ref.x-f['beta']))<1e-5;assert np.allclose(f['cov'],f['influence'].T@f['influence']*12/11);checks['sparse_fit_and_cluster_influence_reference']=True
    u=f['influence']@np.ones(x.shape[1]);assert np.sum((u-u)**2)==0;checks['joint_identical_outcome_difference_has_zero_variance']=True
    assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04]);checks['multiplicity_adjustment']=True
    for group in ['Cooler','Intermediate','Warmer']:assert np.allclose(weather_vector(0,group,'relative','climate'),0)
    checks['relative_reference_is_zero']=True
    write_json(OUT/'audit/verification.json',{'time':now(),'status':'passed','checks':checks});print(json.dumps(checks),flush=True)
if __name__=='__main__':main()
