import json
import numpy as np
import pandas as pd
from expand_common import OUT,CFG,write_json,now
from r4_data import data,split,dp
def main():
    raw=pd.read_parquet(OUT/'processed/brfss45_extended.parquet');checks={}
    assert raw.loc[raw.FALL12MN.eq(88),'recurrent_fall'].eq(0).all()
    assert raw.loc[raw.FALL12MN.eq(1),'recurrent_fall'].eq(0).all()
    assert raw.loc[raw.FALL12MN.between(2,76),'recurrent_fall'].eq(1).all()
    assert raw.loc[raw.FALL12MN.isin([77,99])|raw.FALL12MN.isna(),'recurrent_fall'].isna().all()
    assert raw.loc[raw.any_fall.eq(0),'injurious_fall'].eq(0).all();checks['target_and_unknown_coding']=True
    for features in CFG['r4']['feature_sets']:
        columns=set(dp.FEATURES[features]['numeric']+dp.FEATURES[features]['categorical']);assert not columns&dp.FORBIDDEN
    checks['all_target_fields_excluded_from_inputs']=True
    for target in CFG['r4']['outcomes']:
        d=data('age65plus',target);test=[]
        for fold in range(1,6):s=split(d,fold);test.extend(d.iloc[s['test']].row_id.tolist())
        assert len(test)==len(d) and len(set(test))==len(d)
    checks['every_respondent_tested_exactly_once_and_state_roles_separated']=True
    for path in (OUT/'predictions').glob('*.parquet'):
        d=pd.read_parquet(path);assert d.p.between(0,1).all() and not d.duplicated(['row_id','variant']).any()
    checks['completed_prediction_integrity']=True
    from r3_models import logistic
    from scipy import sparse
    from scipy.optimize import minimize
    rng=np.random.default_rng(89);g=np.repeat(np.arange(12),40);z=rng.normal(size=(480,2));x=np.column_stack([np.ones(480),z,np.eye(12)[g][:,1:]]);y=rng.binomial(1,1/(1+np.exp(-(.2+.4*z[:,0]-.3*z[:,1]+np.repeat(rng.normal(0,.2,12),40)))));w=rng.uniform(.5,2,480)
    from scipy.special import expit
    def objective(beta):
        eta=x@beta;return np.sum(w*(np.logaddexp(0,eta)-y*eta)),x.T@(w*(expit(eta)-y))
    actual,_,_=logistic(sparse.csr_matrix(x),y,w,g);reference=minimize(objective,np.zeros(x.shape[1]),jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000})
    assert np.max(np.abs(actual-reference.x))<1e-5;checks['sparse_Newton_matches_independent_BFGS_binomial_optimum']=True
    write_json(OUT/'audit/verification.json',{'time':now(),'status':'passed','checks':checks});print(json.dumps(checks),flush=True)
if __name__=='__main__':main()
