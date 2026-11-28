"""Freeze train/validation/calibration/test states and the two feature sets before fitting.

Outer test states exactly match the previous prediction experiment. Additional
within-training states are reserved for hyperparameters / stopping. Test labels
are never available to the trainer's selection function.
"""
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from deep_common import BASE,PARENT,OUT,CFG,write_json,save_table,now,progress
from common import frame,sha256

FEATURES={
 'compact9':{
  'numeric':['age','count_shared8','walk_difficulty','adl_proxy','frequency_ge1','frequency_ge3','poor_health'],
  'categorical':['sex','bmi_group'],
  'log1p':[]
 },
 'clinical_detail':{
  'numeric':['age','bmi','frequency_week','minutes_week','strength_frequency','count_shared8'],
  'categorical':['sex','walk_difficulty','adl_proxy','exercise','GENHLTH','dx_htn','dx_diabetes','dx_heart','dx_stroke','dx_copd','dx_arthritis','dx_cancer','dx_depression'],
  'log1p':['frequency_week','minutes_week','strength_frequency']
 }
}
FORBIDDEN={'fall','injury_fall','FALL12MN','FALLINJ5','row_id','weight','_LLCPWT','state_fips','_STATE','stratum','psu','_PSU','_STSTR','interview_date','year','month','IDATE'}

def get_data():
    d=frame('brfss65');return d.loc[d.fall.notna()].reset_index(drop=True)

def get_split(d,fold):
    roles = pd.read_csv(BASE / "source_state_roles.csv", dtype={"states": str})
    roles = roles.loc[roles.fold.eq(fold)].set_index("role").states.str.split(",")
    old = {"train_states": roles["refit_train"], "calibration_states": roles["calibration"], "test_states": roles["test"]}
    train=np.flatnonzero(d.state_fips.isin(old['train_states']));cal=np.flatnonzero(d.state_fips.isin(old['calibration_states']));test=np.flatnonzero(d.state_fips.isin(old['test_states']))
    inner=GroupShuffleSplit(n_splits=1,test_size=CFG['neural']['inner_validation_state_fraction'],random_state=CFG['seed']+fold)
    ii,iv=next(inner.split(train,groups=d.iloc[train].state_fips))
    return {'tune_train':train[ii],'tune_validation':train[iv],'refit_train':train,'calibration':cal,'test':test}

def source_frame(d,feature_set):
    spec=FEATURES[feature_set];cols=spec['numeric']+spec['categorical']
    if FORBIDDEN&set(cols):raise ValueError('Outcome/design leakage')
    x=d[cols].copy()
    if feature_set=='clinical_detail':
        x['GENHLTH']=pd.to_numeric(x.GENHLTH,errors='coerce').where(lambda s:s.between(1,5))
        x['minutes_week']=x.minutes_week.where(x.minutes_week.between(0,10080))
    return x

class Preprocessor:
    """Train-only median/scale/categories; explicit missing indicators for every numeric field."""
    def __init__(self,feature_set):self.feature_set=feature_set
    def _numeric(self,d):
        spec=FEATURES[self.feature_set];a=d[spec['numeric']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        for col in spec['log1p']:
            idx=spec['numeric'].index(col);a[:,idx]=np.log1p(np.where(a[:,idx]>=0,a[:,idx],np.nan))
        return a
    def fit(self,d):
        a=self._numeric(d);self.median=np.nanmedian(a,axis=0);self.median=np.nan_to_num(self.median)
        b=np.where(np.isfinite(a),a,self.median);self.mean=b.mean(axis=0);self.std=np.maximum(b.std(axis=0),1e-6)
        self.categories={}
        for col in FEATURES[self.feature_set]['categorical']:
            levels=sorted(d[col].dropna().astype(str).unique());self.categories[col]={v:i+2 for i,v in enumerate(levels)}
        self.cardinalities=[len(v)+2 for v in self.categories.values()]
        return self
    def transform(self,d):
        a=self._numeric(d);missing=~np.isfinite(a);a=np.where(missing,self.median,a)
        num=np.column_stack([(a-self.mean)/self.std,missing.astype(float)]).astype('float32')
        cat=np.column_stack([d[col].astype(str).map(mapping).fillna(0).where(d[col].notna(),1).to_numpy('int64') for col,mapping in self.categories.items()])
        return num,cat

def main():
    d=get_data();records=[];splits={};index=[]
    for fold in range(1,CFG['outer_folds']+1):
        s=get_split(d,fold);splits[str(fold)]={k:d.iloc[v].row_id.astype(int).tolist() for k,v in s.items()}
        roles=['tune_train','tune_validation','calibration','test']
        sets={k:set(d.iloc[s[k]].state_fips) for k in roles}
        for i,k in enumerate(roles):
            for other in roles[i+1:]:assert not sets[k]&sets[other]
        assert set(np.concatenate([s[k] for k in roles]))==set(range(len(d)))
        for role in s:
            records.append({'fold':fold,'role':role,'n':len(s[role]),'states':','.join(sorted(set(d.iloc[s[role]].state_fips)))})
        index += [{'row_id':int(d.iloc[i].row_id),'outer_fold':fold} for i in s['test']]
    assert len(index)==len(d) and len({r['row_id'] for r in index})==len(d)
    save_table(pd.DataFrame(records),'split_audit');save_table(pd.DataFrame(index),'outer_test_assignment')
    write_json(OUT/'audit/feature_sets.json',FEATURES)
    write_json(OUT/'audit/split_row_ids.json',splits)
    from importlib import metadata as md
    dependencies={p:md.version(p) for p in ['torch','tabm','rtdl-num-embeddings','rtdl-revisiting-models','tabicl','numpy','scipy','scikit-learn']}
    fingerprint=hashlib.sha256(((BASE/'config.json').read_text(encoding='utf-8')+sha256(PARENT/'outputs/processed/brfss65.parquet')).encode()).hexdigest()
    write_json(OUT/'audit/frozen_analysis_plan.json',{'frozen_at':now(),'fingerprint':fingerprint,'n':len(d),'feature_sets':FEATURES,'methods':CFG['methods'],'selection':'Every outer fold: tune/early-stop on disjoint training states; refit on previous full training states for selected epochs, calibrate on separate states; evaluate outer test once. No outer-label hyperparameter selection.','adaptive_reuse_limitation':'Previous outer results were observed in prior research iteration. This is repeated internal validation; independent external cohorts remain necessary.','weights':'Survey weights in neural loss and all evaluation; context sampling for TabICL proportional to weights without replacement (approximation, not exact weighted-likelihood training).','primary':'TabM_PLE, compact9','enriched_feature_limitation':'clinical_detail adds reported disease identities and activity-dose detail. Performance gains can reflect additional information; portability must be checked in external cohorts.','traditional_models':'Historical OOF predictions retained for comparison only; no new classical model fitting. Temperature scaling is neural post-processing.','sampling_CI':'State cluster paired bootstrap, conditional on fitted predictions, no model retraining in bootstrap.','expert_evaluation':'Deferred by explicit user instruction','dependencies':dependencies})
    (BASE/'requirements.lock.txt').write_text('\n'.join(f'{k}=={v}' for k,v in dependencies.items())+'\n',encoding='utf-8')
    progress('prepare',1,1,n=len(d),status='completed')

if __name__=='__main__':main()
