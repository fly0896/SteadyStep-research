import copy
import pandas as pd
import numpy as np
from expand_common import OUT,CFG
import deep_prepare as dp
BASE=copy.deepcopy(dp.FEATURES['clinical_detail'])
dp.FEATURES['function23']=copy.deepcopy(BASE);dp.FEATURES['function23']['categorical']+=['hearing_difficulty','vision_difficulty','cognitive_difficulty','alone_difficulty']
dp.FEATURES['extended28']=copy.deepcopy(dp.FEATURES['function23']);dp.FEATURES['extended28']['numeric']+=['physical_unhealthy_days','mental_unhealthy_days'];dp.FEATURES['extended28']['categorical']+=['education','income','marital_category']
dp.FORBIDDEN.update({'any_fall','recurrent_fall','injurious_fall'})
def data(population,target):
    d=pd.read_parquet(OUT/'processed/brfss45_extended.parquet');mask=d.age65 if population=='age65plus' else d.age45
    d=d[mask&d[target].notna()].copy().reset_index(drop=True);d['fall_original_any']=d['fall'];d['fall']=d[target]
    return d
def split(d,fold):
    s=dp.get_split(d,fold)
    for a in ['tune_train','tune_validation','calibration','test']:
        for b in ['tune_train','tune_validation','calibration','test']:
            if a!=b:assert not set(d.iloc[s[a]].state_fips)&set(d.iloc[s[b]].state_fips)
    assert len(np.unique(np.concatenate([s[k] for k in ['tune_train','tune_validation','calibration','test']])))==len(d)
    return s
