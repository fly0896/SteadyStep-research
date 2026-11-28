"""Recompute five fixed foundation contexts and verify saved predictions."""
import json
import numpy as np
import pandas as pd
from common import OUT,now,write_json,progress
from train import foundation,apply_cal
def main():
    d=pd.read_parquet(OUT/'processed_private/update_cohort.parquet')
    spec=json.loads((OUT/'audit/feature_sets.json').read_text(encoding='utf-8'))['enriched_history']
    roles=json.loads((OUT/'processed_private/fold_roles.json').read_text(encoding='utf-8'));audit=[]
    for fold in range(1,6):
        role={k:np.asarray(v,int) for k,v in roles[str(fold)].items()};folder=OUT/'models'/f'fold{fold}'/'Enriched_History_TabICLv2'
        pc,pt,score=foundation(d,role,spec,fold,folder)
        info=json.loads((folder/'selected.json').read_text(encoding='utf-8'))
        saved=pd.read_parquet(OUT/'predictions_private'/f'Enriched_History_TabICLv2__fold{fold}.parquet')
        p=apply_cal(pt,info['calibration_parameters']);delta=float(np.max(np.abs(p-saved.p.to_numpy())))
        assert np.allclose(p,saved.p,atol=2e-6),(fold,delta)
        assert abs(score-info['validation_AUROC'])<1e-7
        audit.append({'fold':fold,'max_prediction_difference':delta,'correct_context_n':len(role['refit']),'model_selection_or_results_changed':False})
    write_json(OUT/'audit/foundation_reproducibility.json',{'time':now(),'reason':'Recompute fixed public foundation model contexts and verify exact role isolation and prediction reproducibility; all indices serialized as full JSON lists.','folds':audit})
    progress('foundation_reproducibility_passed',5,5)
if __name__=='__main__':main()
