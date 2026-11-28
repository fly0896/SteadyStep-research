"""Apply frozen R4 neural models on CUDA; outcome labels never enter agent prompts."""
import gc,json
import numpy as np
import pandas as pd
import torch,joblib
from v6_common import ROOT,OUT,CFG,sha,write_json,jsonl,progress,now
import r4_data
import deep_prepare as dp
from deep_models import make_model,probability
from deep_train import calibrated

@torch.inference_mode()
def predict(model,prep,frame):
    a,b=prep.transform(frame);parts=[]
    for start in range(0,len(a),1024):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=model(torch.as_tensor(a[start:start+1024],device=CFG['device']),torch.as_tensor(b[start:start+1024],device=CFG['device']))
        parts.append(probability(z).cpu().numpy())
    return np.concatenate(parts)

def quantile(values,weights,qs):
    order=np.argsort(values);v=np.asarray(values)[order];w=np.asarray(weights)[order]
    return np.interp(qs,(np.cumsum(w)-.5*w)/w.sum(),v)

def main():
    assert torch.cuda.is_available(),'CUDA is required'
    torch.set_num_threads(CFG['threads']);torch.set_float32_matmul_precision('high')
    spec=CFG['risk_bridge'];d=r4_data.data(spec['population'],spec['outcome'])
    climate=pd.read_csv(ROOT/'outputs/r3_context_v5/tables/state_climate_context.csv',dtype={'state_fips':str}).set_index('state_fips')
    eligible=d[d.state_fips.isin(climate.index)&d['sex'].notna()&d['activity'].notna()&d['walk_difficulty'].notna()&d['count_shared8'].notna()]
    sampled=eligible.sample(CFG['personas'],replace=True,weights='weight',random_state=CFG['seed']).copy().reset_index(drop=True)
    rng=np.random.default_rng(CFG['seed']);ages=[]
    for r in sampled.itertuples():
        old=int(r.age);low=65 if old<70 else 70 if old<75 else 75 if old<80 else 80
        ages.append(int(rng.integers(low,low+5 if low<80 else 90)))
    sampled['age']=np.minimum(ages,80);x=dp.source_frame(sampled,spec['feature_set'])
    scores=np.full(len(sampled),np.nan);tiers=np.full(len(sampled),'',dtype=object);folds=np.zeros(len(sampled),int);audits=[]
    source_folder=ROOT/'outputs/data_expansion_v4/r4_tasks/age65plus__any_fall/models'
    for fold in range(1,6):
        split=r4_data.split(d,fold);states=set(d.iloc[split['test']].state_fips);indices=np.flatnonzero(sampled.state_fips.isin(states));folder=source_folder/f'extended28__TabM_PLE__fold{fold}'
        assert not states&set(d.iloc[split['refit_train']].state_fips)
        test_parts=[];calibration=[];probes=[]
        # Rebuild numeric embeddings from the exact original training covariates.
        training=dp.source_frame(d.iloc[split['refit_train']],spec['feature_set'])
        probe_frame=dp.source_frame(d.iloc[split['test'][:32]],spec['feature_set'])
        original=pd.read_parquet(ROOT/f'outputs/data_expansion_v4/predictions/age65plus__any_fall__extended28__fold{fold}.parquet')
        for seed in spec['seeds']:
            path=folder/f'seed_{seed}.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            prep=joblib.load(folder/f'preprocessor_{seed}.joblib');train_num,_=prep.transform(training)
            model=make_model('TabM_PLE',torch.as_tensor(train_num,device=CFG['device']),prep.cardinalities,checkpoint['hp']).to(CFG['device'])
            model.load_state_dict(checkpoint['state_dict']);model.eval()
            if len(indices):test_parts.append(predict(model,prep,x.iloc[indices]))
            probes.append(predict(model,prep,probe_frame));calibration.append(np.load(folder/f'seed_{seed}_predictions.npz')['calibration'])
            audits.append(dict(fold=fold,seed=seed,checkpoint=str(path),checkpoint_sha256=sha(path),preprocessor_sha256=sha(folder/f'preprocessor_{seed}.joblib')))
            del model,checkpoint,prep,train_num;gc.collect();torch.cuda.empty_cache()
        probe_mean=np.mean(probes,axis=0);rows=original[original.variant.eq('Raw')].set_index('row_id')
        expected=rows.loc[d.iloc[split['test'][:32]].row_id,'p'].to_numpy()
        error=float(np.max(np.abs(expected-probe_mean)));assert error<2e-4,(fold,error)
        temperature=json.loads((folder/'calibration.json').read_text(encoding='utf-8'))['temperature']
        pcal=calibrated(np.mean(calibration,axis=0),temperature)
        cuts=quantile(pcal,d.iloc[split['calibration']].weight,[1/3,2/3])
        if len(indices):
            values=calibrated(np.mean(test_parts,axis=0),temperature);scores[indices]=values;folds[indices]=fold
            tiers[indices]=np.array(['lower','middle','upper'])[np.searchsorted(cuts,values)]
        audits.append(dict(fold=fold,held_out_states=sorted(states),calibration_states=sorted(set(d.iloc[split['calibration']].state_fips)),cuts=list(map(float,cuts)),probe_max_absolute_error=error))
        progress('R4_neural_bridge',fold,5,personas_scored=int(np.isfinite(scores).sum()))
    assert np.isfinite(scores).all() and (folds>0).all()
    features=sampled[dp.FEATURES[spec['feature_set']]['numeric']+dp.FEATURES[spec['feature_set']]['categorical']].copy()
    features.insert(0,'persona_id',[f'P{i+1:03d}' for i in range(len(sampled))]);features['research_score_private']=scores;features['heldout_fold']=folds
    features.to_parquet(OUT/'processed/persona_neural_features_PRIVATE.parquet',index=False)
    profiles=[]
    for i,r in sampled.iterrows():
        conditions=[col[3:] for col in dp.FEATURES['clinical_detail']['categorical'] if col.startswith('dx_') and r[col]==1]
        profiles.append(dict(id=f'P{i+1:03d}',persona_id=f'P{i+1:03d}',synthetic=True,synthetic_scope='Empirical joint-feature resampling with within-band age perturbation; no formal privacy guarantee',age=ages[i],sex=r.sex,conditions=conditions,walk_difficulty=int(r.walk_difficulty),hearing_difficulty=bool(r.hearing_difficulty==1),vision_difficulty=bool(r.vision_difficulty==1),cognitive_difficulty=bool(r.cognitive_difficulty==1),activity=str(r.activity),research_score_tier=str(tiers[i]),heldout_fold=int(folds[i]),climate_background=str(climate.loc[r.state_fips,'climate_group']),climate_source='External state1991–2020 baseline; not today\'s local weather',state_fips=str(r.state_fips)))
    jsonl(OUT/'processed/persona_profiles.jsonl',profiles)
    write_json(OUT/'audit/bridge_complete.json',dict(time=now(),status='passed',device=torch.cuda.get_device_name(0),n=len(profiles),models=audits,scope='Relative retrospective score only; test-state-excluded models; calibration-state tertile thresholds; no outcomes in LLM prompts; no new risk model fitting'))
if __name__=='__main__':main()
