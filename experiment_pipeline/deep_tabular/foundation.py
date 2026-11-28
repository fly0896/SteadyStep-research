"""Official ICML2026 TabICLv2 with training-only survey-proportional contexts."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tabicl import TabICLClassifier
from deep_common import OUT,CFG,write_json,progress
from deep_prepare import FEATURES,get_data,get_split,source_frame
from deep_train import temperature_scale,calibrated

def input_frame(x,feature_set):
    x=x.copy();spec=FEATURES[feature_set]
    for col in spec['numeric']:
        x[col]=pd.to_numeric(x[col],errors='coerce').astype(float)
        if col in spec['log1p']:x[col]=np.log1p(x[col].where(x[col]>=0))
    for col in spec['categorical']:x[col]=x[col].astype(str).where(x[col].notna(),'<missing>')
    return x

def context(d,indices,size,seed):
    w=d.iloc[indices].weight.to_numpy(float);w=w/w.sum()
    return np.random.default_rng(seed).choice(indices,size=min(size,len(indices)),p=w,replace=False)

def classifier(seed,smoke=False):
    spec=CFG['tabicl'];path=OUT/'models/foundation_provenance.json'
    if not path.exists():
        from download_foundation import main
        main()
    record=json.loads(path.read_text(encoding='utf-8'))
    return TabICLClassifier(n_estimators=2 if smoke else spec['n_estimators'],batch_size=1,checkpoint_version=spec['checkpoint'],model_path=record['path'],allow_auto_download=False,device=CFG['device'],use_amp=spec['use_amp'],use_fa3=False,kv_cache=spec['kv_cache'],offload_mode='auto',random_state=seed,n_jobs=CFG['threads'],verbose=False)

def predict_batched(clf,x,tag):
    bs=CFG['tabicl']['query_batch_size'];out=[]
    for start in range(0,len(x),bs):
        out.append(clf.predict_proba(x.iloc[start:start+bs])[:,1]);progress('TabICLv2_inference',min(start+bs,len(x)),len(x),job=tag)
    return np.concatenate(out)

def run_job(feature_set,fold,smoke=False):
    d=get_data();x=input_frame(source_frame(d,feature_set),feature_set);split=get_split(d,fold);tag=f'{feature_set}__TabICLv2__fold{fold}';folder=OUT/'models'/tag;folder.mkdir(exist_ok=True)
    if smoke:
        ix=context(d,split['tune_train'],512,CFG['seed']);clf=classifier(CFG['seed'],True);start=time.perf_counter();clf.fit(x.iloc[ix],d.iloc[ix].fall.to_numpy('int64'));pp=predict_batched(clf,x.iloc[split['tune_validation'][:128]],tag+'_smoke')
        assert pp.shape==(128,) and np.isfinite(pp).all() and ((pp>=0)&(pp<=1)).all()
        write_json(OUT/'audit'/f'smoke_TabICLv2_{feature_set}.json',{'status':'passed','device':str(clf.device_),'model':'Official pretrained TabICLv2 checkpoint, not random weights','elapsed_seconds':time.perf_counter()-start,'test_labels_accessed':False});return
    trials=[]
    for n in CFG['tabicl']['context_candidates']:
        record=folder/f'context_{n}.json'
        if record.exists():trials.append(json.loads(record.read_text(encoding='utf-8')));continue
        ix=context(d,split['tune_train'],n,CFG['seed']+fold);clf=classifier(CFG['seed']+fold);progress('TabICLv2_context',0,1,job=tag,context_n=len(ix));start=time.perf_counter()
        clf.fit(x.iloc[ix],d.iloc[ix].fall.to_numpy('int64'));p=predict_batched(clf,x.iloc[split['tune_validation']],tag+'_inner')
        score=roc_auc_score(d.iloc[split['tune_validation']].fall,p,sample_weight=d.iloc[split['tune_validation']].weight)
        r={'context_size':n,'actual_context':len(ix),'inner_AUROC':float(score),'seconds':time.perf_counter()-start,'context_row_ids':d.iloc[ix].row_id.astype(int).tolist(),'validation':'Training-internal states only'};write_json(record,r);trials.append(r)
        del clf;gc.collect();torch.cuda.empty_cache()
    winner=max(trials,key=lambda q:q['inner_AUROC']);n=winner['context_size'];ix=context(d,split['refit_train'],n,CFG['seed']+1000+fold)
    clf=classifier(CFG['seed']+1000+fold);clf.fit(x.iloc[ix],d.iloc[ix].fall.to_numpy('int64'))
    pc=predict_batched(clf,x.iloc[split['calibration']],tag+'_calibration');pt=predict_batched(clf,x.iloc[split['test']],tag+'_test');t=temperature_scale(d.iloc[split['calibration']].fall,pc,d.iloc[split['calibration']].weight)
    write_json(folder/'selection.json',{'selected_context':n,'actual_context':len(ix),'context_sampling':CFG['tabicl']['context_sampling'],'temperature':t,'selection_used_test_labels':False,'context_row_ids':d.iloc[ix].row_id.astype(int).tolist(),'context_states':sorted(d.iloc[ix].state_fips.unique())})
    # Preserve the real context and checkpoint identity for reproducible inference.
    d.iloc[ix][['row_id','weight','fall']].to_parquet(folder/'context_manifest.parquet',index=False)
    clf.save(folder/'fitted_tabicl.pkl',save_model_weights=False,save_training_data=True,save_kv_cache=False)
    pred=[]
    for variant,p in [('Raw',pt),('Temperature scaling',calibrated(pt,t))]:
        z=d.iloc[split['test']][['row_id','state_fips','sex','age_group','income','weight']].copy();z['y']=d.iloc[split['test']].fall.to_numpy();z['p']=p;z['method']='TabICLv2';z['feature_set']=feature_set;z['fold']=fold;z['variant']=variant;pred.append(z)
    pd.concat(pred,ignore_index=True).to_parquet(OUT/'predictions'/f'{tag}.parquet',index=False)
    progress('job_finished',1,1,method='TabICLv2',feature_set=feature_set,fold=fold,status='completed')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--features',required=True);ap.add_argument('--fold',required=True,type=int);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run_job(a.features,a.fold,a.smoke)
