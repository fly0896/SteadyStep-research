"""Supplementary source-only neural foundation transport, no target-label fitting.

Added after v2 local-update results: adaptive exploratory supplement, not a new
untouched external confirmation. Both fixed source sampling rules are reported.
"""
import json,gc
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from tabicl import TabICLClassifier
import torch
from common import ROOT,BASE,V1,OUT,CFG,sha,now,table,write_json,progress
from train import foundation_frame
from metrics import draws,calculate

def main():
    d=pd.read_parquet(OUT/'processed_private/update_cohort.parquet');source=pd.read_parquet(V1/'processed_private/source_brfss_common12.parquet')
    spec=json.loads((OUT/'audit/feature_sets.json').read_text(encoding='utf-8'))['common12'];state=pd.read_csv(ROOT/'experiment_pipeline/charls_external_v1/source_state_roles.csv',dtype={'states':str})
    getstates=lambda role:state.loc[state.fold.eq(1)&state.role.eq(role),'states'].iloc[0].split(',')
    train=source[source.state_fips.isin(getstates('refit_train'))].copy();ca=source[source.state_fips.isin(getstates('calibration'))].copy()
    provenance=json.loads((ROOT/'experiment_pipeline/outputs/deep_tabular/models/foundation_provenance.json').read_text(encoding='utf-8'))
    protocol={'time':now(),'prior_v1_and_local_update_results_already_seen':True,'source_context_n':8192,'source_calibration_n':len(ca),'sampling_rules':['Source_survey_PPS','Source_covariate_PPS'],'covariate_matching':['agebin','sex','poor_health','walk_difficulty','adl_proxy'],'target_labels_enter_context_or_calibration':False,'claim':'Adaptive source-only exploratory model comparison; fixed previously chosen primary local-update analysis unchanged'}
    write_json(OUT/'audit/source_only_supplement_plan.json',protocol)
    xsrc=foundation_frame(train,spec);xcal=foundation_frame(ca,spec);xtarget=foundation_frame(d,spec)
    boot,gid=draws(d.communityID,1000,CFG['seed']);rows=[];preds=d[['ID','communityID','y']].copy()
    baseline,_=calculate(d.y,d.p,.5,boot,gid);rows.append(dict(baseline,method='Frozen_source_TabM',context_n=0,target_label_fitting=False));preds['Frozen_source_TabM']=d.p
    for i,name in enumerate(protocol['sampling_rules']):
        pth=OUT/'predictions_private'/f'{name}_source_only.npz'
        if pth.exists():p=np.load(pth)['p']
        else:
            weights=train.weight.to_numpy(float).copy()
            if name=='Source_covariate_PPS':
                a=train.copy();b=d.copy();a['agebin']=pd.cut(a.age,[64,69,74,79,120]).astype(str);b['agebin']=pd.cut(b.age,[64,69,74,79,120]).astype(str)
                logr=np.zeros(len(a))
                for col in protocol['covariate_matching']:
                    src=a[col].astype(str).fillna('<missing>');target=b[col].astype(str).fillna('<missing>')
                    sm=pd.DataFrame({'level':src,'weight':train.weight}).groupby('level').weight.sum();sm=sm/sm.sum();tm=target.value_counts(normalize=True)
                    ratio=src.map((tm+.005)/(sm+.005)).fillna(1.).to_numpy(float);logr+=np.log(np.maximum(ratio,1e-6))
                weights*=np.exp(np.clip(logr,-2.3,2.3))
            weights/=weights.sum();rng=np.random.default_rng(CFG['seed']+i+5000);ix=rng.choice(len(train),size=8192,replace=False,p=weights)
            model=TabICLClassifier(n_estimators=8,batch_size=1,model_path=provenance['path'],checkpoint_version=provenance['file'],allow_auto_download=False,device=CFG['device'],use_amp=True,use_fa3=False,kv_cache=True,offload_mode='auto',random_state=CFG['seed'],n_jobs=6,verbose=False)
            progress('source_only_foundation_context',i+1,2,method=name,context_n=len(ix));model.fit(xsrc.iloc[ix],train.iloc[ix].y.to_numpy('int64'))
            def predict(frame):return np.concatenate([model.predict_proba(frame.iloc[j:j+2048])[:,1] for j in range(0,len(frame),2048)])
            pc=predict(xcal);raw=predict(xtarget)
            # Source-weighted positive scale+intercept calibration, separate source states.
            z=logit(np.clip(pc,1e-6,1-1e-6));y=ca.y.to_numpy(float);w=ca.weight.to_numpy(float);w/=w.sum()
            def fn(v):
                sc=np.exp(v[0]);zz=sc*z+v[1];error=expit(zz)-y
                return w@(np.logaddexp(0,zz)-y*zz)+1e-3*(v@v),np.array([w@(error*sc*z),w@error])+2e-3*v
            fit=minimize(fn,[0.,0.],jac=True,bounds=[(-2.3,2.3),(-5,5)],method='L-BFGS-B');p=expit(np.exp(fit.x[0])*logit(np.clip(raw,1e-6,1-1e-6))+fit.x[1])
            np.savez_compressed(pth,p=p,source_calibration=pc,target_raw=raw)
            write_json(OUT/'audit'/f'{name}_source_context.json',{'context_source_row_ids':train.iloc[ix].row_id.tolist(),'calibration_source_states':getstates('calibration'),'source_calibration_parameters':fit.x.tolist(),'foundation_checkpoint_sha256':provenance['sha256'],'target_outcomes_used':False})
            del model;gc.collect();torch.cuda.empty_cache()
        row,_=calculate(d.y,p,.5,boot,gid);row.update(method=name,context_n=8192,target_label_fitting=False);rows.append(row);preds[name]=p
        progress('source_only_foundation_complete',i+1,2,method=name,AUROC=round(row['AUROC'],4))
    keep=['method','context_n','target_label_fitting','n','events','prevalence','mean_prediction']+[k for metric in ['AUROC','AUPRC','Brier'] for k in [metric,metric+'_lcl',metric+'_ucl']]
    table(pd.DataFrame(rows)[keep],'D07_source_only_foundation');preds.to_parquet(OUT/'predictions_private/source_only_predictions.parquet',index=False)
if __name__=='__main__':main()
