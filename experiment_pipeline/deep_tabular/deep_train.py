"""Nested geographic selection and refitting on RTX3090. No classical predictors fitted."""
import argparse
import copy
import gc
import json
import math
import time
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score,log_loss
from deep_common import BASE,OUT,CFG,write_json,save_table,progress,now
from deep_prepare import get_data,get_split,source_frame,Preprocessor
from deep_models import make_model,individual_loss,probability,GroupDROLoss

torch.set_num_threads(CFG['threads'])
torch.set_float32_matmul_precision('high')

def seed_all(seed):
    torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)

def tensors(prep,x):
    a,b=prep.transform(x)
    return torch.as_tensor(a,device=CFG['device']),torch.as_tensor(b,device=CFG['device'])

@torch.inference_mode()
def predict(model,x_num,x_cat):
    model.eval();out=[];batch=CFG['neural']['predict_batch_size']
    for start in range(0,len(x_num),batch):
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x_num[start:start+batch],x_cat[start:start+batch])
        out.append(probability(logits).cpu().numpy())
    return np.concatenate(out)

def epoch_step(model,optimizer,xn,xc,y,w,group,dro):
    model.train();order=torch.randperm(len(y),device=xn.device);batch=CFG['neural']['batch_size'];total=0.
    for start in range(0,len(y),batch):
        idx=order[start:start+batch];optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(xn[idx],xc[idx])
        losses=individual_loss(logits,y[idx]);loss=dro(losses,w[idx],group[idx]) if dro else (losses*w[idx]).mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite neural training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['neural']['gradient_clip']);optimizer.step()
        total+=float(loss.detach())*len(idx)
    return total/len(y)

def train_run(d,x,split,method,feature_set,hp,seed,jobtag,select=True,epochs=None):
    seed_all(seed);tr=split['tune_train'] if select else split['refit_train'];va=split['tune_validation']
    prep=Preprocessor(feature_set).fit(x.iloc[tr]);xn,xc=tensors(prep,x.iloc[tr])
    yn=torch.as_tensor(d.iloc[tr].fall.to_numpy('float32'),device=CFG['device']);weights=d.iloc[tr].weight.to_numpy('float32');weights=weights/weights.mean();w=torch.as_tensor(weights,device=CFG['device'])
    gids=pd.factorize(d.iloc[tr].state_fips)[0];g=torch.as_tensor(gids,device=CFG['device'])
    vx,vc=tensors(prep,x.iloc[va]) if select else (None,None)
    model=make_model(method,xn,prep.cardinalities,hp).to(CFG['device'])
    # Standard AdamW regularization; 1-D affine/bias parameters are not decayed.
    decay=[p for p in model.parameters() if p.requires_grad and p.ndim>1];no_decay=[p for p in model.parameters() if p.requires_grad and p.ndim<=1]
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':hp['weight_decay']},{'params':no_decay,'weight_decay':0.}],lr=hp['lr'],fused=True)
    dro=GroupDROLoss(int(g.max())+1,CFG['device'],CFG['neural']['group_dro_mix'],CFG['neural']['group_dro_eta']) if 'GroupDRO' in method else None
    best=-np.inf;best_epoch=0;best_state=None;history=[];stale=0;start=time.perf_counter()
    total_epochs=CFG['neural']['max_epochs'] if select else max(1,int(epochs))
    for epoch in range(1,total_epochs+1):
        # No schedule inferred from test outcomes; mild cosine decay over the frozen run budget.
        lr=hp['lr']*(.15+.85*.5*(1+math.cos(math.pi*(epoch-1)/max(CFG['neural']['max_epochs'],1))))
        for param in optimizer.param_groups:param['lr']=lr
        loss=epoch_step(model,optimizer,xn,xc,yn,w,g,dro)
        row={'job':jobtag,'epoch':epoch,'loss':loss,'seconds':round(time.perf_counter()-start,3),'seed':seed,'phase':'selection' if select else 'refit'}
        if select:
            p=predict(model,vx,vc);score=roc_auc_score(d.iloc[va].fall,p,sample_weight=d.iloc[va].weight);row.update(inner_AUROC=float(score),inner_log_loss=float(log_loss(d.iloc[va].fall,p,sample_weight=d.iloc[va].weight)))
            if score>best+1e-5:
                best=float(score);best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
        history.append(row)
        if epoch==1 or epoch%5==0:progress('neural_training',epoch,total_epochs,job=jobtag,method=method,feature_set=feature_set,phase=row['phase'],train_loss=round(loss,6),inner_AUROC=row.get('inner_AUROC'),seconds=row['seconds'])
        if select and stale>=CFG['neural']['patience']:break
    if select:model.load_state_dict(best_state)
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    result={'selected_epoch':best_epoch if select else total_epochs,'inner_AUROC':best if select else None,'seed':seed,'parameters':int(sum(p.numel() for p in model.parameters())),'elapsed_seconds':time.perf_counter()-start,'history':history}
    del xn,xc,yn,w,g,optimizer,vx,vc;gc.collect();torch.cuda.empty_cache()
    return model,prep,state,result

def temperature_scale(y,p,w):
    # Neural temperature scaling, no second predictor and no test-label fitting.
    p=np.clip(p,1e-6,1-1e-6);logits=torch.as_tensor(np.log(p/(1-p)),device=CFG['device'],dtype=torch.float64)
    y=torch.as_tensor(np.asarray(y),device=CFG['device'],dtype=torch.float64);w=torch.as_tensor(np.asarray(w)/np.mean(w),device=CFG['device'],dtype=torch.float64)
    logt=torch.nn.Parameter(torch.zeros((),device=CFG['device'],dtype=torch.float64));optim=torch.optim.LBFGS([logt],lr=.3,max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        optim.zero_grad();temp=logt.exp().clamp(.1,10);loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits/temp,y,reduction='none')*w).mean();loss.backward();return loss
    optim.step(closure);return float(logt.exp().clamp(.1,10).detach())

def calibrated(p,t):
    from scipy.special import expit,logit
    return expit(logit(np.clip(p,1e-6,1-1e-6))/t)

def run_job(method,feature_set,fold,smoke=False):
    d=get_data();x=source_frame(d,feature_set);split=get_split(d,fold);tag=f'{feature_set}__{method}__fold{fold}'
    folder=OUT/'models'/tag;folder.mkdir(exist_ok=True);hpchoices=CFG['neural']['hpo_trials'];records=[]
    if smoke:
        # Software/runtime check only; no outer-test performance is computed.
        gen=np.random.default_rng(CFG['seed']);split={k:gen.choice(v,min(len(v),4096 if k in ['refit_train','tune_train'] else 1024),replace=False) for k,v in split.items()};hpchoices=hpchoices[:1]
    for trial,hp in enumerate(hpchoices):
        record_path=folder/f'trial_{trial}.json'
        if record_path.exists() and not smoke:
            records.append(json.loads(record_path.read_text(encoding='utf-8')));continue
        old=CFG['neural']['max_epochs'];oldpat=CFG['neural']['patience']
        if smoke:CFG['neural']['max_epochs']=2;CFG['neural']['patience']=2
        model,prep,state,result=train_run(d,x,split,method,feature_set,hp,CFG['seed']+fold*100+trial,f'{tag}_trial{trial}',select=True)
        CFG['neural']['max_epochs']=old;CFG['neural']['patience']=oldpat
        record={'trial':trial,'hyperparameters':hp,**result};records.append(record)
        if not smoke:write_json(record_path,record)
        del model;gc.collect();torch.cuda.empty_cache()
    winner=max(records,key=lambda r:r['inner_AUROC']);hp=winner['hyperparameters'];epochs=winner['selected_epoch']
    if smoke:
        write_json(OUT/'audit'/f'smoke_{method}_{feature_set}.json',{'status':'passed','mode':'software_smoke_only_not_outer_test_performance','gpu':torch.cuda.get_device_name(0),'epochs':epochs,'parameters':winner['parameters'],'elapsed_seconds':winner['elapsed_seconds']});return
    write_json(folder/'selection.json',{'rule':'Highest weighted AUROC in inner validation states only','selected_trial':winner['trial'],'selected_epochs':epochs,'hyperparameters':hp,'test_labels_used_for_selection':False})
    cal_predictions=[];test_predictions=[]
    for seed in CFG['neural']['refit_seeds']:
        cp=folder/f'seed_{seed}_predictions.npz'
        if cp.exists():
            z=np.load(cp);cal_predictions.append(z['calibration']);test_predictions.append(z['test']);continue
        model,prep,state,result=train_run(d,x,split,method,feature_set,hp,seed+fold,tag+f'_seed{seed}',select=False,epochs=epochs)
        cx,cc=tensors(prep,x.iloc[split['calibration']]);tx,tc=tensors(prep,x.iloc[split['test']]);pc=predict(model,cx,cc);pt=predict(model,tx,tc)
        np.savez_compressed(cp,calibration=pc,test=pt);cal_predictions.append(pc);test_predictions.append(pt)
        torch.save({'state_dict':state,'method':method,'feature_set':feature_set,'hp':hp,'seed':seed,'n_numeric':len(prep.median)*2,'cardinalities':prep.cardinalities,'epochs':epochs},folder/f'seed_{seed}.pt');joblib.dump(prep,folder/f'preprocessor_{seed}.joblib');write_json(folder/f'refit_{seed}.json',result)
        del model,cx,cc,tx,tc;gc.collect();torch.cuda.empty_cache()
    pcal=np.mean(cal_predictions,axis=0);ptest=np.mean(test_predictions,axis=0);temperature=temperature_scale(d.iloc[split['calibration']].fall,pcal,d.iloc[split['calibration']].weight)
    write_json(folder/'calibration.json',{'method':'Temperature scaling','temperature':temperature,'source':'Separate calibration states only','n_calibration':len(split['calibration'])})
    predictions=[]
    for variant,pp in [('Raw',ptest),('Temperature scaling',calibrated(ptest,temperature))]:
        z=d.iloc[split['test']][['row_id','state_fips','sex','age_group','income','weight']].copy();z['y']=d.iloc[split['test']].fall.to_numpy();z['p']=pp;z['method']=method;z['feature_set']=feature_set;z['fold']=fold;z['variant']=variant;predictions.append(z)
    pd.concat(predictions,ignore_index=True).to_parquet(OUT/'predictions'/f'{tag}.parquet',index=False)
    progress('job_finished',1,1,method=method,feature_set=feature_set,fold=fold,status='completed')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--method',required=True);ap.add_argument('--features',required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run_job(a.method,a.features,a.fold,a.smoke)
