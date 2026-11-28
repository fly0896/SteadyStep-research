"""Same geographic roles; selection sees inner states only, three refit seeds."""
import argparse,gc,json,time,math
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import roc_auc_score
from up_common import CFG,OUT,progress,write_json
from deep_prepare import get_data,get_split,source_frame,Preprocessor
from deep_train import temperature_scale,calibrated
from r4_models import build,mask_groups,losses,probs,TabR

torch.set_num_threads(CFG['threads']);torch.set_float32_matmul_precision('high')
N=CFG['r4'];DEV=CFG['device']
def tensor(prep,x):
    a,b=prep.transform(x);return torch.as_tensor(a,device=DEV),torch.as_tensor(b,device=DEV)
def aux_targets(d):
    recurrence=np.where(d.FALL12MN.between(1,76),d.FALL12MN.ge(2).astype(float),np.nan)
    return np.column_stack([d.injury_fall.to_numpy(),recurrence]).astype('float32')
@torch.inference_mode()
def predict(model,x,c,multi=False):
    model.eval();p=[]
    for i in range(0,len(x),N['predict_batch_size']):
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x[i:i+N['predict_batch_size']],c[i:i+N['predict_batch_size']])
        p.append(probs(z,multi).cpu().numpy())
    return np.concatenate(p)
def scarf_pretrain(model,x,c,w,hp):
    optimizer=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'])
    history=[];bs=N['batch_size']
    for epoch in range(N['scarf_pretrain_epochs']):
        model.train();total=0.
        for idx in torch.randperm(len(x),device=DEV).split(bs):
            if len(idx)<2:continue
            # Each corrupted cell is sampled from the empirical training marginal.
            xn=x[idx].clone();cn=c[idx].clone();mask=torch.rand_like(xn)<N['scarf_corruption_rate'];donor=torch.randint(len(x),xn.shape,device=DEV);xn=torch.where(mask,x[donor,torch.arange(x.shape[1],device=DEV)],xn)
            cmask=torch.rand(cn.shape,device=DEV)<N['scarf_corruption_rate'];cdonor=torch.randint(len(c),cn.shape,device=DEV);cn=torch.where(cmask,c[cdonor,torch.arange(c.shape[1],device=DEV)],cn)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):a=model.projector(model.encode(x[idx],c[idx]));b=model.projector(model.encode(xn,cn))
            z=torch.nn.functional.normalize(torch.cat([a,b]).float(),dim=1);sim=z@z.T/N['scarf_temperature'];sim.fill_diagonal_(-1e9);targets=(torch.arange(2*len(idx),device=DEV)+len(idx))%(2*len(idx))
            item=torch.nn.functional.cross_entropy(sim,targets,reduction='none');ww=torch.cat([w[idx],w[idx]]);loss=(item*ww).mean();loss.backward();optimizer.step();total+=float(loss.detach())*len(idx)
        history.append(total/len(x))
    return history
def train(d,x,split,method,features,hp,seed,select,epochs=None,smoke=False):
    torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
    tr=split['tune_train'] if select else split['refit_train'];va=split['tune_validation']
    prep=Preprocessor(features).fit(x.iloc[tr]);xn,xc=tensor(prep,x.iloc[tr]);y=torch.as_tensor(d.iloc[tr].fall.to_numpy('float32'),device=DEV)
    weights=d.iloc[tr].weight.to_numpy('float32');w=torch.as_tensor(weights/weights.mean(),device=DEV);aux=torch.as_tensor(aux_targets(d.iloc[tr]),device=DEV)
    vx,vc=tensor(prep,x.iloc[va]) if select else (None,None)
    model=build(method,xn,prep.cardinalities,hp).to(DEV);start=time.perf_counter();pretraining=[]
    if method=='SCARF_MLP':
        old=N['scarf_pretrain_epochs']
        if smoke:N['scarf_pretrain_epochs']=1
        pretraining=scarf_pretrain(model,xn,xc,w,hp);N['scarf_pretrain_epochs']=old
    optimizer=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'],fused=True)
    best=-np.inf;best_epoch=0;best_state=None;stale=0;history=[];multi=method.endswith('Multitask')
    total_epochs=2 if smoke else (N['max_epochs'] if select else max(1,int(epochs)))
    for epoch in range(1,total_epochs+1):
        model.train()
        if isinstance(model,TabR):model.set_bank(xn,xc,y)
        lr=hp['lr']*(.15+.85*.5*(1+math.cos(math.pi*(epoch-1)/N['max_epochs'])))
        for g in optimizer.param_groups:g['lr']=lr
        value=0.
        for idx in torch.randperm(len(y),device=DEV).split(N['batch_size']):
            a,b=(mask_groups(xn[idx],xc[idx],prep,probability=N['mask_probability']) if method=='TabM_PLE_Masked' else (xn[idx],xc[idx]))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=model(a,b,exclude=idx) if isinstance(model,TabR) else model(a,b)
            loss=(losses(z,y[idx],aux[idx] if multi else None,N['auxiliary_loss_weight'])*w[idx]).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();value+=float(loss.detach())*len(idx)
        row={'epoch':epoch,'loss':value/len(y),'seconds':time.perf_counter()-start}
        if select:
            model.eval()
            if isinstance(model,TabR):model.set_bank(xn,xc,y)
            p=predict(model,vx,vc,multi);score=float(roc_auc_score(d.iloc[va].fall,p,sample_weight=d.iloc[va].weight));row['inner_AUROC']=score
            if score>best+1e-5:best=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
        history.append(row)
        if epoch==1 or epoch%5==0:progress('r4_training',epoch,total_epochs,method=method,features=features,seed=seed,phase='inner_selection' if select else 'refit',**row)
        if select and stale>=N['patience']:break
    if select:model.load_state_dict(best_state)
    result={'selected_epoch':best_epoch if select else total_epochs,'inner_AUROC':best if select else None,'seconds':time.perf_counter()-start,'history':history,'pretrain_loss':pretraining,'seed':seed}
    # Bank remains training-only and is rebuilt with the final selected parameters.
    model.eval()
    if isinstance(model,TabR):model.set_bank(xn,xc,y)
    return model,prep,result
def run_job(method,features,fold,smoke=False):
    d=get_data();x=source_frame(d,features);split=get_split(d,fold);tag=f'{features}__{method}__fold{fold}'
    if smoke:
        rng=np.random.default_rng(CFG['seed']);split={k:rng.choice(v,min(len(v),1536 if 'train' in k else 512),replace=False) for k,v in split.items()}
    folder=OUT/'models'/tag;folder.mkdir(exist_ok=True);records=[]
    for i,hp in enumerate(N['hpo_trials'][:1] if smoke else N['hpo_trials']):
        path=folder/f'trial_{i}.json'
        if path.exists() and not smoke:records.append(json.loads(path.read_text(encoding='utf-8')));continue
        model,prep,res=train(d,x,split,method,features,hp,CFG['seed']+fold*100+i,True,smoke=smoke)
        row={'trial':i,'hp':hp,**res};records.append(row)
        if not smoke:write_json(path,row)
        del model;gc.collect();torch.cuda.empty_cache()
    if smoke:
        write_json(OUT/'audit'/f'smoke_{method}.json',{'status':'passed','test_labels_used':False,'seconds':records[0]['seconds']});return
    best=max(records,key=lambda r:r['inner_AUROC']);write_json(folder/'selection.json',{'rule':'Inner validation-state weighted AUROC only','winner':best,'test_labels_used':False})
    cal=[];test={s:[] for s in ['observed','activity','diagnosis','function']}
    for seed in N['refit_seeds']:
        cp=folder/f'seed_{seed}_predictions.npz'
        if cp.exists():
            z=np.load(cp);cal.append(z['calibration'])
            for scenario in test:test[scenario].append(z[scenario])
            continue
        model,prep,res=train(d,x,split,method,features,best['hp'],seed+fold,False,best['selected_epoch'])
        a,b=tensor(prep,x.iloc[split['calibration']]);pc=predict(model,a,b,method.endswith('Multitask'));cal.append(pc)
        a,b=tensor(prep,x.iloc[split['test']]);saved={'calibration':pc}
        for scenario in test:
            aa,bb=(a,b) if scenario=='observed' else mask_groups(a,b,prep,scenario)
            pp=predict(model,aa,bb,method.endswith('Multitask'));test[scenario].append(pp);saved[scenario]=pp
        np.savez_compressed(cp,**saved)
        torch.save({'state_dict':model.state_dict(),'hp':best['hp'],'method':method,'features':features,'epochs':best['selected_epoch'],'training_row_ids':d.iloc[split['refit_train']].row_id.to_numpy()},folder/f'seed_{seed}.pt')
        joblib.dump(prep,folder/f'preprocessor_{seed}.joblib');write_json(folder/f'refit_{seed}.json',res)
        del model,a,b,aa,bb;gc.collect();torch.cuda.empty_cache()
    pcal=np.mean(cal,axis=0);temperature=temperature_scale(d.iloc[split['calibration']].fall,pcal,d.iloc[split['calibration']].weight)
    write_json(folder/'calibration.json',{'temperature':temperature,'source':'Separate calibration states; observed features only'})
    rows=[]
    for scenario,parts in test.items():
        pp=np.mean(parts,axis=0)
        for variant,p in [('Raw',pp),('Temperature scaling',calibrated(pp,temperature))]:
            z=d.iloc[split['test']][['row_id','state_fips','sex','age_group','income','weight']].copy();z['y']=d.iloc[split['test']].fall.to_numpy();z['p']=p;z['method']=method;z['feature_set']=features;z['fold']=fold;z['variant']=variant;z['scenario']=scenario;rows.append(z)
    pd.concat(rows,ignore_index=True).to_parquet(OUT/'predictions'/f'{tag}.parquet',index=False)
    progress('r4_fold_completed',1,1,job=tag)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--method',required=True);ap.add_argument('--features',required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();run_job(a.method,a.features,a.fold,a.smoke)
