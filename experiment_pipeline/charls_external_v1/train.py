"""Source-only geographic selection/refitting; fixed ensemble scored on CHARLS.

Author architectures: TabM (ICLR2025), rtdl-num-embeddings PLE.
CHARLS labels do not enter loss, early stopping, calibration, or threshold selection.
"""
import gc, json, math, time, warnings
import joblib
import numpy as np
import pandas as pd
import torch
import tabm
import rtdl_num_embeddings as ne
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score,roc_curve
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit
from common import ROOT,OUT,CFG,Prep,now,sha,write_json,progress,table

torch.set_num_threads(CFG['threads']);torch.set_float32_matmul_precision('high')
DEV=CFG['device'];HP=CFG['hp']

def build(numeric,card,bins=None):
    if bins is None:
        bins=[]
        for c in numeric.T:
            levels=torch.unique(c)
            edges=torch.tensor([-1.,1.],device=c.device) if len(levels)<2 else torch.unique(torch.quantile(c,torch.linspace(0,1,min(HP['n_bins'],len(levels)-1)+1,device=c.device)))
            bins.append(edges.detach().cpu())
    else:bins=[torch.as_tensor(b,dtype=torch.float32) for b in bins]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The .*feature has just two bin edges.*')
        emb=ne.PiecewiseLinearEmbeddings(bins,d_embedding=HP['embedding_dim'],activation=False,version='B')
    model=tabm.TabM.make(n_num_features=len(bins),cat_cardinalities=card,d_out=1,num_embeddings=emb,n_blocks=HP['blocks'],d_block=HP['width'],dropout=HP['dropout'],k=HP['ensemble_k'])
    return model.to(DEV),bins
def tensor(prep,d):return [torch.as_tensor(a,device=DEV) for a in prep.transform(d)]
@torch.inference_mode()
def predict(model,x,c):
    model.eval();out=[]
    for i in range(0,len(x),CFG['predict_batch_size']):
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x[i:i+CFG['predict_batch_size']],c[i:i+CFG['predict_batch_size']])
        out.append(z.float().reshape(len(z),-1).sigmoid().mean(1).cpu().numpy())
    return np.concatenate(out)
def calibrated(p,t):return expit(logit(np.clip(p,1e-6,1-1e-6))/t)
def temperature(y,p,w):
    z=logit(np.clip(p,1e-6,1-1e-6));y=np.asarray(y);w=np.asarray(w)/np.mean(w)
    def loss(a):
        zz=z/np.exp(a)
        return np.mean(w*(np.logaddexp(0,zz)-y*zz))
    r=minimize_scalar(loss,bounds=(-3,3),method='bounded')
    return float(np.exp(r.x))
def split(d,fold):
    # Reuse historical state assignments without deserializing any old predictor.
    audit=pd.read_csv(__import__('common').BASE/'source_state_roles.csv',dtype={'states':str})
    states=lambda role:audit.loc[audit.fold.eq(fold)&audit.role.eq(role),'states'].iloc[0].split(',')
    tr=np.flatnonzero(d.state_fips.isin(states('refit_train')));ca=np.flatnonzero(d.state_fips.isin(states('calibration')));te=np.flatnonzero(d.state_fips.isin(states('test')))
    gs=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=CFG['seed']+fold)
    a,b=next(gs.split(tr,groups=d.iloc[tr].state_fips))
    roles={'selection_train':tr[a],'selection_validation':tr[b],'refit_train':tr,'calibration':ca,'test':te}
    assert len(np.unique(np.r_[tr,ca,te]))==len(d)
    sets=[set(d.iloc[ix].state_fips) for ix in [tr,ca,te]]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
    return roles
def fit(d,ix,seed,fold,validation=None,epochs=None):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed)
    prep=Prep().fit(d.iloc[ix]);xn,xc=tensor(prep,d.iloc[ix]);model,bins=build(xn,prep.cardinalities)
    y=torch.as_tensor(d.iloc[ix].y.to_numpy('float32'),device=DEV)
    weights=d.iloc[ix].weight.to_numpy('float32');w=torch.as_tensor(weights/weights.mean(),device=DEV)
    optimizer=torch.optim.AdamW(model.parameters(),lr=HP['lr'],weight_decay=HP['weight_decay'],fused=True)
    vx,vc=tensor(prep,d.iloc[validation]) if validation is not None else (None,None)
    best=-np.inf;best_epoch=0;stale=0;best_state=None;history=[];start=time.perf_counter()
    total=CFG['max_epochs'] if validation is not None else int(epochs)
    for ep in range(1,total+1):
        model.train();value=0.
        lr=HP['lr']*(.15+.85*.5*(1+math.cos(math.pi*(ep-1)/CFG['max_epochs'])))
        for g in optimizer.param_groups:g['lr']=lr
        for rows in torch.randperm(len(y),device=DEV).split(CFG['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=model(xn[rows],xc[rows])
            zz=z.float().reshape(len(rows),-1);yy=y[rows,None].expand_as(zz)
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(zz,yy,reduction='none').mean(1)*w[rows]).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();value+=float(loss.detach())*len(rows)
        row={'epoch':ep,'loss':value/len(y),'seconds':time.perf_counter()-start}
        if validation is not None:
            pp=predict(model,vx,vc);score=float(roc_auc_score(d.iloc[validation].y,pp,sample_weight=d.iloc[validation].weight));row['inner_AUROC']=score
            if score>best+1e-5:
                best=score;best_epoch=ep;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
        history.append(row)
        if ep==1 or ep%5==0:progress('source_neural_training',ep,total,fold=fold,seed=seed,phase='epoch_selection' if validation is not None else 'refit',loss=round(row['loss'],6),inner_AUROC=row.get('inner_AUROC'),seconds=round(row['seconds'],1))
        if validation is not None and stale>=CFG['patience']:break
    if validation is not None:model.load_state_dict(best_state)
    result={'seed':seed,'selected_epoch':best_epoch if validation is not None else total,'inner_AUROC':best if validation is not None else None,'history':history,'seconds':time.perf_counter()-start}
    del xn,xc,y,w,optimizer,vx,vc;gc.collect();torch.cuda.empty_cache()
    return model,prep,bins,result

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required by study instruction')
    d=pd.read_parquet(OUT/'processed_private/source_brfss_common12.parquet')
    ext=pd.read_parquet(OUT/'processed_private/charls_baseline_followup.parquet');ext=ext[ext.baseline_eligible].reset_index(drop=True)
    # Only these external columns reach prediction functions.
    extx=ext[CFG['numeric']+CFG['categorical']].copy()
    write_json(OUT/'audit/training_environment.json',{'time':now(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'n_source':len(d),'n_external_baseline':len(ext),'model':'TabM_PLE_common12','hp':HP,'target_labels_used_for_model_selection':False})
    oof=[];external=[];roles_audit=[];thresholds=[]
    for fold in range(1,6):
        roles=split(d,fold);folder=OUT/'models'/f'fold{fold}';folder.mkdir(exist_ok=True)
        for role,ix in roles.items():roles_audit.append({'fold':fold,'role':role,'n':len(ix),'states':','.join(sorted(d.iloc[ix].state_fips.unique()))})
        sel=folder/'selection.json'
        if sel.exists():winner=json.loads(sel.read_text(encoding='utf-8'))
        else:
            model,prep,bins,winner=fit(d,roles['selection_train'],CFG['seed']+fold*100,fold,validation=roles['selection_validation'])
            winner.update(rule='One predetermined HP configuration; epochs chosen only by source inner-state weightedAUROC',external_outcomes_used=False)
            write_json(sel,winner);del model,prep;gc.collect();torch.cuda.empty_cache()
        cals=[];tests=[];exts=[]
        for seed in CFG['refit_seeds']:
            path=folder/f'predictions_seed{seed}.npz'
            if path.exists():
                a=np.load(path);cals.append(a['calibration']);tests.append(a['test']);exts.append(a['external']);continue
            model,prep,bins,res=fit(d,roles['refit_train'],seed+fold,fold,epochs=winner['selected_epoch'])
            preds=[]
            for frame in [d.iloc[roles['calibration']],d.iloc[roles['test']],extx]:
                a,b=tensor(prep,frame);preds.append(predict(model,a,b));del a,b
            pc,pt,pe=preds;cals.append(pc);tests.append(pt);exts.append(pe)
            np.savez_compressed(path,calibration=pc,test=pt,external=pe)
            torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'bins':[b.tolist() for b in bins],'cardinalities':prep.cardinalities,'hp':HP,'model':'TabM_PLE_common12','features':CFG['numeric']+CFG['categorical'],'config_sha256':sha(__import__('common').BASE/'config.json')},folder/f'seed{seed}.pt')
            joblib.dump(prep,folder/f'preprocessor_seed{seed}.joblib');write_json(folder/f'refit_seed{seed}.json',res)
            del model,prep;gc.collect();torch.cuda.empty_cache()
            progress('source_seed_completed',(fold-1)*3+CFG['refit_seeds'].index(seed)+1,15,fold=fold,seed=seed)
        cp=np.mean(cals,axis=0);temperature_value=temperature(d.iloc[roles['calibration']].y,cp,d.iloc[roles['calibration']].weight)
        cp=calibrated(cp,temperature_value)
        fpr,tpr,thr=roc_curve(d.iloc[roles['calibration']].y,cp,sample_weight=d.iloc[roles['calibration']].weight)
        valid=np.flatnonzero((fpr<=.2)&np.isfinite(thr));ix=valid[np.argmax(tpr[valid])];threshold=float(thr[ix]);thresholds.append(threshold)
        write_json(folder/'calibration.json',{'temperature':temperature_value,'source_specificity80_threshold':threshold,'fit_data':'BRFSS calibration states only'})
        q=d.iloc[roles['test']][['row_id','state_fips','y','weight','age','sex']].copy();q['fold']=fold;q['p_raw']=np.mean(tests,axis=0);q['p']=calibrated(q.p_raw,temperature_value);oof.append(q)
        external.append(calibrated(np.mean(exts,axis=0),temperature_value))
        progress('source_fold_completed',fold,5,fold=fold)
    source=pd.concat(oof,ignore_index=True);assert source.row_id.is_unique and len(source)==len(d)
    source.to_parquet(OUT/'predictions_private/source_oof.parquet',index=False)
    ext['p']=np.mean(external,axis=0)
    for i,p in enumerate(external,1):ext[f'p_fold{i}']=p
    ext.to_parquet(OUT/'predictions_private/charls_predictions.parquet',index=False)
    table(pd.DataFrame(roles_audit),'T06_source_geographic_splits')
    write_json(OUT/'audit/locked_prediction_pipeline.json',{'time':now(),'external_threshold':float(np.mean(thresholds)),'fold_thresholds':thresholds,'ensemble':CFG['ensemble_rule'],'individual_external_predictions':'private; not included in shareable output zip','external_labels_used_for_model_fitting':False})
    progress('all_gpu_training_and_inference_complete',15,15)

if __name__=='__main__':main()
