"""Nested community validation of neural model updating; preserve frozen v1."""
import gc,json,time,warnings,math
from copy import deepcopy
import numpy as np
import pandas as pd
import joblib
import torch
import tabm
import rtdl_num_embeddings as ne
from sklearn.metrics import roc_auc_score,roc_curve
from scipy.special import expit,logit
from scipy.optimize import minimize
from common import BASE,ROOT,V1,OUT,CFG,Prep,now,sha,write_json,progress,table

torch.set_num_threads(CFG['threads']);torch.set_float32_matmul_precision('high');DEV=CFG['device']
def build(x,card,hp,bins=None):
    if bins is None:
        bins=[]
        for c in x.T:
            u=torch.unique(c)
            z=torch.tensor([-1.,1.],device=c.device) if len(u)<2 else torch.unique(torch.quantile(c,torch.linspace(0,1,min(hp['n_bins'],len(u)-1)+1,device=c.device)))
            bins.append(z.detach().cpu())
    else:bins=[torch.as_tensor(v,dtype=torch.float32) for v in bins]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The .*feature has just two bin edges.*')
        embedding=ne.PiecewiseLinearEmbeddings(bins,d_embedding=hp['embedding_dim'],activation=False,version='B')
    model=tabm.TabM.make(n_num_features=len(bins),cat_cardinalities=card,d_out=1,num_embeddings=embedding,n_blocks=hp['blocks'],d_block=hp['width'],dropout=hp['dropout'],k=hp['ensemble_k']).to(DEV)
    return model,bins
def tensors(prep,d):return [torch.as_tensor(a,device=DEV) for a in prep.transform(d)]
@torch.inference_mode()
def predict(model,x,c):
    model.eval();parts=[]
    for j in range(0,len(x),1024):
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x[j:j+1024],c[j:j+1024])
        parts.append(z.float().reshape(len(z),-1).sigmoid().mean(1).cpu().numpy())
    return np.concatenate(parts)
def cal_fit(y,p):
    z=logit(np.clip(p,1e-6,1-1e-6));yy=np.asarray(y)
    def fn(v):
        scale=np.exp(v[0]);a=scale*z+v[1];error=expit(a)-yy
        value=np.mean(np.logaddexp(0,a)-yy*a)+1e-3*(v@v)
        grad=np.array([np.mean(error*scale*z),np.mean(error)])+2e-3*v
        return value,grad
    result=minimize(fn,[0.,0.],jac=True,bounds=[(-2.3,2.3),(-5,5)],method='L-BFGS-B')
    return [float(v) for v in result.x]
def apply_cal(p,pars):return expit(np.exp(pars[0])*logit(np.clip(p,1e-6,1-1e-6))+pars[1])
def thresholds(y,p):
    fpr,tpr,thr=roc_curve(y,p);ok=np.isfinite(thr)
    a=np.flatnonzero(ok&(fpr<=.2));b=np.flatnonzero(ok&(tpr>=.8))
    return {'specificity80':float(thr[a[np.argmax(tpr[a])]]),'sensitivity80':float(thr[b[np.argmin(fpr[b])]])}

def fit(d,rows,spec,hp,seed,model_name,fold,val=None,epochs=None,transfer=False):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed)
    if transfer:
        folder=V1/'models/fold1';checkpoint=torch.load(folder/'seed20261111.pt',map_location='cpu',weights_only=False)
        prep=joblib.load(folder/'preprocessor_seed20261111.joblib');x,c=tensors(prep,d.iloc[rows]);model,bins=build(x,prep.cardinalities,hp,bins=checkpoint['bins']);model.load_state_dict(checkpoint['state_dict'])
    else:
        prep=Prep(spec).fit(d.iloc[rows]);x,c=tensors(prep,d.iloc[rows]);model,bins=build(x,prep.cardinalities,hp)
    y=torch.as_tensor(d.iloc[rows].y.to_numpy('float32'),device=DEV)
    vx,vc=tensors(prep,d.iloc[val]) if val is not None else (None,None)
    optim=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'],fused=True)
    best=-np.inf;bestepoch=0;state=None;stale=0;history=[];start=time.perf_counter();total=CFG['max_epochs'] if val is not None else int(epochs)
    for ep in range(1,total+1):
        model.train();loss_sum=0.
        for ix in torch.randperm(len(y),device=DEV).split(CFG['batch_size']):
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x[ix],c[ix])
            zz=logits.float().reshape(len(ix),-1);yy=y[ix,None].expand_as(zz)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(zz,yy)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite neural loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step();loss_sum+=float(loss.detach())*len(ix)
        row={'epoch':ep,'loss':loss_sum/len(y)}
        if val is not None:
            pp=predict(model,vx,vc);auc=float(roc_auc_score(d.iloc[val].y,pp));row['validation_AUROC']=auc
            if auc>best+1e-5:best=auc;bestepoch=ep;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
        history.append(row)
        if ep==1 or ep%25==0:progress('local_neural_training',ep,total,model=model_name,fold=fold,seed=seed,phase='inner_selection' if val is not None else 'refit',loss=round(row['loss'],5),validation_AUROC=row.get('validation_AUROC'))
        if val is not None and stale>=CFG['patience']:break
    if val is not None:model.load_state_dict(state)
    result={'hp':hp,'selected_epoch':bestepoch if val is not None else total,'validation_AUROC':best if val is not None else None,'seconds':time.perf_counter()-start,'history':history,'seed':seed}
    del x,c,y,vx,vc,optim;gc.collect();torch.cuda.empty_cache()
    return model,prep,bins,result

def foundation_frame(d,spec):
    x=d[spec['numeric']+spec['categorical']].copy()
    for col in spec['numeric']:x[col]=pd.to_numeric(x[col],errors='coerce').astype(float)
    for col in spec['categorical']:x[col]=x[col].astype(str).where(x[col].notna(),'<missing>')
    return x
def foundation(d,role,spec,fold,folder):
    from tabicl import TabICLClassifier
    provenance=json.loads((ROOT/'experiment_pipeline/outputs/deep_tabular/models/foundation_provenance.json').read_text(encoding='utf-8'))
    def clf():return TabICLClassifier(n_estimators=CFG['tabicl_n_estimators'],batch_size=1,model_path=provenance['path'],checkpoint_version=provenance['file'],allow_auto_download=False,device=DEV,use_amp=True,use_fa3=False,kv_cache=True,offload_mode='auto',random_state=CFG['seed']+fold,n_jobs=CFG['threads'],verbose=False)
    x=foundation_frame(d,spec)
    progress('foundation_inner_context',fold,5,model='TabICLv2',context_n=len(role['fit']))
    model=clf();model.fit(x.iloc[role['fit']],d.iloc[role['fit']].y.to_numpy('int64'))
    pv=model.predict_proba(x.iloc[role['validation']])[:,1];score=float(roc_auc_score(d.iloc[role['validation']].y,pv));del model;gc.collect();torch.cuda.empty_cache()
    progress('foundation_refit_context',fold,5,context_n=len(role['refit']),validation_AUROC=score)
    model=clf();model.fit(x.iloc[role['refit']],d.iloc[role['refit']].y.to_numpy('int64'))
    cal=model.predict_proba(x.iloc[role['calibration']])[:,1];test=model.predict_proba(x.iloc[role['test']])[:,1]
    write_json(folder/'foundation_context.json',{'validation_AUROC':score,'context_positions':role['refit'].tolist(),'model_provenance':provenance,'training_labels':'Outer training contexts only; target test labels absent','pretraining':'Public synthetic-pretrained neural foundation model'})
    del model;gc.collect();torch.cuda.empty_cache()
    return cal,test,score

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    d=pd.read_parquet(OUT/'processed_private/update_cohort.parquet');specs=json.loads((OUT/'audit/feature_sets.json').read_text(encoding='utf-8'));rr=json.loads((OUT/'processed_private/fold_roles.json').read_text(encoding='utf-8'))
    provenance=json.loads((ROOT/'experiment_pipeline/outputs/deep_tabular/models/foundation_provenance.json').read_text(encoding='utf-8'))
    assert sha(provenance['path'])==provenance['sha256']
    write_json(OUT/'audit/GPU_environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'foundation':provenance,'scope':CFG['scope']})
    selections=[]
    for fold in range(1,6):
        role={k:np.asarray(v,int) for k,v in rr[str(fold)].items()}
        for model_name in CFG['models']:
            folder=OUT/'models'/f'fold{fold}'/model_name;folder.mkdir(parents=True,exist_ok=True)
            output=OUT/'predictions_private'/f'{model_name}__fold{fold}.parquet'
            family='common12' if '12_' in model_name else ('enriched_no_history' if 'NoHistory' in model_name else 'enriched_history');spec=specs[family]
            if output.exists():
                selections.append(json.loads((folder/'selected.json').read_text(encoding='utf-8')));continue
            if model_name.endswith('TabICLv2'):
                pc,pt,score=foundation(d,role,spec,fold,folder);selected={'model':model_name,'fold':fold,'family':family,'validation_AUROC':score,'rule':'Fixed public TabICLv2; no outer test labels'}
            else:
                selection=folder/'selection.json';transfer=model_name.startswith('Transfer')
                if selection.exists():winner=json.loads(selection.read_text(encoding='utf-8'))
                else:
                    if transfer:
                        old=torch.load(V1/'models/fold1/seed20261111.pt',map_location='cpu',weights_only=False)['hp'];grid=[dict(old,lr=lr) for lr in CFG['transfer_learning_rates']]
                    else:grid=CFG['hp_grid']
                    trials=[]
                    for j,hp in enumerate(grid):
                        model,prep,bins,result=fit(d,role['fit'],spec,hp,CFG['seed']+fold*100+j,model_name,fold,val=role['validation'],transfer=transfer)
                        trials.append(result);del model,prep;gc.collect();torch.cuda.empty_cache()
                    winner=max(trials,key=lambda r:r['validation_AUROC']);write_json(selection,dict(winner,trials=trials,selection_data='Inner validation communities only'))
                cals=[];tests=[]
                for seed in CFG['refit_seeds']:
                    cp=folder/f'seed{seed}.npz'
                    if cp.exists():z=np.load(cp);cals.append(z['calibration']);tests.append(z['test']);continue
                    model,prep,bins,res=fit(d,role['refit'],spec,winner['hp'],seed+fold,model_name,fold,epochs=winner['selected_epoch'],transfer=transfer)
                    preds=[]
                    for name in ['calibration','test']:
                        x,c=tensors(prep,d.iloc[role[name]]);preds.append(predict(model,x,c));del x,c
                    pc,pt=preds;cals.append(pc);tests.append(pt);np.savez_compressed(cp,calibration=pc,test=pt)
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'bins':[b.tolist() for b in bins],'hp':winner['hp'],'cardinalities':prep.cardinalities,'family':family,'source_transfer':transfer,'config_sha256':sha(BASE/'config.json')},folder/f'seed{seed}.pt')
                    joblib.dump(prep,folder/f'prep_seed{seed}.joblib');write_json(folder/f'refit_seed{seed}.json',res)
                    del model,prep;gc.collect();torch.cuda.empty_cache()
                pc=np.mean(cals,axis=0);pt=np.mean(tests,axis=0)
                selected={'model':model_name,'fold':fold,'family':family,'validation_AUROC':winner['validation_AUROC'],'hp':winner['hp'],'selected_epoch':winner['selected_epoch'],'outer_test_labels_used':False}
            pars=cal_fit(d.iloc[role['calibration']].y,pc);pc=apply_cal(pc,pars);pt=apply_cal(pt,pars);cut=thresholds(d.iloc[role['calibration']].y,pc)
            q=d.iloc[role['test']][['ID','communityID','y','sex','age_actual']].copy();q['p']=pt;q['fold']=fold;q['model']=model_name;q['threshold_spec80']=cut['specificity80'];q['threshold_sens80']=cut['sensitivity80']
            q.to_parquet(output,index=False);selected.update(calibration_parameters=pars,thresholds=cut);write_json(folder/'selected.json',selected);selections.append(selected)
            progress('updated_model_fold_complete',len(selections),5*len(CFG['models']),model=model_name,fold=fold)
        # This choice uses only inner validation scores, never this fold's test labels.
        candidates=[s for s in selections if s['fold']==fold];best=max(candidates,key=lambda s:s['validation_AUROC'])
        q=pd.read_parquet(OUT/'predictions_private'/f"{best['model']}__fold{fold}.parquet");q['selected_component']=best['model'];q['model']='Nested_selected'
        q.to_parquet(OUT/'predictions_private'/f'Nested_selected__fold{fold}.parquet',index=False)
    table(pd.DataFrame([{k:v for k,v in s.items() if k in ['model','fold','family','validation_AUROC','selected_epoch']} for s in selections]),'U03_inner_model_selection')
    progress('all_update_models_complete',25,25)

if __name__=='__main__':main()
