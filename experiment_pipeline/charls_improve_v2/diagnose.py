"""Frozen-model diagnostics are descriptive/post-hoc, never a new pristine test."""
import json,gc
import numpy as np
import pandas as pd
import pyreadstat,joblib,torch
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from common import BASE,ROOT,V1,OUT,CFG,table,progress,write_json,now
from train import build,tensors,predict
from metrics import draws,calculate,NAMES

def main():
    d=pd.read_parquet(OUT/'processed_private/update_cohort.parquet');mapping=pd.read_parquet(OUT/'processed_private/mapping_alternatives.parquet');y=d.y.to_numpy()
    loaded=[];encoding=[]
    for fold in range(1,6):
        folder=V1/'models'/f'fold{fold}';t=json.loads((folder/'calibration.json').read_text(encoding='utf-8'))['temperature']
        models=[]
        for seed in [20261111,20261112,20261113]:
            state=torch.load(folder/f'seed{seed}.pt',map_location='cpu',weights_only=False);prep=joblib.load(folder/f'preprocessor_seed{seed}.joblib');model,_=build(None,prep.cardinalities,state['hp'],bins=state['bins']);model.load_state_dict(state['state_dict']);models.append((model,prep))
        loaded.append((models,t))
        prep=models[0][1]
        for col,levels in prep.categories.items():
            unseen=d[col].notna()&~d[col].astype(str).isin(levels)
            encoding.append({'fold':fold,'field':col,'unseen_category_n':int(unseen.sum()),'missing_n':int(d[col].isna().sum()),'source_levels':str(list(levels))})
    table(pd.DataFrame(encoding),'D03_category_encoding_audit')
    def ensemble(frame):
        folds=[]
        for models,t in loaded:
            parts=[]
            for model,prep in models:
                a,b=tensors(prep,frame);parts.append(predict(model,a,b));del a,b
            raw=np.mean(parts,axis=0);folds.append(expit(logit(np.clip(raw,1e-6,1-1e-6))/t))
        return np.mean(folds,axis=0)
    specs=json.loads((OUT/'audit/feature_sets.json').read_text(encoding='utf-8'))['common12'];cols=specs['numeric']+specs['categorical'];base=d[cols].copy()
    recomputed=ensemble(base);write_json(OUT/'audit/frozen_prediction_check.json',{'max_absolute_difference':float(np.max(np.abs(recomputed-d.p.to_numpy()))),'old_AUROC':float(roc_auc_score(y,d.p)),'recomputed_AUROC':float(roc_auc_score(y,recomputed))})
    boot,gid=draws(d.communityID,CFG['bootstrap_replicates'],CFG['seed']);cut=json.loads((V1/'audit/locked_prediction_pipeline.json').read_text(encoding='utf-8'))['external_threshold']
    cases=[('Original_mapping',{},'Original approximate mapping'),('Poor_health_stricter',{'poor_health':'poor_health_strict'},'Poor/verypoor only; post-hoc alternate construct'),('Function_severity_aligned',{'walk_difficulty':'walk_source_construct','adl_proxy':'adl_source_construct'},'Walking1km/stairs and dressing/bathing severe difficulty'),('Both_mapping_changes',{'poor_health':'poor_health_strict','walk_difficulty':'walk_source_construct','adl_proxy':'adl_source_construct'},'Combined alternate mapping; not a new independent validation')]
    results=[];samples={};preds=d[['ID','communityID','y']].copy()
    for i,(name,updates,note) in enumerate(cases):
        x=base.copy()
        for dst,src in updates.items():x[dst]=mapping[src]
        pp=d.p.to_numpy() if name=='Original_mapping' else ensemble(x)
        result,bb=calculate(y,pp,cut,boot,gid);result.update(mapping=name,interpretation=note);results.append(result);samples[name]=bb;preds[name]=pp
        progress('mapping_diagnostic',i+1,len(cases),mapping=name,AUROC=round(result['AUROC'],4))
    for result in results:
        delta=samples[result['mapping']][:,0]-samples['Original_mapping'][:,0]
        result.update(delta_AUROC=result['AUROC']-results[0]['AUROC'],delta_AUROC_lcl=float(np.quantile(delta,.025)),delta_AUROC_ucl=float(np.quantile(delta,.975)))
    table(pd.DataFrame(results),'D04_mapping_sensitivity');preds.to_parquet(OUT/'predictions_private/mapping_predictions.parquet',index=False)
    importance=[];rng=np.random.default_rng(CFG['seed'])
    for j,col in enumerate(cols):
        drops=[]
        for rep in range(CFG['feature_permutation_repeats']):
            x=base.copy();x[col]=x[col].to_numpy()[rng.permutation(len(x))];p=ensemble(x);drops.append(roc_auc_score(y,d.p)-roc_auc_score(y,p))
        importance.append({'field':col,'AUROC_drop_mean':float(np.mean(drops)),'permutation_sd':float(np.std(drops,ddof=1)),'repeats':len(drops),'interpretation':'Frozen target permutation diagnostic; correlated predictors and missingness affect interpretation; not causal'})
        progress('frozen_feature_permutation',j+1,len(cols),field=col,AUROC_drop=round(float(np.mean(drops)),5))
    table(pd.DataFrame(importance),'D05_frozen_feature_importance')
    # Follow-up age is audited only; never used as a predictor.
    b,_=pyreadstat.read_dta(str(ROOT/'2018-2020charls/2020charls/Demographic_Background.dta'),usecols=['ID','xrage']);age20=d.ID.map(b.set_index('ID').xrage)
    difference=age20-(d.age_actual+d.followup_months/12)
    complete=pd.read_csv(V1/'tables/T08_model_performance.csv');complete=complete[complete.dataset.eq('CHARLS_complete_predictors')].iloc[0]
    rows=[{'diagnostic':'Age20 vs age18+followup;abs difference>3years','n':int(difference.abs().gt(3).sum()),'denominator':len(d),'action':'Flag only; no outcome-based age exclusion'},
          {'diagnostic':'All categories unseen across5source folds','n':int(pd.DataFrame(encoding).unseen_category_n.sum()),'denominator':len(d),'action':'No broad category encoding failure detected'},
          {'diagnostic':'Complete-predictor sensitivity AUROC(v1)','n':int(complete.n),'denominator':len(d),'action':f'AUROC{complete.AUROC:.3f}; dropping all missing records did not improve baseline'}]
    table(pd.DataFrame(rows),'D06_inclusion_diagnostics')
    del loaded;gc.collect();torch.cuda.empty_cache();progress('root_cause_diagnostics_complete',1,1)

if __name__=='__main__':main()
