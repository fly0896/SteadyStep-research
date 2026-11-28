"""Comparison with immutable historical OOF predictions; nominal paired state CIs."""
import importlib.util,json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
from up_common import OUT,PARENT,CFG,save_table,write_json,progress,now
from deep_prepare import get_data
spec=importlib.util.spec_from_file_location('historical_eval',PARENT/'deep_tabular/evaluate.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
CachedMetrics=mod.CachedMetrics;calibration_diagnostic=mod.calibration_diagnostic
def main():
    paths=list((OUT/'predictions').glob('*.parquet'));new=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True) if paths else pd.DataFrame()
    if new.empty:return
    per_fold=[]
    for key,g in new[new.variant.eq('Raw')&new.scenario.eq('observed')].groupby(['method','feature_set','fold']):
        vals=CachedMetrics(g.y,g.p)(g.weight.to_numpy());per_fold.append(dict(zip(['method','feature_set','fold'],key))|dict(zip(['AUROC','AUPRC','Brier'],vals))|{'n':len(g)})
    save_table(pd.DataFrame(per_fold),'R4_completed_fold_performance')
    groups=[g for _,g in new.groupby(['method','feature_set']) if g.fold.nunique()==CFG['outer_folds']]
    if not groups:return
    new=pd.concat(groups,ignore_index=True);new['historical']=False
    legacy=pd.read_parquet(PARENT/'outputs/processed/R4_geographic_oof_predictions.parquet');legacy=legacy.rename(columns={'model':'method'});legacy['feature_set']='compact9'
    refs=[legacy[legacy.variant.eq('Raw')&legacy.method.eq('Logistic')]]
    for p in (PARENT/'outputs/deep_tabular/predictions').glob('*.parquet'):
        if any(s in p.name for s in ['__TabM__','__TabM_PLE__','__TabM_PLE_GroupDRO__']):
            a=pd.read_parquet(p);refs.append(a[a.variant.eq('Raw')])
    old=pd.concat(refs,ignore_index=True);old['scenario']='observed';old['historical']=True
    d=pd.concat([old,new],ignore_index=True);expected=get_data().sort_values('row_id');ids=expected.row_id.to_numpy();y=expected.fall.to_numpy();weights=expected.weight.to_numpy(float);states,gids=np.unique(expected.state_fips,return_inverse=True)
    rng=np.random.default_rng(CFG['seed']);draws=rng.multinomial(len(states),np.full(len(states),1/len(states)),size=CFG['bootstrap_replicates'])
    rows=[];boots={};points={};sub=[];roc=[];cal=[];dca=[]
    for key,g in d.groupby(['method','feature_set','scenario','variant']):
        if key[3]!='Raw' and key[2]!='observed':continue
        g=g.sort_values('row_id');assert len(g)==len(expected) and np.array_equal(g.row_id,ids) and np.array_equal(g.y,y) and np.allclose(g.weight,weights)
        assert g.p.between(0,1).all() and not g.row_id.duplicated().any()
        p=g.p.to_numpy();cache=CachedMetrics(y,p);point=np.array(cache(weights));assert abs(point[0]-roc_auc_score(y,p,sample_weight=weights))<1e-10
        boot=np.array([cache(weights*draw[gids]) for draw in draws]);boots[key]=boot;points[key]=point
        row=dict(zip(['method','feature_set','scenario','variant'],key));row.update(n=len(g),historical=bool(g.historical.iloc[0]))
        for j,name in enumerate(['AUROC','AUPRC','Brier']):row[name]=point[j];row[name+'_lcl'],row[name+'_ucl']=np.nanquantile(boot[:,j],[.025,.975])
        row['calibration_intercept'],row['calibration_slope']=calibration_diagnostic(y,p,weights);rows.append(row)
        progress('r4_paired_evaluation',len(rows),len(d.groupby(['method','feature_set','scenario','variant'])),key=str(key))
        if key[2]!='observed' or key[3]!='Raw':continue
        for group in ['state_fips','sex','age_group','income']:
            for level,idx in g.groupby(group,dropna=False).indices.items():
                idx=np.asarray(idx)
                if len(idx)<100 or len(np.unique(y[idx]))<2:continue
                vals=CachedMetrics(y[idx],p[idx])(weights[idx]);sub.append(dict(zip(['method','feature_set','scenario','variant'],key))|{'group':group,'level':str(level),'n':len(idx),'events':int(y[idx].sum())}|dict(zip(['AUROC','AUPRC','Brier'],vals)))
        fpr,tpr,_=roc_curve(y,p,sample_weight=weights);pick=np.linspace(0,len(fpr)-1,min(300,len(fpr))).astype(int)
        roc.extend([{'method':key[0],'feature_set':key[1],'fpr':fpr[i],'tpr':tpr[i]} for i in pick])
        bins=pd.qcut(p,10,labels=False,duplicates='drop')
        for bi in np.unique(bins):
            ix=bins==bi;cal.append({'method':key[0],'feature_set':key[1],'bin':int(bi),'predicted':np.average(p[ix],weights=weights[ix]),'observed':np.average(y[ix],weights=weights[ix])})
        prevalence=np.average(y,weights=weights)
        for threshold in np.linspace(.05,.6,112):
            ix=p>=threshold;tp=np.sum(weights*y*ix)/weights.sum();fp=np.sum(weights*(1-y)*ix)/weights.sum();dca.append({'method':key[0],'feature_set':key[1],'threshold':threshold,'net_benefit':tp-fp*threshold/(1-threshold),'treat_all':prevalence-(1-prevalence)*threshold/(1-threshold)})
    save_table(pd.DataFrame(rows),'R4_performance');save_table(pd.DataFrame(sub),'R4_subgroups');save_table(pd.DataFrame(roc),'R4_roc');save_table(pd.DataFrame(cal),'R4_calibration');save_table(pd.DataFrame(dca),'R4_decision_curves')
    comparisons=[]
    def contrast(a,b,label):
        if a not in boots or b not in boots:return
        delta=boots[a]-boots[b];row={'comparison':label,'candidate':a[0],'reference':b[0],'feature_set':a[1],'scenario':a[2],'variant':a[3]}
        for j,name in enumerate(['AUROC','AUPRC','Brier']):row['delta_'+name]=points[a][j]-points[b][j];row['delta_'+name+'_lcl'],row['delta_'+name+'_ucl']=np.nanquantile(delta[:,j],[.025,.975])
        comparisons.append(row)
    for features in ['compact9','clinical_detail']:
        contrast(('TabR',features,'observed','Raw'),('TabM',features,'observed','Raw'),'TabR vs prior same-input TabM')
        contrast(('TabR',features,'observed','Raw'),('Logistic','compact9','observed','Raw'),'TabR vs historical9 logistic; input change separately flagged')
    for method in ['TabR','TabM_PLE_control','TabM_PLE_Masked','SCARF_MLP','MLP_control','TabM_PLE_Multitask']:
        contrast((method,'clinical_detail','observed','Raw'),('TabM_PLE_GroupDRO','clinical_detail','observed','Raw'),'New method vs prior19 GroupDRO')
    for method in ['TabM_PLE_Masked','TabM_PLE_Multitask']:
        for scenario in ['observed','activity','diagnosis','function']:
            contrast((method,'clinical_detail',scenario,'Raw'),('TabM_PLE_control','clinical_detail',scenario,'Raw'),'Same-budget ablation vs unmodified TabM_PLE')
    contrast(('SCARF_MLP','clinical_detail','observed','Raw'),('MLP_control','clinical_detail','observed','Raw'),'SCARF pretraining ablation; same supervised backbone/budget')
    save_table(pd.DataFrame(comparisons),'R4_paired_comparisons')
    write_json(OUT/'evaluation_status.json',{'time':now(),'completed_model_feature_pairs':len(groups),'n':len(expected),'bootstrap':CFG['bootstrap_replicates'],'CI':'Nominal paired state-cluster bootstrap conditional on fixed model predictions; not training-repeat variance or multiple-testing adjusted. Internal test states previously observed; exploratory only.','external_validation':'awaiting authorized data; no prospective claim','masking':'Whole correlated groups, including disease count, masked together. Temperature calibrator fitted on observed calibration inputs, not separately retuned per missingness scenario.'})
if __name__=='__main__':main()
