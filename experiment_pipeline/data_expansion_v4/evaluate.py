"""Target-specific comparisons. Changing prevalence is never presented as algorithm gain."""
import json,importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from expand_common import OUT,PARENT,CFG,save_table,write_json,progress,now
from r4_data import data,split
spec=importlib.util.spec_from_file_location('fixed_oof_eval',PARENT/'deep_tabular/evaluate.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def main():
    paths=list((OUT/'predictions').glob('*.parquet'))
    if not paths:return
    d=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True);complete=[];foldrows=[]
    for key,g in d[d.variant.eq('Raw')].groupby(['population','outcome','feature_set','fold']):
        v=mod.CachedMetrics(g.y,g.p)(g.weight.to_numpy());foldrows.append(dict(zip(['population','outcome','feature_set','fold'],key))|dict(zip(['AUROC','AUPRC','Brier'],v))|{'n':len(g)})
    save_table(pd.DataFrame(foldrows),'R4_completed_fold_performance')
    for key,g in d.groupby(['population','outcome','feature_set']):
        if g.fold.nunique()==5:complete.append(g)
    if not complete:return
    d=pd.concat(complete,ignore_index=True);metrics=[];contrasts=[];subgroups=[];boot={};point={};calibration=[];decisions=[]
    for key,g in d.groupby(['population','outcome','feature_set','variant']):
        population,target,features,variant=key;expected=data(population,target).sort_values('row_id');g=g.sort_values('row_id');assert np.array_equal(expected.row_id,g.row_id) and np.array_equal(expected.fall,g.y) and np.allclose(expected.weight,g.weight)
        y=g.y.to_numpy(float);p=g.p.to_numpy(float);w=g.weight.to_numpy(float);prev=np.average(y,weights=w);baseline=prev*(1-prev);cache=mod.CachedMetrics(y,p);v=np.array(cache(w));point[key]=v
        states,gid=np.unique(g.state_fips,return_inverse=True);draws=np.random.default_rng(CFG['seed']).multinomial(len(states),np.full(len(states),1/len(states)),size=CFG['bootstrap_replicates']);samples=np.array([cache(w*draw[gid]) for draw in draws]);boot[key]=samples
        row=dict(zip(['population','outcome','feature_set','variant'],key));row.update(n=len(g),events=int(y.sum()),weighted_prevalence=prev,AUPRC_lift=v[1]/prev,Brier_skill=1-v[2]/baseline)
        for j,name in enumerate(['AUROC','AUPRC','Brier']):row[name]=v[j];row[name+'_lcl'],row[name+'_ucl']=np.nanquantile(samples[:,j],[.025,.975])
        row['calibration_intercept'],row['calibration_slope']=mod.calibration_diagnostic(y,p,w);metrics.append(row)
        if variant=='Raw':
            # Fit each classification threshold using calibration states only.
            tp=fp=fn=tn=0.;thresholds=[]
            for fold in range(1,6):
                s=split(expected.reset_index(drop=True),fold);cal=expected.reset_index(drop=True).iloc[s['calibration']]
                folder=OUT/'r4_tasks'/f'{population}__{target}'/'models'/f'{features}__TabM_PLE__fold{fold}'
                pp=np.mean([np.load(folder/f'seed_{seed}_predictions.npz')['calibration'] for seed in CFG['r4']['refit_seeds']],axis=0)
                fpr,tpr,thr=roc_curve(cal.fall,pp,sample_weight=cal.weight);valid=np.flatnonzero(fpr<=.2);ix=valid[np.argmax(tpr[valid])];threshold=float(thr[ix]);thresholds.append(threshold)
                q=g[g.fold.eq(fold)];pred=q.p.ge(threshold).to_numpy();yy=q.y.to_numpy();ww=q.weight.to_numpy();tp+=np.sum(ww*pred*yy);fp+=np.sum(ww*pred*(1-yy));fn+=np.sum(ww*~pred*yy);tn+=np.sum(ww*~pred*(1-yy))
            row.update(sensitivity_at_calibration_specificity80=tp/(tp+fn),test_specificity=tn/(tn+fp),PPV=tp/(tp+fp) if tp+fp else np.nan,calibration_thresholds=str(thresholds))
            for var in ['age_group','sex','income']:
                for level,ix in g.groupby(var,dropna=False).indices.items():
                    ix=np.asarray(ix)
                    if len(ix)<100 or len(np.unique(y[ix]))<2:continue
                    vals=mod.CachedMetrics(y[ix],p[ix])(w[ix]);subgroups.append(dict(zip(['population','outcome','feature_set','variant'],key))|{'group':var,'level':str(level),'n':len(ix),'events':int(y[ix].sum())}|dict(zip(['AUROC','AUPRC','Brier'],vals)))
            if population=='age45plus':
                ix=expected.age65.to_numpy();vals=mod.CachedMetrics(y[ix],p[ix])(w[ix]);subgroups.append(dict(zip(['population','outcome','feature_set','variant'],key))|{'group':'transfer65subset','level':'identical65plus_respondents','n':int(ix.sum()),'events':int(y[ix].sum())}|dict(zip(['AUROC','AUPRC','Brier'],vals)))
            bins=pd.qcut(p,10,labels=False,duplicates='drop')
            for bi in np.unique(bins):
                ix=bins==bi;calibration.append(dict(zip(['population','outcome','feature_set','variant'],key))|{'bin':int(bi),'predicted':np.average(p[ix],weights=w[ix]),'observed':np.average(y[ix],weights=w[ix])})
            for t in np.linspace(.02,.5,97):
                yes=p>=t;benefit=np.sum(w*y*yes)/w.sum()-np.sum(w*(1-y)*yes)/w.sum()*t/(1-t);decisions.append(dict(zip(['population','outcome','feature_set','variant'],key))|{'threshold':t,'net_benefit':benefit,'treat_all':prev-(1-prev)*t/(1-t)})
        progress('r4_evaluation',len(metrics),len(d.groupby(['population','outcome','feature_set','variant'])),outcome=target,features=features)
    for target in CFG['r4']['outcomes']:
        for features in ['function23','extended28']:
            a=('age65plus',target,features,'Raw');b=('age65plus',target,'clinical_detail','Raw')
            if a not in boot or b not in boot:continue
            delta=boot[a]-boot[b];row={'outcome':target,'candidate':features,'reference':'clinical_detail','population':'age65plus','same_target_and_test_subjects':True}
            for j,name in enumerate(['AUROC','AUPRC','Brier']):row['delta_'+name]=point[a][j]-point[b][j];row['delta_'+name+'_lcl'],row['delta_'+name+'_ucl']=np.nanquantile(delta[:,j],[.025,.975])
            contrasts.append(row)
    save_table(pd.DataFrame(metrics),'R4_performance');save_table(pd.DataFrame(contrasts),'R4_information_gain_paired');save_table(pd.DataFrame(subgroups),'R4_subgroups');save_table(pd.DataFrame(calibration),'R4_calibration');save_table(pd.DataFrame(decisions),'R4_decision_curves')
    write_json(OUT/'evaluation_status.json',{'time':now(),'complete_model_target_population_combinations':len(complete),'expected_combinations':10,'CI':'500 paired state-bootstrap resamples, nominal and conditional on trained predictions; not training variation or multiplicity-adjusted','target_comparison':'Different outcomes/populations have different prevalence and clinical meaning. No claim that their AUROCs rank algorithms. More informative features are compared within the same outcome and same individuals.','threshold':'Selected for80% specificity only on calibration states; resulting test specificity can differ','scope':'Retrospective cross-sectional classification, no prospective fall prediction validation'})
if __name__=='__main__':main()
