import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
from scipy.special import logit,expit
from common import OUT,CFG,V1,now,table,write_json,progress
from train import cal_fit,apply_cal,thresholds
from metrics import NAMES,draws,calculate,calibration

def smooth(q,boot,gid):
    z=logit(np.clip(q.p.to_numpy(),1e-5,1-1e-5));grid=np.linspace(np.quantile(z,.01),np.quantile(z,.99),90);delta=z[:,None]-grid
    k=np.exp(-.5*(delta/.35)**2);yy=q.y.to_numpy()[:,None];g=int(gid.max()+1);parts=[]
    for a in [k,k*delta,k*delta**2,k*yy,k*delta*yy]:
        b=np.zeros((g,len(grid)));np.add.at(b,gid,a);parts.append(b)
    def estimate(a,b,c,d,e):return np.clip((c*d-b*e)/np.maximum(a*c-b*b,1e-12),0,1)
    point=estimate(*[a.sum(0) for a in parts]);samples=estimate(*[boot[:500]@a for a in parts])
    return pd.DataFrame({'predicted':expit(grid),'observed':point,'lcl':np.quantile(samples,.025,axis=0),'ucl':np.quantile(samples,.975,axis=0)})

def main():
    d=pd.read_parquet(OUT/'processed_private/update_cohort.parquet');rr=json.loads((OUT/'processed_private/fold_roles.json').read_text(encoding='utf-8'))
    boot,gid=draws(d.communityID,CFG['bootstrap_replicates'],CFG['seed']);ys=d.y.to_numpy();allpred={};roles={};selection=[]
    for name in CFG['models']+['Nested_selected']:
        q=pd.concat([pd.read_parquet(OUT/'predictions_private'/f'{name}__fold{f}.parquet') for f in range(1,6)],ignore_index=True)
        assert q.ID.is_unique and set(q.ID)==set(d.ID)
        q=q.set_index('ID').loc[d.ID].reset_index();assert np.array_equal(q.y,ys)
        allpred[name]=q
        if name=='Nested_selected':
            for fold,qf in q.groupby('fold'):selection.append({'fold':int(fold),'selected_component':qf.selected_component.iloc[0],'test_n':len(qf),'rule':'Inner-validation AUROC only; no outer-label selection'})
    old=d[['ID','communityID','y','sex','age_actual','p']].copy();old['model']='Frozen12_original';old['fold']=0
    threshold=json.loads((V1/'audit/locked_prediction_pipeline.json').read_text(encoding='utf-8'))['external_threshold'];old['threshold_spec80']=threshold;old['threshold_sens80']=threshold
    allpred={'Frozen12_original':old,**allpred}
    rethreshold=old.copy();rethreshold['model']='Frozen12_target_threshold';recal=old.copy();recal['model']='Frozen12_target_calibration'
    for fold in range(1,6):
        role=rr[str(fold)];ca=d.iloc[role['calibration']];test=np.asarray(role['test']);cut=thresholds(ca.y,ca.p);pars=cal_fit(ca.y,ca.p)
        for key in ['specificity80','sensitivity80']:
            col='threshold_spec80' if key=='specificity80' else 'threshold_sens80'
            rethreshold.loc[test,col]=cut[key]
        recal.loc[test,'p']=apply_cal(d.iloc[test].p,pars);pc=apply_cal(ca.p,pars);cc=thresholds(ca.y,pc)
        recal.loc[test,'threshold_spec80']=cc['specificity80'];recal.loc[test,'threshold_sens80']=cc['sensitivity80']
        rethreshold.loc[test,'fold']=fold;recal.loc[test,'fold']=fold
    allpred['Frozen12_target_threshold']=rethreshold;allpred['Frozen12_target_calibration']=recal
    results=[];samples={};trades=[];roc=[];pr=[];cal=[];foldrows=[]
    for i,(name,q) in enumerate(allpred.items()):
        row,bb=calculate(ys,q.p.to_numpy(),q.threshold_spec80.to_numpy(),boot,gid);samples[name]=bb
        row.update(model=name,scope='Original frozen external result' if name=='Frozen12_original' else 'Exploratory target updating; community nested validation')
        row['calibration_intercept'],row['calibration_slope']=calibration(ys,q.p)
        row['balanced_accuracy']=(row['sensitivity']+row['specificity'])/2;row['AUPRC_lift']=row['AUPRC']/row['prevalence']
        if name!='Frozen12_original':
            folds=[]
            for f,qf in q.groupby('fold'):
                auc=roc_auc_score(qf.y,qf.p);folds.append(auc);foldrows.append({'model':name,'fold':int(f),'n':len(qf),'events':int(qf.y.sum()),'AUROC':auc})
            row['macro_fold_AUROC']=np.mean(folds)
        results.append(row)
        for label,column in [('Calibration_specificity80','threshold_spec80'),('Calibration_sensitivity80','threshold_sens80')]:
            if name=='Frozen12_original' and label=='Calibration_sensitivity80':continue
            r,_=calculate(ys,q.p.to_numpy(),q[column].to_numpy(),boot[:500],gid);r.update(model=name,operating_point=label);trades.append(r)
        if name in ['Frozen12_original','Local12_TabM','Enriched_History_TabM','Enriched_History_TabICLv2','Nested_selected']:
            fpr,tpr,_=roc_curve(ys,q.p);ix=np.linspace(0,len(fpr)-1,min(400,len(fpr))).astype(int);roc.append(pd.DataFrame({'model':name,'fpr':fpr[ix],'tpr':tpr[ix]}))
            precision,recall,_=precision_recall_curve(ys,q.p);ix=np.linspace(0,len(recall)-1,min(400,len(recall))).astype(int);pr.append(pd.DataFrame({'model':name,'precision':precision[ix],'recall':recall[ix]}))
        if name in ['Frozen12_original','Nested_selected']:
            cc=smooth(q,boot,gid);cc['model']=name;cal.append(cc)
        progress('update_evaluation',i+1,len(allpred),model=name,AUROC=round(row['AUROC'],4),Brier=round(row['Brier'],4))
    table(pd.DataFrame(results),'U04_model_comparison');table(pd.DataFrame(trades),'U07_threshold_tradeoffs');table(pd.DataFrame(selection),'U08_nested_selected_components');table(pd.DataFrame(foldrows),'U10_outer_fold_performance')
    contrasts=[(n,'Frozen12_original') for n in allpred if n!='Frozen12_original']+[('Enriched_History_TabM','Enriched_NoHistory_TabM'),('Enriched_History_TabICLv2','Enriched_History_TabM')]
    points={r['model']:r for r in results};deltas=[]
    for candidate,reference in contrasts:
        delta=samples[candidate]-samples[reference];row={'candidate':candidate,'reference':reference,'n':len(d),'interval':'Paired community bootstrap; conditional on fitted crossvalidated predictions; exploratory'}
        for j,metric in enumerate(NAMES[:3]):row['delta_'+metric]=points[candidate][metric]-points[reference][metric];row['delta_'+metric+'_lcl'],row['delta_'+metric+'_ucl']=np.quantile(delta[:,j],[.025,.975])
        deltas.append(row)
    table(pd.DataFrame(deltas),'U05_paired_changes');table(pd.concat(roc,ignore_index=True),'plot_ROC');table(pd.concat(pr,ignore_index=True),'plot_PR');table(pd.concat(cal,ignore_index=True),'plot_calibration')
    subgroup=[]
    for name in ['Frozen12_original','Nested_selected','Enriched_History_TabM','Enriched_History_TabICLv2']:
        q=allpred[name]
        for variable in ['sex','age_group','baseline_fall']:
            for level,positions in d.groupby(variable,dropna=False).indices.items():
                if pd.isna(level) or len(positions)<150:continue
                positions=np.asarray(positions);qq=q.iloc[positions];ss,gg=draws(qq.communityID,500,CFG['seed']+100)
                r,_=calculate(qq.y,qq.p,qq.threshold_spec80,ss,gg);r.update(model=name,group=variable,level=str(level));subgroup.append(r)
    table(pd.DataFrame(subgroup),'U06_subgroup_comparison')
    # A clinical history ranking benchmark, not a fitted probabilistic classifier.
    history=d.baseline_fall.fillna(.5)
    table(pd.DataFrame([{'model':'Prior_fall_indicator_only','n':len(d),'AUROC':roc_auc_score(ys,history),'AUPRC':average_precision_score(ys,history),'Brier':np.nan,'interpretation':'Nonlearned ranking benchmark; unknown history assigned neutral0.5; not a risk probability'},
                        {'model':'Always_predict_no_fall','n':len(d),'accuracy':1-ys.mean(),'sensitivity':0.,'specificity':1.,'interpretation':'Illustrates why accuracy alone is misleading'}]),'U09_metric_and_history_benchmarks')
    for name,q in allpred.items():q.to_parquet(OUT/'predictions_private'/f'OOF_{name}.parquet',index=False)
    np.savez_compressed(OUT/'audit/bootstrap_values.npz',**samples)
    primary=points['Nested_selected'];comparison=next(r for r in deltas if r['candidate']=='Nested_selected' and r['reference']=='Frozen12_original')
    write_json(OUT/'audit/evaluation_summary.json',{'time':now(),'n':len(d),'events':int(ys.sum()),'primary_model':'Nested_selected','AUROC':primary['AUROC'],'AUROC_lcl':primary['AUROC_lcl'],'AUROC_ucl':primary['AUROC_ucl'],'paired_change':comparison,'model_selection_uses_only_inner_validation':True,'prior_external_results_seen':True,'scope':CFG['scope'],'bootstrap':'1000 community paired resamples; fixed fitted predictions, not whole-pipeline training resampling'})
    progress('all_update_evaluation_complete',1,1)

if __name__=='__main__':main()
