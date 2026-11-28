"""Weighted, paired geographic evaluation. This module never selects hyperparameters."""
import argparse
import itertools
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,roc_curve
from deep_common import PARENT,OUT,CFG,write_json,save_table,progress,now
from deep_prepare import get_data

def calibration_diagnostic(y,p,w):
    x=np.column_stack([np.ones(len(y)),logit(np.clip(p,1e-6,1-1e-6))]);w=w/w.mean();b=np.array([0.,1.])
    for _ in range(30):
        mu=expit(x@b);h=x.T@(x*(w*mu*(1-mu))[:,None])+np.eye(2)*1e-8;g=x.T@(w*(y-mu));step=np.linalg.solve(h,g);b+=step
        if np.max(np.abs(step))<1e-8:break
    return b.tolist()

class CachedMetrics:
    """Rank once, then exact tie-aware weighted AUROC/AP for each state bootstrap."""
    def __init__(self,y,p):
        self.y=np.asarray(y,float);self.p=np.asarray(p,float)
        self.order=np.argsort(self.p,kind='stable');a=self.p[self.order]
        self.starts=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1]
    def __call__(self,w):
        y=self.y[self.order];ww=w[self.order];pos=np.add.reduceat(ww*y,self.starts);neg=np.add.reduceat(ww*(1-y),self.starts)
        sp=pos.sum();sn=neg.sum()
        if sp<=0 or sn<=0:return [np.nan,np.nan,np.nan]
        auc=np.sum(pos*(np.cumsum(neg)-.5*neg))/(sp*sn)
        tp=np.cumsum(pos[::-1]);allw=np.cumsum((pos+neg)[::-1]);ap=np.sum(pos[::-1]*tp/np.maximum(allw,1e-15))/sp
        brier=np.sum(w*(self.p-self.y)**2)/w.sum()
        return [float(auc),float(ap),float(brier)]

def main(partial=False):
    paths=list((OUT/'predictions').glob('*.parquet'));parts=[pd.read_parquet(p) for p in paths]
    if not parts:return
    new=pd.concat(parts,ignore_index=True);complete=[]
    for (method,features),g in new.groupby(['method','feature_set']):
        if g.fold.nunique()==CFG['outer_folds']:complete.append(g)
    if not complete:return
    new=pd.concat(complete,ignore_index=True)
    old=pd.read_parquet(PARENT/'outputs/processed/R4_geographic_oof_predictions.parquet')
    old=old.rename(columns={'model':'method'});old['feature_set']='compact9';old['historical']=True;new['historical']=False
    d=pd.concat([old,new],ignore_index=True)
    expected=get_data();expected=expected.sort_values('row_id');ids=expected.row_id.to_numpy();yy=expected.fall.to_numpy();weights=expected.weight.to_numpy(float);states,gids=np.unique(expected.state_fips,return_inverse=True)
    rng=np.random.default_rng(CFG['seed']);draws=rng.multinomial(len(states),np.full(len(states),1/len(states)),size=CFG['bootstrap_replicates'])
    metrics=[];group_rows=[];boot={};roc=[];cal=[];decisions=[]
    reference_key=('Logistic','compact9','Raw')
    for key,g in d.groupby(['method','feature_set','variant']):
        g=g.sort_values('row_id');assert len(g)==len(expected) and np.array_equal(g.row_id,ids)
        assert np.array_equal(g.y,yy) and np.allclose(g.weight,weights)
        assert not g.row_id.duplicated().any() and g.p.between(0,1).all()
        method,features,variant=key;p=g.p.to_numpy(float);cache=CachedMetrics(yy,p);point=cache(weights)
        assert abs(point[0]-roc_auc_score(yy,p,sample_weight=weights))<1e-10
        assert abs(point[1]-average_precision_score(yy,p,sample_weight=weights))<1e-10
        a,b=calibration_diagnostic(yy,p,weights)
        row={'method':method,'feature_set':features,'variant':variant,'historical':bool(g.historical.iloc[0]),'n':len(g),'AUROC':point[0],'AUPRC':point[1],'Brier':point[2],'calibration_intercept':a,'calibration_slope':b}
        progress('paired_bootstrap',len(boot),len(d.groupby(['method','feature_set','variant'])),method=method,feature_set=features,variant=variant)
        samples=np.array([cache(weights*draw[gids]) for draw in draws]);boot[key]=samples
        for i,name in enumerate(['AUROC','AUPRC','Brier']):row[name+'_lcl'],row[name+'_ucl']=np.nanquantile(samples[:,i],[.025,.975])
        metrics.append(row)
        for var in ['state_fips','sex','age_group','income']:
            for level,ix in g.groupby(var,dropna=False).indices.items():
                ix=np.asarray(ix)
                if len(ix)<100 or len(np.unique(yy[ix]))<2:continue
                state_metric=CachedMetrics(yy[ix],p[ix])(weights[ix]);group_rows.append({'method':method,'feature_set':features,'variant':variant,'group':var,'level':str(level),'n':len(ix),'events':int(yy[ix].sum()),'AUROC':state_metric[0],'AUPRC':state_metric[1],'Brier':state_metric[2]})
        fpr,tpr,_=roc_curve(yy,p,sample_weight=weights);pick=np.linspace(0,len(fpr)-1,min(400,len(fpr))).astype(int)
        roc += [{'method':method,'feature_set':features,'variant':variant,'fpr':fpr[i],'tpr':tpr[i]} for i in pick]
        bins=pd.qcut(p,10,labels=False,duplicates='drop')
        for level in np.unique(bins):
            ix=bins==level
            cal.append({'method':method,'feature_set':features,'variant':variant,'bin':int(level),'predicted':np.average(p[ix],weights=weights[ix]),'observed':np.average(yy[ix],weights=weights[ix]),'n':int(ix.sum())})
        prevalence=np.average(yy,weights=weights)
        for threshold in np.linspace(.05,.60,112):
            yes=p>=threshold;tp=np.sum(weights*yy*yes)/weights.sum();fp=np.sum(weights*(1-yy)*yes)/weights.sum();decisions.append({'method':method,'feature_set':features,'variant':variant,'threshold':threshold,'net_benefit':tp-fp*threshold/(1-threshold),'treat_all':prevalence-(1-prevalence)*threshold/(1-threshold)})
    result=pd.DataFrame(metrics);save_table(result,'performance');save_table(pd.DataFrame(group_rows),'subgroups');save_table(pd.DataFrame(roc),'roc');save_table(pd.DataFrame(cal),'calibration');save_table(pd.DataFrame(decisions),'decision_curves')
    changes=[];ref=result[result.method.eq('Logistic')&result.variant.eq('Raw')].iloc[0]
    for key,samples in boot.items():
        if key[2]!='Raw' or key[0] in ['Logistic','Gradient boosting']:continue
        point=result[result.method.eq(key[0])&result.feature_set.eq(key[1])&result.variant.eq(key[2])].iloc[0]
        row={'method':key[0],'feature_set':key[1],'reference':'Historical logistic, identical outer test rows, raw predictions','additional_information':key[1]!='compact9'}
        for i,name in enumerate(['AUROC','AUPRC','Brier']):
            delta=samples[:,i]-boot[reference_key][:,i];row['delta_'+name]=point[name]-ref[name];row['delta_'+name+'_lcl'],row['delta_'+name+'_ucl']=np.nanquantile(delta,[.025,.975])
        row['AUROC_CI_above_zero']=row['delta_AUROC_lcl']>0
        changes.append(row)
    save_table(pd.DataFrame(changes),'paired_changes_vs_historical_logistic')
    feature_changes=[]
    for method in CFG['methods']:
        ka=(method,'compact9','Raw');kb=(method,'clinical_detail','Raw')
        if ka in boot and kb in boot:
            delta=boot[kb]-boot[ka];row={'method':method,'contrast':'clinical_detail minus compact9 (method unchanged)'}
            for j,name in enumerate(['AUROC','AUPRC','Brier']):row[name+'_delta_lcl'],row[name+'_delta_ucl']=np.nanquantile(delta[:,j],[.025,.975])
            a=result[result.method.eq(method)&result.feature_set.eq('compact9')&result.variant.eq('Raw')].iloc[0];b=result[result.method.eq(method)&result.feature_set.eq('clinical_detail')&result.variant.eq('Raw')].iloc[0]
            for name in ['AUROC','AUPRC','Brier']:row[name+'_delta']=b[name]-a[name]
            feature_changes.append(row)
    save_table(pd.DataFrame(feature_changes),'feature_detail_ablation')
    states_df=pd.DataFrame(group_rows);eligible=states_df[states_df.group.eq('state_fips')&states_df.n.ge(200)&states_df.events.ge(20)&((states_df.n-states_df.events)>=20)]
    robustness=eligible.groupby(['method','feature_set','variant']).agg(macro_state_AUROC=('AUROC','mean'),minimum_eligible_state_AUROC=('AUROC','min'),n_states=('AUROC','size')).reset_index();save_table(robustness,'state_robustness')
    write_json(OUT/'evaluation_status.json',{'time':now(),'status':'partial_complete_models_only' if partial else 'completed','complete_model_feature_pairs':len(complete),'paired_bootstrap_replicates':CFG['bootstrap_replicates'],'CI_interpretation':'Nominal state-cluster bootstrap CI, conditional on fixed predictions. Multiple model comparisons are exploratory, not independent external confirmation.','feature_ablation':'Differences from enriched inputs are reported separately from same-input method changes.','n_rows':len(expected)})
    from summarize import main as summarize_results
    summarize_results()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--partial',action='store_true');main(a.parse_args().partial)
