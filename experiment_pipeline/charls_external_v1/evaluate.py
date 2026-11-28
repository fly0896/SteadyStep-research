"""External metrics, community bootstrap and explicitly separated recalibration."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq,minimize
from sklearn.metrics import roc_curve,precision_recall_curve
from common import OUT,CFG,now,progress,table,write_json

METRICS=['AUROC','AUPRC','Brier','prevalence','mean_prediction','sensitivity','specificity','PPV']
class Cache:
    def __init__(self,y,p,threshold):
        self.y=np.asarray(y,float);self.p=np.asarray(p,float);self.order=np.argsort(-self.p,kind='stable')
        self.ends=np.r_[np.flatnonzero(np.diff(self.p[self.order])!=0),len(y)-1]
        self.pred=self.p>=threshold
    def __call__(self,w):
        w=np.asarray(w,float);mass=w.sum();event=w@self.y;nonevent=mass-event
        if event<=0 or nonevent<=0:return np.full(len(METRICS),np.nan)
        sy=self.y[self.order];sw=w[self.order]
        tp=np.cumsum(sw*sy)[self.ends];fp=np.cumsum(sw*(1-sy))[self.ends]
        tpr=tp/event;fpr=fp/nonevent
        auc=np.trapezoid(np.r_[0,tpr],np.r_[0,fpr])
        precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
        ap=np.sum(np.diff(np.r_[0,tpr])*precision)
        positive=w@(self.pred*self.y);negative=w@(~self.pred*(1-self.y));totalpos=w@self.pred
        return np.array([auc,ap,w@((self.y-self.p)**2)/mass,event/mass,w@self.p/mass,positive/event,negative/nonevent,positive/totalpos if totalpos>0 else np.nan])

def calibration(y,p,w):
    y=np.asarray(y,float);w=np.asarray(w,float);w=w/w.sum();z=logit(np.clip(p,1e-6,1-1e-6))
    offset=brentq(lambda b:w@(expit(z+b)-y),-35,35)
    def objective(b):
        zz=b[0]+b[1]*z;mu=expit(zz)
        return w@(np.logaddexp(0,zz)-y*zz),np.array([w@(mu-y),w@((mu-y)*z)])
    fit=minimize(objective,[offset,1.],jac=True,method='BFGS',options={'gtol':1e-8,'maxiter':150})
    return np.array([offset,fit.x[1]])

def bootstrap(q,w,threshold,reps,seed,calibration_ci=False):
    cache=Cache(q.y,q.p,threshold);point=cache(w);groups,gid=np.unique(q.cluster.astype(str),return_inverse=True)
    draws=np.random.default_rng(seed).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=reps)
    samples=[];cals=[]
    for draw in draws:
        ww=np.asarray(w)*draw[gid];samples.append(cache(ww))
        if calibration_ci:cals.append(calibration(q.y.to_numpy(),q.p.to_numpy(),ww))
    samples=np.array(samples);row={'n':len(q),'events':int(q.y.sum()),'clusters':len(groups),'bootstrap_replicates':reps}
    for j,name in enumerate(METRICS):
        row[name]=point[j];row[name+'_lcl'],row[name+'_ucl']=np.nanquantile(samples[:,j],[.025,.975])
    c=calibration(q.y.to_numpy(),q.p.to_numpy(),w)
    for j,name in enumerate(['calibration_intercept','calibration_slope']):
        row[name]=c[j]
        if cals:row[name+'_lcl'],row[name+'_ucl']=np.nanquantile(np.array(cals)[:,j],[.025,.975])
    row['AUPRC_lift']=point[1]/point[3]
    row['Brier_null_same_cohort_prevalence']=point[3]*(1-point[3])
    row['Brier_skill_vs_same_cohort_prevalence']=1-point[2]/row['Brier_null_same_cohort_prevalence']
    return row,samples

def smooth_curve(q,w,seed):
    z=logit(np.clip(q.p.to_numpy(),1e-5,1-1e-5));lo,hi=np.quantile(z,[.01,.99]);grid=np.linspace(lo,hi,90)
    k=np.exp(-.5*((z[:,None]-grid[None,:])/.35)**2)*np.asarray(w)[:,None]
    groups,gid=np.unique(q.cluster.astype(str),return_inverse=True)
    # Local-linear smoothing reduces the density/boundary bias of a kernel mean.
    delta=z[:,None]-grid[None,:];yy=q.y.to_numpy()[:,None]
    moments=[]
    for values in [k,k*delta,k*delta**2,k*yy,k*delta*yy]:
        grouped=np.zeros((len(groups),len(grid)));np.add.at(grouped,gid,values);moments.append(grouped)
    def estimate(a,b,c,d,e):
        return np.clip((c*d-b*e)/np.maximum(a*c-b*b,1e-12),0,1)
    draws=np.random.default_rng(seed).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=500)
    ss=estimate(*[draws@moment for moment in moments]);point=estimate(*[moment.sum(0) for moment in moments])
    return pd.DataFrame({'predicted':expit(grid),'observed':point,'lcl':np.quantile(ss,.025,axis=0),'ucl':np.quantile(ss,.975,axis=0)})

def main():
    ext=pd.read_parquet(OUT/'predictions_private/charls_predictions.parquet')
    src=pd.read_parquet(OUT/'predictions_private/source_oof.parquet')
    lock=json.loads((OUT/'audit/locked_prediction_pipeline.json').read_text(encoding='utf-8'));threshold=lock['external_threshold']
    primary=ext[ext.primary_eligible].copy();primary['y']=primary.followup_fall;primary['cluster']=primary.communityID
    src['cluster']=src.state_fips
    retro=ext[ext.retrospective_eligible].copy();retro['y']=retro.baseline_fall;retro['cluster']=retro.communityID
    sets=[('BRFSS_source_OOF',src,np.asarray(src.weight),'Retrospective12months; source-stateOOF; weighted'),
          ('CHARLS_2018_retrospective',retro,np.ones(len(retro)),'Since prior interview; approximately3years; same-wave classification'),
          ('CHARLS_2018_to_2020_primary',primary,np.ones(len(primary)),'Prospective transport across22-28months; unweighted'),
          ('CHARLS_2018_to_2020_baseline_weighted',primary,np.asarray(primary.weight),'Baseline cross-sectional weights; not attrition-adjusted longitudinal inference')]
    free=primary[primary.baseline_fall.eq(0)].copy();prior=primary[primary.baseline_fall.eq(1)].copy()
    sets.extend([('CHARLS_no_reported_baseline_fall',free,np.ones(len(free)),'No fall reported since prior interview; not lifetime incident-fall definition'),
                 ('CHARLS_reported_baseline_fall',prior,np.ones(len(prior)),'Baseline fall history; not an input predictor')])
    complete=primary.dropna(subset=CFG['numeric']+CFG['categorical']).copy()
    sets.append(('CHARLS_complete_predictors',complete,np.ones(len(complete)),'Complete predictor sensitivity; main uses source-frozen missing handling'))
    broader=ext[ext.broader_eligible].copy();broader['y']=broader.followup_fall;broader['cluster']=broader.communityID
    sets.append(('CHARLS_broader_window',broader,np.ones(len(broader)),'Recall start within one month of baseline'))
    allrows=[];curves=[];rocs=[];prs=[];binned=[]
    for i,(name,q,w,note) in enumerate(sets):
        row,boot=bootstrap(q,w,threshold,CFG['bootstrap_replicates'],CFG['seed']+i,calibration_ci=name=='CHARLS_2018_to_2020_primary')
        row.update(dataset=name,description=note,threshold=threshold);allrows.append(row)
        np.savez_compressed(OUT/'audit'/f'bootstrap_metrics_{name}.npz',values=boot,metrics=np.asarray(METRICS))
        if name in ['BRFSS_source_OOF','CHARLS_2018_retrospective','CHARLS_2018_to_2020_primary']:
            fpr,tpr,_=roc_curve(q.y,q.p,sample_weight=w);ix=np.linspace(0,len(fpr)-1,min(len(fpr),500)).astype(int)
            rocs.append(pd.DataFrame({'dataset':name,'fpr':fpr[ix],'tpr':tpr[ix]}))
            precision,recall,_=precision_recall_curve(q.y,q.p,sample_weight=w);ix=np.linspace(0,len(recall)-1,min(len(recall),500)).astype(int)
            prs.append(pd.DataFrame({'dataset':name,'precision':precision[ix],'recall':recall[ix]}))
            if name!='BRFSS_source_OOF':
                smooth=smooth_curve(q,w,CFG['seed']+i);smooth['dataset']=name;curves.append(smooth)
            bins=pd.qcut(q.p,10,labels=False,duplicates='drop').to_numpy()
            for bi in np.unique(bins):
                choose=bins==bi;ww=w[choose]
                binned.append({'dataset':name,'bin':int(bi),'n':int(choose.sum()),'predicted':np.average(q.p.to_numpy()[choose],weights=ww),'observed':np.average(q.y.to_numpy()[choose],weights=ww)})
        progress('external_evaluation',i+1,len(sets),dataset=name,AUROC=round(row['AUROC'],4))
    result=pd.DataFrame(allrows);table(result,'T08_model_performance')
    table(pd.concat(rocs,ignore_index=True),'plot_ROC');table(pd.concat(prs,ignore_index=True),'plot_PR');table(pd.concat(curves,ignore_index=True),'plot_calibration_smooth');table(pd.DataFrame(binned),'plot_calibration_bins')
    # Summary of cohorts and attrition, before applying any target-driven updates.
    full=pd.read_parquet(OUT/'processed_private/charls_baseline_followup.parquet');baseline=full[full.baseline_eligible]
    sourcefeatures=pd.read_parquet(OUT/'processed_private/source_brfss_common12.parquet')
    descriptive=[]
    for name,q,weight in [('BRFSS_source',sourcefeatures,sourcefeatures.weight.to_numpy()),('CHARLS_baseline',baseline,np.ones(len(baseline))),('CHARLS_primary',primary,np.ones(len(primary))),('CHARLS_not_primary',baseline[~baseline.primary_eligible],np.ones((~baseline.primary_eligible).sum()))]:
        for c in CFG['numeric']+CFG['categorical']:
            if c=='sex':
                values=q.sex.map({'Male':0.,'Female':1.});label='Female'
            else:values=pd.to_numeric(q[c],errors='coerce');label=c
            good=values.notna().to_numpy();v=values.to_numpy(float)[good];ww=weight[good]
            descriptive.append({'cohort':name,'field':label,'n':len(q),'observed_n':int(good.sum()),'missing_n':int((~good).sum()),'mean_or_fraction':np.average(v,weights=ww),'sd':np.sqrt(np.average((v-np.average(v,weights=ww))**2,weights=ww))})
    table(pd.DataFrame(descriptive),'T07_cohort_characteristics')
    status=np.select([baseline.primary_eligible,baseline.died20.eq(1),baseline.died20.isna(),~baseline.has_health20,baseline.followup_fall.isna()],['Evaluated_primary','Recorded_death','Followup_status_unknown','Alive_without_health_questionnaire','Fall_response_missing'],default='Window_or_other_ineligible')
    attrition=pd.Series(status).value_counts().rename_axis('status').reset_index(name='n')
    table(attrition,'T12_followup_status')
    windows=[]
    for label,values in [('Prospective interview interval',primary.followup_months),('Retrospective recall interval',retro.prior_window_months)]:
        windows.append({'interval':label,'n':len(values),'min_months':values.min(),'q25_months':values.quantile(.25),'median_months':values.median(),'q75_months':values.quantile(.75),'max_months':values.max()})
    table(pd.DataFrame(windows),'T13_observation_windows')
    # Prespecified subgroup estimates; performance differences do not imply causal effects.
    sub=[]
    for var in ['sex','age_group','walk_difficulty','baseline_fall']:
        for level,q in primary.groupby(var,dropna=False):
            if pd.isna(level) or len(q)<150 or q.y.sum()<20 or len(q)-q.y.sum()<20:continue
            row,_=bootstrap(q,np.ones(len(q)),threshold,CFG['subgroup_bootstrap_replicates'],CFG['seed']+len(sub)+100)
            row.update(group=var,level=str(level));sub.append(row)
    table(pd.DataFrame(sub),'T09_subgroup_performance')
    # A single frozen community split for exploratory target intercept update.
    groups=np.array(sorted(primary.communityID.unique()));order=np.random.default_rng(CFG['seed']).permutation(groups)
    calibration_groups=set(order[:len(order)//2]);ca=primary[primary.communityID.isin(calibration_groups)].copy();te=primary[~primary.communityID.isin(calibration_groups)].copy()
    offset=calibration(ca.y,ca.p,np.ones(len(ca)))[0]
    adapted=te.copy();adapted['p']=expit(logit(np.clip(adapted.p,1e-6,1-1e-6))+offset)
    recal=[];recalcurves=[]
    for i,(name,q) in enumerate([('Frozen_source_model',te),('Target_intercept_updated',adapted)]):
        row,boot=bootstrap(q,np.ones(len(q)),threshold,CFG['bootstrap_replicates'],CFG['seed']+500,calibration_ci=True)
        row.update(variant=name,offset_fit_only_in_other_communities=offset,calibration_n=len(ca),calibration_events=int(ca.y.sum()))
        recal.append(row);curve=smooth_curve(q,np.ones(len(q)),CFG['seed']+500);curve['variant']=name;recalcurves.append(curve)
        np.savez_compressed(OUT/'audit'/f'bootstrap_recalibration_{name}.npz',values=boot)
    table(pd.DataFrame(recal),'T10_exploratory_recalibration');table(pd.concat(recalcurves,ignore_index=True),'plot_recalibration')
    old=np.load(OUT/'audit/bootstrap_recalibration_Frozen_source_model.npz')['values']
    new=np.load(OUT/'audit/bootstrap_recalibration_Target_intercept_updated.npz')['values']
    delta=new[:,2]-old[:,2]
    table(pd.DataFrame([{'contrast':'Updated minus frozen; same target heldout communities','delta_Brier':recal[1]['Brier']-recal[0]['Brier'],'delta_Brier_lcl':np.quantile(delta,.025),'delta_Brier_ucl':np.quantile(delta,.975),'interval_scope':'Conditional on fitted intercept; target-calibration parameter uncertainty not resampled'}]),'T14_paired_recalibration_change')
    write_json(OUT/'audit/recalibration_split.json',{'seed':CFG['seed'],'unit':'community','calibration_n':len(ca),'heldout_n':len(te),'calibration_communities':len(calibration_groups),'heldout_communities':len(groups)-len(calibration_groups),'offset':float(offset),'new_neural_training':False,'primary_model_changed':False})
    for q,role in [(ca,'calibration'),(te,'heldout_test')]:
        zz=q[['ID','communityID']].copy();zz['role']=role
        zz.to_parquet(OUT/'predictions_private'/f'recalibration_{role}_membership.parquet',index=False)
    events=[]
    for name,q,col in [('CHARLS_2018_baseline',baseline,'baseline_fall'),('CHARLS_2020_primary',primary,'followup_fall'),('CHARLS_2020_medically_treated',primary,'medical_fall')]:
        events.append({'population':name,'n':len(q),'observed':int(q[col].notna().sum()),'events':int(q[col].sum()),'missing':int(q[col].isna().sum()),'note':'Medical-treatment fall is descriptive only; no direct validation of original injury model'})
    table(pd.DataFrame(events),'T11_observed_outcomes')
    primaryrow=result[result.dataset.eq('CHARLS_2018_to_2020_primary')].iloc[0]
    write_json(OUT/'audit/evaluation_summary.json',{'time':now(),'status':'completed','primary_n':int(primaryrow.n),'primary_events':int(primaryrow.events),'primary_AUROC':float(primaryrow.AUROC),'source_training':'BRFSS only','intervals':'1000 community-bootstrap replicates for external main;1000 state bootstrap for source;500 for subgroups; fixed trained predictions','calibration_intercept':'Offset-only calibration-in-the-large; slope from joint intercept+slope diagnostic','recalibration':'Exploratory community-split intercept update; separate heldout target sample','model_scope':CFG['scope'],'original28_direct_validation':False,'clinical_decision_curves':'Not generated: source retrospective12month target differs from prospective2year endpoint; no validated intervention threshold'})
    progress('evaluation_complete',1,1)

if __name__=='__main__':main()
