import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq,minimize
NAMES=['AUROC','AUPRC','Brier','sensitivity','specificity','PPV','accuracy']
class Metrics:
    def __init__(self,y,p,threshold=.5):
        self.y=np.asarray(y,float);self.p=np.asarray(p,float);self.positive=self.p>=np.asarray(threshold)
        self.order=np.argsort(-self.p,kind='stable');self.ends=np.r_[np.flatnonzero(np.diff(self.p[self.order])!=0),len(y)-1]
    def __call__(self,w):
        w=np.asarray(w,float);n=w.sum();e=w@self.y;ne=n-e
        if min(e,ne)<=0:return np.full(len(NAMES),np.nan)
        sy=self.y[self.order];sw=w[self.order];tp=np.cumsum(sy*sw)[self.ends];fp=np.cumsum((1-sy)*sw)[self.ends]
        tpr=tp/e;fpr=fp/ne;precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
        pos=w@(self.positive*self.y);neg=w@((~self.positive)*(1-self.y));allpos=w@self.positive
        return np.array([np.trapezoid(np.r_[0,tpr],np.r_[0,fpr]),np.sum(np.diff(np.r_[0,tpr])*precision),w@((self.y-self.p)**2)/n,pos/e,neg/ne,pos/allpos if allpos>0 else np.nan,(pos+neg)/n])
def draws(groups,n,seed):
    unique,gid=np.unique(np.asarray(groups).astype(str),return_inverse=True)
    return np.random.default_rng(seed).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=n),gid
def calculate(y,p,threshold,bootstrap,gid):
    m=Metrics(y,p,threshold);point=m(np.ones(len(y)));boot=np.array([m(b[gid]) for b in bootstrap]);out={}
    for j,name in enumerate(NAMES):out[name]=float(point[j]);out[name+'_lcl'],out[name+'_ucl']=np.nanquantile(boot[:,j],[.025,.975])
    out.update(n=len(y),events=int(np.sum(y)),prevalence=float(np.mean(y)),mean_prediction=float(np.mean(p)))
    return out,boot
def calibration(y,p):
    y=np.asarray(y,float);z=logit(np.clip(p,1e-6,1-1e-6));offset=brentq(lambda b:np.mean(expit(z+b)-y),-35,35)
    def fn(b):
        zz=b[0]+b[1]*z;err=expit(zz)-y
        return np.mean(np.logaddexp(0,zz)-y*zz),np.array([err.mean(),np.mean(err*z)])
    r=minimize(fn,[offset,1.],jac=True,method='BFGS')
    return float(offset),float(r.x[1])
