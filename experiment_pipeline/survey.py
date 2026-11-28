"""Stratified PSU Taylor variance, full-design domain inference and CUDA GLM fitting.

WR variance (no FPC); lonely strata use average non-lonely stratum variance,
explicitly reported. No case-level bootstrap is substituted for a survey design.
"""
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import t as tdist
from common import CFG

torch.set_num_threads(CFG['analysis']['threads'])

class Design:
    def __init__(self,d,by_year=False,roster=None):
        h=d.stratum.astype(str)
        p=d.psu.astype(str)
        if by_year:
            h=d.year.astype(str)+'|'+h
        key=h+'|'+p
        if roster is None:
            self.key,self.c=np.unique(key,return_inverse=True)
            lookup=pd.DataFrame({'key':key,'h':h}).drop_duplicates('key').set_index('key').loc[self.key]
        else:
            rh=roster.stratum.astype(str)
            if by_year:
                rh=roster.year.astype(str)+'|'+rh
            rk=rh+'|'+roster.psu.astype(str)
            lookup=pd.DataFrame({'key':rk,'h':rh}).drop_duplicates('key').set_index('key').sort_index()
            self.key=lookup.index.to_numpy()
            self.c=pd.Index(self.key).get_indexer(key)
            assert (self.c>=0).all()
        self.h,self.ch=np.unique(lookup.h,return_inverse=True)
        self.nh=np.bincount(self.ch)
        self.w=d.weight.to_numpy(float)
        self.df=len(self.key)-len(self.h)
        self.lonely=int((self.nh==1).sum())
    def vcov(self,u):
        u=np.asarray(u,float)
        if u.ndim==1:u=u[:,None]
        z=np.zeros((len(self.key),u.shape[1]))
        np.add.at(z,self.c,u)
        sums=np.zeros((len(self.h),u.shape[1])); np.add.at(sums,self.ch,z)
        centered=z-sums[self.ch]/self.nh[self.ch,None]
        m=self.nh[self.ch]>1
        f=self.nh[self.ch[m]]/(self.nh[self.ch[m]]-1)
        v=(centered[m]*f[:,None]).T@centered[m]
        if self.lonely and (self.nh>1).any():
            v*=len(self.h)/int((self.nh>1).sum())
        return v
    def mean(self,y,domain):
        y=np.asarray(y,float); mask=np.asarray(domain,bool)&np.isfinite(y)
        den=self.w[mask].sum()
        if not den:return (np.nan,np.nan,0)
        value=np.average(y[mask],weights=self.w[mask])
        u=np.zeros(len(y));u[mask]=self.w[mask]*(y[mask]-value)/den
        se=float(np.sqrt(max(self.vcov(u)[0,0],0)))
        return value,se,int(mask.sum())
    def total(self,domain):
        u=self.w*np.asarray(domain,bool)
        return float(u.sum()),float(np.sqrt(max(self.vcov(u)[0,0],0)))

def matrix(d,continuous=(),categorical=None):
    parts=[np.ones(len(d))]; names=['Intercept']; valid=np.ones(len(d),bool)
    for col in continuous:
        x=d[col].to_numpy(float)
        valid &= np.isfinite(x)
        parts.append(np.nan_to_num(x)); names.append(col)
    for col,levels in (categorical or {}).items():
        valid &= d[col].isin(levels).to_numpy()
        for lev in levels[1:]:
            parts.append(d[col].eq(lev).to_numpy(float)); names.append(f'{col}[{lev}]')
    return np.column_stack(parts),names,valid

def fit(des,x,y,domain,family='binomial',names=None,max_iter=80,extra_cluster=None):
    x=np.asarray(x,float);y=np.asarray(y,float)
    mask=np.asarray(domain,bool)&np.isfinite(y)&np.isfinite(x).all(axis=1)
    if mask.sum()<x.shape[1]+5:raise ValueError('Insufficient observations for GLM')
    dev=CFG['device']
    if not torch.cuda.is_available():raise RuntimeError('CUDA required by configured experiment')
    xt=torch.as_tensor(x[mask],device=dev,dtype=torch.float64)
    yt=torch.as_tensor(y[mask],device=dev,dtype=torch.float64)
    wt=torch.as_tensor(des.w[mask]/np.mean(des.w[mask]),device=dev,dtype=torch.float64)
    b=torch.zeros(x.shape[1],device=dev,dtype=torch.float64)
    avg=torch.sum(wt*yt)/wt.sum()
    if family=='binomial':b[0]=torch.logit(avg.clamp(1e-5,1-1e-5))
    elif family=='poisson':b[0]=torch.log(avg.clamp_min(1e-5))
    def quantities(beta):
        eta=(xt@beta).clamp(-30,30)
        if family=='binomial':
            mu=torch.sigmoid(eta);v=(mu*(1-mu)).clamp_min(1e-10)
            loss=torch.sum(wt*(torch.nn.functional.softplus(eta)-yt*eta))
        elif family=='poisson':
            mu=torch.exp(eta);v=mu;loss=torch.sum(wt*(mu-yt*eta))
        else:
            mu=eta;v=torch.ones_like(mu);loss=torch.sum(wt*(yt-mu)**2)/2
        return mu,v,loss
    converged=False
    for it in range(max_iter):
        mu,v,loss=quantities(b)
        h=xt.T@(xt*(wt*v)[:,None])
        score=xt.T@(wt*(yt-mu))
        step=torch.linalg.lstsq(h,score[:,None]).solution[:,0]
        scale=1.
        while scale>1/1024 and quantities(b+scale*step)[2]>loss+1e-8:
            scale/=2
        b=b+scale*step
        if float(torch.max(torch.abs(scale*step)))<1e-7:
            converged=True;break
    mu,v,_=quantities(b)
    # Scores and bread use the same normalized weights.
    h=xt.T@(xt*(wt*v)[:,None])
    hi=torch.linalg.pinv(h)
    influence=((xt*(wt*(yt-mu))[:,None])@hi).cpu().numpy()
    allu=np.zeros_like(x);allu[mask]=influence
    cov=des.vcov(allu)
    if extra_cluster is not None:
        # Report a separate state-cluster covariance for shared weather context.
        ids=pd.factorize(np.asarray(extra_cluster)[mask])[0]
        k=ids.max()+1
        s=np.zeros((k,x.shape[1]));np.add.at(s,ids,influence)
        cluster_cov=s.T@s*k/max(k-1,1)
        cov=cluster_cov
        df=k-1
    else:df=max(des.df-x.shape[1]+1,1)
    beta=b.cpu().numpy();se=np.sqrt(np.maximum(np.diag(cov),0))
    critical=tdist.ppf(.975,df)
    lo=beta-critical*se;hi_ci=beta+critical*se
    out=pd.DataFrame({'term':names or [f'x{i}' for i in range(len(beta))], 'beta':beta,'se':se,'lcl_beta':lo,'ucl_beta':hi_ci,'p':2*tdist.sf(np.abs(beta/np.maximum(se,1e-15)),df),'n':int(mask.sum()),'df':df,'converged':converged,'iterations':it+1,'device':dev})
    if family in ['binomial','poisson']:
        out['effect']=np.exp(beta.clip(-30,30));out['lcl']=np.exp(lo.clip(-30,30));out['ucl']=np.exp(hi_ci.clip(-30,30))
    return out,beta,cov,mask
