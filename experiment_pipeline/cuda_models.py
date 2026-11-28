"""Serializable CUDA weighted logistic model, importable by training and inference scripts."""
import numpy as np
import torch
from scipy.special import expit
from common import CFG

class CUDALogistic:
    def fit(self,x,y,w):
        x=np.column_stack([np.ones(len(x)),x]);dev=CFG['device']
        xt=torch.tensor(x,device=dev,dtype=torch.float64);yt=torch.tensor(np.asarray(y),device=dev,dtype=torch.float64);wt=torch.tensor(np.asarray(w)/np.mean(w),device=dev,dtype=torch.float64)
        b=torch.zeros(x.shape[1],device=dev,dtype=torch.float64);b[0]=torch.logit((wt@yt/wt.sum()).clamp(.001,.999))
        penalty=torch.eye(x.shape[1],device=dev,dtype=torch.float64)*.01;penalty[0,0]=0
        for _ in range(70):
            mu=torch.sigmoid(xt@b);h=xt.T@(xt*(wt*mu*(1-mu))[:,None])+penalty;g=xt.T@(wt*(yt-mu))-penalty@b
            step=torch.linalg.solve(h,g);step=step/torch.maximum(torch.tensor(1.,device=dev),torch.max(torch.abs(step))/2)
            b+=step
            if float(torch.max(torch.abs(step)))<1e-7:break
        self.coef_=b.cpu().numpy();return self
    def predict_proba(self,x):
        pp=expit(np.column_stack([np.ones(len(x)),x])@self.coef_)
        return np.column_stack([1-pp,pp])
