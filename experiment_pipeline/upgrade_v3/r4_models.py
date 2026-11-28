"""Neural upgrade candidates. TabR equations adapted from author implementation.

Reference: ICLR2024 TabR, MIT yandex-research/tabular-dl-tabr/bin/tabr.py.
Exact torch squared-L2/topk replaces FAISS; candidates are training rows only.
SCARF and multi-task heads are explicitly study adaptations, not author code.
"""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import tabm
from deep_models import make_model, probability
from deep_prepare import FEATURES

class MLP(nn.Module):
    def __init__(self,n,card,hp):
        super().__init__();self.card=card;w=hp['width'];dims=n+sum(card)
        self.encoder=nn.Sequential(nn.Linear(dims,w),nn.ReLU(),nn.Dropout(hp['dropout']),nn.Linear(w,w),nn.ReLU())
        self.projector=nn.Sequential(nn.Linear(w,w),nn.ReLU(),nn.Linear(w,64));self.head=nn.Linear(w,1)
    def features(self,x,c):return torch.cat([x]+[F.one_hot(c[:,i],n).to(x.dtype) for i,n in enumerate(self.card)],dim=1)
    def encode(self,x,c):return self.encoder(self.features(x,c))
    def forward(self,x,c):return self.head(self.encode(x,c))

class TabR(nn.Module):
    def __init__(self,n,card,hp):
        super().__init__();self.card=card;w=hp['width'];self.k=hp['context_size'];self.linear=nn.Linear(n+sum(card),w)
        self.norm=nn.LayerNorm(w);self.key=nn.Linear(w,w);self.label=nn.Embedding(2,w)
        self.T=nn.Sequential(nn.Linear(w,2*w),nn.ReLU(),nn.Dropout(hp['dropout']),nn.Linear(2*w,w,bias=False))
        self.context_drop=nn.Dropout(hp['dropout']);self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.ReLU(),nn.Dropout(hp['dropout']),nn.Linear(2*w,w)) for _ in range(hp['blocks'])])
        self.head=nn.Sequential(nn.LayerNorm(w),nn.ReLU(),nn.Linear(w,1));self._bank=None
        nn.init.uniform_(self.label.weight,-1,1)
    def encode(self,x,c):
        z=self.linear(torch.cat([x]+[F.one_hot(c[:,i],n).to(x.dtype) for i,n in enumerate(self.card)],dim=1))
        return z,self.key(self.norm(z))
    @torch.no_grad()
    def set_bank(self,x,c,y):
        self._bank=(x,c,y);self._keys=None
        if not self.training:
            self._keys=torch.cat([self.encode(x[i:i+8192],c[i:i+8192])[1] for i in range(0,len(x),8192)])
    def forward(self,x,c,exclude=None):
        if self._bank is None:raise RuntimeError('Training-only retrieval bank not initialized')
        bx,bc,by=self._bank;z,k=self.encode(x,c)
        with torch.no_grad():
            keys=self._keys if self._keys is not None else torch.cat([self.encode(bx[i:i+8192],bc[i:i+8192])[1] for i in range(0,len(bx),8192)])
            # Exact L2 search is intentionally outside the gradient graph.
            kk=k.detach().float();bk=keys.float();dist=kk.square().sum(1)[:,None]+bk.square().sum(1)[None,:]-2*kk@bk.T
            if exclude is not None:dist[torch.arange(len(x),device=x.device),exclude]=torch.inf
            idx=dist.topk(min(self.k,len(bx)-(exclude is not None)),largest=False).indices
            if exclude is not None and (idx==exclude[:,None]).any():raise RuntimeError('Self-neighbour leakage')
        if self.training:context=self.encode(bx[idx].flatten(0,1),bc[idx].flatten(0,1))[1].reshape(len(x),idx.shape[1],-1)
        else:context=keys[idx]
        similarity=-((k[:,None,:]-context).float().square().sum(-1))
        weights=self.context_drop(similarity.softmax(-1)).to(z.dtype)
        values=self.label(by[idx].long())+self.T(k[:,None,:]-context)
        z=z+(weights[:,:,None]*values).sum(1)
        for block in self.blocks:z=z+block(z)
        return self.head(z)

def build(method,x,card,hp):
    if method=='TabR':return TabR(x.shape[1],card,hp)
    if method in ['SCARF_MLP','MLP_control']:return MLP(x.shape[1],card,hp)
    model=make_model('TabM_PLE',x,card,hp)
    if method=='TabM_PLE_Multitask':
        # Preserve identical numerical embedding and shared TabM backbone; three heads.
        model=tabm.TabM.make(n_num_features=x.shape[1],cat_cardinalities=card,d_out=3,num_embeddings=model.num_module,n_blocks=hp['blocks'],d_block=hp['width'],dropout=hp['dropout'],k=hp['ensemble_k'])
    return model

GROUPS={
 'activity':['exercise','frequency_week','minutes_week','strength_frequency','frequency_ge1','frequency_ge3'],
 'diagnosis':['count_shared8','dx_htn','dx_diabetes','dx_heart','dx_stroke','dx_copd','dx_arthritis','dx_cancer','dx_depression'],
 'function':['walk_difficulty','adl_proxy']}
def mask_groups(x,c,prep,scenario=None,probability=.25):
    x=x.clone();c=c.clone();spec=FEATURES[prep.feature_set];nn=len(spec['numeric'])
    choices=torch.randint(0,3,(len(x),),device=x.device);selected=torch.rand(len(x),device=x.device)<probability
    for gi,(name,cols) in enumerate(GROUPS.items()):
        rows=torch.ones(len(x),dtype=torch.bool,device=x.device) if scenario==name else selected&(choices==gi)
        if scenario is not None and scenario!=name:continue
        for col in cols:
            if col in spec['numeric']:
                j=spec['numeric'].index(col)
                # Median imputation after the parent's original-unit/log transformation.
                x[rows,j]=float((prep.median[j]-prep.mean[j])/prep.std[j]);x[rows,j+nn]=1.
            elif col in spec['categorical']:c[rows,spec['categorical'].index(col)]=1
    return x,c

def losses(logits,y,aux=None,aux_weight=.25):
    if aux is None:
        z=logits.float().reshape(len(y),-1);return F.binary_cross_entropy_with_logits(z,y[:,None].expand_as(z),reduction='none').mean(1)
    z=logits.float().reshape(len(y),-1,3)
    main=F.binary_cross_entropy_with_logits(z[:,:,0],y[:,None].expand_as(z[:,:,0]),reduction='none').mean(1)
    # Conditional heads ensure P(injurious/recurrent)<=P(any fall).
    for j in range(2):
        valid=torch.isfinite(aux[:,j]) & (y==1)
        a=F.binary_cross_entropy_with_logits(z[:,:,j+1],aux[:,j].nan_to_num()[:,None].expand_as(z[:,:,j+1]),reduction='none').mean(1)
        main=main+aux_weight*a*valid
    return main
def probs(logits,multitask=False):
    return logits.float().reshape(len(logits),-1,3)[:,:,0].sigmoid().mean(1) if multitask else probability(logits)
