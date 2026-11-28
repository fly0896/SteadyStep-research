"""Official tabular DL architectures plus an explicitly labelled GroupDRO adaptation."""
import torch
import numpy as np
import warnings
import tabm
import rtdl_num_embeddings as ne
import rtdl_revisiting_models as rtdl

def make_model(method,numeric,cardinalities,hp):
    if method=='FT_Transformer':
        return rtdl.FTTransformer(n_cont_features=numeric.shape[1],cat_cardinalities=cardinalities,d_out=1,n_blocks=hp['blocks'],d_block=hp['width'],attention_n_heads=8,attention_dropout=hp['dropout'],ffn_d_hidden=None,ffn_d_hidden_multiplier=4/3,ffn_dropout=hp['dropout'],residual_dropout=0.)
    emb=None
    if 'PLE' in method:
        bins=[]
        for col in numeric.T:
            levels=torch.unique(col)
            if len(levels)<2:
                # Explicit missing indicators can be constant in a training split.
                edges=torch.tensor([-1.,1.],device=col.device)
            else:
                edges=torch.unique(torch.quantile(col,torch.linspace(0,1,min(hp['n_bins'],len(levels)-1)+1,device=col.device)))
            bins.append(edges.cpu())
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='The .*feature has just two bin edges.*')
            emb=ne.PiecewiseLinearEmbeddings(bins,d_embedding=hp['embedding_dim'],activation=False,version='B')
    return tabm.TabM.make(n_num_features=numeric.shape[1],cat_cardinalities=cardinalities,d_out=1,num_embeddings=emb,n_blocks=hp['blocks'],d_block=hp['width'],dropout=hp['dropout'],k=hp['ensemble_k'])

def individual_loss(logits,y):
    """TabM members are supervised separately, exactly as required by its authors."""
    logits=logits.float().reshape(len(y),-1)
    target=y[:,None].expand_as(logits)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(dim=1)

def probability(logits):
    # Mean probability, rather than sigmoid(mean logits), for the efficient ensemble.
    return logits.float().reshape(len(logits),-1).sigmoid().mean(dim=1)

class GroupDROLoss:
    def __init__(self,n_groups,device,mix,eta):
        self.logq=torch.zeros(n_groups,device=device);self.mix=mix;self.eta=eta
    def __call__(self,loss,weights,groups):
        n=len(self.logq);mass=torch.zeros(n,device=loss.device).scatter_add_(0,groups,weights)
        totals=torch.zeros(n,device=loss.device).scatter_add_(0,groups,weights*loss)
        valid=mass>0;group_loss=totals/mass.clamp_min(1e-12)
        with torch.no_grad():
            self.logq[valid]+=self.eta*group_loss.detach()[valid]
            self.logq-=torch.logsumexp(self.logq,dim=0)
        q=torch.softmax(self.logq.masked_fill(~valid,-torch.inf),dim=0)
        erm=(weights*loss).mean();robust=(q*group_loss).sum()
        return (1-self.mix)*erm+self.mix*robust
