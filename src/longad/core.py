"""Audited historical predictor and mask utilities; no file discovery or data reads."""
import random,copy
import numpy as np
import torch
from torch import nn
WEEKS=[0,2,4,8,12]
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def fit_scaler(train):
    assert train.shape[1:]==(5,3)
    mean=np.nanmean(train.astype(float),axis=(0,1));scale=np.nanstd(train.astype(float),axis=(0,1));scale[scale==0]=1
    assert np.isfinite(mean).all() and np.isfinite(scale).all()
    return mean,scale
def encode(x,mean,scale): return ((x-mean)/scale).astype(np.float32)
def historical_inputs(record):
    if record.ndim!=3 or record.shape[1:]!=(5,3):raise ValueError('Expected B,5,3 nominal records')
    history=record[:,:4].copy();return history,np.isfinite(history)
def clean_history(history,mask):
    if history.ndim!=3 or history.shape[1:]!=(4,3) or mask.shape!=history.shape:raise ValueError('Expected history B,4,3 and same-shaped mask')
    if mask.dtype!=bool:raise ValueError('Mask must be boolean')
    if not np.isfinite(history[mask]).all():raise ValueError('Observed history must be finite')
    return np.where(mask,history,0).astype(np.float32)
def training_mask(n,rng):
    mask=np.ones((n,4,3),bool)
    for i in range(n):
        mode=rng.choice(3,p=[.5,.25,.25])
        if mode==1:
            rate=rng.choice([.1,.3,.5]);m=rng.random((4,3))>=rate
            while not m.any():m=rng.random((4,3))>=rate
            mask[i]=m
        elif mode==2:mask[i,rng.integers(4)]=False
    return mask
def scenario_mask(history,scenario,rngseed):
    m=np.isfinite(history)
    if scenario=='mcar30':m &= np.random.default_rng(rngseed).random(m.shape)>=.3
    elif scenario=='drop_week8':m[:,3]=False
    elif scenario!='observed_history':raise ValueError(scenario)
    return m
class EndpointHead(nn.Module):
    def __init__(self,width):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(24,width),nn.ReLU(),nn.Linear(width,10));self.decoder=nn.Sequential(nn.Linear(5,width),nn.ReLU(),nn.Linear(width,1))
    def forward(self,h,eps):
        mu,lv=self.encoder(h).chunk(2,dim=-1);out=self.decoder(mu+torch.exp(.5*lv)*eps).squeeze(-1);return out,mu,lv
class HVar(nn.Module):
    def __init__(self):
        super().__init__();self.heads=nn.ModuleList([EndpointHead(16),EndpointHead(32),EndpointHead(16)])
    def context(self,h,c):return torch.cat([h.flatten(1),c.float().flatten(1)],1)
    def objective(self,h,c,y,eps,active=(0,1,2)):
        ctx=self.context(h,c);parts=[]
        for e,head in enumerate(self.heads):
            if e not in active:continue
            pred,mu,lv=head(ctx,eps[:,e]);mse=(pred-y[:,e]).square().mean();kl=-.5*(1+lv-mu.square()-lv.exp()).sum(1).mean();parts.append(mse+[.01,.01,1][e]*kl)
        return torch.stack(parts).mean()
class ConditionalDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        from .external import load_imdiffusion
        CSDI_Physio=load_imdiffusion()
        cfg={'diffusion':{'layers':4,'channels':64,'nheads':8,'diffusion_embedding_dim':128,'beta_start':1e-4,'beta_end':.5,'num_steps':50,'schedule':'quad'},'model':{'timeemb':32,'featureemb':32,'is_unconditional':False,'target_strategy':'random'}}
        assert cfg['diffusion']['num_steps']==50
        beta=np.linspace(cfg['diffusion']['beta_start']**.5,cfg['diffusion']['beta_end']**.5,50)**2
        assert np.prod(1-beta)<=1e-4, 'Terminal signal not near zero under engineering gate'
        self.base=CSDI_Physio(copy.deepcopy(cfg),torch.device('cpu'),target_dim=3)
        self.register_buffer('alpha',torch.tensor(self.base.alpha,dtype=torch.float32));self.register_buffer('beta',torch.tensor(self.base.beta,dtype=torch.float32));self.register_buffer('alpha_hat',torch.tensor(self.base.alpha_hat,dtype=torch.float32))
    def context(self,h,c):
        data=torch.zeros(len(h),3,5);data[:,:,:4]=h.permute(0,2,1)
        mask=torch.zeros_like(data);mask[:,:,:4]=c.permute(0,2,1)
        tp=torch.tensor(WEEKS,dtype=torch.float32).expand(len(h),-1)
        return data,self.base.get_side_info(tp,mask)
    def denoise(self,context,side,target_state,t):
        noisy=torch.zeros_like(context);noisy[:,:,-1]=target_state
        inp=torch.stack([context,noisy],dim=1)
        return self.base.diffmodel(inp,side,t,torch.ones(len(context),dtype=torch.long))[:,:,-1]
    def objective(self,h,c,y,t,eps):
        if not torch.isfinite(y).all():raise ValueError('First stage requires complete observed training targets')
        context,side=self.context(h,c);a=self.alpha[t,None];noisy=a.sqrt()*y+(1-a).sqrt()*eps
        return (self.denoise(context,side,noisy,t)-eps).square().mean()

def build(kind):
    if kind=='hvar':return HVar()
    if kind=='diffusion':return ConditionalDiffusion()
    raise ValueError(kind)
