"""Single-level TD-VAE eq.(6) adaptation and existing mixed TabDDPM."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from .vendor.tab_ddpm import GaussianMultinomialDiffusion
from .vendor.tab_ddpm.modules import MLPDiffusion
from .vendor.tab_ddpm.utils import index_to_log_onehot

class Gaussian(nn.Module):
    def __init__(self,ni,no):
        super().__init__(); self.net=nn.Sequential(nn.Linear(ni,64),nn.Tanh(),nn.Linear(64,2*no))
    def forward(self,x):
        mu,lv=self.net(x).chunk(2,-1)
        return Normal(mu,torch.exp(.5*lv.clamp(-6,3)))

class TDVAE(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn=nn.GRU(7,64,batch_first=True)
        self.belief=Gaussian(64,8);self.smoothing=Gaussian(8+128+1,8)
        self.transition=Gaussian(8+1,8)
        self.decoder=nn.Sequential(nn.Linear(8,64),nn.Tanh(),nn.Linear(64,3))
        self.register_buffer('weeks',torch.tensor([0.,2.,4.,8.,12.])/12)
    def beliefs(self,x,mask):
        time=self.weeks[:x.shape[1]].expand(len(x),-1).unsqueeze(-1)
        clean=torch.where(mask,x,torch.zeros_like(x))
        return self.rnn(torch.cat([clean,mask.float(),time],-1))[0]
    def pair_loss(self,x,mask,i,j):
        b=self.beliefs(x,mask);pi=self.belief(b[:,i]);pj=self.belief(b[:,j]);zj=pj.rsample()
        dt=(self.weeks[j]-self.weeks[i]).expand(len(x),1)
        q=self.smoothing(torch.cat([zj,b[:,i],b[:,j],dt],-1));zi=q.rsample()
        pt=self.transition(torch.cat([zi,dt],-1))
        reconstruction=-(Normal(self.decoder(zj),1.).log_prob(x[:,j])*mask[:,j]).sum(-1)
        temporal=(pj.log_prob(zj)-pt.log_prob(zj)).sum(-1)
        smoothing=kl_divergence(q,pi).sum(-1)
        total=reconstruction+temporal+smoothing
        return total.mean(),torch.stack([reconstruction.mean(),temporal.mean(),smoothing.mean()])
    @torch.no_grad()
    def predict(self,history,mask,draws=128,bank=17011,batch=64):
        assert history.shape[1:]==(4,3) and mask.shape==history.shape
        assert draws%2==0
        self.eval();g=torch.Generator().manual_seed(bank)
        e=torch.randn(draws//2,2,8,generator=g);e=torch.cat([e,-e],0)
        result=[]
        for start in range(0,len(history),batch):
            h=torch.as_tensor(history[start:start+batch],dtype=torch.float32)
            m=torch.as_tensor(mask[start:start+batch],dtype=torch.bool)
            pb=self.belief(self.beliefs(h,m)[:,-1])
            zi=pb.loc[:,None]+pb.scale[:,None]*e[None,:,0]
            dt=torch.full((*zi.shape[:2],1),4/12)
            pt=self.transition(torch.cat([zi,dt],-1))
            zj=pt.loc+pt.scale*e[None,:,1]
            # Decoder has a fixed Gaussian variance; its conditional mean integrates
            # observation noise analytically. Both latent distributions are sampled.
            y=self.decoder(zj).mean(1).numpy();y[~m.numpy().any((1,2))]=np.nan;result.append(y)
        return np.concatenate(result)

NUM_INDEX=[i for i in range(15) if i%3!=2]
CAT_INDEX=[i for i in range(15) if i%3==2]
def build_tab():
    denoiser=MLPDiffusion(d_in=35,num_classes=0,is_y_cond=False,rtdl_params={'d_layers':[128,512],'dropout':0.})
    return GaussianMultinomialDiffusion(np.array([5]*5),10,denoiser,num_timesteps=1000,scheduler='cosine',device=torch.device('cpu'))

@torch.no_grad()
def tab_score(diff,x,draws=20,bank=314159):
    diff.eval();g=torch.Generator().manual_seed(bank)
    times=torch.randint(0,1000,(draws,),generator=g)
    noise=torch.randn(draws,10,generator=g);uniform=torch.rand(draws,25,generator=g)
    result=[]
    for chunk in torch.as_tensor(x,dtype=torch.float32).split(256):
        num=chunk[:,:10];cats=index_to_log_onehot(chunk[:,10:].long(),np.array([5]*5));losses=[]
        for t0,n,u in zip(times,noise,uniform):
            t=torch.full((len(chunk),),int(t0),dtype=torch.long)
            xt=diff.gaussian_q_sample(num,t,n.expand_as(num));q=diff.q_pred(cats,t)
            gumbel=-torch.log(-torch.log(u.clamp(1e-20,1-1e-7)))
            ct=index_to_log_onehot((q+gumbel).reshape(len(chunk),5,5).argmax(-1),np.array([5]*5))
            out=diff._denoise_fn(torch.cat([xt,ct],1),t)
            gl=diff._gaussian_loss(out[:,:10],num,xt,t,n.expand_as(num))
            ml=diff._multinomial_loss(out[:,10:],cats,ct,t,torch.full((len(chunk),),.001),{})/5
            losses.append(gl+ml)
        result.append(torch.stack(losses).mean(0).numpy())
    return np.concatenate(result)
