"""Version 2 indexed, nested Monte Carlo paths. Antithetic pairs preserve Gaussian marginals."""
from pathlib import Path
import sys,time,json
import numpy as np
import torch
from .core import HVar,build,clean_history,encode,scenario_mask,seed

def noise_bank(kind,draws,bank,antithetic=True):
    if antithetic and draws%2:raise ValueError('Even number of antithetic draws required')
    shape=(3,5) if kind=='hvar' else (51,3);values=[]
    for j in range(draws//2 if antithetic else draws):
        g=torch.Generator().manual_seed(int(bank)+104729*j);w=torch.randn(*shape,generator=g);values.append(w)
        if antithetic:values.append(-w)
    return torch.stack(values)
@torch.no_grad()
def predict(model,h,mask,draws,bank,antithetic=True,max_trajectories=256,reference=False):
    model.eval();kind='hvar' if isinstance(model,HVar) else 'diffusion';noise=noise_bank(kind,draws,bank,antithetic);clean=clean_history(h,mask);valid=mask.any((1,2));out=np.full((len(h),draws,3),np.nan,np.float32);ix=np.flatnonzero(valid)
    if not len(ix):return out
    hh=torch.tensor(clean[ix]);cc=torch.tensor(mask[ix]);n=len(ix)
    if kind=='hvar':
        ctx=model.context(hh,cc);pieces=[]
        for e,head in enumerate(model.heads):
            mu,lv=head.encoder(ctx).chunk(2,-1);z=mu[:,None,:]+torch.exp(.5*lv[:,None,:])*noise[None,:,e,:];pieces.append(head.decoder(z.reshape(-1,5)).reshape(n,draws))
        out[ix]=torch.stack(pieces,-1).numpy()
    else:
        context,side=model.context(hh,cc);result=torch.empty(n,draws,3)
        if reference:
            groups=[(torch.arange(n),torch.full((n,),j,dtype=torch.long)) for j in range(draws)]
        else:
            groups=[(v//draws,v%draws) for v in torch.arange(n*draws).split(max_trajectories)]
        for ni,di in groups:
            ctx=context[ni];si=side[ni];state=noise[di,0].clone()
            for t in reversed(range(50)):
                eps=model.denoise(ctx,si,state,torch.full((len(ni),),t,dtype=torch.long));state=(state-model.beta[t]/(1-model.alpha[t]).sqrt()*eps)/model.alpha_hat[t].sqrt()
                if t:state=state+((1-model.alpha[t-1])/(1-model.alpha[t])*model.beta[t]).sqrt()*noise[di,t+1]
            result[ni,di]=state
        out[ix]=result.numpy()
    if not np.isfinite(out[ix]).all():raise ValueError('Nonfinite sampled prediction')
    return out
