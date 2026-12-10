import numpy as np
def generate(n,kind,rng,forced_rare=False):
    t=np.array([0,2,4,8,12.],float)[None,:]
    baseline=rng.uniform(.3,.85,(n,1)); rate=rng.uniform(.02,.12,(n,1))
    subtype=rng.choice(3,n,p=[.95,.025,.025])
    if forced_rare: subtype=np.tile([1,2],(n+1)//2)[:n];rng.shuffle(subtype)
    if kind=='linear': severity=baseline-rng.uniform(.012,.045,(n,1))*t
    elif kind=='nonlinear': severity=.08+(baseline-.08)*np.exp(-rate*t)+rng.normal(0,.025,(n,1))*np.sin(t/3)
    else: raise ValueError(kind)
    # Rare lawful flare is already emerging by week8; delayed responders start after week6.
    flare=subtype==1;delay=subtype==2
    severity[flare]+=rng.uniform(.22,.4,(int(flare.sum()),1))/(1+np.exp(-(t-7)/.9))
    if kind=='linear': severity[delay]=baseline[delay]-rng.uniform(.025,.055,(int(delay.sum()),1))*np.maximum(t-6,0)
    else: severity[delay]=.08+(baseline[delay]-.08)*np.exp(-1.8*rate[delay]*np.maximum(t-6,0))
    innovations=rng.normal(0,.025,(n,5)); ar=innovations.copy()
    for j in range(1,5): ar[:,j]+=.55*ar[:,j-1]
    s=np.clip(severity+ar,.01,.99)
    x=np.stack([np.clip(72*s**1.25+rng.normal(0,1.2,(n,5)),0,72),np.clip(10*np.sqrt(s)+rng.normal(0,.3,(n,5)),0,10),np.clip(np.rint(4*s+rng.normal(0,.14,(n,5))),0,4)],-1).astype(np.float32)
    return x,subtype.astype(np.int8)
