"""Public synthetic data and explicit array contracts; no clinical file discovery."""
import numpy as np
from .synthetic import generate
WEEKS=[0,2,4,8,12];ENDPOINTS=['EASI','NRS','IGA']
COLUMNS=[f'{e}_wk{w}' for w in WEEKS for e in ENDPOINTS]
def records(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(5,3) or not len(x):raise ValueError('Expected nonempty numeric (subjects,5 visits,3 endpoints).')
    if np.isinf(x).any():raise ValueError('Use NaN for missing values, never infinity.')
    iga=x[:,:,2];v=iga[np.isfinite(iga)]
    if not ((v>=0)&(v<=4)&(v==np.floor(v))).all():raise ValueError('Observed IGA must be an integer in 0..4.')
    return x

def id_set(values,n):
    if len(values)!=n:raise ValueError('One subject ID is required for every record.')
    result=[]
    for v in values:
        if v is None or isinstance(v,(bool,np.bool_)):raise ValueError('Invalid subject ID.')
        if isinstance(v,(float,np.floating)):
            if not np.isfinite(v) or not float(v).is_integer():raise ValueError('Invalid numeric subject ID.')
            v=int(v)
        s=str(v)
        if not s or s!=s.strip():raise ValueError('Use nonempty canonical subject IDs.')
        result.append(s)
    if len(set(result))!=n:raise ValueError('Subject IDs must be unique within each role.')
    return set(result)

def make_cohort(seed=42,kind='linear',sizes=None):
    """Fresh demonstration cohort; not a claim to repeat a paper replicate."""
    sizes=sizes or {'train':512,'validation':128,'calibration':199,'test':256}
    if set(sizes)!={'train','validation','calibration','test'} or any(int(n)!=n or n<1 for n in sizes.values()):raise ValueError('Specify four positive integer split sizes.')
    x,subtype=generate(sum(sizes.values()),kind,np.random.default_rng(seed))
    order=np.random.default_rng(seed+100000).permutation(len(x));out={};start=0
    for role,n in sizes.items():
        ix=order[start:start+n];start+=n;out[role]=x[ix];out[role+'_id']=np.array([f'synthetic-{seed}-{i}' for i in ix]);out[role+'_subtype']=subtype[ix]
    return out

def mask_history(x,scene,seed=8301):
    x=records(x).copy()
    if scene=='mcar30':
        h=x[:,:4];h[np.random.default_rng(seed).random(h.shape)<.3]=np.nan
    elif scene=='drop_week8':x[:,3]=np.nan
    elif scene!='observed_history':raise ValueError(scene)
    return x
