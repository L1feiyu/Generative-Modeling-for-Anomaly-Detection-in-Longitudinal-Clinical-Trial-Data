"""Portable training/scoring for existing architectures, with role separation."""
from pathlib import Path
import json,hashlib,copy,time
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from .core import HVar,ConditionalDiffusion,seed,fit_scaler,encode,training_mask,clean_history,scenario_mask
from .sampling import predict as conditional_draws
from .models import TDVAE,build_tab,tab_score,NUM_INDEX,CAT_INDEX
from .legacy import SimpleDDPM,diffusion_schedule,fixed_scores
from .data import records,id_set
MODELS=('hvar','tdvae','tabddpm','ddpm','mahalanobis','isolation_forest','lof','diffusion')
CLASSICAL=('mahalanobis','isolation_forest','lof')
PAIRS=[(i,j) for i in range(5) for j in range(i+1,5)]
BUDGETS={'demo':{'hvar':40,'tdvae':40,'tabddpm':300,'ddpm':40,'diffusion':2},'paper':{'hvar':300,'tdvae':300,'tabddpm':5000,'ddpm':1000,'diffusion':120}}

def _build(kind):
    if kind=='hvar':return HVar()
    if kind=='tdvae':return TDVAE()
    if kind=='tabddpm':return build_tab()
    if kind=='ddpm':return SimpleDDPM()
    if kind=='diffusion':return ConditionalDiffusion()
    raise ValueError(kind)

class Detector:
    """fit(train, validation, IDs) -> calibrate(reference, IDs) -> evaluate(query, IDs)."""
    def __init__(self,model='hvar',seed_value=42,profile='demo',budget=None,draws=None,bank=None):
        if model not in MODELS or profile not in BUDGETS:raise ValueError('Unknown model or profile.')
        default_draws=2048 if model=='tabddpm' and profile=='paper' else (128 if model in ['tdvae','tabddpm'] else (8 if profile=='demo' else 128))
        self.kind=model;self.seed=int(seed_value);self.profile=profile;self.budget=budget or BUDGETS[profile].get(model,0)
        self.draws=int(draws or default_draws);self.bank=int(bank if bank is not None else (314159 if model in ['tabddpm','ddpm'] else 17011))
        if self.draws<1 or (model in ['hvar','tdvae','diffusion'] and self.draws%2):raise ValueError('Conditional antithetic draws must be positive and even.')
        if model not in CLASSICAL and (not isinstance(self.budget,int) or self.budget<1):raise ValueError('Positive integer training budget required.')
        self.model=None;self.history=[]
    def _transform(self,x):
        if self.kind in ['hvar','tdvae','diffusion']:return ((x-self.mean)/self.scale).astype(np.float32)
        if self.kind=='tabddpm':
            flat=x.reshape(-1,15);return np.concatenate([(flat[:,NUM_INDEX]-self.mean)/self.scale,flat[:,CAT_INDEX]],1).astype(np.float32)
        return ((x[:,4]-self.mean)/self.scale).astype(np.float32)
    def fit(self,train,validation,train_ids,validation_ids):
        train=records(train);validation=records(validation);ti=id_set(train_ids,len(train));vi=id_set(validation_ids,len(validation))
        if ti&vi:raise ValueError('Training and validation subjects overlap.')
        if not np.isfinite(train[:,4]).all() or not np.isfinite(validation[:,4]).all():raise ValueError('Fit targets must be complete; no target completion.')
        if self.kind in ['tdvae','tabddpm'] and (not np.isfinite(train).all() or not np.isfinite(validation).all()):raise ValueError('This audited TD-VAE/TabDDPM fitting protocol requires complete source trajectories; masking is applied during training.')
        if self.kind in ['hvar','diffusion'] and (not np.isfinite(train[:,:4]).any((1,2)).all() or not np.isfinite(validation[:,:4]).any((1,2)).all()):raise ValueError('Fit records require some observed history.')
        self.fit_ids=ti|vi;seed(self.seed)
        if self.kind in ['hvar','tdvae','diffusion']:self.mean,self.scale=fit_scaler(train)
        else:
            values=train.reshape(-1,15)[:,NUM_INDEX] if self.kind=='tabddpm' else train[:,4]
            sc=StandardScaler().fit(values.astype(float));self.mean,self.scale=sc.mean_,sc.scale_
        x=self._transform(train);v=self._transform(validation)
        if self.kind in CLASSICAL:
            if self.kind=='mahalanobis':self.model=LedoitWolf()
            elif self.kind=='isolation_forest':self.model=IsolationForest(n_estimators=200,max_samples=256,random_state=self.seed,n_jobs=1)
            else:
                if len(x)<=20:raise ValueError('LOF requires more than 20 training records.')
                self.model=LocalOutlierFactor(n_neighbors=20,novelty=True,n_jobs=1)
            self.model.fit(x.astype(float));return self
        self.model=_build(self.kind);lr=.002 if self.kind=='tabddpm' else (.003 if self.kind=='diffusion' else .001)
        opt=torch.optim.AdamW(self.model.parameters(),lr=lr,weight_decay=.0001) if self.kind=='tabddpm' else torch.optim.Adam(self.model.parameters(),lr=lr,weight_decay=1e-6 if self.kind=='diffusion' else 0)
        self.history=[];best=float('inf');rng=np.random.default_rng(self.seed if self.kind=='tdvae' else self.seed+91000);start=time.monotonic()
        interval=250 if self.kind=='tabddpm' else (4 if self.kind=='diffusion' else 10)
        for step in range(1,self.budget+1):
            self.model.train();losses=[]
            if self.kind=='diffusion' and step==61:
                for g in opt.param_groups:g['lr']=.0003
            if self.kind in ['hvar','tdvae','diffusion']:
                mask=training_mask(len(x),rng)&np.isfinite(x[:,:4]);bad=~mask.any((1,2))
                while bad.any():mask[bad]=training_mask(int(bad.sum()),rng)&np.isfinite(x[bad,:4]);bad=~mask.any((1,2))
            if self.kind=='tabddpm':batches=[torch.randint(0,len(x),(1024,))]
            else:batches=torch.randperm(len(x)).split(256 if self.kind=='tdvae' else 64)
            for ix in batches:
                ix=ix.numpy();opt.zero_grad()
                if self.kind=='tdvae':
                    m=np.ones(x[ix].shape,bool);m[:,:4]=mask[ix];i,j=PAIRS[int(rng.integers(10))];loss,_=self.model.pair_loss(torch.tensor(x[ix]),torch.tensor(m),i,j)
                elif self.kind in ['hvar','diffusion']:
                    h=torch.tensor(clean_history(x[ix,:4],mask[ix]));m=torch.tensor(mask[ix]);y=torch.tensor(x[ix,4])
                    if self.kind=='hvar':loss=self.model.objective(h,m,y,torch.randn(len(ix),3,5),active=(0,1,2) if step<=150 else (0,1))
                    else:loss=self.model.objective(h,m,y,torch.randint(0,50,(len(ix),)),torch.randn(len(ix),3))
                elif self.kind=='tabddpm':ml,gl=self.model.mixed_loss(torch.tensor(x[ix]),{});loss=ml+gl
                else:
                    t=torch.randint(0,1000,(len(ix),));noise=torch.randn(len(ix),3);aa=diffusion_schedule()[t,None];xt=aa.sqrt()*torch.tensor(x[ix])+(1-aa).sqrt()*noise;loss=(self.model(xt,t)-noise).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training objective.')
                loss.backward()
                if self.kind=='tdvae':torch.nn.utils.clip_grad_norm_(self.model.parameters(),10.)
                opt.step();losses.append((float(loss.detach()),len(ix)))
            if self.kind=='tabddpm':
                for g in opt.param_groups:g['lr']=lr*(1-step/self.budget)
            row={'step':step,'training_loss':sum(a*b for a,b in losses)/sum(b for a,b in losses)}
            if step==1 or step%interval==0 or step==self.budget:
                val=self._validation(v);row['validation_loss']=val
                if val<best:best=val;self.best_step=step;best_state=copy.deepcopy(self.model.state_dict())
            self.history.append(row)
        self.model.load_state_dict(best_state);self.model.eval();self.fit_seconds=time.monotonic()-start
        return self
    @torch.no_grad()
    def _validation(self,v):
        self.model.eval();values=[]
        with torch.random.fork_rng():
            torch.manual_seed(271828)
            if self.kind in ['hvar','diffusion']:
                for j,scene in enumerate(['observed_history','mcar30','drop_week8']):
                    m=scenario_mask(v[:,:4],scene,271828+j);h=torch.tensor(clean_history(v[:,:4],m));mt=torch.tensor(m);y=torch.tensor(v[:,4]);g=torch.Generator().manual_seed(271828)
                    for _ in range(4):
                        if self.kind=='hvar':values.append(float(self.model.objective(h,mt,y,torch.randn(len(v),3,5,generator=g))))
                        else:
                            t=torch.randint(0,50,(len(v),),generator=g);noise=torch.randn(len(v),3,generator=g);parts=[]
                            for ix in torch.arange(len(v)).split(64):parts.append(float(self.model.objective(h[ix],mt[ix],y[ix],t[ix],noise[ix]))*len(ix))
                            values.append(sum(parts)/len(v))
            elif self.kind=='tdvae':
                for i,j in PAIRS:
                    for _ in range(4):
                        total=0.
                        for xx in torch.tensor(v).split(256):total+=float(self.model.pair_loss(xx,torch.isfinite(xx),i,j)[0])*len(xx)
                        values.append(total/len(v))
            elif self.kind=='tabddpm':
                for _ in range(4):
                    total=0.
                    for xx in torch.tensor(v).split(256):ml,gl=self.model.mixed_loss(xx,{});total+=float(ml+gl)*len(xx)
                    values.append(total/len(v))
            else:
                for _ in range(4):
                    t=torch.randint(0,1000,(len(v),));noise=torch.randn(len(v),3);aa=diffusion_schedule()[t,None];xt=aa.sqrt()*torch.tensor(v)+(1-aa).sqrt()*noise;values.append(float((self.model(xt,t)-noise).square().mean()))
        value=float(np.mean(values))
        if not np.isfinite(value):raise RuntimeError('Nonfinite validation loss.')
        return value
    @torch.no_grad()
    def predict_history(self,history):
        if self.kind not in ['hvar','tdvae','diffusion']:raise ValueError('Only conditional models predict from history.')
        h=np.asarray(history,dtype=np.float32)
        if h.ndim!=3 or h.shape[1:]!=(4,3) or not len(h) or np.isinf(h).any():raise ValueError('Pass only (N,4,3) historical values, NaN allowed.')
        if self.model is None:raise ValueError('Fit first.')
        z=((h-self.mean)/self.scale).astype(np.float32);m=np.isfinite(z)
        if self.kind=='tdvae':return self.model.predict(z,m,self.draws,self.bank)
        return conditional_draws(self.model,z,m,self.draws,self.bank,True,max_trajectories=8).mean(1)
    @torch.no_grad()
    def scores(self,x):
        if self.model is None:raise ValueError('Fit first.')
        raw=records(x);z=self._transform(raw);out=np.full(len(raw),np.nan)
        if self.kind in ['hvar','tdvae','diffusion']:
            pred=self.predict_history(raw[:,:4]);ep=np.abs(pred-z[:,4]);ok=np.isfinite(ep).all(1);out[ok]=ep[ok].mean(1)
            return {'scores':out,'eligible':ok,'prediction':pred,'endpoint_scores':ep}
        ok=np.isfinite(z).all(1)
        if ok.any():
            if self.kind=='tabddpm':out[ok]=tab_score(self.model,z[ok],self.draws,self.bank)
            elif self.kind=='ddpm':out[ok]=fixed_scores(self.model,z[ok],'ddpm',self.bank)[0]
            elif self.kind=='mahalanobis':out[ok]=self.model.mahalanobis(z[ok].astype(float))
            else:out[ok]=-self.model.score_samples(z[ok].astype(float))
        return {'scores':out,'eligible':ok}
    def fingerprint(self):
        import joblib
        if self.model is None:raise ValueError('Fit first.')
        h=hashlib.sha256(json.dumps([self.kind,self.draws,self.bank,sorted(self.fit_ids)]).encode());h.update(self.mean.tobytes());h.update(self.scale.tobytes())
        if self.kind in CLASSICAL:
            from .fingerprints import classical_state_digest
            h.update(classical_state_digest(self.model,self.kind).encode())
        else:
            for k,v in self.model.state_dict().items():h.update(k.encode());h.update(v.detach().numpy().tobytes())
        return h.hexdigest()
    def calibrate(self,x,subject_ids):
        x=records(x);ci=id_set(subject_ids,len(x))
        if ci&self.fit_ids:raise ValueError('Calibration overlaps fitted roles.')
        s=self.scores(x)['scores'];self.cal=np.sort(s[np.isfinite(s)])
        if not len(self.cal):raise ValueError('No eligible calibration records.')
        self.cal_ids=ci;self.cal_identity=self.fingerprint();return self
    def evaluate(self,x,subject_ids,alpha=.05):
        if not 0<alpha<1:raise ValueError('alpha must be between 0 and 1.')
        if not hasattr(self,'cal'):raise ValueError('Calibrate first.')
        if self.fingerprint()!=self.cal_identity:raise ValueError('Model or scoring settings changed; recalibrate.')
        x=records(x);qi=id_set(subject_ids,len(x))
        if qi&(self.fit_ids|self.cal_ids):raise ValueError('Query overlaps train/validation/calibration.')
        r=self.scores(x);p=np.full(len(x),np.nan);ok=r['eligible'];p[ok]=(1+len(self.cal)-np.searchsorted(self.cal,r['scores'][ok],side='left'))/(len(self.cal)+1)
        r['pvalues']=p;r['alerts']=ok&(p<=alpha);r['abstained']=~ok;return r
    def save(self,path):
        """Inference checkpoint; never use an untrusted classical pickle."""
        import joblib
        path=Path(path);path.mkdir(parents=True,exist_ok=False)
        meta={k:getattr(self,k) for k in ['kind','seed','profile','budget','draws','bank']};meta.update(fit_ids=sorted(self.fit_ids),history=self.history)
        if self.kind in CLASSICAL:joblib.dump(self.model,path/'model.joblib')
        else:torch.save(self.model.state_dict(),path/'model.pt')
        arrays={'mean':self.mean,'scale':self.scale}
        if hasattr(self,'cal'):arrays['cal']=self.cal;meta['cal_ids']=sorted(self.cal_ids);meta['cal_identity']=self.cal_identity
        np.savez(path/'arrays.npz',**arrays);(path/'metadata.json').write_text(json.dumps(meta,indent=2));return path
    @classmethod
    def load(cls,path):
        import joblib
        path=Path(path);m=json.loads((path/'metadata.json').read_text());obj=cls(m['kind'],m['seed'],m['profile'],m['budget'],m['draws'],m['bank']);z=np.load(path/'arrays.npz');obj.mean=z['mean'];obj.scale=z['scale'];obj.fit_ids=set(m['fit_ids']);obj.history=m['history']
        if obj.kind in CLASSICAL:obj.model=joblib.load(path/'model.joblib')
        else:obj.model=_build(obj.kind);obj.model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True));obj.model.eval()
        if 'cal_ids' in m:obj.cal=z['cal'];obj.cal_ids=set(m['cal_ids']);obj.cal_identity=m['cal_identity']
        return obj
