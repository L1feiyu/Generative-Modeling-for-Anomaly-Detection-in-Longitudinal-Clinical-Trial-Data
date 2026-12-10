"""Unchanged detector-independent injection function copied from Phase1."""
import math
import numpy as np
import pandas as pd
TARGETS=["EASI_wk12","NRS_wk12","IGA_wk12"]

def inject(clean,train,scenario,seed,prevalence=.05):
    """Returns a new dataframe, row labels and a complete cell-level audit."""
    rng=np.random.default_rng(seed);n=len(clean);k=math.ceil(n*prevalence);out=clean.copy(deep=True);audit=[]
    lo=train[TARGETS].min();hi=train[TARGETS].max();sd=train[TARGETS].std(ddof=0)
    if scenario=='copy_forward':eligible=np.flatnonzero(clean.EASI_wk8.to_numpy()!=clean.EASI_wk12.to_numpy())
    elif scenario=='decimal_shift':eligible=np.flatnonzero((clean.EASI_wk12.to_numpy()>max(0,float(lo.iloc[0]))))
    elif scenario=='endpoint_swap':eligible=np.flatnonzero(~clean.EASI_wk12.duplicated().to_numpy())
    else:eligible=np.arange(n)
    if len(eligible)<k:raise ValueError('Insufficient non-no-op injection candidates')
    rows=np.sort(rng.choice(eligible,k,replace=False));donors=np.roll(rows,1)
    for j,row in enumerate(rows):
        col=TARGETS[int(rng.integers(3))] if scenario.startswith('bounded_jump') else 'EASI_wk12'
        before=float(clean.at[row,col]);donor=None
        if scenario.startswith('bounded_jump'):
            severity=1 if scenario=='bounded_jump_1sd' else 2
            delta=float(severity if col.startswith('IGA') else severity*sd[col]);sign=int(rng.choice([-1,1]))
            after=float(np.clip(before+sign*delta,lo[col],hi[col]))
            if np.float32(after)==np.float32(before):after=float(np.clip(before-sign*delta,lo[col],hi[col]))
        elif scenario=='copy_forward':after=float(clean.at[row,'EASI_wk8'])
        elif scenario=='endpoint_swap':
            donor=int(donors[j]);after=float(clean.at[donor,col])
        elif scenario=='decimal_shift':after=float(max(lo[col],before/10))
        else:raise ValueError(scenario)
        after=float(np.float32(after))
        if after==np.float32(before):raise ValueError('No-op cannot be labeled an injection')
        out.at[row,col]=after
        audit.append({'row':int(row),'endpoint':col.split('_')[0],'column':col,'visit':12,'before':float(np.float32(before)),
                      'after':after,'donor_row':donor,'scenario':scenario,'seed':seed})
    original=clean.to_numpy(np.float32);corrupt=out.to_numpy(np.float32);cell_mask=original!=corrupt
    labels=cell_mask.any(1).astype(np.int64)
    assert labels.sum()==k and cell_mask.sum()==k
    history=[i for i,c in enumerate(clean.columns) if c not in TARGETS]
    assert np.array_equal(original[:,history],corrupt[:,history])
    assert np.isfinite(corrupt).all()
    for c in [c for c in clean if c.startswith('IGA')]:
        v=out[c].to_numpy();assert ((v>=0)&(v<=4)&(v==np.floor(v))).all()
    if scenario.startswith('bounded_jump') or scenario=='decimal_shift':
        for a in audit:assert float(lo[a['column']])-1e-5<=a['after']<=float(hi[a['column']])+1e-5
    if scenario=='endpoint_swap':assert np.array_equal(np.sort(original[:,clean.columns.get_loc('EASI_wk12')]),np.sort(corrupt[:,clean.columns.get_loc('EASI_wk12')]))
    return corrupt,labels,cell_mask,audit
