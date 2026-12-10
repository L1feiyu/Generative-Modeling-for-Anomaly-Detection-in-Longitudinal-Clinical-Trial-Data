"""Fresh synthetic benchmark: model fits never see injected query labels."""
from pathlib import Path
import json,platform,sys,time
import numpy as np
import pandas as pd
import torch,scipy,sklearn
from sklearn.metrics import roc_auc_score,average_precision_score
from .api import Detector
from .data import make_cohort,COLUMNS,mask_history
from .injection import inject
MECHANISMS=['bounded_jump_1sd','bounded_jump_2sd','copy_forward','endpoint_swap','decimal_shift']

def metrics(labels,result):
    y=np.asarray(labels,bool);ok=result['eligible'];p=result['pvalues'];s=result['scores'];pos=y&ok;neg=~y&ok
    return {'auroc':float(roc_auc_score(y[ok],s[ok])) if pos.any() and neg.any() else None,'ap':float(average_precision_score(y[ok],s[ok])) if pos.any() and neg.any() else None,'detection':float(result['alerts'][pos].mean()) if pos.any() else None,'unmodified_alert':float(result['alerts'][neg].mean()) if neg.any() else None,'coverage':float(ok.mean()),'injected_count':int(y.sum()),'eligible_injected':int(pos.sum()),'all_injected_detection':float(result['alerts'][y].mean()) if y.any() else None}

def make_cases(cohort,seeds=(1001,),prevalence=.05):
    clean=pd.DataFrame(cohort['test'].reshape(-1,15),columns=COLUMNS);train=pd.DataFrame(cohort['train'].reshape(-1,15),columns=COLUMNS);cases={}
    for mechanism in MECHANISMS:
        for seed in seeds:
            x,y,mask,audit=inject(clean,train,mechanism,int(seed),prevalence)
            cases[f'{mechanism}_{seed}']={'x':x.reshape(-1,5,3),'labels':y,'cell_mask':mask.reshape(-1,5,3),'mechanism':mechanism,'injection_seed':int(seed),'audit':audit}
    return cases

def run_experiment(config,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    (output/'config.json').write_text(json.dumps(config,indent=2));cohort=make_cohort(config.get('data_seed',42),config.get('dgp','linear'),config.get('sizes'));np.savez_compressed(output/'synthetic_cohort.npz',**cohort)
    cases=make_cases(cohort,config.get('injection_seeds',[1001]),config.get('prevalence',.05));rows=[];coverage=[];models={};scores={}
    for kind in config['models']:
        for s in config.get('training_seeds',[42]):
            kw=config.get('model_settings',{}).get(kind,{})
            model=Detector(kind,seed_value=s,profile=config.get('profile','demo'),**kw)
            model.fit(cohort['train'],cohort['validation'],cohort['train_id'],cohort['validation_id']);model.calibrate(cohort['calibration'],cohort['calibration_id']);models[f'{kind}_{s}']=model
            model.save(output/'checkpoints'/f'{kind}_{s}')
            for name,case in cases.items():
                result=model.evaluate(case['x'],cohort['test_id']);row=metrics(case['labels'],result);row.update(model=kind,training_seed=s,mechanism=case['mechanism'],injection_seed=case['injection_seed']);rows.append(row)
                key=f'{kind}_{s}_{name}';scores[key]={**result,'labels':case['labels']};np.savez_compressed(output/f'{key}.npz',**scores[key])
            for scene in ['observed_history','mcar30','drop_week8','missing_targets30']:
                if scene=='missing_targets30':
                    q=cohort['test'].copy();q[:,4][np.random.default_rng(9101).random(q[:,4].shape)<.3]=np.nan
                else:q=mask_history(cohort['test'],scene)
                available=model.scores(q)['eligible'];coverage.append({'model':kind,'training_seed':s,'scene':scene,'coverage':float(available.mean()),'eligible':int(available.sum()),'total':len(q)})
            print(f'Completed {kind}, seed {s}',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(output/'metrics.csv',index=False);pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    frame.groupby('model')[['auroc','ap','detection','unmodified_alert','coverage']].mean().to_csv(output/'summary.csv')
    env={'python':platform.python_version(),'platform':platform.system()+' '+platform.machine(),'numpy':np.__version__,'torch':torch.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}
    (output/'run.json').write_text(json.dumps({'completed':True,'fresh_synthetic_demo':True,'paper_results_reproduced':False,'environment':env,'seconds':time.monotonic()-start,'models':list(models),'metric_rows':len(rows)},indent=2))
    return {'cohort':cohort,'cases':cases,'models':models,'scores':scores,'metrics':frame,'coverage':pd.DataFrame(coverage),'output':output}
