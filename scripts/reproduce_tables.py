"""Recompute archived synthetic model summaries; no fitting, external files or network."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.stats import t
P=Path(__file__).resolve().parents[1]
def main():
 a=argparse.ArgumentParser();a.add_argument('--output',required=True);args=a.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
 raw=pd.read_csv(P/'results/synthetic_archive/model_metrics.csv');saved=pd.read_csv(P/'results/synthetic_archive/model_summary.csv');rows=[]
 for _,r in saved.iterrows():
  g=raw[(raw.dgp==r.dgp)&(raw.model==r.model)&(raw.mechanism==r.mechanism)];v=g[r.metric].dropna().to_numpy();assert len(v)==g.loc[g[r.metric].notna(),'rep'].nunique();n=len(v);mean=float(v.mean());sd=float(v.std(ddof=1));mcse=sd/np.sqrt(n);delta=t.ppf(.975,n-1)*mcse
  calc={'n_replicates':n,'mean':mean,'sd':sd,'mcse':mcse,'mc95_lower':mean-delta,'mc95_upper':mean+delta}
  for k,value in calc.items():np.testing.assert_allclose(value,r[k],rtol=1e-10,atol=1e-12)
  rows.append({'dgp':r.dgp,'model':r.model,'mechanism':r.mechanism,'metric':r.metric,**calc})
 pd.DataFrame(rows).to_csv(out/'recomputed_model_summary.csv',index=False)
 for n in ['paired_mechanism_average_summary.csv','model_clean_summary.csv','stress_summary.csv','stream_summary.csv']:pd.read_csv(P/'results/synthetic_archive'/n).to_csv(out/n,index=False)
 report={'all_passed':True,'model_summary_rows_recomputed':len(rows),'raw_replicate_metric_rows':len(raw),'clinical_data_read':False,'models_fitted':0,'other_tables':'copied archived summaries, not recomputed by this script'};(out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
