import argparse,json
from pathlib import Path
from .api import MODELS

def main():
    p=argparse.ArgumentParser(prog='python -m longad');sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run',help='Fit/evaluate a fresh synthetic benchmark.');run.add_argument('--config',required=True);run.add_argument('--output',required=True);run.add_argument('--models',nargs='+',choices=MODELS);run.add_argument('--seed',type=int)
    check=sub.add_parser('doctor',help='Report environment and optional-backend availability.')
    args=p.parse_args()
    if args.command=='doctor':
        import importlib.metadata as m,os,platform
        for pkg in ['numpy','torch','pandas','scipy','scikit-learn','matplotlib','joblib','nbformat','nbclient','ipykernel','jupyterlab','tqdm']:
            try:print(pkg,m.version(pkg))
            except m.PackageNotFoundError:print(pkg,'not installed (see docs/INSTALL.md)')
        print('Python',platform.python_version());print('Optional backend configured:',bool(os.environ.get('LONGAD_IMDIFFUSION')));return
    from .experiment import run_experiment
    cfg=json.loads(Path(args.config).read_text())
    if args.models:cfg['models']=args.models
    if args.seed is not None:cfg['training_seeds']=[args.seed]
    result=run_experiment(cfg,args.output)
    import matplotlib
    matplotlib.use("Agg")  # CLI exports do not require a display server.
    from .plotting import plot_run
    plot_run(result,Path(args.output)/'figures');print(result['metrics'].groupby('model')[['auroc','ap','detection','unmodified_alert','coverage']].mean().round(3).to_string())
if __name__=='__main__':main()
