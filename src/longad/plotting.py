"""Matplotlib only; all example figures originate from synthetic records."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,precision_recall_curve
from .data import WEEKS,ENDPOINTS

def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'savefig.dpi':160,'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.15})

def save(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);fig.savefig(folder/f'{name}.png',bbox_inches='tight');fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')

def plot_run(result,folder):
    import matplotlib.pyplot as plt
    style();figures=[];c=result['cohort']
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
    for e,ax in enumerate(axes):
        for j in range(min(12,len(c['test']))):ax.plot(WEEKS,c['test'][j,:,e],alpha=.45,lw=1.1)
        ax.set(title=ENDPOINTS[e],xlabel='Nominal week');ax.set_xticks(WEEKS)
    fig.suptitle('Fresh synthetic trajectories — teaching example');save(fig,folder,'synthetic_trajectories');figures.append(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for key,model in result['models'].items():
        if not model.history:continue
        h=pd.DataFrame(model.history);h=h.dropna(subset=['validation_loss']);axes[0].plot(h.step,h.validation_loss,marker='.',label=key)
    axes[0].set(title='Validation objectives (different scales)',xlabel='Epoch / optimizer step',ylabel='Native objective')
    if axes[0].lines:axes[0].legend(fontsize=8)
    else:axes[0].text(.5,.5,'Classical estimators: one fit, no epoch curve',ha='center',va='center',transform=axes[0].transAxes)
    summary=result['metrics'].groupby('model')[['auroc','ap']].mean();summary.plot.bar(ax=axes[1],rot=20,color=['#0072B2','#E69F00']);axes[1].set(title='Demo: mean over five mechanisms',ylim=(0,1),ylabel='Metric',xlabel='');save(fig,folder,'training_and_metrics');figures.append(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained');case=next(v for v in result['cases'].values() if v['mechanism']=='bounded_jump_2sd');name=next(k for k,v in result['cases'].items() if v is case)
    for key in result['models']:
        r=result['scores'][key+'_'+name];ok=r['eligible'];y=r['labels'][ok];s=r['scores'][ok];fpr,tpr,_=roc_curve(y,s);precision,recall,_=precision_recall_curve(y,s);axes[0].plot(fpr,tpr,label=key);axes[1].plot(recall,precision,label=key)
    axes[0].plot([0,1],[0,1],'--',color='gray',lw=1);axes[1].axhline(case['labels'].mean(),ls='--',color='gray',lw=1)
    axes[0].set(xlabel='Unmodified-record alert fraction',ylabel='Injected-record detection',title='Demo ROC: 2 SD jump',xlim=(0,1),ylim=(0,1));axes[1].set(xlabel='Recall',ylabel='Precision',title='Demo precision–recall: 2 SD jump',xlim=(0,1),ylim=(0,1));axes[1].legend(fontsize=8);save(fig,folder,'roc_pr');figures.append(fig)
    fig,ax=plt.subplots(figsize=(9,3.7),layout='constrained');table=result['coverage'].pivot_table(index='model',columns='scene',values='coverage');im=ax.imshow(table.to_numpy(),vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set_xticks(range(len(table.columns)),table.columns,rotation=12);ax.set_yticks(range(len(table)),table.index)
    for i in range(len(table)):
        for j in range(len(table.columns)):ax.text(j,i,f'{table.iloc[i,j]:.1%}',ha='center',va='center',color='white' if table.iloc[i,j]>.6 else 'black')
    fig.colorbar(im,ax=ax,label='Eligible fraction');ax.set_title('Scoring coverage — abstention is not normality');save(fig,folder,'missingness_coverage');figures.append(fig)
    return figures

def plot_archive(root,folder):
    import matplotlib.pyplot as plt
    style();p=Path(root)/'results/synthetic_archive';frame=pd.read_csv(p/'model_summary.csv');d=frame[(frame.metric=='tpr_0.05')&frame.model.isin(['hvar','diffusion','lof'])]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    mechanisms=['jump_2sd','copy_forward','decimal_shift'];colors={'hvar':'#0072B2','diffusion':'#D55E00','lof':'#009E73'}
    for ax,dgp in zip(axes,['linear','nonlinear']):
        for j,model in enumerate(colors):
            z=d[(d.dgp==dgp)&(d.model==model)].set_index('mechanism').loc[mechanisms]
            ax.errorbar(np.arange(3)+(j-1)*.18,z['mean'],yerr=z['mcse'],fmt='o',capsize=3,color=colors[model],label=f'{model} (R={int(z.n_replicates.iloc[0])})')
        ax.set_xticks(range(3),['2 SD jump','Copy-forward','Decimal shift']);ax.set(ylim=(0,1.05),title=dgp.capitalize(),ylabel='Detection at calibrated alpha = 0.05');ax.legend(fontsize=8)
    fig.suptitle('Archived independent simulations: mean ± MCSE\nTD-VAE and TabDDPM were not evaluated in these cohorts',fontsize=11);save(fig,folder,'archived_simulation_detection');return fig
