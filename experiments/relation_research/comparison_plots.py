"""Plot matched encoder ACC and cumulative application-layer bytes, no training."""
from pathlib import Path
from collections import defaultdict
import numpy as np

LABELS={'qflesd_1e3_self':'ESD Self','qflesd_1e3_peers':'ESD Peers','qflesd_1e3_shuffled':'ESD Shuffled',
        'softw_self':'Mixed Self','mix_4s_peers':'Mixed Peers','mix_4s_shuffled':'Mixed Shuffled',
        'esd_self':'ESD Self','normexp_peers':'NormExp-ESD Peers','normexp_shuffled':'NormExp Shuffled',
        'baseline_peers':'Old Peers','local_only':'Local Only','Hetero-SSFL':'Hetero-SSFL','FedMKD':'FedMKD'}


def make_plots(out,rows,arms,budget_bytes=120000000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[dict(r,round=int(r['round']),encoder_acc=float(r['encoder_acc']),bytes=int(float(r['bytes']))) for r in rows]
    palette={arm:plt.get_cmap('tab10')(i%10) for i,arm in enumerate(arms)}
    grouped=defaultdict(list)
    for r in rows:grouped[(r['arm'],r['round'])].append(r)
    def panels(path,data,title):
        points=defaultdict(list)
        for r in data:points[(r['arm'],r['round'])].append(r)
        fig,axes=plt.subplots(1,3,figsize=(16,4.5))
        for arm in arms:
            rounds=sorted(n for a,n in points if a==arm)
            if not rounds:continue
            acc=[100*np.mean([r['encoder_acc'] for r in points[(arm,n)]]) for n in rounds]
            byte=[np.mean([r['bytes'] for r in points[(arm,n)]])/1e6 for n in rounds]
            name=LABELS.get(arm,arm)
            axes[0].plot(rounds,acc,label=name,linewidth=1.8,color=palette[arm])
            axes[1].plot(rounds,byte,label=name,linewidth=1.8,color=palette[arm])
            if max(byte)==0:
                axes[2].scatter([0],[acc[-1]],label=name+' (final)',s=45,color=palette[arm])
            else:axes[2].plot(byte,acc,label=name,linewidth=1.8,color=palette[arm])
        axes[0].set(xlabel='Round',ylabel='Encoder clustering ACC (%)')
        axes[1].set(xlabel='Round',ylabel='Cumulative bytes (MB, symlog)')
        axes[1].set_yscale('symlog',linthresh=1)
        axes[1].axhline(budget_bytes/1e6,color='grey',linestyle=':',label='ESD budget')
        axes[2].set(xlabel='Cumulative bytes (MB, symlog)',ylabel='Encoder clustering ACC (%)')
        axes[2].set_xscale('symlog',linthresh=1)
        axes[2].axvline(budget_bytes/1e6,color='grey',linestyle=':')
        for ax in axes:ax.grid(True,alpha=.25);ax.legend(fontsize=8)
        fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
    paths=[]
    path=out/'comparison_curves.png';panels(path,rows,'Matched methods: mean across seed/partition cases');paths.append(path)
    directory=out/'plots';directory.mkdir(exist_ok=True)
    for seed,part in sorted({(r['seed'],r['partition']) for r in rows}):
        data=[r for r in rows if (r['seed'],r['partition'])==(seed,part)]
        path=directory/f'{seed}_{part}.png';panels(path,data,f'Seed {seed}, {part}');paths.append(path)
    last=max(r['round'] for r in rows)
    acc=[];byte=[];names=[];colors=[]
    for arm in arms:
        final=grouped.get((arm,last),[])
        if not final:continue
        acc.append(100*np.mean([r['encoder_acc'] for r in final]));byte.append(np.mean([r['bytes'] for r in final])/1e6);names.append(LABELS.get(arm,arm));colors.append(palette[arm])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].bar(names,acc,color=colors);axes[0].set(ylabel='Final encoder ACC (%)',ylim=(0,100))
    axes[1].bar(names,byte,color=colors);axes[1].set_yscale('symlog',linthresh=1);axes[1].set(ylabel='Final cumulative bytes (MB, symlog)')
    axes[1].axhline(budget_bytes/1e6,color='grey',linestyle=':',label='ESD budget only');axes[1].legend(fontsize=8)
    for i in range(len(names)):
        axes[0].annotate(f'{acc[i]:.2f}',(i,acc[i]),xytext=(0,3),textcoords='offset points',ha='center',fontsize=9)
        axes[1].annotate(f'{byte[i]:.2f} MB',(i,byte[i]),xytext=(0,3),textcoords='offset points',ha='center',fontsize=9)
    for ax in axes:ax.tick_params(axis='x',labelrotation=20);ax.grid(axis='y',alpha=.25)
    fig.suptitle(f'Final checkpoint: round {last}');fig.tight_layout();path=out/'comparison_final.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(path)
    return paths
