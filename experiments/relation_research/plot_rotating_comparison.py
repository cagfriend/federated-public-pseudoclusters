"""Plot already completed rotating comparison CSVs; never starts training."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
METHODS={'anchored_rotating':('Anchored rotating','#d62728'),'pairgraph_local_rotating':('Local ranking rotating','#1f77b4'),'Hetero-SSFL_rotating':('Hetero rotating','#2ca02c'),'Hetero-SSFL_fixed':('Hetero fixed','#9467bd'),'FedMKD_fixed':('FedMKD fixed','#ff7f0e')}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);a=p.parse_args()
 data=pd.read_csv(a.results/'curves.csv')
 fig,axes=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
 for row,part in enumerate(['iid','dirichlet_0.1']):
  for method,(label,color) in METHODS.items():
   grouped=data[(data['partition']==part)&(data['method']==method)].groupby('round')
   mean=grouped[['encoder_acc_pct','bytes','peak_node_cumulative_bytes']].mean().sort_index()
   std=grouped['encoder_acc_pct'].std().reindex(mean.index).fillna(0)
   axes[row,0].plot(mean.index,mean.encoder_acc_pct,label=label,color=color)
   axes[row,0].fill_between(mean.index,mean.encoder_acc_pct-std,mean.encoder_acc_pct+std,color=color,alpha=.08)
   axes[row,1].plot(mean.index,mean.bytes/1e6,color=color)
   axes[row,2].plot(mean.index,mean.peak_node_cumulative_bytes/1e6,color=color)
  for col,title in enumerate(['Encoder ACC (mean +/- seed std)','Network bytes','Max cumulative node Tx+Rx']):
   ax=axes[row,col];ax.set_title(('IID' if row==0 else 'Non-IID alpha=0.1')+' | '+title);ax.set_xlabel('Round');ax.grid(alpha=.25)
  axes[row,0].set_ylabel('ACC (%)')
  for col in [1,2]:axes[row,col].set_ylabel('MB (decimal; symlog)');axes[row,col].set_yscale('symlog',linthresh=.1)
 axes[0,0].legend(fontsize=8)
 fig.savefig(a.results/'comparison_curves.png',dpi=150)
 plt.close(fig)
 print(a.results/'comparison_curves.png')
if __name__=='__main__':main()
