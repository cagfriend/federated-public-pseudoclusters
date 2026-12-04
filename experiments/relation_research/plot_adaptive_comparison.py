"""Plot 300-round adaptive consensus v2 vs original anchor, fixed kNN, and external baselines."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHOD_STYLES = {
    'consensus_anchor_adaptive_v2': ('Adaptive Consensus v2 (primary)', '#d62728', '-'),
    'consensus_anchor_knn': ('Fixed kNN Consensus (w=0.25)', '#1f77b4', '--'),
    'anchored_stateless': ('Original Anchor (stateless 8-bit)', '#17becf', '-.'),
    'Hetero-SSFL_rotating': ('Hetero-SSFL rotating', '#2ca02c', '-'),
    'Hetero-SSFL_fixed': ('Hetero-SSFL fixed', '#9467bd', ':'),
    'FedMKD_fixed': ('FedMKD fixed', '#ff7f0e', '-'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--external-curves', type=Path, required=True)
    a = p.parse_args()

    s_df = pd.read_csv(a.results / 'curves.csv')
    e_df = pd.read_csv(a.external_curves)
    data = pd.concat([s_df, e_df], ignore_index=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for row, part in enumerate(('iid', 'dirichlet_0.1')):
        for method, (label, color, style) in METHOD_STYLES.items():
            sub = data[(data['partition'] == part) & (data['method'] == method)]
            if sub.empty:
                continue
            grouped = sub.groupby('round')
            mean = grouped[['encoder_acc_pct', 'bytes', 'peak_node_cumulative_bytes']].mean().sort_index()
            std = grouped['encoder_acc_pct'].std().reindex(mean.index).fillna(0)
            axes[row, 0].plot(mean.index, mean.encoder_acc_pct, label=label, color=color, linestyle=style, linewidth=1.8)
            axes[row, 0].fill_between(mean.index, mean.encoder_acc_pct - std, mean.encoder_acc_pct + std, color=color, alpha=0.07)
            axes[row, 1].plot(mean.index, mean.bytes / 1e6, color=color, linestyle=style, linewidth=1.8)
            axes[row, 2].plot(mean.index, mean.peak_node_cumulative_bytes / 1e6, color=color, linestyle=style, linewidth=1.8)
        for col, title in enumerate(['Encoder ACC (4-seed mean +/- std)', 'Total network bytes', 'Max cumulative node Tx+Rx']):
            ax = axes[row, col]
            ax.set_title(('IID' if row == 0 else 'Non-IID Dirichlet alpha=0.1') + ' | ' + title)
            ax.set_xlabel('Round')
            ax.grid(alpha=0.25)
        axes[row, 0].set_ylabel('ACC (%)')
        for col in (1, 2):
            axes[row, col].set_ylabel('MB (decimal; symlog)')
            axes[row, col].set_yscale('symlog', linthresh=0.1)
    axes[0, 0].legend(fontsize=8)
    out = a.results / 'comparison_curves.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
