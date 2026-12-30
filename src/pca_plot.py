"""Figures for the residual PCA: page scatter with within-page spread, and loadings."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def page_spread(scores, pages, n_components=2):
    """Per-page standard deviation of each PC score (within-page spread)."""
    pages = np.array(pages)
    order = sorted(set(pages))
    return order, np.array([[float(scores[pages == p, j].std()) for j in range(n_components)]
                            for p in order])


def _read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def make(dest):
    plt.rcParams['font.family'] = 'Microsoft YaHei'
    sample = _read(dest/'sample_scores.csv')
    page = _read(dest/'page_scores.csv')
    load = _read(dest/'loadings.csv')
    scores = np.array([[float(r['pc1']), float(r['pc2'])] for r in sample])
    pages = [r['page_id'] for r in sample]
    order, spread = page_spread(scores, pages)
    spread = {p: s for p, s in zip(order, spread)}

    fig, ax = plt.subplots(figsize=(7.5, 5.5), layout='constrained')
    for r in page:
        pid = r['page_id']
        x, y = float(r['pc1']), float(r['pc2'])
        sx, sy = spread[pid]
        ax.errorbar(x, y, xerr=sx, yerr=sy, fmt='o', ms=5, alpha=.35,
                    color='tab:blue', ecolor='tab:blue', capsize=2)
        ax.annotate(pid[5:], (x, y), xytext=(5, 4), textcoords='offset points', fontsize=9)
    ax.axhline(0, color='gray', lw=.5)
    ax.axvline(0, color='gray', lw=.5)
    ax.set_xlabel('PC1 轮廓频率细节（页均值）')
    ax.set_ylabel('PC2 局部曲率（页均值）')
    ax.set_title('17 个训练页的残差主成分均值，误差棒为同页样本标准差', fontsize=10)
    fig.savefig(dest/'page_scatter.png', dpi=160)
    plt.close(fig)

    feats = [r['feature'] for r in load]
    pc1 = [float(r['pc1']) for r in load]
    pc2 = [float(r['pc2']) for r in load]
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(7.5, 5.5), layout='constrained')
    ax.barh(y - .2, pc1, height=.4, label='PC1')
    ax.barh(y + .2, pc2, height=.4, label='PC2')
    ax.set_yticks(y, feats)
    ax.axvline(0, color='gray', lw=.5)
    ax.set_xlabel('载荷')
    ax.set_title('同字符标准化后残差的前两个主成分', fontsize=10)
    ax.legend()
    fig.savefig(dest/'loadings.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    make(Path(sys.argv[1]))
