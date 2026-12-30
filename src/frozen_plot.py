"""Median-area examples within labels, respecting separate rings and graph edges."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .fourier import reconstruct
from .batch import write


def make(dest):
    plt.rcParams['font.family']='Microsoft YaHei'
    with (dest/'features.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    rings = defaultdict(list)
    with (dest/'spectra.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rings[r['sample_id']].append(r)
    chosen = []
    for c in '0流α2':
        pool = sorted((r for r in rows if r['character_label']==c and int(r['usable'])),
                      key=lambda r:(int(r['area']),r['sample_id']))
        if pool:
            chosen.append(pool[len(pool)//2])
    fig,axes = plt.subplots(len(chosen),5,figsize=(13,2.6*len(chosen)),squeeze=False,layout='constrained')
    for ax,h in zip(axes[0],['原始掩膜','4 阶轮廓','32 阶轮廓','骨架与最长可用分支','该分支的曲率']):
        ax.set_title(h,pad=16)
    for row,axs in zip(chosen,axes):
        sid = row['sample_id']
        with np.load(dest/'arrays'/f'{sid}.npz') as z:
            m = z['mask']
            for ax in axs[:4]:
                ax.set_aspect('equal')
                ax.set_xlim(-5,m.shape[1]+4)
                ax.set_ylim(m.shape[0]+4,-5)
                ax.axis('off')
            axs[0].imshow(m,cmap='gray_r',interpolation='nearest')
            axs[0].text(.5,-.04,sid,transform=axs[0].transAxes,ha='center',va='top',fontsize=8)
            for ax,k in zip(axs[1:3],[4,32]):
                for r in rings[sid]:
                    u = reconstruct(z['fft'+r['ring']],k)
                    v = np.r_[u,u[0]]*float(r['scale'])+complex(float(r['cx']),float(r['cy']))
                    ax.plot(v.real,v.imag,color='#006b78' if r['kind']=='outer' else '#ba4e20',lw=1.2)
            axs[3].imshow(z['sk'],cmap='gray_r',interpolation='nearest')
            p = max((z[key] for key in z.files if key.startswith('curve')),key=lambda a:a[-1,0]-a[0,0])
            axs[3].plot(p[:,1],p[:,2],color='#bb4820',lw=2)
            ax = axs[4]
            ax.axhline(0,color='0.8',lw=1)
            ax.plot(p[:,0],p[:,7],color='#bb4820')
            ax.set_xlabel('弧长 (px)')
            ax.set_ylabel('κ (1/px)')
            ax.spines[['top','right']].set_visible(False)
    fig.savefig(dest/'examples.png',dpi=125)
    plt.close(fig)
    write(dest/'examples.json',chosen)


if __name__=='__main__':
    make(Path(sys.argv[1]))
