import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .fourier import reconstruct,ORDERS
from .experiment import out
from .catalog import write

def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def run():
    features=read('features')
    spectra=read('spectra')
    ids=[next(r['sample_id'] for r in features if r['character_label']==label) for label in '8流力α']
    write(out/'figure_index.json',dict(atlas=ids,errors=[r['sample_id'] for r in features]))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(len(ids),6,figsize=(12,9),width_ratios=[1,1,1,1,1,1.7],layout='constrained')
    for row,sid in zip(axes,ids):
        a=np.load(out/'arrays'/f'{sid}.npz')
        row[0].imshow(a['gray'],cmap='gray',vmin=0,vmax=255)
        row[0].set_xlabel(sid,fontsize=8)
        for ax in row[:5]:
            ax.set(xticks=[],yticks=[])
            for s in ax.spines.values():s.set_visible(False)
        for k,ax in zip((2,8,32),row[1:4]):
            ax.set_aspect('equal')
            ax.set(xlim=row[0].get_xlim(),ylim=row[0].get_ylim())
            for r in spectra:
                if r['sample_id']!=sid:continue
                z=reconstruct(a['fft'+r['ring']],k)*float(r['scale'])+complex(float(r['cx']),float(r['cy']))
                z=np.r_[z,z[0]]
                ax.plot(z.real,z.imag,color='#076967' if r['kind']=='outer' else '#dc6929',lw=1.2)
        row[4].imshow(a['gray'],cmap='gray',alpha=.25)
        y,x=np.nonzero(a['sk'])
        row[4].scatter(x,y,s=2,color='#263e68')
        names=[n for n in a.files if n.startswith('curve')]
        if names:
            n=max(names,key=lambda name:len(a[name]))
            v=a[n]
            row[4].plot(v[:,1],v[:,2],color='#db503b',lw=1.6)
            row[5].axhline(0,color='.7',lw=.7)
            row[5].plot(v[:,0],v[:,7],color='#db503b')
            row[5].set_xlabel(n+'   /   arc length (px)')
        a.close()
    for ax,t in zip(axes[0],['Original','K = 2','K = 8','K = 32','Skeleton','Longest branch  κ (1/px)']):ax.set_title(t,fontsize=10)
    fig.savefig(out/'atlas.png',dpi=130)
    plt.close(fig)
    fig,(ax,b)=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for kind,color in [('outer','#076967'),('hole','#dc6929')]:
        subset=[r for r in spectra if r['kind']==kind]
        low,med,high=np.percentile([[float(r[f'rmse{k}']) for k in ORDERS] for r in subset],[25,50,75],axis=0)
        ax.plot(ORDERS,med,'o-',color=color,label=f'{kind} (n={len(subset)})')
        ax.fill_between(ORDERS,low,high,alpha=.13,color=color)
    ax.set(xscale='log',yscale='log',xlabel='Truncation order K',ylabel='Normalized RMSE',title='Contour median and interquartile range')
    ax.set_xticks(ORDERS,labels=ORDERS)
    ax.minorticks_off()
    ax.legend(frameon=False)
    keys=['holes','components','endpoints']
    counts=[sum(any(r[k]!=r[k+str(t)] for t in (135,175)) for r in features) for k in keys]
    bars=b.barh(keys,counts,color=['#2b7879','#42849b','#345477'])
    b.bar_label(bars,padding=5)
    b.set(xlim=(0,len(features)),xlabel='Number of crops',title='Any change at 135 or 175 vs. 155')
    fig.savefig(out/'errors.png',dpi=135)
    plt.close(fig)

if __name__=='__main__':run()
