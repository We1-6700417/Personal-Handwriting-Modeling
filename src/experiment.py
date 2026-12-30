"""Run only on reviewed crops. Output paths refer to local sample IDs."""
import csv,json,platform,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from .catalog import write
from .dataset import samples
from .geometry import measure
from .fourier import describe,ORDERS,N
from .skeleton import trace
from .curvature import curve,SIGMA,MIN_LENGTH

out=Path('outputs')
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def analyze(meta,gray,issues,*,exact_mask=None,dest=out):
    sid=meta['sample_id']
    mask=gray<155 if exact_mask is None else exact_mask
    f,rings=measure(mask)
    g,paths,sk,dist=trace(mask)
    row={**meta,**f,**g}
    for cutoff in ((135,175) if exact_mask is None else ()):
        alt=gray<cutoff
        if not alt.any():
            issues.append([sid,cutoff,'empty threshold'])
            continue
        altf={**measure(alt)[0],**trace(alt)[0]}
        for k in ('components','holes','endpoints'):
            row[k+str(cutoff)]=altf[k]
    arrays=dict(sk=sk,width=2*dist*sk)
    if exact_mask is None:
        arrays['gray']=gray
    else:
        arrays['mask']=mask
    spectra=[]
    for i,(depth,parent,p) in enumerate(rings):
        arrays[f'ring{i}']=p
        if len(p)<2:
            issues.append([sid,i,'point contour'])
            continue
        c,m,s,stats=describe(p)
        arrays[f'fft{i}']=c
        spectra.append(dict(sample_id=sid,ring=i,depth=depth,parent=parent,
            kind='hole' if depth%2 else 'outer',cx=m.real,cy=m.imag,scale=s,**stats))
    if spectra:
        main=max((r for r in spectra if r['kind']=='outer'),key=lambda r:r['scale'])
        row.update({k:main[k] for k in ['ring','low','mid','high']})
    ks=[]
    for i,p in enumerate(paths):
        arrays[f'path{i}']=p
        v=curve(p)
        if v is None:
            issues.append([sid,i,'short raw branch' if np.linalg.norm(np.diff(p,axis=0),axis=1).sum()<MIN_LENGTH else 'short smoothed branch or low speed'])
            continue
        arrays[f'curve{i}']=v
        ks.append(v[:,7])
    k=np.concatenate(ks) if ks else None
    if not ks:issues.append([sid,None,'no usable branch'])
    row.update(usable=len(ks),median_abs_k=np.median(abs(k)) if ks else None,
               min_k=k.min() if ks else None,max_k=k.max() if ks else None,
               sign_changes=sum(int(np.sum(a[1:]*a[:-1]<0)) for a in ks))
    np.savez_compressed(dest/'arrays'/f'{sid}.npz',**arrays)
    return row,spectra

def run():
    (out/'arrays').mkdir(parents=True,exist_ok=True)
    rows,stats,issues=[],[],[]
    for m,gray in samples(gray=True):
        try:
            row,s=analyze(m,gray,issues)
        except ValueError as exc:
            issues.append([m['sample_id'],None,str(exc)])
            continue
        rows.append(row)
        stats.extend(s)
    write(out/'warnings.json',issues)
    if not rows or not stats:raise ValueError('No usable samples')
    save('features',rows)
    save('spectra',stats)
    groups=[]
    for label in sorted(set(r['character_label'] for r in rows)):
        subset=[r for r in rows if r['character_label']==label]
        pages=sorted(set(r['page_id'] for r in subset))
        item=dict(label=label,n=len(subset),pages=len(pages))
        for key in ['aspect','low','width_px','median_abs_k']:
            v=[[r[key] for r in subset if r['page_id']==pid and r.get(key)!=None] for pid in pages]
            x=[np.mean(a) for a in v if a]
            item[key+'_pages']=len(x)
            item[key+'_mean']=np.mean(x) if x else None
            item[key+'_sd']=np.std(x,ddof=1) if len(x)>1 else None
        groups.append(item)
    save('page_summary',groups)
    log=dict(time=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
             source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*Path('src').glob('*.py'),Path('data/pages.json'),Path('requirements.txt'),Path('data/reviewed.json')]},
             threshold=155,sensitivity=[135,175],sigma=SIGMA,min_length=MIN_LENGTH,N=N,orders=ORDERS,
             samples=len(rows),labels=len(groups),multi_page=sum(g['pages']>=2 for g in groups),
             rings=len(stats),holes=sum(r['kind']=='hole' for r in stats),
             median_rmse=[float(np.median([r[f'rmse{k}'] for r in stats])) for k in ORDERS],
             changed={key:sum(any(r.get(key+str(t))!=r[key] for t in [135,175]) for r in rows)
                      for key in ['holes','components','endpoints']})
    write(out/'run.json',log)
    print({k:v for k,v in log.items() if k!='source'})
    from collections import Counter
    print(Counter(i[2] for i in issues))
    print([g for g in groups if g['pages']>=7])

if __name__=='__main__':run()
