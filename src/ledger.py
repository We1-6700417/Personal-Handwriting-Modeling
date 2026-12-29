"""Nonoverlapping local inventory. Old overlapping proposals stay outside the release."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .annotations import connect
from .batch import folder,read,write
from .pixels import pack,selected

def claim(ink,seen,box,m):
    x,y,X,Y=box
    if not (0<=x<X<=ink.shape[1] and 0<=y<Y<=ink.shape[0]):
        raise ValueError(box)
    if m.shape!=(Y-y,X-x) or not m.any() or (m&~ink[y:Y,x:X]).any():
        raise ValueError('empty, invented or incorrectly sized mask')
    if (seen[y:Y,x:X]&m).any():
        raise ValueError('overlap')
    seen[y:Y,x:X]|=m

def pending(source,n,ink,seen,hints):
    boxes=read(source/f'{n}.json')
    with np.load(source/f'{n}.npz') as masks:
        for i,(x,y,X,Y) in enumerate(boxes):
            m=masks[str(i)]&~seen[y:Y,x:X]
            if not m.any():continue
            h=hints.get(str(i),'')
            reason=h[1:] if h.startswith('@') else ('boundary_or_label' if h else
                    'tiny' if m.sum()<23 else 'fragment_or_mark')
            yy,xx=np.nonzero(m)
            a,b,c,d=map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
            box=[x+a,y+b,x+c,y+d]
            m=m[b:d,a:c]
            claim(ink,seen,box,m)
            yield dict(region_id=f'MESO_{n:03d}_R{i:04d}',annotation_status='pending',
                       reason=reason,bounding_box=box,mask=pack(m),pixels=int(m.sum()),
                       source_block=i,reviewer='algorithm',hint_source='pass8')

def build(dest):
    dest.mkdir(parents=True,exist_ok=False)
    pages=read(Path('data/pages.json'))
    hints=read(Path('data/pass8.json'))
    db=connect()
    counts=Counter()
    labels=Counter()
    report=[]
    for n in range(1,23):
        pid=f'MESO_{n:03d}'
        page=pages[pid]
        path=Path(page['image_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=page['sha256']:raise ValueError(pid)
        ink=np.asarray(Image.open(path).convert('L'))<155
        seen=np.zeros_like(ink)
        samples=[]
        for row in db.execute('select * from confirmed where page_id=? order by sample_id',(pid,)):
            item=dict(row)
            box=json.loads(item['bounding_box'])
            x,y,X,Y=box
            m=selected(db,item['sample_id'],ink[y:Y,x:X])
            claim(ink,seen,box,m)
            item.update(bounding_box=box,mask=pack(m),pixels=int(m.sum()),split=page['split'])
            samples.append(item)
            labels[item['character_label']]+=1
            counts[item['character_type']]+=1
        covered=int(seen.sum())
        regions=list(pending(folder/'pass8',n,ink,seen,hints[str(n)]))
        if not np.array_equal(ink,seen):
            from .remainder import make
            for j,(box,m) in enumerate(make(ink&~seen,3)):
                claim(ink,seen,box,m)
                regions.append(dict(region_id=f'{pid}_Q{j:04d}',annotation_status='pending',
                             reason='additional_review',bounding_box=box,mask=pack(m),
                             pixels=int(m.sum()),reviewer='algorithm'))
        if not np.array_equal(ink,seen):raise ValueError(f'{pid} unaccounted ink')
        write(dest/f'{pid}.json',dict(page=page,samples=samples,regions=regions))
        report.append(dict(page=pid,verified=len(samples),regions=len(regions),ink=int(ink.sum()),
                           covered=covered,pending_pixels=int(ink.sum())-covered,
                           reasons=dict(Counter(r['reason'] for r in regions))))
    db.close()
    summary=dict(version='1.0-review',threshold='Pillow L < 155',box='xyxy half-open',
                 mask='base64 zlib numpy.packbits C big-endian',pages=report,
                 types=dict(counts),frequencies=dict(labels.most_common()))
    write(dest/'manifest.json',summary)
    print(sum(counts.values()),dict(counts),len(labels),sum(p['regions'] for p in report))

if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
