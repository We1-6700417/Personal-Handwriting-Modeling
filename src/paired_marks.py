"""Propose pairs of isolated residual regions. Only explicit visual choices enter SQLite."""
from pathlib import Path
import sys
import zlib
import base64
import numpy as np
from .batch import folder,read,write
from .windows import render
from .pairs import pairs

def classify(a,b):
    x,y,X,Y=a
    u,v,U,V=b
    if not (0<v-Y<42 and abs(x+X-u-U)<20):return
    widths=(X-x,U-u)
    heights=(Y-y,V-v)
    if min(widths)>=15 and min(widths)>1.6*max(heights) and max(widths)<1.8*min(widths):
        return '='
    if max(widths)<=12 and max(heights)<=14 and abs(x+X-u-U)<=14:
        return ':'

def join(a,b):
    x,y,X,Y=a['bounding_box']
    u,v,U,V=b['bounding_box']
    l,r=min(x,u),max(X,U)
    m=np.zeros((V-y,r-l),bool)
    for t in [a,b]:
        h,i,H,I=t['bounding_box']
        data=zlib.decompress(base64.b64decode(t['mask']))
        m[i-y:I-y,h-l:H-l]=np.unpackbits(np.frombuffer(data,np.uint8),count=(I-i)*(H-h)).reshape(I-i,H-h)
    if m.sum()!=a['pixels']+b['pixels']:raise ValueError('lost pixels')
    return [l,y,r,V],m

def build(root,name):
    dest=folder/name
    dest.mkdir(exist_ok=False)
    items=[]
    masks={}
    source={}
    for path in sorted(root.glob('MESO_*.json')):
        rows=read(path)['regions']
        for a in rows:
            for b in rows:
                label=classify(a['bounding_box'],b['bounding_box'])
                if not label:continue
                sid=f'{path.stem}_{name}{len(items):04d}'
                box,m=join(a,b)
                source[sid]=[a['region_id'],b['region_id']]
                items.append([sid,box,label])
                masks[sid]=m
    write(dest/'parents.json',source)
    render(dest,items,masks)
    pairs(dest,list(range(len(items))),True,True)

if __name__=='__main__':build(Path(sys.argv[1]),sys.argv[2])
