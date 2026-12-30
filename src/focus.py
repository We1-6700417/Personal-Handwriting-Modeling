"""Paired full context and enlarged residuals for a frozen review subset."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label
from .batch import folder,read,write
from .mathreview import decode
from .freeze import digest
from .windows import render

TYPES = ('分母与横线相接','上下标、撇号或附标')


def inspect(root,dest):
    dest.mkdir(exist_ok=False)
    rows = [r for r in read(root/'math_review.json') if r['decision'] in TYPES]
    index = {}
    last = None
    for j,r in enumerate(rows):
        key = r['region_id']
        pid = key[:8]
        if last!=pid:
            path = root/(pid+'.json')
            data = read(path)
            im = Image.open(data['page']['image_path']).convert('L')
            last = pid
        region = next(q for q in data['regions'] if q['region_id']==key)
        x,y,X,Y = region['bounding_box']
        m = decode(region)
        if int(m.sum())!=r['remaining']:
            raise ValueError(key)
        z = min(7,300//(X-x),210//(Y-y))
        if not z:
            raise ValueError(key)
        index[str(r['index'])] = [key,z,digest(path)]
        tile = Image.new('RGB',(340,350),'white')
        ctx = im.crop((x-135,y-62,X+135,Y+62)).convert('RGB')
        ImageDraw.Draw(ctx).rectangle((134,61,X-x+135,Y-y+62),outline='red')
        ctx.thumbnail((330,110))
        tile.paste(ctx,(0,0))
        enlarged = Image.fromarray(np.where(m,0,255).astype('uint8')).resize(((X-x)*z,(Y-y)*z),0)
        tile.paste(enlarged,(0,130))
        d = ImageDraw.Draw(tile)
        d.text((0,110),f"{r['index']}  {key}   {X-x} x {Y-y}   zoom {z}",fill='red')
        for a in range(0,X-x,10):
            for b in range(0,Y-y,10):
                d.point((a*z,130+b*z),fill='red')
        d.rectangle((0,0,339,349),outline='lightblue')
        if j%12==0:
            out = Image.new('RGB',(1360,1050),'white')
        out.paste(tile,(340*(j%4),350*(j%12//4)))
        if j%12==11 or j==len(rows)-1:
            out.save(dest/f'p{j//12}.png')
    write(dest/'index.json',index)


def cut(m,coords):
    if not coords:
        return m.copy()
    if len(coords)%2 or len(coords)<4:
        raise ValueError(coords)
    canvas = Image.new('1',m.shape[::-1])
    d = ImageDraw.Draw(canvas)
    if len(coords)==4:
        d.rectangle(coords,fill=1)
    else:
        d.polygon(coords,fill=1)
    return np.asarray(canvas)&m


def combine(box,m,prior,component=None):
    x,y,X,Y = box
    l,t,h,b = prior['bounding_box']
    a,v,A,V = min(x,l),min(y,t),max(X,h),max(Y,b)
    whole = np.zeros((V-v,A-a),bool)
    whole[y-v:Y-v,x-a:X-a] = m
    view = whole[t-v:b-v,l-a:h-a]
    old = decode(prior)
    if component is not None:
        cc,n = label(old,np.ones((3,3)))
        if not 1<=component<=n:
            raise ValueError(component)
        old = cc==component
    if (old & view).any():
        raise ValueError('source pixels overlap')
    view |= old
    return a,v,whole


def propose(root,source,notes):
    dest = folder/notes.stem
    dest.mkdir(exist_ok=False)
    items,masks = [],{}
    index = read(source/'index.json')
    for i,ops in read(notes).items():
        key,z,sha = index[i]
        path = root/(key[:8]+'.json')
        if digest(path)!=sha:
            raise ValueError(key)
        data = read(path)
        r = next(t for t in data['regions'] if t['region_id']==key)
        for j,(c,*p) in enumerate(ops):
            x,y,_,_ = r['bounding_box']
            prior = None
            if p and isinstance(p[0],dict):
                merge = p.pop(0)
                sid = merge['merge']
                prior = next(s for s in data['samples'] if s['sample_id']==sid)
            m = decode(r)
            if p and isinstance(p[0],str):
                labels,n = label(m,np.ones((3,3)))
                component = int(p.pop(0))
                if not 1<=component<=n:
                    raise ValueError(component)
                m = labels==component
            m = cut(m,p)
            if prior:
                x,y,m = combine(r['bounding_box'],m,prior,merge.get('component'))
            yy,xx = np.where(m)
            l,t,h,b = map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
            sid = f'{key[:8]}_{notes.stem}_{i}_{j}'
            items.append([sid,[x+l,y+t,x+h,y+b],c])
            masks[sid] = m[t:b,l:h]
    render(dest,items,masks)


if __name__=='__main__':
    args = Path(sys.argv[1]),folder/sys.argv[2]
    if len(sys.argv)==3:
        inspect(*args)
    else:
        propose(*args,Path(sys.argv[3]))
