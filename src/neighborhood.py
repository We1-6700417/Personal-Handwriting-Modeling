"""Inspect and reunite detached strokes across pending block boundaries."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from .batch import folder,read,write
from .freeze import digest
from .mathreview import decode
from .windows import render
from .focus import cut


def prepare(root,source,selected,dest,retired=False):
    if retired:
        keys = read(source/'masked.json')
        changes = read(root/'review_changes.json')
        files = read(root/'checkpoint.json')['files']
    else:
        keys = read(source/'index.json')
    dest.mkdir(exist_ok=False)
    last = None
    tiles = {}
    meta = {}
    for j,i in enumerate(selected):
        if retired:
            key,box,c = keys[i]
            if changes.get(key)!=[c,'?']:
                raise ValueError(key)
            sha = files[key[:8]+'.json']
        else:
            key,sha = keys[i]
        pid = key[:8]
        if pid!=last:
            path = root/(pid+'.json')
            if digest(path)!=sha:
                raise ValueError(key)
            data = read(path)
            im = Image.open(data['page']['image_path']).convert('L')
            ink = np.zeros_like(np.asarray(im),bool)
            regs = {r['region_id']:r for r in data['regions']}
            for r in regs.values():
                x,y,X,Y = r['bounding_box']
                ink[y:Y,x:X] |= decode(r)
            layer = Image.fromarray(ink)
            last = pid
        x,y,X,Y = box if retired else regs[key]['bounding_box']
        a,b = (x+X)//2-100,(y+Y)//2-70
        box = a,b,a+200,b+140
        m = np.asarray(layer.crop(box))
        tiles[str(i)] = m
        meta[i] = [key,a,b,sha]
        t = np.asarray(im.crop(box))//4+191
        t[m] = 0
        tile = Image.fromarray(t).convert('RGB')
        d = ImageDraw.Draw(tile)
        d.text((0,0),str(i),fill='red')
        for u in range(0,200,20):
            for v in range(0,140,20):
                d.point((u,v),fill='red')
        d.rectangle((0,0,199,139),outline='lightblue')
        if j%48==0:
            out = Image.new('RGB',(1200,1120),'white')
        out.paste(tile,(200*(j%6),140*(j%48//6)))
        if j%48==47 or j==len(selected)-1:
            out.save(dest/f'n{j//48}.png')
    write(dest/'index.json',meta)
    np.savez_compressed(dest/'tiles.npz',**tiles)


def run(source,notes):
    dest = folder/notes.stem
    dest.mkdir(exist_ok=False)
    items,masks = [],{}
    index = read(source/'index.json')
    with np.load(source/'tiles.npz') as pool:
        for i,ops in read(notes).items():
            key,a,b,sha = index[i]
            for j,(c,*coords) in enumerate(ops):
                m = cut(pool[i],coords)
                yy,xx = np.where(m)
                if not len(xx):
                    continue
                l,t,h,v = map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
                sid = f'{key[:8]}_{notes.stem}_{i}_{j}'
                masks[sid] = m[t:v,l:h]
                items.append([sid,[a+l,b+t,a+h,b+v],c])
    render(dest,items,masks)


if __name__=='__main__':
    if sys.argv[1] in ('prepare','retired'):
        prepare(Path(sys.argv[2]),folder/sys.argv[3],read(Path(sys.argv[4])),folder/sys.argv[5],sys.argv[1]=='retired')
    else:
        run(folder/sys.argv[2],Path(sys.argv[3]))
