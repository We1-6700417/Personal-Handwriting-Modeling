"""All remaining pixels in page context, without suppressing small regions."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from .batch import read,write,folder
from .mathreview import decode
from .freeze import digest
from .windows import render


def scan(root,dest):
    dest.mkdir(exist_ok=False)
    index = {}
    frozen = read(root/'checkpoint.json')['files']
    for n,path in enumerate(sorted(root.glob('MESO_*.json')),1):
        if digest(path)!=frozen[path.name]:
            raise ValueError(path)
        data = read(path)
        im = Image.open(data['page']['image_path']).convert('L')
        m = np.zeros((im.height,im.width),bool)
        for r in data['regions']:
            x,y,X,Y = r['bounding_box']
            m[y:Y,x:X] |= decode(r)
        if m.sum()!=sum(r['pixels'] for r in data['regions']):
            raise ValueError(path)
        t = np.asarray(im)//5+204
        t[m] = 0
        size = 760,round(im.height*760/im.width)
        img = Image.fromarray(t).resize(size).convert('RGB')
        d = ImageDraw.Draw(img)
        for x in range(0,760,50):
            for y in range(0,size[1],50):
                d.point((x,y),fill='red')
        img.save(dest/f'p{n}.png')
        index[n] = [path.stem,size,len(data['regions']),int(m.sum())]
        np.savez_compressed(dest/f'p{n}.npz',m=m)
    write(dest/'index.json',index)


def extract(source,notes):
    from .windows import crop
    dest = folder/notes.stem
    dest.mkdir(exist_ok=False)
    index = read(source/'index.json')
    items,masks = [],{}
    for n,windows in read(notes).items():
        pid,size,*_ = index[n]
        with np.load(source/f'p{n}.npz') as pool:
            mask = pool['m']
        for i,window in enumerate(windows):
            *coords,word = window.split(',')
            box = [min(int(t),d) for t,d in zip(coords,size*2)]
            for j,c,b,m in crop(mask,box,size,word):
                sid = f'{pid}_{notes.stem}_{i}_{j}'
                items.append([sid,b,c])
                masks[sid] = m
    render(dest,items,masks)


if __name__=='__main__':
    if len(sys.argv)==3:
        scan(Path(sys.argv[1]),folder/sys.argv[2])
    else:
        extract(folder/sys.argv[2],Path(sys.argv[3]))
