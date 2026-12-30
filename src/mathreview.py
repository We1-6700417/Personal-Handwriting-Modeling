"""Review only source math regions, retaining their exact mask and stable key."""
import base64
import csv
import hashlib
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from .batch import folder, read, write
from .windows import render

W,H = 260,180


def decode(row):
    x,y,X,Y = row['bounding_box']
    buf = zlib.decompress(base64.b64decode(row['mask']))
    bits = np.unpackbits(np.frombuffer(buf,np.uint8),count=(X-x)*(Y-y))
    return bits.reshape(Y-y,X-x).astype(bool)


def prepare(root,dest):
    dest.mkdir(exist_ok=False)
    with (root/'queue.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['reason']=='math']
    index,masks = [],{}
    last = None
    for i,r in enumerate(rows):
        pid = r['id'][:8]
        if last != pid:
            path = root/(pid+'.json')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            data = read(path)
            regions = {v['region_id']:v for v in data['regions']}
            im = Image.open(data['page']['image_path']).convert('L')
            last = pid
        if digest != r['source_sha256']:
            raise ValueError(pid)
        region = regions[r['id']]
        x,y,X,Y = region['bounding_box']
        m = decode(region)
        s = max(1,(X-x+32)/W,(Y-y+32)/H)
        w,h = round(W*s),round(H*s)
        a,b = (x+X-w)//2,(y+Y-h)//2
        index.append([r['id'],a,b,w,h,digest])
        mask = np.zeros((h,w),bool)
        mask[y-b:Y-b,x-a:X-a] = m
        masks[str(i)] = mask
        t = np.asarray(im.crop((a,b,a+w,b+h)))//2+127
        t[mask] = 0
        tile = Image.fromarray(t).resize((W,H)).convert('RGB')
        d = ImageDraw.Draw(tile)
        d.rectangle((0,0,W-1,H-1),outline='#9ecace')
        d.text((1,1),str(i)+' p'+pid[-2:],fill='red')
        for j in range(20,W,20):
            d.point((j,90),fill='red')
        for j in range(10,H,20):
            d.point((130,j),fill='red')
        if i%30==0:
            sheet = Image.new('RGB',(W*5,H*6),'white')
        sheet.paste(tile,(W*(i%5),H*((i%30)//5)))
        if i%30==29 or i==len(rows)-1:
            sheet.save(dest/f's{i//30}.png')
    write(dest/'index.json',index)
    np.savez_compressed(dest/'regions.npz',**masks)
    print(len(index))


def clip(mask,points):
    h,w = mask.shape
    if len(points)<4 or len(points)%2:
        raise ValueError(points)
    p = [round(v*scale) for v,scale in zip(points,[w/W,h/H]*(len(points)//2))]
    canvas = Image.new('1',(w,h))
    draw = ImageDraw.Draw(canvas)
    if len(p)==4:
        draw.rectangle(p,fill=1)
    else:
        draw.polygon(p,fill=1)
    return np.asarray(canvas)&mask


def propose(source,notes):
    dest = folder/notes.stem
    dest.mkdir(exist_ok=False)
    index = read(source/'index.json')
    items,masks = [],{}
    with np.load(source/'regions.npz') as pool:
        for i,ops in read(notes).items():
            key,a,b,*_ = index[int(i)]
            for j,(label,*p) in enumerate(ops):
                m = clip(pool[i],p)
                yy,xx = np.where(m)
                if not len(xx):
                    print('empty',i,j)
                    continue
                l,u,r,v = map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
                sid = f'{key[:8]}_{notes.stem}_{i}_{j}'
                items.append([sid,[a+l,b+u,a+r,b+v],label])
                masks[sid] = m[u:v,l:r]
    render(dest,items,masks)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(Path(sys.argv[2]),folder/sys.argv[3])
    else:
        propose(folder/sys.argv[2],Path(sys.argv[3]))
