"""Exact-scale review tiles. Black is unclaimed ink, grey is context."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
from .batch import folder,read,write
from .windows import render

def sheets(root,name):
    dest=folder/name
    dest.mkdir(exist_ok=False)
    items=[]
    masks={}
    for path in sorted(root.glob('MESO_*.json')):
        data=read(path)
        page=path.stem
        pending=np.asarray(Image.open(path.with_suffix('.png')))[:,:,0]==213
        for r in data['regions']:
            x,y,X,Y=r['bounding_box']
            if r['pixels']<130 or X-x>215 or Y-y>155:continue
            a,b=(x+X)//2-110,(y+Y)//2-80
            items.append([page,a,b,r['region_id'],r['reason']])
        masks[page]=pending
    write(dest/'index.json',items)
    for start in range(0,len(items),42):
        out=Image.new('RGB',(1320,1120),'white')
        d=ImageDraw.Draw(out)
        last=None
        for j,(page,a,b,key,reason) in enumerate(items[start:start+42]):
            if page!=last:
                last=page
                im=Image.open(read(root/(page+'.json'))['page']['image_path']).convert('L')
                m=Image.fromarray(masks[page])
            box=(a,b,a+220,b+160)
            t=np.asarray(im.crop(box))//3+170
            t[np.asarray(m.crop(box))]=0
            x,y=j%6*220,j//6*160
            out.paste(Image.fromarray(t),(x,y))
            d.rectangle((x,y,x+219,y+159),outline='#aac9d3')
            d.text((x+1,y+1),f'{start+j} p{page[-2:]}',fill='red')
            for k in range(20,220,20): d.point((x+k,y+80),fill='red')
            for k in range(20,160,20): d.point((x+110,y+k),fill='red')
        out.save(dest/f'd{start}.png')
    print(len(items))

def select(mask,points):
    if len(points)<4 or len(points)%2:raise ValueError(points)
    t=Image.new('1',(220,160))
    d=ImageDraw.Draw(t)
    if len(points)==4:d.rectangle(points,fill=1)
    else:d.polygon(points,fill=1)
    return np.asarray(t)&mask

def extract(root,source,notes):
    dest=folder/notes.stem
    dest.mkdir(exist_ok=False)
    index=read(source/'index.json')
    masks={}
    items=[]
    cache={}
    for i,ops in read(notes).items():
        page,a,b,_,_=index[int(i)]
        if page not in cache:
            cache[page]=np.asarray(Image.open(root/(page+'.png')))[:,:,0]==213
        for j,op in enumerate(ops):
            c,*points=op
            m=select(np.asarray(Image.fromarray(cache[page]).crop((a,b,a+220,b+160))),points)
            y,x=np.where(m)
            if not len(x):continue
            l,u,r,v=map(int,(x.min(),y.min(),x.max()+1,y.max()+1))
            sid=f'{page}_{notes.stem}_{i}_{j}'
            items.append([sid,[a+l,b+u,a+r,b+v],c])
            masks[sid]=m[u:v,l:r]
    render(dest,items,masks)

if __name__=='__main__':
    if len(sys.argv)==3:sheets(Path(sys.argv[1]),sys.argv[2])
    else:extract(Path(sys.argv[1]),folder/sys.argv[2],Path(sys.argv[3]))
