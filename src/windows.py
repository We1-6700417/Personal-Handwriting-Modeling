"""Transcribe user-selected windows on proof images to tight native-resolution proposals."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .batch import folder,read,write
from .seams import separate

def crop(mask,box,size,word):
    h,w=mask.shape
    x,y,X,Y=[round(t*dim/scale) for t,dim,scale in zip(box,[w,h,w,h],size*2)]
    if not(0<=x<X<=w and 0<=y<Y<=h):raise ValueError(box)
    ink=mask[y:Y,x:X]
    groups=separate(ink,len(word))
    for j,c in enumerate(word):
        t=groups==j+1
        b,a=np.nonzero(t)
        if not len(a):continue
        l,r=int(a.min()),int(a.max()+1)
        u,v=int(b.min()),int(b.max()+1)
        yield j,c,[x+l,y+u,x+r,y+v],t[u:v,l:r]

def run(root,source,prefix):
    dest=folder/source.stem
    dest.mkdir(exist_ok=False)
    items=[]
    masks={}
    for n,lines in read(source).items():
        pid=f'MESO_{int(n):03d}'
        size=Image.open(root/f'proof{n}.png').size
        rgb=np.asarray(Image.open(root/f'{pid}.png'))
        mask=(rgb[:,:,0]==213)&(rgb[:,:,1]==79)
        for i,line in enumerate(lines):
            *box,word=line.split(',')
            for j,c,b,t in crop(mask,list(map(int,box)),size,word):
                sid=f'{pid}_{prefix}{i:03d}_{j:02d}'
                items.append([sid,b,c])
                masks[sid]=t
    render(dest,items,masks)

def render(dest,items,masks):
    write(dest/'masked.json',items)
    np.savez_compressed(dest/'masks.npz',**masks)
    font=ImageFont.truetype('msyh.ttc',14)
    for start in range(0,len(items),400):
        part=items[start:start+400]
        a=Image.new('RGB',(1300,((len(part)+19)//20)*60),'white')
        d=ImageDraw.Draw(a)
        for j,(key,b,c) in enumerate(part):
            x,y=j%20*65,j//20*60
            tile=Image.fromarray(np.where(masks[key],0,255).astype('uint8'))
            tile.thumbnail((43,56))
            a.paste(tile,(x+21,y))
            d.text((x,y),c,font=font,fill='teal')
            d.text((x,y+24),str(start+j),fill='red')
        a.save(dest/f't{start}.png')
    print(len(items))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
