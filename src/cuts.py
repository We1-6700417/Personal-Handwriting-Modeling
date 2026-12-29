"""Split transcribed word strips. Permit only background cuts into review pool."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from .batch import folder,read,write,connect

def cuts(mask,k):
    width=mask.shape[1]
    projection=mask.sum(axis=0)
    target=width/k
    paths={0:(0,[])}
    for i in range(1,k+1):
        new={}
        for x in range(max(i,int((i-.6)*target)),min(width,int((i+.6)*target))+1) if i<k else [width]:
            options=[(cost+((x-prev)/target-1)**2,points+[x]) for prev,(cost,points) in paths.items()
                      if .35*target<=x-prev<=1.75*target]
            if not options:continue
            cost,pts=min(options)
            new[x]=(cost+(0 if x==width else .1*min(projection[x-1],projection[x])),pts)
        paths=new
    return [0]+paths[width][1]

def pieces(a,b,text):
    x,y,X,Y=b
    m=a[y:Y,x:X]
    edges=cuts(m,len(text))
    for l,i,j in zip(text,edges,edges[1:]):
        yy,xx=np.nonzero(m[:,i:j])
        if not len(yy):continue
        p,q,r,s=map(int,(x+i+xx.min()-1,y+yy.min()-1,x+i+xx.max()+2,y+yy.max()+2))
        if p<0 or q<0 or r>a.shape[1] or s>a.shape[0]:continue
        patch=a[q:s,p:r]
        good=not (patch[[0,-1]].any() or patch[:,[0,-1]].any())
        yield l,[p,q,r,s],bool(good)

def run():
    pages=read(Path('data/pages.json'))
    words=read(Path('data/strings.json'))
    db=connect()
    eligible=[]
    pending=[]
    for n,entries in words.items():
        pid=f'MESO_{int(n):03d}'
        im=Image.open(pages[pid]['image_path']).convert('L')
        a=np.asarray(im)<155
        used=np.zeros_like(a)
        for (b,) in db.execute('select bounding_box from confirmed where page_id=?',(pid,)):
            x,y,X,Y=__import__('json').loads(b)
            used[y:Y,x:X]=True
        boxes=read(folder/f'w{n}.json')
        for i,text in entries.items():
            box=boxes[int(i)]
            for j,(l,b,good) in enumerate(pieces(a&~used,box,text)):
                x,y,X,Y=b
                sid=f'{pid}_C{int(i):03d}_{j:02d}'
                if not good or (used[y:Y,x:X]&a[y:Y,x:X]).any():
                    pending.append([sid,b,l,'pending'])
                    continue
                eligible.append((sid,b,l,im.crop(b)))
    db.close()
    eligible.sort(key=lambda item:(item[2],item[0]))
    write(folder/'third.json',[[s,b,l,'verified'] for s,b,l,_ in eligible])
    write(folder/'conflicts.json',pending)
    font=ImageFont.truetype('msyh.ttc',14)
    for start in range(0,len(eligible),500):
        out=Image.new('RGB',(1280,1250),'white')
        d=ImageDraw.Draw(out)
        for j,(s,b,l,t) in enumerate(eligible[start:start+500]):
            x,y=j%20*64,j//20*50
            t.thumbnail((44,46))
            out.paste(t,(x+19,y))
            d.text((x,y),l,font=font,fill='teal')
            d.text((x,y+24),str(j%100),fill='red')
            if j%100==0:d.line((0,y,1280,y),fill='navy')
        out.save(folder/f'c{start}.png')
    print(len(eligible),len(pending))
if __name__=='__main__':run()
