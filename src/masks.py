"""Recover overlapping bounding rectangles without cutting connected strokes."""
import json
import numpy as np
from scipy.ndimage import label,find_objects
from PIL import Image,ImageDraw,ImageFont
from .batch import folder,read,write,connect,Path
from .cuts import cuts

def partition(mask,n):
    edges=cuts(mask,n)
    centers=np.array([(a+b)/2 for a,b in zip(edges,edges[1:])])
    h,w=mask.shape
    cc,count=label(mask,np.ones((3,3)))
    groups=np.zeros(mask.shape,dtype=np.int32)
    for i,(ys,xs) in enumerate(find_objects(cc)):
        yy,xx=np.nonzero(cc[ys,xs]==i+1)
        score=np.mean(abs(xx[:,None]+xs.start-centers),axis=0)
        j=int(np.argmin(score))
        groups[ys,xs][yy,xx]=j+1
    return groups

def run():
    words=read(Path('data/strings.json'))
    pages=read(Path('data/pages.json'))
    db=connect()
    pool=[]
    for n,entries in words.items():
        pid=f'MESO_{int(n):03d}'
        im=Image.open(pages[pid]['image_path']).convert('L')
        a=np.asarray(im)<155
        assigned=np.zeros_like(a)
        previous=np.zeros_like(a)
        for sid,b in db.execute('select sample_id,bounding_box from confirmed where page_id=?',(pid,)):
            x,y,X,Y=json.loads(b)
            assigned[y:Y,x:X]=True
            if '_C' not in sid:previous[y:Y,x:X]=True
        boxes=read(folder/f'w{n}.json')
        for i,text in entries.items():
            x,y,X,Y=boxes[int(i)]
            m=a[y:Y,x:X]&~previous[y:Y,x:X]
            if len(text)==1:continue
            groups=partition(m,len(text))
            for j,l in enumerate(text):
                part=groups==j+1
                if np.any(assigned[y:Y,x:X]&part) or part.sum()<30:continue
                yy,xx=np.nonzero(part)
                p,q,r,s=map(int,(x+xx.min()-1,y+yy.min()-1,x+xx.max()+2,y+yy.max()+2))
                if p<0 or q<0 or r>a.shape[1] or s>a.shape[0]:continue
                valid=np.pad(part[yy.min():yy.max()+1,xx.min():xx.max()+1],1)
                if np.any((a[q:s,p:r]&~valid)&__import__('scipy').ndimage.maximum_filter(valid,size=3)):continue
                local=np.asarray(im.crop((p,q,r,s)))
                tile=Image.fromarray(np.where(valid,local,255).astype('uint8'))
                sid=f'{pid}_D{int(i):03d}_{j:02d}'
                pool.append((l,sid,[p,q,r,s],tile,valid))
    db.close()
    pool.sort(key=lambda e:e[:2])
    write(folder/'masked.json',[[sid,b,l] for l,sid,b,t,m in pool])
    np.savez_compressed(folder/'masks.npz',**{sid:m for l,sid,b,t,m in pool})
    font=ImageFont.truetype('msyh.ttc',14)
    for start in range(0,len(pool),500):
        a=Image.new('RGB',(1280,1250),'white')
        d=ImageDraw.Draw(a)
        for j,(l,sid,b,t,m) in enumerate(pool[start:start+500]):
            x,y=j%20*64,j//20*50
            t.thumbnail((44,46))
            a.paste(t,(x+19,y))
            d.text((x,y),l,font=font,fill='teal')
            d.text((x,y+22),str(j%100),fill='red')
            if j%100==0:d.line((0,y,1280,y),fill='blue')
        a.save(folder/f'd{start}.png')
    print(len(pool))
if __name__=='__main__':run()
