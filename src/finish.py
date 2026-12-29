"""Keep split failures as hypotheses. Only explicitly reviewed whole components qualify."""
from .batch import *
from .masks import partition
from PIL import Image,ImageDraw,ImageFont
import numpy as np

def run(name='pass5',prefix='E'):
    root=folder/name
    labels=read(Path('data')/f'{name}.json')
    items=[]
    rest=[]
    for n,marks in labels.items():
        pid=f'MESO_{int(n):03d}'
        boxes=read(root/f'{n}.json')
        with np.load(root/f'{n}.npz') as z:
            for i,b in enumerate(boxes):
                x,y,X,Y=b
                t=z[str(i)]
                sid=f'{pid}_{prefix}{i:03d}'
                word=marks.get(str(i),'')
                if not word or word.startswith('@'):
                    rest.append([sid,b,int(t.sum()),'small' if t.sum()<23 else 'unresolved'])
                    continue
                if prefix in ('F','H') and len(word)>1:
                    from .seams import separate
                    groups=separate(t,len(word))
                else:
                    groups=partition(t,len(word)) if len(word)>1 else t
                for j,c in enumerate(word):
                    m=groups==j+1
                    yy,xx=np.nonzero(m)
                    key=f'{sid}_{j:02d}'
                    if not len(yy):
                        rest.append([key,b,0,'joined'])
                        continue
                    p,q,r,s=map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
                    mask=np.pad(m[q:s,p:r],1)
                    items.append((c,key,[x+p-1,y+q-1,x+r+1,y+s+1],mask))
    items.sort(key=lambda v:v[:2])
    write(root/'masked.json',[[key,b,l] for l,key,b,m in items])
    write(root/'rest.json',rest)
    np.savez_compressed(root/'masks.npz',**{key:m for l,key,b,m in items})
    font=ImageFont.truetype('msyh.ttc',14)
    for start in range(0,len(items),500):
        a=Image.new('RGB',(1280,1250),'white')
        d=ImageDraw.Draw(a)
        for j,(l,key,b,m) in enumerate(items[start:start+500]):
            x,y=j%20*64,j//20*50
            t=Image.fromarray(np.where(m,0,255).astype('uint8'))
            t.thumbnail((44,46))
            a.paste(t,(x+19,y))
            d.text((x,y),l,font=font,fill='teal')
            d.text((x,y+22),str(j%100),fill='red')
            if j%100==0:d.line((0,y,1280,y),fill='blue')
        a.save(root/f'e{start}.png')
    print(len(items),len(rest))
if __name__=='__main__':run(*sys.argv[1:])
