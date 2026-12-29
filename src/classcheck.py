"""Review all accepted masks by label, with a frozen index and explicit exclusions."""
from PIL import Image, ImageDraw, ImageFont
from collections import Counter
import numpy as np
from .dataset import samples
from .batch import folder,write,read,sys,Path
from .correct import apply

def build(target):
    target.mkdir(exist_ok=False)
    items=[(r['character_label'],r['sample_id'],m) for r,m in samples() if r['page_id'].startswith('MESO_')]
    count=Counter(l for l,k,m in items)
    items.sort(key=lambda row:(count[row[0]],row[0],row[1]))
    write(target/'index.json',[[k,l] for l,k,m in items])
    font=ImageFont.truetype('msyh.ttc',15)
    for start in range(0,len(items),500):
        part=items[start:start+500]
        a=Image.new('RGB',(1280,((len(part)+19)//20)*52),'white')
        d=ImageDraw.Draw(a)
        for j,(l,k,m) in enumerate(part):
            y,x=np.where(m)
            m=m[y.min():y.max()+1,x.min():x.max()+1]
            tile=Image.fromarray(np.where(m,0,255).astype('uint8'))
            tile.thumbnail((42,48))
            u,v=j%20*64,j//20*52
            a.paste(tile,(u+21,v+2))
            d.text((u,v+1),l,font=font,fill='#007571')
            d.text((u,v+23),str(j%100),fill='#aa3451')
            if j%100==0:d.line((0,v,1280,v),fill='#7e95a1')
        a.save(target/f'a{start}.png')
    print(len(items),len(count))

def reject(target,indices):
    items=read(target/'index.json')
    changes={items[i][0]:[items[i][1],'?'] for i in indices}
    if len(changes)!=len(indices):raise ValueError('duplicate')
    write(target/'changes.json',changes)
    apply(changes)
    print(len(changes))

if __name__=='__main__':
    if len(sys.argv)==2:build(folder/sys.argv[1])
    else:reject(folder/sys.argv[1],read(Path(sys.argv[2])))
