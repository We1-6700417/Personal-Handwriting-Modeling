"""Review all accepted masks by label, with a frozen index and explicit exclusions."""
from PIL import Image, ImageDraw, ImageFont

import numpy as np
from .dataset import samples
from .batch import folder,write,read,sys,Path
from .classcheck import reject

def build(target, source, selection):
    target.mkdir(exist_ok=False)
    items=[(r['character_label'],r['sample_id'],m) for r,m in samples() if r['page_id'].startswith('MESO_')]
    byid={k:(l,k,m) for l,k,m in items}
    ids=read(source/'texcheck.json')
    items=[byid[ids[i]] for i in read(selection)]
    write(target/'index.json',[[k,l] for l,k,m in items])
    font=ImageFont.truetype('msyh.ttc',15)
    for start in range(0,len(items),500):
        part=items[start:start+500]
        a=Image.new('RGB',(1440,((len(part)+19)//20)*52),'white')
        d=ImageDraw.Draw(a)
        for j,(l,k,m) in enumerate(part):
            y,x=np.where(m)
            m=m[y.min():y.max()+1,x.min():x.max()+1]
            tile=Image.fromarray(np.where(m,0,255).astype('uint8'))
            tile.thumbnail((42,48))
            u,v=j%20*72,j//20*52
            a.paste(tile,(u+28,v+2))
            d.text((u,v+1),l,font=font,fill='#007571')
            d.text((u,v+23),str(start+j),fill='#aa3451')
            if j%100==0:d.line((0,v,1440,v),fill='#7e95a1')
        a.save(target/f'a{start}.png')
    print(len(items))

if __name__=='__main__':
    if len(sys.argv)==4:build(folder/sys.argv[1],folder/sys.argv[2],Path(sys.argv[3]))
    else:reject(folder/sys.argv[1],read(Path(sys.argv[2])))
