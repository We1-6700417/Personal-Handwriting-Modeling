"""Context plus exact ink cutout keyed to a frozen local index."""
from PIL import Image, ImageDraw, ImageFont
from .batch import folder,read,Path,sys
from .annotations import connect
import json
from .pixels import selected
import numpy as np

def pairs(target,indices,proposals=False):
    items=read(target/('masked.json' if proposals else 'index.json'))
    if proposals:
        pages=read(Path('data/pages.json'))
        masks=np.load(target/'masks.npz')
    db=connect()
    font=ImageFont.truetype('msyh.ttc',15)
    page=None
    for start in range(0,len(indices),180):
        a=Image.new('RGB',(1440,1200),'white')
        d=ImageDraw.Draw(a)
        for j,i in enumerate(indices[start:start+180]):
            if proposals:
                sid,box,label=items[i]
                r=pages[sid[:8]]
            else:
                sid,label=items[i]
                r=db.execute('select * from confirmed where sample_id=?',(sid,)).fetchone()
            if page!=r['page_id']:
                page=r['page_id']
                im=Image.open(r['image_path']).convert('RGB')
            x,y,X,Y=box if proposals else json.loads(r['bounding_box'])
            m=masks[sid] if proposals else selected(db,sid,np.asarray(im.crop((x,y,X,Y)).convert('L'))<155)
            t=im.crop((x-32,y-4,X+32,Y+4))
            ImageDraw.Draw(t).rectangle((31,3,X-x+32,Y-y+4),outline='red')
            t.thumbnail((86,56))
            u,v=j%9*160,j//9*60
            a.paste(t,(u+21,v))
            mask=Image.fromarray(np.where(m,0,255).astype('uint8'))
            mask.thumbnail((50,56))
            a.paste(mask,(u+108,v))
            d.text((u,v),label,font=font,fill='teal')
            d.text((u,v+24),str(i),fill='black')
        a.save(target/f'pair{start}.png')

    if proposals:masks.close()
    db.close()

if __name__=='__main__':pairs(folder/sys.argv[1],read(Path(sys.argv[2])),len(sys.argv)>3)
