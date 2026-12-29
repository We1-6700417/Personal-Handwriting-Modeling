"""Context plus exact ink cutout keyed to a frozen local index."""
from PIL import Image, ImageDraw, ImageFont
from .batch import folder,read,Path,sys
from .annotations import connect
import json
from .pixels import selected
import numpy as np

def pairs(target,indices,proposals=False,wide=False):
    items=read(target/('masked.json' if proposals else 'index.json'))
    if proposals:
        pages=read(Path('data/pages.json'))
        masks=np.load(target/'masks.npz')
    db=connect()
    font=ImageFont.truetype('msyh.ttc',15)
    page=None
    size,cols,pad=(90,5,86) if wide else (180,9,32)
    for start in range(0,len(indices),size):
        a=Image.new('RGB',(1440,((len(indices[start:start+size])+cols-1)//cols)*65),'white')
        d=ImageDraw.Draw(a)
        for j,i in enumerate(indices[start:start+size]):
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
            h=45 if wide else 8
            t=im.crop((x-pad,y-h,X+pad,Y+h))
            ImageDraw.Draw(t).rectangle((pad-1,h-1,X-x+pad,Y-y+h),outline='red')
            t.thumbnail(((215 if wide else 86),56))
            u,v=j%cols*(1440//cols),j//cols*65
            a.paste(t,(u+21,v))
            mask=Image.fromarray(np.where(m,0,255).astype('uint8'))
            mask.thumbnail((50,56))
            a.paste(mask,(u+1440//cols-52,v))
            d.text((u,v),label,font=font,fill='teal')
            d.text((u,v+24),str(i),fill='black')
        a.save(target/(('context' if wide else 'pair')+str(start)+'.png'))

    if proposals:masks.close()
    db.close()

if __name__=='__main__':pairs(folder/sys.argv[1],read(Path(sys.argv[2])),'proposals' in sys.argv,'wide' in sys.argv)
