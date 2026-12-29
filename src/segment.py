"""Region proposals, not labels. Boxes are native half-open XYXY."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from .annotations import put,connect
from .catalog import write

def propose(gray):
    scale=gray.shape[1]/2000
    ink=gray<155
    groups=nd.maximum_filter(ink,size=(5,5))
    boxes=[]
    for y,x in nd.find_objects(nd.label(groups,np.ones((3,3)))[0]):
        w,h=x.stop-x.start,y.stop-y.start
        if not (24*scale<h<83*scale and .25<w/h<1.22):continue
        patch=ink[y,x]
        if not .07<patch.mean()<.48:continue
        boxes.append([x.start,y.start,x.stop,y.stop])
    return boxes

def sheet(items,pages,out):
    canvas=Image.new('L',(1200,70*((len(items)+19)//20)),245)
    draw=ImageDraw.Draw(canvas)
    last=None
    for i,(pid,box) in enumerate(items):
        if last!=pid:
            a=Image.open(pages[pid]['image_path']).convert('L')
            last=pid
        tile=a.crop(box)
        tile.thumbnail((54,52))
        x,y=i%20*60,i//20*70
        canvas.paste(tile,(x+(60-tile.width)//2,y))
        draw.text((x+17,y+52),str(i),fill=0)
    canvas.save(out)

def run():
    Path('outputs').mkdir(exist_ok=True)
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    batch=[]
    db=connect()
    for course in ['MESO','STAT','FLUID','SYN']:
        for n in ([1,2,3,5,10,11] if course!='STAT' else [1,2,3,4,6,10]):
            pid=f'{course}_{n:03d}'
            p=pages[pid]
            a=np.array(Image.open(p['image_path']).convert('L'))
            boxes=propose(a)
            for i,box in enumerate(boxes):
                put(db,p,f'{pid}_{i:04d}',box)
            batch.extend((pid,b) for b in boxes[:20])
    db.commit()
    print('proposals',db.execute('select count(*) from samples').fetchone()[0])
    write('data/contact.json',batch)
    for start in range(0,len(batch),240):
        sheet(batch[start:start+240],pages,f'outputs/contact{start}.png')

if __name__=='__main__':run()
