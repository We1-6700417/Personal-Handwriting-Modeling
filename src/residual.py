"""Group uncovered ink at a larger spacing, preserving small and wide exceptions."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as nd
from .annotations import connect
from .catalog import write
from .meso import folder,ordered

def uncovered(a,boxes):
    m=a<155
    for x,y,X,Y in boxes:m[y:Y,x:X]=False
    return m

def regions(m):
    # coarse grouping to reunite split strokes
    blob=nd.maximum_filter(m,size=(9,11))
    labels,n=nd.label(blob,np.ones((3,3)))
    boxes=[]
    for i,(y,x) in enumerate(nd.find_objects(labels)):
        yy,xx=np.nonzero((labels[y,x]==i+1)&m[y,x])
        if not len(yy):continue
        b=[int(xx.min()+x.start),int(yy.min()+y.start),int(xx.max()+x.start)+1,int(yy.max()+y.start)+1]
        boxes.append(b)
    return list(ordered(boxes))

def run():
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    db=connect()
    font=ImageFont.truetype('arial.ttf',12)
    for n in range(1,23):
        pid=f'MESO_{n:03d}'
        a=Image.open(pages[pid]['image_path']).convert('L')
        arr=np.asarray(a)
        m=uncovered(arr,[json.loads(r[0]) for r in db.execute('select bounding_box from confirmed where page_id=?',(pid,))])
        boxes=regions(m)
        clean=[]
        for x,y,X,Y in boxes:
            if not (23<=Y-y<=109 and 14<=X-x<=105 and .24<(X-x)/(Y-y)<1.45): continue
            x,y,X,Y=x-1,y-1,X+1,Y+1
            if min(x,y)<0 or X>a.width or Y>a.height:continue
            tile=arr[y:Y,x:X]<155
            if not np.array_equal(tile,m[y:Y,x:X]) or tile[[0,-1]].any() or tile[:,[0,-1]].any():continue
            clean.append([x,y,X,Y])
        write(folder/f'uncovered{n}.json',boxes)
        write(folder/f'pass2_{n}.json',clean)
        im=Image.new('L',(920,45*((len(clean)+19)//20)),255)
        d=ImageDraw.Draw(im)
        for j,b in enumerate(clean):
            x=j%20*43+(j%20//10+1)*30
            y=j//20*45
            if j%10==0:
                d.rectangle((x-30,y,x+429,y+44),fill=238 if j//20%2 else 255)
                d.text((x-30,y+12),str(j),fill=10,font=font)
            tile=a.crop(b)
            tile.thumbnail((40,42))
            im.paste(tile,(x,y))
        im.save(folder/f'r{n}.png')
        print(n,len(boxes),len(clean))

if __name__=='__main__':run()
