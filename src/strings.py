"""Local word strips for residual manual transcription and projection-based cuts."""
from .batch import *
from .residual import uncovered,regions
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def run():
    db=connect()
    pages=read(Path('data/pages.json'))
    for n in range(1,23):
        pid=f'MESO_{n:03d}'
        im=Image.open(pages[pid]['image_path']).convert('L')
        m=uncovered(np.asarray(im),[json.loads(r[0]) for r in db.execute('select bounding_box from confirmed where page_id=?',(pid,))])
        boxes=regions(m)
        tiles=[]
        for x,y,X,Y in boxes:
            if (X-x<11 or Y-y<18) or m[y:Y,x:X].sum()<45:continue
            tile=Image.fromarray(np.where(m[y:Y,x:X],0,255).astype('uint8'))
            tile.thumbnail((520,45))
            tiles.append(([x,y,X,Y],tile))
        x=y=0
        out=Image.new('L',(1180,6000),255)
        d=ImageDraw.Draw(out)
        for i,(b,tile) in enumerate(tiles):
            if x+tile.width+32>1180:x,y=0,y+49
            d.text((x,y+12),str(i),fill=100)
            out.paste(tile,(x+22,y))
            x+=tile.width+30
        out.crop((0,0,1180,y+48)).save(folder/f'w{n}.png')
        write(folder/f'w{n}.json',[b for b,_ in tiles])
        print(n,len(tiles),y)

if __name__=='__main__':run()
