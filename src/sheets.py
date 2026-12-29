"""Compact context sheets, each block holds ten proposal crops."""
from .meso import folder
from .annotations import connect
from PIL import Image,ImageDraw,ImageFont
import json
def run():
    db=connect()
    font=ImageFont.truetype('arial.ttf',13)
    for n in range(1,23):
        ids=json.loads((folder/f'{n}.json').read_text())
        a=Image.open(db.execute('select image_path from samples where sample_id=?',(ids[0],)).fetchone()[0]).convert('L')
        a.thumbnail((a.width,a.height))
        page=a.copy()
        page.thumbnail((675,1000))
        out=Image.new('L',(675+800,max(page.height,39*((len(ids)+19)//20))),255)
        out.paste(page)
        d=ImageDraw.Draw(out)
        for i,sid in enumerate(ids):
            b=json.loads(db.execute('select bounding_box from samples where sample_id=?',(sid,)).fetchone()[0])
            tile=a.crop(b)
            tile.thumbnail((35,36))
            x=675+i%20//10*400
            y=i//20*39
            if i%10==0:
                d.rectangle((x,y,x+399,y+38),fill=235 if i//20%2 else 250)
                d.text((x+2,y+12),str(i),fill=50,font=font)
            out.paste(tile,(x+29+i%10*37+(36-tile.width)//2,y+(38-tile.height)//2))
        out.save(folder/f's{n}.png')
if __name__=='__main__':run()
