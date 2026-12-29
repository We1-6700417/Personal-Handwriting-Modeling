"""Match native visual sheet decisions to immutable IDs. No automatic approval."""
import json
from .meso import folder
from .catalog import write
from .annotations import connect
from PIL import Image,ImageDraw,ImageFont
import numpy as np

def decode(s,ids):
    blocks=s.split()
    if any(len(b)!=10 for b in blocks[:-1]) or len(''.join(blocks))!=len(ids):
        raise ValueError((len(ids),[(i,b) for i,b in enumerate(blocks) if len(b)!=10]))
    return dict(zip(ids,''.join(blocks)))

def stage():
    db=connect()
    data=[]
    for n in range(1,23):
        path=folder/f'{n}.txt'
        if not path.exists():continue
        ids=json.loads((folder/f'{n}.json').read_text())
        try: marks=decode(path.read_text(encoding='utf8'),ids)
        except ValueError as exc:
            print(n,exc)
            continue
        a=None
        for sid,label in marks.items():
            r=db.execute('select * from samples where sample_id=?',(sid,)).fetchone()
            if a is None:a=Image.open(r['image_path']).convert('L')
            if label=='.':continue
            b=json.loads(r['bounding_box'])
            tile=a.crop(b)
            m=np.asarray(tile)<155
            edge=bool(m[[0,-1]].any() or m[:,[0,-1]].any())
            if not edge and r['annotation_status']=='pending':
                data.append((label,sid,tile))
    data.sort(key=lambda v:v[:2])
    write(folder/'staged.json',[(l,i) for l,i,_ in data])
    font=ImageFont.truetype('msyh.ttc',14)
    for start in range(0,len(data),500):
        im=Image.new('RGB',(1250,25*50),'white')
        d=ImageDraw.Draw(im)
        for j,(label,sid,tile) in enumerate(data[start:start+500]):
            x,y=j%20*62,j//20*50
            tile.thumbnail((42,46))
            im.paste(tile,(x+18,y))
            d.text((x,y),label,font=font,fill='#007880')
            d.text((x,y+25),str(j%100),fill='#aa4747')
            if j%100==0:d.line((0,y,1249,y),fill='grey')
        im.save(folder/f'q{start}.png')
    print('eligible',len(data))
if __name__=='__main__':stage()
