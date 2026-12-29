"""Page overlays for native visual review, with stable local IDs."""
from pathlib import Path
import json,hashlib
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from .annotations import connect,put
from .segment import propose
from .catalog import write

folder=Path('outputs/meso')
def ordered(boxes):
    pool=sorted(boxes,key=lambda b:b[1]+b[3])
    while pool:
        y=pool[0][1]+pool[0][3]
        i=next((i for i,b in enumerate(pool) if b[1]+b[3]>y+70),len(pool))
        yield from sorted(pool[:i])
        pool=pool[i:]

def build():
    folder.mkdir(parents=True,exist_ok=True)
    db=connect()
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    font=ImageFont.truetype('arialbd.ttf',12)
    for n in range(1,23):
        pid=f'MESO_{n:03d}'
        p=pages[pid]
        assert hashlib.sha256(Path(p['image_path']).read_bytes()).hexdigest()==p['sha256']
        a=Image.open(p['image_path']).convert('L')
        with db:
            for i,b in enumerate(propose(np.asarray(a))):
                put(db,p,f'{pid}_{i:04d}',b)
        rows={tuple(json.loads(r['bounding_box'])):r['sample_id'] for r in db.execute('select * from samples where page_id=?',(pid,))}
        ids=[rows[b] for b in ordered(rows)]
        write(folder/f'{n}.json',ids)
        scale=1060/a.width
        im=a.resize((1060,round(a.height*scale))).convert('RGB')
        d=ImageDraw.Draw(im)
        for i,b in enumerate(ordered(rows)):
            x,y,X,Y=[round(t*scale) for t in b]
            d.rectangle((x,y,X,Y),outline='#74b9bd')
            d.text((x,y),str(i),anchor='ld',font=font,fill='#b00030',stroke_width=1,stroke_fill='white')
        im.save(folder/f'{n}.png')
        print(n,len(ids))

if __name__=='__main__':build()
