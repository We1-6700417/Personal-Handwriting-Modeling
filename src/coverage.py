"""Count foreground coverage, including diagram ink, separately from glyph counts."""
import json
import numpy as np
from pathlib import Path
from PIL import Image
from .pixels import selected
from .annotations import connect
from .catalog import write
from .meso import folder

def run():
    db=connect()
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    result=[]
    for n in range(1,23):
        pid=f'MESO_{n:03d}'
        a=np.asarray(Image.open(pages[pid]['image_path']).convert('L'))<155
        seen=np.zeros_like(a)
        rows=list(db.execute('select * from confirmed where page_id=?',(pid,)))
        for r in rows:
            x,y,X,Y=json.loads(r['bounding_box'])
            part=selected(db,r['sample_id'],a[y:Y,x:X])
            assert not (seen[y:Y,x:X]&part).any(),r['sample_id']
            seen[y:Y,x:X]|=part
        im=Image.fromarray(np.where(a&~seen,0,255).astype('uint8'))
        im.save(folder/f'left{n}.png')
        im.thumbnail((670,980))
        im.save(folder/f'preview{n}.png')
        result.append(dict(page=pid,verified=len(rows),ink=int(a.sum()),covered=int((seen&a).sum()),
                           pending=db.execute("select count(*) from samples where page_id=? and annotation_status='pending'",(pid,)).fetchone()[0]))
    write(folder/'coverage.json',result)
    print([r['verified'] for r in result])
    print(sum(r['verified'] for r in result),sum(r['covered'] for r in result)/sum(r['ink'] for r in result))
    db.close()
if __name__=='__main__':run()
