import json,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from .pixels import selected
from .annotations import connect

def samples(gray=False):
    db=connect()
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    last=None
    for r in db.execute('select * from confirmed order by sample_id'):
        p=pages[r['page_id']]
        if last!=p['page_id']:
            file=Path(p['image_path'])
            digest=hashlib.sha256(file.read_bytes()).hexdigest()
            im=Image.open(file).convert('L')
            last=p['page_id']
        if digest!=r['sha256'] or digest!=p['sha256']: raise ValueError(last+' source changed')
        meta={k:r[k] for k in ('sample_id','page_id','course_id','character_label','character_type')}
        tile=np.asarray(im.crop(json.loads(r['bounding_box'])))
        part=selected(db,r['sample_id'],tile<155)
        tile=np.where((tile<155)&~part,255,tile)
        yield dict(meta,split=p['split']),tile if gray else tile<155
    db.close()
