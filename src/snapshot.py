"""Archive the local reviewed set for reproducible analysis or migration."""
from .annotations import connect,put
from .catalog import write
import json,sys
from pathlib import Path

def run(restore=False):
    path=Path('data/reviewed.json')
    db=connect()
    if restore:
        pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
        with db:
            for r in json.loads(path.read_text(encoding='utf8')):
                p=pages[r['page_id']]
                if p['sha256']!=r['sha256'] or r['preprocessing_version']!='1.0':
                    raise ValueError(r['sample_id'])
                put(db,p,r['sample_id'],r['bounding_box'],r['character_label'],r['annotation_status'],r['reviewer'])
                if 'mask' in r:
                    db.execute('insert or replace into masks values(?,?)',(r['sample_id'],r['mask']))
    else:
        masks=dict(db.execute('select sample_id,bits from masks'))
        rows=[dict(r) for r in db.execute("select * from samples where reviewer!='algorithm' order by sample_id")]
        for r in rows:
            if r['sample_id'] in masks:r['mask']=masks[r['sample_id']]
            r['bounding_box']=json.loads(r['bounding_box'])
        if not rows: raise ValueError('No reviews to archive')
        write(path,rows)
    db.close()

if __name__=='__main__':run('--restore' in sys.argv)
