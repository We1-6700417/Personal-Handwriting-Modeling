"""Check page sources, annotation boundaries and deterministic replay in isolation."""
from pathlib import Path
import hashlib,tempfile,contextlib,shutil,json
import numpy as np
from .snapshot import run as restore
from .annotations import connect
from .experiment import run
from .plots import read

def validate():
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    for page in pages.values():
        assert hashlib.sha256(Path(page['image_path']).read_bytes()).hexdigest()==page['sha256']
        assert page['tex']
        assert all(Path(t['file']).is_file() for t in page['tex'])
    db=connect()
    ids={r[0] for r in db.execute('select sample_id from confirmed')}
    print([tuple(r) for r in db.execute('select annotation_status,count(*) from samples group by annotation_status')])
    db.close()
    rows=read('features')
    assert len(ids)==len(rows) and ids=={r['sample_id'] for r in rows}
    assert not ({r['page_id'] for r in rows if r['split']=='train'} &
                {r['page_id'] for r in rows if r['split']=='test'})
    for r in rows:
        with np.load('outputs/arrays/'+r['sample_id']+'.npz') as z:
            b=z['gray']<155
            assert not (b[[0,-1]].any() or b[:,[0,-1]].any()),r['sample_id']
    for r in read('spectra'):
        assert abs(sum(float(r[k]) for k in ('low','mid','high'))-1)<1e-9
        e=[float(r['rmse'+k]) for k in ('2','4','8','16','32')]
        assert np.all(np.diff(e)<=1e-12)
    root=Path.cwd()
    with tempfile.TemporaryDirectory() as temp,contextlib.chdir(temp):
        Path('data').mkdir()
        for f in ['data/pages.json','data/reviewed.json','requirements.txt']:
            shutil.copyfile(root/f,f)
        restore(True)
        run()
        for name in ['features.csv','spectra.csv','page_summary.csv','warnings.json']:
            p=Path('outputs')/name
            assert p.read_bytes()==(root/p).read_bytes(),name
    print('PASS: all sources, gate, splits, borders, energy, RMSE, isolated replay')

if __name__=='__main__':validate()
