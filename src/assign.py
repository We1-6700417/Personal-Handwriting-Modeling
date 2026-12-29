"""Record native decisions and skip any duplicate ownership of ink."""
from .batch import *
from .pixels import pack,selected
import numpy as np
from PIL import Image

def assign(source=folder,selection=Path('data/maskids.json')):
    pages=read(Path('data/pages.json'))
    db=connect()
    candidates=read(source/'masked.json')
    items=[candidates[i] for i in read(selection)]
    last=None
    conflicts=[]
    with db,np.load(source/'masks.npz') as masks:
        for sid,b,label in sorted(items):
            pid=sid[:8]
            if pid!=last:
                last=pid
                p=pages[pid]
                a=np.asarray(Image.open(p['image_path']).convert('L'))<155
                used=np.zeros_like(a)
                for key,rect in db.execute('select sample_id,bounding_box from confirmed where page_id=?',(pid,)):
                    x,y,X,Y=json.loads(rect)
                    used[y:Y,x:X]|=selected(db,key,a[y:Y,x:X])
            if db.execute('select 1 from samples where sample_id=?',(sid,)).fetchone():continue
            x,y,X,Y=b
            m=masks[sid]
            if min(x,y)<0 or X>a.shape[1] or Y>a.shape[0]:
                conflicts.append(sid)
                continue
            if (m&used[y:Y,x:X]).any():
                conflicts.append(sid)
                continue
            put(db,p,sid,b,label,'verified','GPT-vision')
            if not np.array_equal(m,a[y:Y,x:X]):
                db.execute('insert into masks values(?,?)',(sid,pack(m)))
            used[y:Y,x:X]|=m
    print('duplicates',len(conflicts),'masks',db.execute('select count(*) from masks').fetchone()[0])
    write(source/'duplicates.json',conflicts)
    db.close()
if __name__=='__main__':
    if len(sys.argv)==3:assign(folder/sys.argv[1],Path(sys.argv[2]))
    else:assign()
