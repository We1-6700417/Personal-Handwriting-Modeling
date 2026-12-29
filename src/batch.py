"""Import explicit visual decisions. A fixed snapshot prevents accidental reindexing."""
import json,hashlib,sys
from pathlib import Path
from .meso import folder
from .annotations import put,connect
from .catalog import write

def read(p):return json.loads(p.read_text(encoding='utf8'))

def record():
    staged=folder/'staged.json'
    hold=set(read(folder/'hold.json'))
    choices=read(staged)
    if not hold or max(hold)>=len(choices):raise ValueError('invalid hold list')
    file=Path('data/meso_review.json')
    if file.exists():raise FileExistsError(file)
    rows=[]
    db=connect()
    for i,(label,sid) in enumerate(choices):
        r=db.execute('select * from samples where sample_id=?',(sid,)).fetchone()
        assert r['annotation_status']=='pending'
        rows.append([sid,json.loads(r['bounding_box']),label,'pending' if i in hold else 'verified'])
    write(file,dict(index=hashlib.sha256(staged.read_bytes()).hexdigest(),rows=rows))
    db.close()

def apply(file):
    pages=read(Path('data/pages.json'))
    db=connect()
    with db:
        for sid,b,label,status in read(file)['rows']:
            p=pages[sid[:8]]
            old=db.execute('select * from samples where sample_id=?',(sid,)).fetchone()
            if old:
                if old['reviewer']=='human' or old['annotation_status']!='pending':continue
                if b!=json.loads(old['bounding_box']) or old['sha256']!=p['sha256']: raise ValueError(sid)
            put(db,p,sid,b,label,status,'GPT-vision')
    db.close()

if __name__=='__main__':
    if sys.argv[1]=='record':record()
    else:apply(Path(sys.argv[1]))
