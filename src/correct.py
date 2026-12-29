"""Map visual proof notes to IDs, requiring an exact old-label match."""
from .batch import Path,read,write,connect,put,sys
import json

def resolve(root,notes):
    changes={}
    for n,items in notes.items():
        lookup=read(root/f'proof{n}.json')
        for x,y,old,new in items:
            possible=[r for r in lookup if r[3]==old and abs(r[0]-x)<13 and abs(r[1]-y)<16]
            if len(possible)!=1:
                print('skip',n,x,y,old,new)
                continue
            sid=possible[0][2]
            if sid in changes:raise ValueError(sid)
            changes[sid]=[old,new]
    return changes

def apply(changes):
    db=connect()
    pages=read(Path('data/pages.json'))
    with db:
        for sid,(old,new) in changes.items():
            r=db.execute('select * from confirmed where sample_id=?',(sid,)).fetchone()
            if not r or r['character_label']!=old or r['reviewer']!='GPT-vision':raise ValueError(sid)
            put(db,pages[r['page_id']],sid,json.loads(r['bounding_box']),old if new=='?' else new,
                'pending' if new=='?' else 'verified','GPT-vision')
    db.close()

if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='prepare':
        changes=resolve(root,read(Path(sys.argv[3])))
        write(root/'changes.json',changes)
        print(len(changes),sum(new=='?' for old,new in changes.values()))
    elif sys.argv[2]=='apply':apply(read(root/'changes.json'))
