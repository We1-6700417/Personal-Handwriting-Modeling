"""Apply explicit visual adjudication to an immutable list of TeX flags."""
import json,hashlib,sys
from .batch import read,folder,Path,connect,put

def run(root):
    decisions=read(Path('data/texaudit.json'))
    path=root/'texcheck.json'
    ids=read(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=decisions['sha256'] or len(set(ids))!=len(ids):raise ValueError('unexpected flag list')
    pages=read(Path('data/pages.json'))
    db=connect()
    with db:
        for i,sid in enumerate(ids):
            if i in decisions['keep']:continue
            row=db.execute('select * from samples where sample_id=?',(sid,)).fetchone()
            if row['reviewer']!='GPT-vision':raise ValueError(sid)
            label=decisions['fix'].get(str(i))
            put(db,pages[row['page_id']],sid,json.loads(row['bounding_box']),label or row['character_label'],
                'verified' if label else 'pending','GPT-vision')
    db.close()
    print(len(decisions['fix']),len(ids)-len(decisions['keep'])-len(decisions['fix']))

if __name__=='__main__':run(Path(sys.argv[1]))
