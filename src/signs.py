"""Create a review batch for signs with visually similar uses."""
from .batch import sys,folder,write,read,Path
from .pairs import pairs
from .correct import apply

def build(root,labels):
    root.mkdir(exist_ok=False)
    rows=read(Path('data/reviewed.json'))
    items=[[r['sample_id'],r['character_label']] for r in rows if
           r['annotation_status']=='verified' and r['page_id'].startswith('MESO_')
           and r['character_label'] in labels]
    items.sort(key=lambda pair:(pair[1],pair[0]))
    write(root/'index.json',items)
    print(len(items))
    pairs(root,list(range(len(items))))

def correct(root,decisions):
    rows=read(root/'index.json')
    changes={}
    for i,new in decisions.items():
        sid,old=rows[int(i)]
        if sid in changes or old==new:raise ValueError(i)
        changes[sid]=[old,new]
    if (root/'changes.json').exists():raise FileExistsError(root)
    write(root/'changes.json',changes)
    apply(changes)
    print(len(changes))

if __name__=='__main__':
    if sys.argv[1]=='build':build(folder/sys.argv[2],sys.argv[3])
    elif sys.argv[1]=='correct':correct(folder/sys.argv[2],read(Path(sys.argv[3])))
