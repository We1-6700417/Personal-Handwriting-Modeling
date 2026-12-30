"""Review changed accepted samples in context against a prior local release."""
from .batch import read,write,folder,sys,Path
from .pairs import pairs

def build(old,target):
    rows=read(Path('data/reviewed.json'))
    base={r['sample_id']:r['character_label'] for path in old.glob('MESO_*.json')
          for r in read(path)['samples']}
    if not base:raise ValueError('missing baseline')
    items=[[r['sample_id'],r['character_label']] for r in rows
           if r['annotation_status']=='verified' and r['page_id'].startswith('MESO_')
           and base.get(r['sample_id'])!=r['character_label']]
    target.mkdir(exist_ok=False)
    write(target/'index.json',items)
    pairs(target,list(range(len(items))),wide=True)
    print(len(items))

if __name__=='__main__':build(Path(sys.argv[1]),folder/sys.argv[2])
