"""Prepare a page-stratified candidate list; no pending ink or feature fitting."""
import sys
from pathlib import Path
from collections import defaultdict,Counter
from .batch import read,write
from .fractions import build
from .freeze import freeze


def run(old,new):
    groups = []
    labels = defaultdict(list)
    splits = {}
    for path in sorted(old.glob('MESO_*.json')):
        prev = read(path)
        cur = read(new/path.name)
        pid = path.stem
        splits[pid] = cur['page']['split']
        samples = cur['samples']
        lookup = {s['sample_id']:i for i,s in enumerate(samples)}
        for s in prev['samples']:
            if samples[lookup[s['sample_id']]]!=s:
                raise ValueError(s['sample_id'])
        for s in samples:
            if s['annotation_status']!='verified' or s['split']!=splits[pid]:
                raise ValueError(s['sample_id'])
            labels[s['character_label']].append([pid,s['sample_id']])
        for g in read(old/'fractions.json'):
            if g['page_id']==pid:
                sides = [[lookup[sid] for sid,c in g[k]] for k in ('numerator','denominator')]
                groups.append([pid,*g['bounding_box'],*(p[1] for p in g['approximate_bar']),*sides])
    if not (new/'fractions.json').exists():
        build(new,groups)
    stats = {c:len(set(p for p,s in rows)) for c,rows in labels.items()}
    write(new/'page_candidates.json',dict(splits=splits,page_counts=stats,by_label=labels))
    print(Counter(splits.values()),'labels on >= 2, 5, 10 pages',
          [sum(v>=k for v in stats.values()) for k in (2,5,10)])
    freeze(new)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
