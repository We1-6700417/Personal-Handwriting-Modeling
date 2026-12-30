"""Triage training samples by robust within-label shape differences. Never change labels."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from .type_review import build, folder, write, digest, read


def rank(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['split']!='train':
            raise ValueError(r['sample_id'])
        groups[r['character_label']].append(r)
    result = []
    for label,group in groups.items():
        if len(group)<10 or len({r['page_id'] for r in group})<3:
            continue
        metrics = ['aspect','area','complexity','width_px']
        a = np.log([[max(float(r[k]),1e-6) for k in metrics] for r in group])
        dev = abs(a-np.median(a,axis=0))
        scores = dev/np.maximum(1.4826*np.median(dev,axis=0),0.1)
        for r,s in zip(group,scores):
            result.append([float(max(s)),r['sample_id'],metrics[int(np.argmax(s))]])
    return sorted(result,reverse=True)


def run(root,trial,name):
    if read(trial/'run.json')['checkpoint']!=digest(root/'checkpoint.json'):
        raise ValueError('release')
    with (trial/'features.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    ranked = rank(rows)[:180]
    dest = folder/name
    keys = {sid for score,sid,k in ranked}
    build(root,dest,{r['character_type'] for r in rows},keys)
    if {r[0] for r in read(dest/'index.json')}!=keys:
        raise ValueError('sample mismatch')
    write(dest/'scores.json',ranked)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
