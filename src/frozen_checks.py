"""Verify saved mask identity and numerical consistency independently of extraction."""
import csv
from pathlib import Path
import sys

import numpy as np

from .frozen_analysis import training, digest, read
from .fourier import ORDERS


def check(root,dest):
    run = read(dest/'run.json')
    if run['checkpoint']!=digest(root/'checkpoint.json'):
        raise ValueError('release mismatch')
    with (dest/'features.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    ids = {r['sample_id']:r for r in rows}
    if len(ids)!=len(rows) or len(ids)!=run['samples']:
        raise ValueError('features')
    total = 0
    for meta,mask in training(root):
        sid = meta['sample_id']
        r = ids.pop(sid)
        if r['page_id']!=meta['page_id'] or r['character_label']!=meta['character_label']:
            raise ValueError(sid)
        with np.load(dest/'arrays'/f'{sid}.npz') as z:
            if not np.array_equal(z['mask'],mask) or int(r['area'])!=mask.sum() or (z['sk']&~mask).any():
                raise ValueError(sid)
            if len([k for k in z.files if k.startswith('curve')])!=int(r['usable']):
                raise ValueError(sid)
            total += sum(k.startswith('fft') for k in z.files)
    if ids:
        raise ValueError('additional samples')
    with (dest/'spectra.csv').open(encoding='utf-8-sig') as f:
        keys = set()
        for r in csv.DictReader(f):
            key = r['sample_id'],r['ring']
            rmse = [float(r[f'rmse{k}']) for k in ORDERS]
            if (key in keys or not np.isfinite(rmse).all() or np.any(np.diff(rmse)>1e-10)
                    or not np.isclose(sum(float(r[k]) for k in ('low','mid','high')),1)):
                raise ValueError(key)
            keys.add(key)
    if len(keys)!=total:
        raise ValueError('ring count')
    print('masks',len(rows),'spectra',total)


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
