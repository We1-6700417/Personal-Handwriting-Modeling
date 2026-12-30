"""M2/M3 feasibility analysis. Use only the exact training masks in a frozen release."""
import csv
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np

from .batch import read, write
from .freeze import digest
from .mathreview import decode
from .experiment import analyze
from .fourier import N, ORDERS
from .curvature import SIGMA, MIN_LENGTH


def training(root):
    files = read(root/'checkpoint.json')['files']
    seen = set()
    for name in sorted(files):
        if not (name.startswith('MESO_') and name.endswith('.json')):
            continue
        path = root/name
        if digest(path) != files[name]:
            raise ValueError(name)
        page = read(path)
        pid = page['page']['page_id']
        split = page['page']['split']
        if name != pid+'.json' or split not in ('train','test'):
            raise ValueError(name)
        if split == 'test':
            continue
        for s in page['samples']:
            sid = s['sample_id']
            if (sid in seen or s['page_id'] != pid or s['split'] != split
                    or s['annotation_status'] != 'verified'):
                raise ValueError(sid)
            seen.add(sid)
            meta = {k:s[k] for k in ('sample_id','page_id','character_label',
                    'character_type','split','bounding_box','reviewer')}
            meta['ledger_sha256'] = files[name]
            yield meta, decode(s)


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


def run(root,dest):
    (dest/'arrays').mkdir(parents=True,exist_ok=False)
    features, spectra, warnings, failed = [], [], [], []
    for meta,mask in training(root):
        try:
            f,r = analyze(meta,None,warnings,exact_mask=mask,dest=dest)
        except ValueError as err:
            failed.append([meta['sample_id'],str(err)])
            continue
        features.append(f)
        spectra.extend(r)
    table(dest/'features.csv',features)
    table(dest/'spectra.csv',spectra)
    write(dest/'warnings.json',warnings)
    write(dest/'failed.json',failed)
    errors = {k:float(np.median([r[f'rmse{k}'] for r in spectra
                               if r['kind']=='outer'])) for k in ORDERS}
    result = dict(source=root.name,checkpoint=digest(root/'checkpoint.json'),
                  timestamp=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                  cv2=cv2.__version__,numpy=np.__version__,scipy=version('scipy'),
                  skimage=version('scikit-image'),split='train',N=N,sigma_px=SIGMA,
                  min_length_px=MIN_LENGTH,samples=len(features),failed=len(failed),
                  pages=sorted(set(r['page_id'] for r in features)),
                  rings=Counter(r['kind'] for r in spectra),outer_median_rmse=errors,
                  usable_samples=sum(r['usable']>0 for r in features),
                  warnings=Counter(w[-1] for w in warnings))
    write(dest/'run.json',result)
    print(result)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
