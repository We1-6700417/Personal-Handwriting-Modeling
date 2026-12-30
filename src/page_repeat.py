"""Within-label page summaries, avoiding extra weight for prolific pages."""
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np

from .frozen_analysis import table, write, digest


def summarize(pages):
    med = np.array([np.median(v) for v in pages.values()])
    center = np.median(med)
    return dict(pages=len(med),samples=sum(map(len,pages.values())),
                page_median=center,page_mad=np.median(abs(med-center)),
                page_q25=np.quantile(med,.25),page_q75=np.quantile(med,.75))


def run(root,dest):
    dest.mkdir(parents=True,exist_ok=False)
    rings = defaultdict(list)
    with (root/'spectra.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['kind']=='outer':
                rings[r['sample_id']].append(r)
    groups = defaultdict(lambda:defaultdict(list))
    detail = []
    with (root/'features.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split']!='train':
                raise ValueError(r['sample_id'])
            sid = r['sample_id']
            row = dict(sample_id=sid,page_id=r['page_id'],label=r['character_label'])
            metrics = {k:float(r[k]) for k in ('aspect','width_px','complexity','components','holes')}
            if rings[sid]:
                # Weighted by squared ring radii, with each outer ring sampled at N points.
                weights = [float(s['scale'])**2 for s in rings[sid]]
                for k in ('rmse4','rmse32'):
                    metrics[k] = np.sqrt(np.average([float(s[k])**2 for s in rings[sid]],weights=weights))
            if r['median_abs_k']:
                metrics['median_abs_k'] = float(r['median_abs_k'])
                metrics['width_times_k'] = metrics['median_abs_k']*metrics['width_px']
            for k,v in metrics.items():
                groups[row['label'],k][row['page_id']].append(v)
            detail.append({**row,**metrics})
    table(dest/'per_sample.csv',detail)
    stats = [dict(label=c,metric=k,**summarize(p)) for (c,k),p in sorted(groups.items()) if len(p)>=5]
    table(dest/'per_label.csv',stats)
    write(dest/'settings.json',dict(min_pages=5,split='train',source=digest(root/'run.json'),
          features=digest(root/'features.csv'),spectra=digest(root/'spectra.csv')))
    print(len(set(s['label'] for s in stats)),len(stats))
    for s in stats:
        if s['label'] in '流0α2' and s['metric'] in ('rmse4','rmse32','width_times_k','aspect'):
            print(s['label'],s['metric'],s['pages'],s['samples'],round(s['page_median'],4),round(s['page_mad'],4))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
