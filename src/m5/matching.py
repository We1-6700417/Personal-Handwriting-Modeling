"""M5-A. Skeleton branch assignment and label-balanced disturbance distances.

All raw paths use the same original pixel lattice within a single frozen box.
A missing correspondence is never replaced by a second-best candidate.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

CUTS = (1.5, 1.2, 1.8)
THRESHOLDS = ('threshold_145', 'threshold_165')


@dataclass(frozen=True)
class Settings:
    max_cost: float = 1.5
    max_d: float = .75
    max_e: float = 1.
    ratio_min: float = .67
    ratio_max: float = 1.5
    margin: float = .15
    sensitivity: tuple = (.8, 1.2)
    review_min: int = 30
    precision: float = .95
    coverage: float = .7

    @property
    def cuts(self):
        return (self.max_cost, *(self.max_cost*x for x in self.sensitivity))


DEFAULT = Settings()


def settings_from_config(config):
    """Read the frozen match section; missing keys keep the frozen defaults."""
    section = config.get('match', {})
    ratio = section.get('ratio', [.67, 1.5])
    return Settings(
        max_cost=float(section.get('max_cost', 1.5)),
        max_d=float(section.get('d', .75)),
        max_e=float(section.get('e', 1.)),
        ratio_min=float(ratio[0]), ratio_max=float(ratio[1]),
        margin=float(section.get('margin', .15)),
        sensitivity=tuple(float(x) for x in section.get('sensitivity', (.8, 1.2))),
        review_min=int(section.get('review_min', 30)),
        precision=float(section.get('precision', .95)),
        coverage=float(section.get('coverage', .7)))


def _at_key(cut):
    for value, key in ((1.2, 'at_12'), (1.5, 'at_15'), (1.8, 'at_18')):
        if abs(cut-value) < 1e-9:
            return key
    raise ValueError(f'unsupported cutoff {cut}')


def _periodic(xy, n=128):
    extended = np.vstack((xy, xy[0]))
    s = np.r_[0., np.linalg.norm(np.diff(extended, axis=0), axis=1).cumsum()]
    u = np.arange(n)*s[-1]/n
    return np.column_stack([np.interp(u, s, v) for v in extended.T])


def _align(a, b):
    x, y = _periodic(a), _periodic(b)
    k = np.arange(len(x))
    indices = (k[None, :, None] + np.array([1, -1])[:, None, None] * k) % len(k)
    mse = np.square(y[indices] - x).sum(axis=(2, 3))
    rev, shift = np.unravel_index(mse.argmin(), mse.shape)
    return int(rev), shift/len(k)


def _path(branch):
    points = np.asarray(branch['xy'], float)
    if branch['closed'] and np.array_equal(points[0], points[-1]):
        return points[:-1]
    return points


def _runner_up(cost):
    if cost.shape[1] < 2:
        return np.full(len(cost), np.inf)
    return np.partition(cost, 1, axis=1)[:, 1]


def match(original, variant, settings=DEFAULT):
    """Return accepted and rejected rows including all originals and new variant paths.

    Endpoint direction is determined before assigning open branches. The margin
    compares real competitors only. A non-minimum in either dimension fails.
    Split / merge hints count nearby partial paths; they are not causal labels.
    """
    old, new = sorted(original), sorted(variant)
    a, b = [_path(original[i]) for i in old], [_path(variant[i]) for i in new]
    dims = (len(old), len(new))
    costs = np.full(dims, np.inf)
    desc = {}
    split, merge = np.zeros(len(a), int), np.zeros(len(b), int)
    for i, u in enumerate(a):
        left = original[old[i]]
        w = left.get('median_width')
        if w is None or not np.isfinite(w) or w <= 0 or left['raw_length'] <= 0:
            continue
        for j, v in enumerate(b):
            right = variant[new[j]]
            if left['closed'] != right['closed'] or right['raw_length'] <= 0:
                continue
            distances = cdist(u, v)
            f = distances.min(axis=1).mean()/w
            g = distances.min(axis=0).mean()/w
            split[i] += g <= .75
            merge[j] += f <= .75
            d = (f+g)*.5
            direct = (distances[0, 0] + distances[-1, -1])/(2*w)
            flipped = (distances[0, -1] + distances[-1, 0])/(2*w)
            e = None if left['closed'] else min(direct, flipped)
            ratio = right['raw_length']/left['raw_length']
            ell = abs(np.log(ratio))
            costs[i, j] = d+.5*(e or 0)+.25*ell
            desc[i, j] = dict(d=d, e=e, length_ratio=ratio, log_gap=ell,
                              reverse=None if left['closed'] else int(flipped < direct))
    row_alt, col_alt = _runner_up(costs), _runner_up(costs.T)
    assigned = {}
    cuts = settings.cuts
    for cut in cuts:
        padded = np.column_stack((costs, np.full((len(a), len(a)), cut)))
        _, assigned[cut] = linear_sum_assignment(padded)
    accepted, rejected, used = [], [], set()
    for i, branch in enumerate(old):
        item = original[branch]
        row = dict(branch_id=branch, closed=int(item['closed']),
                   width=item.get('median_width'), raw_length=item['raw_length'],
                   split_hint=int(split[i] > 1), merge_hint=0)
        for cut in cuts:
            j = int(assigned[cut][i])
            dummy = j >= len(b)
            if dummy and b:
                j = int(costs[i].argmin())
            failed = []
            record = {}
            if (i, j) not in desc:
                w = row['width']
                failed.append('invalid_width' if w is None or not np.isfinite(w) or w <= 0
                              else 'lost_or_no_compatible_branch')
            else:
                c = costs[i, j]
                row_gap, col_gap = row_alt[i]-c, col_alt[j]-c
                r = desc[i, j]
                record = dict(**r, variant_branch_id=new[j], cost=c,
                              row_gap=row_gap, col_gap=col_gap, merge_hint=int(merge[j] > 1))
                if dummy:
                    failed.append('dummy')
                if c >= cut:
                    failed.append('cost')
                if r['d'] > settings.max_d:
                    failed.append('distance')
                if r['e'] is not None and r['e'] > settings.max_e:
                    failed.append('endpoints')
                if not settings.ratio_min <= r['length_ratio'] <= settings.ratio_max:
                    failed.append('length')
                if min(row_gap, col_gap) < settings.margin:
                    failed.append('ambiguous')
            row[_at_key(cut)] = None if failed else new[j]
            if cut == settings.max_cost:
                row.update(record, reason='|'.join(failed), assigned=int(not dummy))
                if not failed:
                    used.add(new[j])
                    row['phase'] = 0.
                    if item['closed']:
                        row['reverse'], row['phase'] = _align(a[i], b[j])
        (rejected if row['reason'] else accepted).append(row)
    for j in new:
        if j not in used:
            rejected.append(dict(variant_branch_id=j, reason='unmatched_variant',
                                 closed=int(variant[j]['closed'])))
    return accepted, rejected


def _runs(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    return [np.arange(lo, hi) for lo, hi in edges.reshape(-1, 2) if hi-lo >= 2]


def common_ranges(original, variant, reverse=0, phase=0.):
    """Intersect contiguous valid supports on the unit arc. No gap interpolation.

    Use normalized raw_s when provided, otherwise equally spaced samples.
    Returns index-array pairs in original traversal order; flip signed kappa,
    tangent and normal explicitly when using reversed variant indices.
    Periodic phase is quantized to the nearest actual sample.
    """
    x, y = np.asarray(original['valid'], bool), np.asarray(variant['valid'], bool)
    if original['closed'] != variant['closed']:
        raise ValueError('open and closed mismatch')
    m, n = len(x), len(y)
    if min(m, n) < 2:
        return []
    sign = -1 if int(reverse) else 1
    def arc(path, size):
        if 'raw_s' in path and 'raw_length' in path:
            return np.asarray(path['raw_s'], float) / path['raw_length']
        return np.linspace(0., 1., size, endpoint=not path['closed'])
    p, q = arc(original, m), arc(variant, n)
    if original['closed']:
        q = ((q-float(phase))*sign) % 1.
        if x.all() and y.all():
            k = int(np.argmin(np.minimum(q, 1-q)))
            return [(np.arange(m), (k+sign*np.arange(n)) % n)]
        # Cut at an invalid sample and unwrap both curves at the same phase.
        start = p[np.flatnonzero(~x)[0]] if not x.all() else q[np.flatnonzero(~y)[0]]
        p, q = (p-start) % 1., (q-start) % 1.
        i, j = np.argsort(p), np.argsort(q)
        p, q = p[i], q[j]
    else:
        i, j = np.arange(m), np.arange(n)[::sign]
        if sign < 0:
            q = 1.-q[j]
    out = []
    for ix in _runs(x[i]):
        for jx in _runs(y[j]):
            lo, hi = max(p[ix[0]], q[jx[0]])-1e-12, min(p[ix[-1]], q[jx[-1]])+1e-12
            ii = ix[(p[ix] >= lo) & (p[ix] <= hi)]
            jj = jx[(q[jx] >= lo) & (q[jx] <= hi)]
            if min(len(ii), len(jj)) >= 2:
                out.append((i[ii], j[jj]))
    return out


def _num(value):
    return float(value) if value not in ('', None) else np.nan


def _dist(a, b, axial):
    return abs(np.angle(np.exp(2j*(a-b))))*.5 if axial else abs(a-b)


def _center(values, axial):
    if axial:
        z = np.exp(2j*np.asarray(values)).mean()
        return np.angle(z)*.5 if abs(z) >= .1 else np.nan
    return np.median(values)


def _weights(rows):
    counts = Counter((r['label'], r['size_bin']) for r in rows)
    layers = Counter(t[0] for t in counts)
    for r in rows:
        c, s = r['label'], r['size_bin']
        r['weight'] = 1/(len(layers)*layers[c]*counts[c, s])
    if not rows:
        return None
    x = np.array([r['distance'] for r in rows])
    w = np.array([r['weight'] for r in rows])
    order = np.argsort(x)
    k = np.searchsorted(w[order].cumsum(), [.5-1e-11, .5+1e-11])
    return float(x[order[k]].mean())


def q_tables(samples, changes, axial=False):
    """Distance ratio for identical label × size support, equal label weights.

    samples: sample_id, label, page_id, size_bin, value (one exact per ID).
    changes: sample_id, method, original, variant (one per ID and method).
    Returns summary, exact cross-page pairs, perturbation pairs as lists of dicts.
    Caller can restrict samples to a prespecified label eligibility layer.
    """
    pages = defaultdict(lambda: defaultdict(list))
    by_id = {}
    for r in samples:
        sid = r['sample_id']
        if sid in by_id:
            raise ValueError('duplicate exact sample')
        by_id[sid] = r
        value = _num(r['value'])
        if np.isfinite(value):
            pages[r['label'], r['size_bin']][r['page_id']].append(value)
    centers = {}
    for key, cells in pages.items():
        values = [(p, _center(v, axial)) for p, v in sorted(cells.items())]
        centers[key] = [(p, v) for p, v in values if np.isfinite(v)]
    methods = defaultdict(list)
    seen = set()
    for change in changes:
        method, sid = change['method'], change['sample_id']
        if (method, sid) in seen:
            raise ValueError('duplicate disturbance')
        seen.add((method, sid))
        methods[method].append(change)
    stats, cross, perturb = [], [], []
    for method, rows in sorted(methods.items()):
        num, den, keys = [], [], set()
        for r in rows:
            sid = r['sample_id']
            s = by_id[sid]
            key = s['label'], s['size_bin']
            a, b = _num(r['original']), _num(r['variant'])
            if (not np.isfinite(_num(s['value'])) or len(centers.get(key, ())) < 2
                    or not np.isfinite(a) or not np.isfinite(b)):
                continue
            keys.add(key)
            num.append(dict(method=method, sample_id=sid, label=key[0], size_bin=key[1],
                            page_id=s['page_id'], original=a, variant=b, distance=_dist(a,b,axial)))
        for key in sorted(keys):
            for (p, a), (q, b) in combinations(centers[key], 2):
                den.append(dict(method=method, label=key[0], size_bin=key[1], page_a=p,
                                page_b=q, center_a=a, center_b=b, distance=_dist(a,b,axial)))
        x, y = _weights(num), _weights(den)
        stats.append(dict(method=method, n_raw=len(rows), n_pairs=len(num),
                          n_pages=len({r['page_id'] for r in num}),
                          n_labels=len({r['label'] for r in num}), n_cells=len(keys),
                          n_cross=len(den), perturbation=x, cross_page=y,
                          q=x/y if y else None,
                          status='ok' if y else ('zero_denominator' if den else 'no_support'),
                          agreement=sum(r['weight'] for r in num if r['distance'] <= 1e-9) if num else None,
                          cross_agreement=sum(r['weight'] for r in den if r['distance'] <= 1e-9) if den else None))
        cross.extend(den)
        perturb.extend(num)
    return stats, cross, perturb


META = 'sample_id page_id label character_type size_bin'.split()
LOCAL = ['abs_curvature', 'axis', 'width']
TOPOLOGY = ['components', 'holes', 'euler', 'endpoints', 'branches']
COLUMNS = META + (' method branch_id variant_branch_id closed width raw_length split_hint'
                  ' merge_hint d e length_ratio log_gap cost reverse phase row_gap col_gap'
                  ' assigned at_12 at_15 at_18 eligible variant_eligible common_eligible'
                  ' reason').split()
SHARD_FIELDS = {
    'matches': COLUMNS,
    'unmatched': COLUMNS,
    'measurements': META + LOCAL + TOPOLOGY,
    'paired_changes': META + ['method', 'feature', 'original', 'variant'],
    'retention': META + ['method', 'branch_id', 'accepted', 'common', 'raw_length', *LOCAL],
}
REVIEW_FIELDS = ('figure', 'reviewer', 'key', 'sample_id', 'method', 'branch_id',
                 'variant_branch_id', 'accepted', 'reason', 'verdict', 'note', 'disposition')
SUMMARY_FIELDS = {
    'match_coverage': ('method', 'layer', 'cutoff', 'total', 'accepted', 'rejected', 'coverage',
                       'common', 'changed_vs_primary', 'pages', 'labels', 'sizes'),
    'retention_summary': ('method', 'layer', 'metric', 'n', 'q25', 'median', 'q75'),
    'reliability': ('feature', 'method', 'n_raw', 'n_pairs', 'n_pages', 'n_labels', 'n_cells',
                    'n_cross', 'perturbation', 'cross_page', 'q', 'status', 'agreement',
                    'cross_agreement'),
    'cross_page_pairs': ('feature', 'method', 'label', 'size_bin', 'page_a', 'page_b',
                         'center_a', 'center_b', 'distance', 'weight'),
    'perturbation_pairs': ('feature', 'method', 'sample_id', 'label', 'size_bin', 'page_id',
                           'original', 'variant', 'distance', 'weight'),
    'match_review': REVIEW_FIELDS,
    'match_visual_review': REVIEW_FIELDS,
}


def _eligible(b):
    return any(run['eligible'] for run in b['runs'])


def _qualifies(b, ix):
    full = b['closed'] and len(ix) == len(b['s'])
    return len(ix) >= 16 and b['step']*(len(ix)-1+int(full)) >= 15


def _accumulate(b, ix):
    """Return additive arc integrals, treating disconnected runs separately."""
    w = np.full(len(ix), b['step'])
    if not (b['closed'] and len(ix) == len(b['s'])):
        w[[0, -1]] *= .5
    z = b['tangent'][ix]
    ok = b['width_valid'][ix]
    return np.array([w.sum(), w @ np.abs(b['kappa'][ix]), w @ (z[:,0]**2-z[:,1]**2),
                     2*w @ (z[:,0]*z[:,1]), w[ok].sum(), w[ok] @ b['width'][ix][ok]])


def _metrics(parts):
    if not parts:
        return dict.fromkeys(LOCAL)
    length, curvature, c, s, mass, width = np.sum(parts, axis=0)
    return dict(abs_curvature=curvature/length,
                axis=np.arctan2(s, c)/2 if np.hypot(s,c) >= .1*length else None,
                width=width/mass if mass > 0 else None)


def _arcs(b):
    return [_accumulate(b,r['indices']) for r in b['runs'] if r['eligible']]


def _paired(a, b, accepted):
    left, right = [], []
    for r in accepted:
        x, y = a[r['branch_id']], b[r['variant_branch_id']]
        r['common_eligible'] = 0
        if not (_eligible(x) and _eligible(y)):
            continue
        for i, j in common_ranges(x, y, r['reverse'], r['phase']):
            if _qualifies(x, i) and _qualifies(y, j):
                left.append(_accumulate(x, i))
                right.append(_accumulate(y, j))
                r['common_eligible'] = 1
    return _metrics(left), _metrics(right)


def _load(folder, row, scale='1.5'):
    from .reliability import load_branches
    path = folder / row['array_path']
    if not path.resolve().is_relative_to((folder/'arrays').resolve()):
        raise ValueError('untrusted array')
    with np.load(path, allow_pickle=False) as z:
        if z['sample_id'].item() != row['sample_id'] or z['method'].item() != row['method']:
            raise ValueError('identity mismatch')
        return load_branches(z, scale), z['bbox']


def _sample(folder, variants, settings=DEFAULT):
    from .reliability import SCALES
    row = variants['exact']
    meta = {k: row[k] for k in META}
    a, bbox = _load(folder, row)
    values = {bid: _arcs(b) for bid, b in a.items()}
    sample = dict(meta, **_metrics([v for parts in values.values() for v in parts]),
                  **{k: int(row[k]) for k in TOPOLOGY})
    records = dict(matches=[], unmatched=[], measurements=[sample], paired_changes=[], retention=[])
    def collect(method, x, y):
        for key in x:
            records['paired_changes'].append(dict(meta, method=method, feature=key,
                                                  original=x[key], variant=y[key]))
    for sigma in SCALES[1:]:
        b, _ = _load(folder, row, sigma)
        identity = [dict(branch_id=i, variant_branch_id=i, reverse=0, phase=0.) for i in a]
        collect('scale_'+sigma, *_paired(a,b,identity))
    for method, var in sorted(variants.items()):
        if method == 'exact':
            continue
        b, box = _load(folder, var)
        if not np.array_equal(box, bbox):
            raise ValueError('different raw frames')
        good, bad = match(a,b,settings)
        collect(method, *_paired(a,b,good))
        collect(method, {k: sample[k] for k in TOPOLOGY}, {k: int(var[k]) for k in TOPOLOGY})
        for group, rows in [('matches', good), ('unmatched', bad)]:
            for r in rows:
                i, j = r.get('branch_id'), r.get('variant_branch_id')
                if i is not None:
                    r['eligible'] = int(_eligible(a[i]))
                    if r['eligible']:
                        records['retention'].append(dict(meta, method=method, branch_id=i,
                            accepted=int(group=='matches'), common=r.get('common_eligible',0),
                            raw_length=r['raw_length'], **_metrics(values[i])))
                if j is not None:
                    r['variant_eligible'] = int(_eligible(b[j]))
                records[group].append(dict(meta, method=method, **r))
    return records


def _table(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields) if fields is not None else (list(rows[0]) if rows else [])
    with path.open('x',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def _rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def _digest(path):
    with path.open('rb') as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1<<20), b''):
            sha.update(block)
        return sha.hexdigest()


def _json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def _shard(job):
    folder, cache, marker, rows, signature, settings = job
    cache.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        try:
            info = json.loads(marker.read_text(encoding='utf8'))
            expected = {key+'.csv' for key in SHARD_FIELDS}
            valid = (info.get('inputs') == signature and info.get('status') == 'complete'
                     and set(info.get('outputs', {})) == expected
                     and all((cache/name).is_file() and _digest(cache/name) == sha
                             for name, sha in info['outputs'].items()))
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            valid = False
        if valid:
            return
        bad = Path(tempfile.mkdtemp(dir=cache.parent, prefix='bad_'))
        marker.replace(bad/marker.name)
        if cache.exists():
            cache.replace(bad/cache.name)
        print('matching discarded invalid checkpoint', marker, flush=True)
    temp = Path(tempfile.mkdtemp(dir=cache.parent, prefix=cache.name+'_'))
    result = {key: [] for key in SHARD_FIELDS}
    for var in rows:
        for k,v in _sample(folder, var, settings).items():
            result[k].extend(v)
    for key, values in result.items():
        _table(temp/(key+'.csv'), values, SHARD_FIELDS[key])
    if cache.exists():
        cache.rename(temp.parent/(temp.name+'_incomplete'))
    temp.rename(cache)
    checkpoint = dict(status='complete', inputs=signature, seed=None, deterministic=True,
                      outputs={p.name: _digest(p) for p in cache.glob('*.csv')})
    stage = temp.with_suffix('.json')
    _json(stage, checkpoint)
    stage.replace(marker)


def _summary(tables):
    groups = defaultdict(list)
    for key in ('matches','unmatched'):
        for r in _rows(tables/(key+'.csv')):
            if r['branch_id']:
                groups[r['method']].append(r)
    summary = []
    for method,rows in sorted(groups.items()):
        for layer in ('all','eligible'):
            support = [r for r in rows if layer=='all' or r['eligible']=='1']
            for cut in sorted(CUTS):
                key = f'at_{int(cut*10)}'
                n = len(support)
                ok = sum(bool(r[key]) for r in support)
                summary.append(dict(method=method, layer=layer, cutoff=cut, total=n,
                                    accepted=ok, rejected=n-ok, coverage=ok/n if n else None,
                                    common=sum(r['common_eligible']=='1' for r in support) if cut==1.5 else None,
                                    changed_vs_primary=sum(r[key]!=r['at_15'] for r in support),
                                    pages=len({r['page_id'] for r in support}),
                                    labels=len({r['label'] for r in support}),
                                    sizes=len({r['size_bin'] for r in support})))
    _table(tables/'match_coverage.csv', summary)
    retained = defaultdict(list)
    for row in _rows(tables/'retention.csv'):
        for layer in ('before','accepted','common','rejected'):
            if layer=='before' or (layer=='rejected' and row['accepted']=='0') or row.get(layer)=='1':
                retained[row['method'],layer].append(row)
    distribution = []
    for (method,layer),rows in sorted(retained.items()):
        for k in ('abs_curvature','raw_length','width'):
            vals = [_num(r[k]) for r in rows if r[k]]
            if vals:
                a,b,c = np.quantile(vals,[.25,.5,.75])
                distribution.append(dict(method=method, layer=layer, metric=k,
                                         n=len(vals), q25=a, median=b, q75=c))
    _table(tables/'retention_summary.csv', distribution)
    samples = list(_rows(tables/'measurements.csv'))
    changes = defaultdict(list)
    for r in _rows(tables/'paired_changes.csv'):
        changes[r['feature']].append(r)
    outputs = [[],[],[]]
    for key, pairs in sorted(changes.items()):
        base = [dict(r, value=r[key]) for r in samples]
        for i, data in enumerate(q_tables(base, pairs, axial=key=='axis')):
            outputs[i].extend(dict(feature=key, **v) for v in data)
    for name,rows in zip(('reliability','cross_page_pairs','perturbation_pairs'),outputs):
        _table(tables/(name+'.csv'), rows, None if rows else ['feature','method','distance','weight'])
    return summary, outputs[0]


def _recompute(folder, tables, variants, checks):
    # Repeat the assignment and compare independently recomputed symmetric
    # distances using explicit point-wise minima on a training subsample.
    ids = sorted(sid for sid, rows in variants.items() if any(t in rows for t in THRESHOLDS))
    rng = np.random.default_rng(np.random.SeedSequence([59,14,93]))
    rng.shuffle(ids)
    chosen, used = [], set()
    for field in ('page_id','character_type','size_bin','sample_id'):
        for sid in ids:
            k = variants[sid]['exact'][field]
            if len(chosen)<16 and sid not in chosen and (field,k) not in used:
                used.add((field,k))
                chosen.append(sid)
                if field=='page_id' and len(chosen)>=8:
                    break
    archive = defaultdict(dict)
    for r in _rows(tables/'matches.csv'):
        if r['sample_id'] in chosen:
            archive[r['sample_id'],r['method']][int(r['branch_id'])] = r
    out = []
    for sid in chosen:
        a, _ = _load(folder,variants[sid]['exact'])
        for method in THRESHOLDS:
            if method not in variants[sid]:
                continue
            b, _ = _load(folder,variants[sid][method])
            result = archive[sid,method]
            accepted, _ = match(a,b)
            replay = {r['branch_id']: r['variant_branch_id'] for r in accepted}
            if replay != {i: int(r['variant_branch_id']) for i,r in result.items()}:
                raise ValueError('assignment mismatch')
            err = 0.
            for i,j in replay.items():
                x,y = _path(a[i]),_path(b[j])
                d = np.linalg.norm(x[:,None]-y[None,:],axis=2)
                dist = (np.min(d,axis=1).mean()+np.min(d,axis=0).mean())/(2*a[i]['median_width'])
                err = max(err,abs(dist-float(result[i]['d'])))
            if err > 1e-9:
                raise ValueError('distance mismatch')
            out.append(dict(sample_id=sid, method=method, assignments=len(replay),
                            max_abs_error=err, passed=1))
    _table(checks/'match_recompute.csv', out, ['sample_id','method','assignments','max_abs_error','passed'])

def _overlay_image(folder, row, bid, colour):
    from PIL import Image, ImageDraw
    from .reliability import load_branches
    path = folder/row['array_path']
    with np.load(path, allow_pickle=False) as z:
        mask = z['mask'].astype(bool)
        skeleton = z['skeleton'].astype(bool)
        branch = load_branches(z)[int(bid)] if bid!='' else None
    image = np.full(mask.shape+(3,),255,np.uint8)
    image[mask] = [183,193,202]
    image[skeleton] = [73,82,89]
    im = Image.fromarray(image)
    scale = 90/max(mask.shape)
    w,h = round(scale*im.width),round(scale*im.height)
    im = im.resize((max(1,w),max(1,h)),Image.Resampling.NEAREST)
    if branch:
        draw = ImageDraw.Draw(im)
        pts = (branch['xy']+.5)*[w/mask.shape[1],h/mask.shape[0]]
        draw.line([tuple(v) for v in pts],fill=colour,width=3)
        for x,y in pts[[0,-1]]:
            draw.ellipse((x-2,y-2,x+2,y+2),fill=colour)
    return im,_digest(path)


def _figures(folder, tables, variants, figures, stats):
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    figures.mkdir(exist_ok=True,parents=True)
    for accepted,source,name,n in [(True,'matches','match_examples',50),
                                    (False,'unmatched','match_failures',20)]:
        path = tables/(source+'.csv')
        pool = defaultdict(list)
        for r in _rows(path):
            if r['method'] in THRESHOLDS and r['branch_id']:
                pool[r['method']].append(r)
        selected = []
        for t,method in enumerate(THRESHOLDS):
            rng = np.random.default_rng(np.random.SeedSequence([59,14,91+int(accepted),t]))
            group = pool[method]
            order = rng.permutation(len(group))[:n]
            selected.extend(group[i] for i in order)
        columns = min(10,max(1,len(selected)))
        height = (len(selected)+columns-1)//columns
        canvas = Image.new('RGB',(max(590,columns*192),max(height,1)*114+24),'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((6,4), 'Exact (blue) | threshold (red)   equal scale within each pair    '
                  + ('ACCEPTED' if accepted else 'REJECTED (nearest if dummy)'),
                  fill='black')
        if not selected:
            draw.text((8,42),'No applicable pairs',fill='black')
        members = []
        for k,r in enumerate(selected):
            key = ('A' if accepted else 'R')+str(k+1)
            sid,method = r['sample_id'], r['method']
            x,y = (k%columns)*192,(k//columns)*114+24
            draw.rectangle((x,y,x+191,y+113),outline='#c0cbd8')
            draw.text((x+5,y+2),f"{key}   T{method[-3:]}  #{r['branch_id']} / #{r['variant_branch_id']}",
                      fill='black')
            sources = {}
            for pos,m,bid,colour in ((48,'exact',r['branch_id'],'#0059e6'),
                                     (144,method,r['variant_branch_id'],'#d02614')):
                img,sha = _overlay_image(folder,variants[sid][m],bid,colour)
                sources[variants[sid][m]['array_path']] = sha
                canvas.paste(img,(x+pos-img.width//2,y+66-img.height//2))
            members.append(dict(key=key, **r, sources=sources))
        canvas.save(figures/(name+'.png'))
        _json(figures/(name+'.json'), dict(seed=59, members=members, weights='uniform branches',
            parameters=dict(n_per_method=n, methods=THRESHOLDS, cutoff=1.5),
            selection='original rows with a branch ID', table='tables/'+path.name, sha256=_digest(path)))
    fig,ax = plt.subplots(figsize=(10,4.8))
    methods = (*THRESHOLDS,'erode_3x3','dilate_3x3','scale_1.0','scale_2.5','scale_relative_width')
    keys = LOCAL+TOPOLOGY
    for idx,m in enumerate(methods):
        pts = {r['feature']:r['q'] for r in stats if r['method']==m and r['q'] is not None}
        ax.scatter([keys.index(k)+(idx-3)*.08 for k in pts],list(pts.values()),label=m,s=28)
    ax.set_xticks(range(len(keys)),keys,rotation=20)
    ax.set_ylabel('Q (unitless)')
    ax.set_title('Matched disturbance / cross-page distance   |   Missing or zero denominator omitted')
    ax.axhline(.5,color='#566570',ls='--',lw=.9)
    ax.set_yscale('symlog',linthresh=1)
    ax.set_ylim(bottom=-.05)
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1.),frameon=False)
    fig.tight_layout()
    fig.savefig(figures/'perturbation_effects.png',dpi=135)
    plt.close(fig)
    _json(figures/'perturbation_effects.json',dict(
        sources={'tables/'+s+'.csv':_digest(tables/(s+'.csv'))
                 for s in ('reliability','cross_page_pairs','perturbation_pairs','measurements')},
        parameters=dict(methods=methods,features=keys,symlog_linthresh=1),
        selection='finite Q only; exact page centers and compatible perturbation pairs',
        weights='equal labels, equal shared size strata within label, equal pairs within stratum'))


def finish(root, decisions, pilot=False):
    """Persist native classifications keyed by figure cell after viewing the PNGs.

    accepted: correct / wrong / uncertain; rejected: justified / missed / uncertain.
    A rejection concerns a possible correspondence; numerical gate validity
    is audited independently. No visual review can override a numerical gate.
    """
    root = Path(root)
    folder = root/('tmp/a_reliability/pilot' if pilot else 'a_reliability')
    checks = folder/'checks' if pilot else root/'checks/a_reliability'
    coverage = {r['method']:r for r in _rows(folder/'tables/match_coverage.csv')
                if r['layer']=='eligible' and float(r['cutoff'])==1.5}
    records = []
    for figure in ('match_examples','match_failures'):
        path = folder/'figures'/(figure+'.json')
        for r in json.loads(path.read_text(encoding='utf8'))['members']:
            key = r['key']
            verdict,note = decisions[key]
            accepted = key.startswith('A')
            legal = ('correct','wrong','uncertain') if accepted else ('justified','missed','uncertain')
            if verdict not in legal:
                raise ValueError(key)
            records.append(dict(figure=figure+'.png', reviewer='Codex native vision', key=key,
                sample_id=r['sample_id'], method=r['method'], branch_id=r['branch_id'],
                variant_branch_id=r['variant_branch_id'], accepted=int(accepted), reason=r['reason'],
                verdict=verdict, note=note, disposition='retain algorithm output'))
    if {r['key'] for r in records} != set(decisions):
        raise ValueError('inconsistent review cells')
    gate = {}
    for m in THRESHOLDS:
        counts = Counter(r['verdict'] for r in records if r['method']==m and r['accepted'])
        rejected = Counter(r['verdict'] for r in records if r['method']==m and not r['accepted'])
        n = counts.total()
        share = counts['correct']/n if n else None
        c = coverage.get(m)
        prop = float(c['coverage']) if c and c['coverage'] else None
        common = int(c['common'])/int(c['total']) if c and int(c['total']) else None
        passed = n>=30 and share>=.95 and prop is not None and prop>=.70
        gate[m] = dict(accepted=dict(counts), rejected=dict(rejected), n=n, correct_fraction=share,
                       eligible_coverage=prop, common_coverage=common, passed=passed)
    _table(folder/'tables/match_review.csv',records)
    _table(checks/'match_visual_review.csv',records)
    _json(folder/'match_gate.json',dict(methods=gate, passed=all(g['passed'] for g in gate.values())))
    return gate


def run(root, pilot=False):
    """Produce one resumable assignment shard per eligible training page."""
    from concurrent.futures import ProcessPoolExecutor
    from .io import PAGES, truth
    root = Path(root)
    if (root/'a_reliability/done.json').exists():
        raise ValueError('sealed')
    phase = 'pilot' if pilot else 'run'
    folder = root/('tmp/a_reliability/pilot' if pilot else 'a_reliability')
    checks = folder/'checks' if pilot else root/'checks/a_reliability'
    work = root/'tmp/matching'/phase
    checkpoints = root/'checkpoints/matching'/phase
    checkpoints.mkdir(parents=True,exist_ok=True)
    train = {r['sample_id']:r['page_id'] for r in _rows(root/'inputs/train_ids.csv')}
    variants = defaultdict(dict)
    groups = defaultdict(list)
    path = folder/'tables/variants.csv'
    for r in _rows(path):
        sid,pid,method = r['sample_id'],r['page_id'],r['method']
        if pid not in PAGES or train.get(sid)!=pid:
            raise ValueError('training boundary')
        if truth(r['valid']):
            if method in variants[sid]:
                raise ValueError('duplicate variant')
            variants[sid][method] = r
    if not pilot and set(train)!=set(variants):
        raise ValueError('missing training IDs')
    for sid,rows in sorted(variants.items()):
        if any(m in rows for m in THRESHOLDS) and 'threshold_155' not in rows:
            raise ValueError('missing 155 control')
        groups[rows['exact']['page_id']].append(rows)
    signature = {p.name:_digest(p) for p in (path, Path(__file__), Path(__file__).with_name('reliability.py'),
                                                 root/'config.json',root/'inputs/train_ids.csv')}
    config = json.loads((root/'config.json').read_text(encoding='utf8'))['match']
    settings = dict(cuts=[config['max_cost']*x for x in config['sensitivity']] + [config['max_cost']],
                    max_cost=config['max_cost'], max_d=config['d'], max_e=config['e'],
                    ratio_min=config['ratio'][0], ratio_max=config['ratio'][1],
                    margin=config['margin'])
    settings = json.loads(json.dumps(settings), object_hook=lambda d: SimpleNamespace(**d))
    jobs = []
    for pid,rows in sorted(groups.items()):
        digest = hashlib.sha256()
        for item in rows:
            for r in item.values():
                path = folder/r['array_path']
                if (not path.resolve().is_relative_to((folder/'arrays').resolve())
                        or _digest(path) != r['sha256']):
                    raise ValueError('untrusted array')
                digest.update(r['sha256'].encode())
        jobs.append((folder,work/pid,checkpoints/(pid+'.json'),rows,
                     dict(signature,arrays=digest.hexdigest()),settings))
    with ProcessPoolExecutor(max_workers=min(5,len(jobs))) as pool:
        for job,_ in zip(jobs,pool.map(_shard,jobs)):
            print('matching',job[1].name,'completed',flush=True)
    # Stage final files separately. A partial publication is preserved before retry.
    temp = Path(tempfile.mkdtemp(dir=work,prefix='aggregate_'))
    tables = temp/'tables'
    tables.mkdir()
    for path in jobs[0][1].glob('*.csv'):
        with (tables/path.name).open('xb') as out:
            for idx,job in enumerate(jobs):
                with (job[1]/path.name).open('rb') as src:
                    if idx:
                        src.readline()
                    shutil.copyfileobj(src,out)
    summary,stats = _summary(tables)
    _recompute(folder,tables,variants,temp/'checks')
    _figures(folder,tables,variants,temp/'figures',stats)
    for section,target in (('figures',folder/'figures'),('tables',folder/'tables'),('checks',checks)):
        target.mkdir(exist_ok=True,parents=True)
        for src in (temp/section).iterdir():
            dst = target/src.name
            if dst.exists():
                dst.rename(temp/('prior_'+src.name))
            src.replace(dst)
    print([r for r in summary if r['layer']=='eligible' and r['cutoff']==1.5])
