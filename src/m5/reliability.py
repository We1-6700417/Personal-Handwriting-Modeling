"""M5-A: replay frozen training masks, trace all graph edges and audit variants.

The packed archives use image pixel centres for xy and y-up coordinates for
points. Read with load_branches(npz, scale). No identification of pen order.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from ..mathreview import decode
from ..profile_curves import prepare_branch, resample_polyline, valid_runs
from ..profile_qc import perturb_mask, threshold_mask
from ..profile_topology import build_topology, build_pixel_graph

SCALES = ('1.5', '1.0', '2.5', 'relative_width')
PAGES = frozenset(f'MESO_{i:03}' for i in range(1, 23) if i not in (7, 11, 14, 16, 19))
BASE = Path('outputs/meso_profile_v1/20261231_011500')
FROZEN = Path('data/meso_v2h')
FIELDS = dict(s=0, points=slice(1, 3), speed=3, tangent=slice(4, 6), normal=slice(6, 8),
              kappa=8, valid=9, width=10, width_valid=11, raw_s=12)
SEGMENTS = ('sample_id page_id label character_type size_bin method array_path branch_id scale '
            'segment_id start stop closed length step sigma eligible direction_eligible reason '
            'points_key source_row raw_length median_width').split()


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def _hash(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def _rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def _table(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fields or list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def _save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def _runs(b, key):
    """Half-open intervals. Never connect through an invalid point or a junction."""
    result = []
    for i, idx in enumerate(valid_runs(b['valid'], b['closed'])):
        cycle = bool(b['closed'] and len(idx) == len(b['s']))
        length = float(b['step'] * (len(idx) - 1 + int(cycle)))
        ok = len(idx) >= 16 and length >= 15
        result.append(dict(segment_id=f'{key}:{i}', indices=idx, length=length,
                           eligible=ok, closed=cycle, direction_eligible=len(idx) > 1))
    return result


def load_branches(npz, scale='1.5'):
    """Unpack one scale from a path or a pickle-disabled NpzFile."""
    if isinstance(npz, (Path, str)):
        with np.load(npz, allow_pickle=False) as z:
            return load_branches(z, scale)
    scale = str(scale)
    idx = SCALES.index(scale)
    xy, edges = npz['xy'], npz['edges']
    name = 'curves_' + scale
    data, offsets = npz[name], npz['offsets'][idx]
    key = f"{npz['sample_id'].item()}:{npz['method'].item()}"
    out = {}
    for row, span in zip(edges, offsets, strict=True):
        bid, lo, hi, closed, length, width, self_loop, restored = row
        a, b, spacing, sigma = span
        bid = int(bid)
        branch = dict(xy=xy[int(lo):int(hi)], closed=bool(closed), raw_length=length,
                      median_width=width, self_loop=bool(self_loop), restored_cycle=bool(restored), runs=[])
        if b > a:
            section = data[int(a):int(b)]
            branch.update({k: section[:, j] for k, j in FIELDS.items()})
            for k in ('valid', 'width_valid'):
                branch[k] = branch[k].astype(bool)
            branch.update(step=float(spacing), sigma_samples=float(sigma))
            branch['runs'] = _runs(branch, f'{key}:{bid}:{scale}')
        out[bid] = branch
    return out


def _source_arc(curve):
    """Transport pre-smoothing arc labels through the second resampling."""
    closed = curve['closed']
    pos, raw_s = resample_polyline(curve['source_points'] * [1, -1], 1., closed)
    smooth = gaussian_filter1d(pos, curve['sigma_samples'], axis=0,
                               mode='wrap' if closed else 'nearest')
    if closed:
        smooth = np.vstack([smooth, smooth[0]])
        raw_s = np.r_[raw_s, curve['raw_length']]
    smooth_s = np.r_[0., np.linalg.norm(np.diff(smooth, axis=0), axis=1).cumsum()]
    return np.interp(curve['s'], smooth_s, raw_s)


def _curve(path, w, sigma):
    c = prepare_branch(path, sigma=sigma)
    if c is None:
        return None
    x, y = np.rint(c['points'] * [1, -1]).astype(int).T
    _check(np.all((x >= 0) & (x < w.shape[1]) & (y >= 0) & (y < w.shape[0])), 'bounds')
    width = w[y, x]
    c.update(width=width, width_valid=width > 0, raw_s=_source_arc(c))
    c['valid'] &= np.isfinite(c['kappa'])
    return c


def _restore_cycle(raw, graph, count):
    """EXP05 stores a pure cycle as one virtual node containing *all* pixels.
    Keep its first directed edge, and follow degree-two pixels to the anchor.
    """
    a, b = map(tuple, raw[:, ::-1])
    path = [a, b]
    while path[-1] != a:
        choices = graph[path[-1]] - {path[-2]}
        _check(len(choices) == 1 and len(path) <= count, 'ambiguous pure cycle')
        path.append(next(iter(choices)))
    _check(len(path) == count + 1 and len(set(path)) == count, 'partial pure cycle')
    return np.asarray(path)[:, ::-1]


def replay(mask, sample_id, method, bbox):
    """Return packed arrays, segment table, topology counts and QC flags."""
    graph = build_topology(mask)
    skeleton = graph['skeleton']
    _check(not (skeleton & ~mask).any(), sample_id)
    junction = np.zeros_like(mask)
    covered = np.zeros_like(mask)
    nodes = {}
    for node in graph['nodes']:
        pixels = set(map(tuple, node['pixels_yx']))
        nodes[node['node_id']] = pixels
        yi = tuple(np.asarray(node['pixels_yx']).T)
        covered[yi] = True
        if node['junction_pixel_count']:
            junction[yi] = True
    w = 2 * graph['distance']
    outputs = dict(mask=mask, skeleton=skeleton, junction_mask=junction, bbox=np.asarray(bbox),
                   sample_id=np.asarray(sample_id), method=np.asarray(method))
    edges, paths, rows = [], [], []
    curves = defaultdict(list)
    starts = Counter()
    offsets = np.zeros((len(SCALES), len(graph['edges']), 4))
    pixels = build_pixel_graph(skeleton) if graph['cycle_virtual_nodes'] else None
    for e in graph['edges']:
        bid, path = e['edge_id'], e['path_xy']
        _check(tuple(path[0, ::-1]) in nodes[e['source']] and
               tuple(path[-1, ::-1]) in nodes[e['target']], f'endpoints {sample_id}')
        restored = graph['nodes'][e['source']]['virtual']
        if restored:
            path = _restore_cycle(path, pixels, len(nodes[e['source']]))
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        closed = np.array_equal(path[0], path[-1])
        iy = tuple(path[:, ::-1].T)
        covered[iy] = True
        median_width = float(np.median(w[iy]))
        start = int(edges[-1][2]) if edges else 0
        paths.append(path)
        edges.append([bid, start, start + len(path), closed, length, median_width,
                      e['source'] == e['target'], restored])
        relative = None
        for j, scale in enumerate(SCALES):
            sigma = relative if scale == 'relative_width' else float(scale)
            info = dict(branch_id=bid, scale=scale, raw_length=length, sigma=sigma,
                        median_width=median_width, points_key='curves_' + scale,
                        source_row=starts[scale])
            reason = 'no_primary_width' if sigma is None else 'short_or_invalid'
            c = None
            if sigma is not None and length >= 12 - 1e-9:
                try:
                    c = _curve(path, w, sigma)
                except ValueError as exc:
                    if 'zero or non-finite arc length' not in str(exc):
                        raise
                    reason = 'collapsed_smoothing'
            runs = []
            if c is not None:
                block = np.column_stack([c[k] for k in FIELDS])
                curves[scale].append(block)
                offsets[j, bid] = (starts[scale], starts[scale] + len(block), c['step'], sigma)
                starts[scale] += len(block)
                runs = _runs(c, f'{sample_id}:{method}:{bid}:{scale}')
                reason = 'no_valid_arc'
                if j == 0 and any(s['length'] > 0 for s in runs) and c['width_valid'].any():
                    relative = 1.5 * np.median(c['width'][c['width_valid']])
            if not runs:
                rows.append(dict(info, eligible=0, direction_eligible=0, closed=int(closed),
                                 start='', stop='', length=0., step=0., reason=reason,
                                 segment_id=f'{sample_id}:{method}:{bid}:{scale}:none'))
            for r in runs:
                rows.append(dict(info, segment_id=r['segment_id'], start=int(r['indices'][0]),
                                 stop=int(r['indices'][-1])+1, length=r['length'], step=c['step'],
                                 closed=int(r['closed']), eligible=int(r['eligible']),
                                 direction_eligible=int(r['direction_eligible']),
                                 reason='' if r['eligible'] else 'short_valid_run'))
    _check(np.array_equal(covered, skeleton), f'uncovered skeleton {sample_id}')
    outputs.update(offsets=offsets, edges=np.asarray(edges, float).reshape(-1, 8),
                   xy=np.vstack(paths).astype(np.int32) if paths else np.empty((0, 2), np.int32))
    for scale in SCALES:
        outputs['curves_' + scale] = np.vstack(curves[scale]) if curves[scale] else np.empty((0, 13))
    counts = dict(components=graph['foreground_components'], holes=graph['holes'], euler=graph['euler'],
                  endpoints=sum(n['degree'] == 1 for n in graph['nodes']), branches=len(edges),
                  junction_pixels=graph['junction_pixels'], junction_nodes=graph['junction_nodes'],
                  skeleton_pixels=int(skeleton.sum()), loops=sum(int(e[3]) for e in edges),
                  open_self_loops=sum(int(e[6] and not e[3]) for e in edges),
                  restored_cycles=graph['cycle_virtual_nodes'], cycle_rank=graph['raw_cycle_rank'], isolated=graph['isolated_nodes'])
    return outputs, rows, counts


def select(rows, limit=40, seed=59):
    """Cycle through shuffled page × global tight-diagonal terciles per type."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r['character_type']][r['page_id'], r['size_bin']].append(r['sample_id'])
    chosen = []
    for i, kind in enumerate(sorted(groups)):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 14, i]))
        d = groups[kind]
        keys = sorted(d)
        rng.shuffle(keys)
        for k in keys:
            d[k].sort()
            rng.shuffle(d[k])
        for _ in range(limit):
            if not keys:
                break
            k = keys.pop(0)
            chosen.append(d[k].pop())
            if d[k]:
                keys.append(k)
    return chosen


def _page_source(pid):
    _check(pid in PAGES, f'not a training page {pid}')
    f = FROZEN / f'{pid}.json'
    _check(_hash(f) == _json(FROZEN / 'checkpoint.json')['files'][f.name], pid)
    doc = _json(f)
    p = doc['page']
    _check(p['page_id'] == pid and p['split'] == 'train', pid)
    _check(_hash(Path(p['image_path'])) == p['sha256'], f'source image {pid}')
    with Image.open(p['image_path']) as im:
        gray = np.asarray(im.convert('L'))
    return gray, {s['sample_id']: s for s in doc['samples']}, p['sha256']


def _identity(row, sample, gray):
    sid = row['sample_id']
    _check(sample['annotation_status'] == 'verified' and sample['split'] == row['split'] == 'train'
           and sample['character_label'] == row['label'] and sample['page_id'] == row['page_id']
           and sample['character_type'] == row['character_type'] and sample['sample_id'] == sid
           and sample['bounding_box'] == json.loads(row['bounding_box']), sid)
    x, y, x1, y1 = sample['bounding_box']
    mask = decode(sample)
    crop = gray[y:y1, x:x1]
    _check(crop.shape == mask.shape and mask.any(), sid)
    for d in ('exp03_fourier', 'baseline'):
        with np.load(BASE / d / 'arrays' / f'{sid}.npz', allow_pickle=False) as a:
            _check(np.array_equal(a['mask'], mask), f'{d} {sid}')
    return mask, crop


def _assert_source(sid, arrays, branches, metrics, audit):
    """All graph paths against EXP05; independent EXP06/09 arc audit subset."""
    main = load_branches(arrays)
    _check(set(main) == set(branches), sid)
    top = next(iter(branches.values()))['array_path'] if branches else f'exp05_topology/arrays/{sid}.npz'
    with np.load(BASE / top, allow_pickle=False) as old:
        for k in ('skeleton', 'junction_mask'):
            _check(np.array_equal(arrays[k], old[k]), f'{sid} {k}')
        for bid, b in main.items():
            original = b['xy'][:2] if b['restored_cycle'] else b['xy']
            _check(np.array_equal(original, old[branches[bid]['points_key']]), f'{sid} {bid}')
            ok = not b['restored_cycle'] and any(r['length'] > 0 for r in b['runs'])
            _check(ok == (metrics[bid] == 'ok'), f'M4 branch status {sid} {bid}')
    if not audit:
        return
    checked, width_count, err = 0, 0, 0.
    for scale in SCALES:
        for bid, b in load_branches(arrays, scale).items():
            if 'points' not in b or b['restored_cycle']:
                continue
            prefix = f'branch{bid}' + ('' if scale == '1.5' else f'_sigma{scale}')
            src = branches[bid]
            with np.load(BASE / src['curvature_array_path'], allow_pickle=False) as z:
                for k in ('s', 'points', 'speed', 'tangent', 'normal', 'kappa', 'valid', 'width'):
                    ref = z[f'{prefix}_{k}']
                    np.testing.assert_allclose(b[k], ref, rtol=1e-9, atol=1e-9)
                    if k != 'valid':
                        err = max(err, np.nanmax(np.abs(b[k] - ref)))
                np.testing.assert_array_equal(z[prefix + '_source_points'],
                                              b['xy'][:-1] if b['closed'] else b['xy'])
            checked += 1
            if scale == '1.5' and src['width_available'] == '1':
                with np.load(BASE / src['width_array_path'], allow_pickle=False) as z:
                    np.testing.assert_allclose(b['width'], z[src['width_key']], rtol=1e-9, atol=1e-9)
                    np.testing.assert_array_equal(np.rint(b['points'] * [1, -1]),
                                                  z[src['width_coordinates_key']])
                    _check(not (z[src['width_valid_key']] & ~b['width_valid']).any(), sid)
                width_count += 1
    return dict(sample_id=sid, method='replay_vs_frozen_EXP05_06_09',
                paths=len(main), scales=checked, widths=width_count, max_abs_error=err,
                status='pass')


def _variants(records, exact, crop):
    """EXP01 validity gate comes first. Never expand the box for segmentation.

    The 155 crop is the identity control.  A 145 or 165 crop is admitted only
    when 155 is EXP01-valid and reproduces the exact mask pixel for pixel.
    """
    control = records.get('threshold_155')
    control_valid = bool(control and control.get('valid') == 'True')
    canonical = np.array_equal(threshold_mask(crop, 155), exact) if control_valid else None
    for method, src in records.items():
        _check(src['valid'] in ('True', 'False'), 'valid')
        if src['valid'] != 'True':
            yield method, None, src['exclusion_reason'], canonical
            continue
        if method == 'exact':
            mask = exact
        elif method in ('erode_3x3', 'dilate_3x3'):
            mask = perturb_mask(exact, method.split('_')[0])
        else:
            _check(method in ('threshold_145', 'threshold_155', 'threshold_165'),
                   f'unknown threshold method {method}')
            mask = threshold_mask(crop, int(method.split('_')[1]))
            _check(not (mask[[0, -1], :].any() or mask[:, [0, -1]].any()), 'edge contact')
        _check(mask.any() and mask.sum() == int(src['area']) and
               (mask & ~exact).sum() == int(src['added_pixels']) and
               (~mask & exact).sum() == int(src['removed_pixels']), src['sample_id'] + method)
        if method.startswith('threshold_'):
            if canonical is None:
                yield method, None, 'threshold_155_unavailable', canonical
            elif not canonical:
                yield method, None, 'threshold_155_mismatch', canonical
            else:
                yield method, mask, '', canonical
        else:
            yield method, mask, '', canonical


def _page(root, dest, pid, items, identity, pilot):
    """Publish a page only after its entire set of outputs has been hashed."""
    key = ('pilot_' if pilot else 'full_') + pid
    tmp = root / 'tmp/a_reliability'
    tmp.mkdir(parents=True, exist_ok=True)
    marker = root / 'checkpoints/a_reliability' / (key + '.json')
    target = dest / 'arrays' / pid
    if marker.exists():
        saved = _json(marker)
        _check(identity == saved['input'] and saved['status'] == 'complete', f'stale {key}')
        if all((target / k).is_file() and _hash(target / k) == h
               for k, h in saved['files'].items()):
            return f'{key} verified'
        marker.rename(Path(mkdtemp(dir=tmp, prefix=key + '_bad_')) / marker.name)
    if target.exists():
        target.rename(Path(mkdtemp(dir=tmp, prefix=key + '_partial_')) / pid)
    stage = Path(mkdtemp(dir=tmp, prefix=key + '_'))
    gray, samples, image_hash = _page_source(pid)
    variants, qc, segments, audit = [], [], [], []
    for row, records, branches, metrics, selected in items:
        sid = row['sample_id']
        mask, crop = _identity(row, samples[sid], gray)
        summary = {k: row[k] for k in ('sample_id', 'page_id', 'label', 'character_type', 'size_bin')}
        bbox = samples[sid]['bounding_box']
        for method, variant, reason, identity_155 in _variants(records, mask, crop):
            rec = dict(summary, method=method, valid=int(variant is not None), exclusion_reason=reason,
                       exp01_valid=int(records[method]['valid'] == 'True'), canonical_155=identity_155)
            variants.append(rec)
            if variant is None:
                continue
            path = stage / sid / (method + '.npz')
            path.parent.mkdir(exist_ok=True)
            info = dict(summary, method=method, array_path=f'arrays/{pid}/{sid}/{method}.npz')
            arrays, rows, counts = replay(variant, sid, method, bbox)
            if method == 'exact':
                check = _assert_source(sid, arrays, branches, metrics, selected)
                if check:
                    audit.append(check)
                qc.append(dict(summary, **counts, image_sha256=image_hash, bounding_box=row['bounding_box'],
                               area=int(mask.sum()), mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                               mask_baseline_identical=1, mask_exp03_identical=1,
                               untraced_pixels=0, replay_audit=int(selected),
                               exp05_paths_equal=1 if selected else None,
                               exp06_status_equal=1 if selected else None,
                               border_pixels=int(mask.sum() - mask[1:-1, 1:-1].sum()),
                               canonical_155=identity_155))
            segments.extend({**info, **r} for r in rows)
            np.savez_compressed(path, **arrays)
            rec.update(info, **counts, area=int(variant.sum()), sha256=_hash(path))
    for name, rows in [('mask_qc', qc), ('variants', variants), ('segments', segments),
                       ('recompute', audit)]:
        if rows or name == 'segments':
            _table(stage / (name + '.csv'), rows, SEGMENTS if name == 'segments' else None)
    files = {p.relative_to(stage).as_posix(): _hash(p) for p in stage.rglob('*') if p.is_file()}
    target.parent.mkdir(parents=True, exist_ok=True)
    target_tmp = stage / 'manifest.tmp'
    _save(target_tmp, dict(input=identity, status='complete', seed=[59, 14, int(pid[-3:])],
                           deterministic=True, files=files, page_id=pid, samples=len(qc)))
    marker.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(target)
    (target / target_tmp.name).rename(marker)
    return f'{key}: {len(qc)} masks, {len(segments)} segment rows'


def _inputs():
    _check(_hash(BASE / 'inputs/train_ids.csv') ==
           '6d14a83450e2aedf0f8a90b2b49147b133065cef43d152722c8663dd4964b613', 'whitelist')
    _check(_hash(FROZEN / 'checkpoint.json') ==
           '76af032846b888a71c86fa332123319d87a039cf418b37e9698f3637c1625484', 'ledger')
    train = {r['sample_id']: r for r in _rows(BASE / 'inputs/train_ids.csv')}
    _check(len(train) == 5561 and {r['page_id'] for r in train.values()} == PAGES and
           all(r['split'] == 'train' for r in train.values()), 'whitelist')
    records, branches, metrics = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for s in _rows(BASE / 'exp01_qc/tables/sensitivity.csv'):
        sid, method = s['sample_id'], s['method']
        _check(sid in train and method not in records[sid], sid)
        records[sid][method] = s
    for t in ('threshold_145', 'threshold_155', 'threshold_165'):
        _check(sum(d.get(t, {}).get('valid') == 'True' for d in records.values()) == 730, t)
    dims = {}
    for row in _rows(BASE / 'exp01_qc/tables/samples.csv'):
        dims[row['sample_id']] = float(row['box_diagonal_px'])
    _check(set(dims) == set(train) == set(records), 'EXP01 IDs')
    cuts = np.quantile(list(dims.values()), [1/3, 2/3])
    for sid, r in train.items():
        r['size_bin'] = int(np.searchsorted(cuts, dims[sid]))
    for r in _rows(BASE / 'exp14_profile/tables/branch_index.csv'):
        sid, bid = r['sample_id'], int(r['branch_id'])
        _check(sid in train and bid not in branches[sid], sid)
        branches[sid][bid] = r
    for r in _rows(BASE / 'exp05_topology/tables/branches.csv'):
        b = branches[r['sample_id']][int(r['branch_id'])]
        _check(all(r[k] == b[k] for k in ('array_path', 'points_key', 'closed', 'length_px')),
               r['sample_id'])
    for r in _rows(BASE / 'exp06_curvature/tables/branch_metrics.csv'):
        if r['sigma'] == '1.5' and r['scale_kind'] == 'fixed':
            metrics[r['sample_id']][int(r['branch_id'])] = r['status']
    _check(sum(len(d) for d in metrics.values()) == 57559, 'primary metrics')
    _check(sum(v == 'ok' for d in metrics.values() for v in d.values()) == 24351, 'primary usable')
    return train, records, branches, metrics, cuts


def _context(gray, bbox, margin=8):
    """Return the page crop with a constant canvas, clipping only at page edges."""
    x, y, x1, y1 = map(int, bbox)
    left, top = max(0, x-margin), max(0, y-margin)
    right, bottom = min(gray.shape[1], x1+margin), min(gray.shape[0], y1+margin)
    crop = gray[top:bottom, left:right]
    canvas = np.full((y1-y+2*margin, x1-x+2*margin), 255, np.uint8)
    oy, ox = top-y+margin, left-x+margin
    canvas[oy:oy+crop.shape[0], ox:ox+crop.shape[1]] = crop
    return Image.fromarray(canvas).convert('RGB'), left, top


def _overlay(root, dest, selections):
    """Review context is read separately. Its pixels never enter any mask."""
    figures = dest / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    tiny = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 14)
    selection = sorted(selections, key=lambda r: (r['role'], r['sample_id']))
    current = gray = None
    for i in range(0, len(selection), 20):
        items = selection[i:i+20]
        sheet = Image.new('RGB', (1460, 50 + 154 * ((len(items)+3)//4)), '#ecf1f5')
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 12), '训练页原位（蓝框）  |  精确掩膜与骨架（红）  分叉簇（蓝）  端点（绿）'
                  '     每格左右同倍率，标尺 10 px。图像坐标，非笔顺。', font=font, fill='#112e44')
        members = []
        for j, row in enumerate(items):
            pid, sid = row['page_id'], row['sample_id']
            if current != pid:
                gray, _, imgsha = _page_source(pid)
                current = pid
            file = dest / 'arrays' / pid / sid / 'exact.npz'
            with np.load(file, allow_pickle=False) as a:
                mask, skel, junction = a['mask'], a['skeleton'], a['junction_mask']
                x, y, x1, y1 = map(int, a['bbox'])
                paths = load_branches(a)
            raw, left, top = _context(gray, [x, y, x1, y1])
            overlay = np.full((raw.height, raw.width, 3), 255, np.uint8)
            view = overlay[y-top:y1-top, x-left:x1-left]
            view[mask] = [67, 67, 71]
            view[skel] = [255, 72, 61]
            view[junction] = [0, 173, 255]
            for branch in paths.values():
                if not branch['closed']:
                    for u, v in branch['xy'][[0, -1]]:
                        if not junction[v, u]:
                            view[v, u] = [0, 202, 54]
            ImageDraw.Draw(raw).rectangle((x-left-1, y-top-1, x1-left, y1-top), outline='#0067ce')
            ratio = min(169 / raw.width, 116 / raw.height)
            dims = (round(raw.width*ratio), round(raw.height*ratio))
            u, v = 6 + (j%4)*365, 45 + (j//4)*154
            draw.rectangle((u, v, u+353, v+148), fill='white')
            for panel, dx in ((raw, 0), (Image.fromarray(overlay), 176)):
                sheet.paste(panel.resize(dims, Image.Resampling.NEAREST),
                            (u+dx+88-dims[0]//2, v+27+(116-dims[1])//2))
            draw.text((u+6, v+2), f"{i+j+1:03d}   {row['label']}", font=font, fill='#16446a')
            draw.text((u+89, v+4), sid, font=tiny, fill='#16446a')
            draw.line((u+345-round(10*ratio), v+14, u+345, v+14), width=2, fill='#16446a')
            members.append(dict(row, cell=i+j+1, method='exact',
                                array=file.relative_to(dest).as_posix(),
                                sha256=_hash(file), image_sha256=imgsha, scale=ratio,
                                bbox=[x, y, x1, y1]))
        out = figures / ('mask_overlay' + (f'_{i//20+1:02}' if i else '') + '.png')
        meta = out.with_suffix('.json')
        if out.exists() and meta.exists():
            with Image.open(out) as prior:
                same = (_json(meta)['members'] == members and
                        np.array_equal(np.asarray(prior), np.asarray(sheet)))
            if same:
                continue
        for old in (out, meta):
            if old.exists():
                old.replace(Path(mkdtemp(dir=root/'tmp/a_reliability', prefix='figure_prior_'))/old.name)
        sheet.save(out)
        _save(meta, dict(members=members, weighting='one tile per sample',
                         selection='seed 59, page and size strata, 40/type plus prior exceptions',
                         coordinates='image y down', context_px=8, scale_bar_px=10))


def _combine(files, output, tmp_root):
    """Atomic concatenation with a single header, preserving CSV quoted labels."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(mkdtemp(dir=tmp_root, prefix='assemble_'))
    file = tmp / output.name
    header = None
    with file.open('xb') as dst:
        for source in files:
            if not source.exists():
                continue
            with source.open('rb') as src:
                first = src.readline()
                if header is None:
                    dst.write(first)
                    header = first
                _check(header == first, f'inconsistent header {source}')
                shutil.copyfileobj(src, dst)
    if output.exists():
        if _hash(output) == _hash(file):
            file.unlink()
            tmp.rmdir()
            return 'verified'
        output.replace(tmp / ('prior_' + output.name))
    else:
        file.rename(output)
        tmp.rmdir()
        return 'written'
    file.replace(output)
    if not any(tmp.iterdir()):
        tmp.rmdir()
    return 'replaced'


def _publish(path, payload, tmp_root, fields=None):
    """Write a derived file atomically, retiring a differing prior copy to tmp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(mkdtemp(dir=tmp_root, prefix='derived_'))
    staged = tmp / path.name
    if isinstance(payload, str):
        staged.write_text(payload, encoding='utf-8')
    elif isinstance(payload, dict):
        _save(staged, payload)
    else:
        _table(staged, payload, fields)
    if path.exists():
        if _hash(path) == _hash(staged):
            staged.unlink()
            tmp.rmdir()
            return 'verified'
        path.replace(tmp / ('prior_' + path.name))
    staged.replace(path)
    if not any(tmp.iterdir()):
        tmp.rmdir()
    return 'written'


def _finish(root, dest, pilot, batch, audit, summary, jobs, review):
    """Derive the experiment-level provenance, coverage and exception tables."""
    tmp_root = root / 'tmp/a_reliability'
    tmp_root.mkdir(parents=True, exist_ok=True)
    variants = list(_rows(dest / 'tables/variants.csv'))
    segments = list(_rows(dest / 'tables/segments.csv'))
    coverage = {}

    def cell(row):
        key = (row['page_id'], row['character_type'], row['size_bin'], row['method'])
        if key not in coverage:
            coverage[key] = dict(n_samples=0, n_valid=0, n_segments=0,
                                 n_segments_eligible=0, n_segments_direction=0)
        return coverage[key]

    for r in variants:
        c = cell(r)
        c['n_samples'] += 1
        c['n_valid'] += int(r['valid'])
    for r in segments:
        c = cell(r)
        c['n_segments'] += 1
        c['n_segments_eligible'] += int(r['eligible'])
        c['n_segments_direction'] += int(r['direction_eligible'])
    coverage_rows = [dict(page_id=k[0], character_type=k[1], size_bin=k[2], method=k[3], **v)
                     for k, v in sorted(coverage.items())]
    exceptions, failed = [], []

    def exception(stage, r, reason, category, impact):
        row = dict(stage=stage, sample_id=r['sample_id'], page_id=r['page_id'],
                   label=r['label'], character_type=r['character_type'],
                   size_bin=r['size_bin'], method=r['method'], branch_id='',
                   scale='', segment_id='', reason=reason, category=category,
                   impact=impact)
        (failed if category == 'algorithm_failure' else exceptions).append(row)

    for r in variants:
        if r['valid'] == '1':
            continue
        reason = r['exclusion_reason']
        category = ('algorithm_failure' if reason == 'empty_variant' else
                    'not_applicable' if 'crop_boundary' in reason else
                    'identity_control' if reason.startswith('threshold_155') else 'excluded')
        exception('mask_variant', r, reason, category, 'variant excluded from replay and matching')
    for r in segments:
        if r['reason'] not in ('no_valid_arc', 'no_primary_width', 'short_or_invalid',
                               'collapsed_smoothing'):
            continue
        category = 'algorithm_failure' if r['reason'] == 'collapsed_smoothing' else 'low_quality'
        row = dict(stage='segment', sample_id=r['sample_id'], page_id=r['page_id'],
                   label=r['label'], character_type=r['character_type'],
                   size_bin=r['size_bin'], method=r['method'], branch_id=r['branch_id'],
                   scale=r['scale'], segment_id=r['segment_id'], reason=r['reason'],
                   category=category, impact='branch/scale excluded from curve statistics')
        (failed if category == 'algorithm_failure' else exceptions).append(row)
    recompute_path = (dest / 'checks' if pilot else root / 'checks/a_reliability') / 'mask_recompute.csv'
    recompute = list(_rows(recompute_path)) if recompute_path.exists() else []
    errors = [float(r['max_abs_error']) for r in recompute]
    audit_max = max(errors, default=0.)
    review_path = root / 'checks/a_reliability/mask_visual_review.csv'
    review_rows = list(_rows(review_path)) if review_path.exists() else []
    cfg = _json(root / 'config.json')
    settings = dict(
        module='src/m5/reliability.py', source_sha256=_hash(Path(__file__)),
        config_sha256=_hash(root / 'config.json'),
        base_index_sha256=_hash(BASE / 'index.json'),
        frozen_checkpoint_sha256=_hash(FROZEN / 'checkpoint.json'),
        review_sha256=_hash(review), pilot=pilot, pages=sorted(jobs), n_batch=len(batch),
        selection=dict(seed=59, per_type=40, audit_per_type=3, audit_total=len(audit)),
        thresholds=[145, 155, 165],
        threshold_rule='Pillow L strictly below threshold; 155 must equal the exact mask before 145/165 pairing',
        morphology='3x3 erode/dilate stress tests only; not threshold evidence',
        scales=list(SCALES), min_points=int(cfg['min_points']), min_length=float(cfg['min_length']),
        segment_rule='at least 16 consecutive valid samples and 15 px; a full closed cycle uses its perimeter',
        match=cfg['match'],
        notes='Only 17 training pages; no held-out image or feature was read.')
    checks = dict(
        status='complete', module='reliability', pilot=pilot,
        n_batch=len(batch), n_pages=len(jobs),
        variant_counts={k: int(summary[k]) for k in sorted(summary)},
        exact_masks=int(summary['exact']),
        threshold_155_canonical=int(summary['threshold_155']),
        audit=dict(n=len(recompute), max_abs_error=audit_max,
                   all_pass=all(r['status'] == 'pass' for r in recompute)),
        pages={pid: int(sum(1 for r in variants if r['page_id'] == pid and r['method'] == 'exact'))
               for pid in sorted(jobs)},
        visual_review='recorded' if review_rows else 'pending',
        visual_review_rows=len(review_rows),
        matching=_json(dest / 'match_gate.json') if (dest / 'match_gate.json').exists() else 'pending',
        notes='Exact masks and arrays are training-page only. Native mask review is recorded in '
              'checks/a_reliability/mask_visual_review.csv.')
    eligible = sum(int(r['eligible']) for r in segments)
    direction = sum(int(r['direction_eligible']) for r in segments)
    report = '\n'.join([
        f"# M5-A 测量可靠性（{'试跑' if pilot else '全量'}）",
        '',
        f'- 运行根：`{root.as_posix()}`',
        f'- 页面：{len(jobs)} 个训练页；样本 {len(batch)}；精确掩膜 {summary["exact"]}。',
        f'- 阈值变体有效：145={summary["threshold_145"]}，155={summary["threshold_155"]}，'
        f'165={summary["threshold_165"]}；155 与精确掩膜一致 {summary["threshold_155"]}。',
        f'- 形态学压力测试：erode={summary["erode_3x3"]}，dilate={summary["dilate_3x3"]}。',
        f'- 分段：{len(segments)} 行，合格 {eligible}，方向可用 {direction}。',
        f'- 复算：{len(recompute)} 例，最大绝对误差 {audit_max:.3g}。',
        '- 图：`figures/mask_overlay.png`（样本多时另分 `_02` 等分页）与同名 JSON，'
        '逐格登记样本、数组哈希、原页哈希、缩放与框。',
        '- 复核：试跑图待原生逐格复核；全量前需写入 '
        '`checks/a_reliability/mask_visual_review.csv`。',
        '- 限制：只用 17 个训练页；未识别笔顺、速度、压力；宽度为距离变换代理；'
        '形态学变体只作压力测试。',
        ''])
    _publish(dest / 'settings.json', settings, tmp_root)
    _publish(dest / 'checks.json', checks, tmp_root)
    _publish(dest / 'report.md', report, tmp_root)
    _publish(dest / 'tables/coverage.csv', coverage_rows, tmp_root,
             ['page_id', 'character_type', 'size_bin', 'method', 'n_samples', 'n_valid',
              'n_segments', 'n_segments_eligible', 'n_segments_direction'])
    _publish(dest / 'tables/exceptions.csv', exceptions, tmp_root,
             ['stage', 'sample_id', 'page_id', 'label', 'character_type', 'size_bin', 'method',
              'branch_id', 'scale', 'segment_id', 'reason', 'category', 'impact'])
    _publish(dest / 'tables/failed.csv', failed, tmp_root,
             ['stage', 'sample_id', 'page_id', 'label', 'character_type', 'size_bin', 'method',
              'branch_id', 'scale', 'segment_id', 'reason', 'category', 'impact'])
    return dict(checks=checks, eligible=eligible, direction=direction,
                exceptions=len(exceptions), failed=len(failed))


def run(root, pilot=False):
    root = Path(root)
    _check(Path(_json(root / 'source.json')['base']).resolve() == BASE.resolve(), 'base')
    _check(not (root / 'a_reliability/done.json').exists(), 'sealed A')
    dest = root / ('tmp/a_reliability/pilot' if pilot else 'a_reliability')
    tmp_root = root / 'tmp/a_reliability'
    tmp_root.mkdir(parents=True, exist_ok=True)
    train, records, branches, metrics, cuts = _inputs()
    cfg = _json(root / 'config.json')
    _check(cfg['min_points'] == 16 and cfg['min_length'] == 15, 'segment config')
    _check(cfg['thresholds'] == [145, 155, 165], 'threshold config')
    chosen = select(train.values())
    ids = _json(BASE / 'checks/E/counterexamples.json')['sample_ids']
    selections = [dict(train[s], role='pilot' if s in chosen else 'previous_counterexample')
                  for s in chosen + sorted(set(ids)-set(chosen))]
    review = root / 'inputs/review_ids.csv'
    if not review.exists():
        _table(review, selections)
    else:
        _check([r['sample_id'] for r in _rows(review)] ==
               [r['sample_id'] for r in selections], 'review IDs')
    if not pilot:
        reviewed = {r['sample_id'] for r in _rows(root / 'checks/a_reliability/mask_visual_review.csv')}
        _check(reviewed == {r['sample_id'] for r in selections}, 'review required before full replay')
        _check(set(train) and {r['page_id'] for r in train.values()} == PAGES, 'page coverage')
    batch = {s['sample_id'] for s in selections} if pilot else set(train)
    audit = set(select([train[s] for s in sorted(batch)], limit=3))
    audit.add(next(s for s in sorted(batch) if s not in audit and train[s]['character_type'] == 'han'))
    jobs = defaultdict(list)
    for sid in sorted(batch):
        jobs[train[sid]['page_id']].append((train[sid], records[sid], branches[sid], metrics[sid], sid in audit))
    identity = dict(source=_hash(Path(__file__)), config=_hash(root / 'config.json'),
                    frozen=_hash(FROZEN / 'checkpoint.json'), base=_hash(BASE / 'index.json'),
                    pilot=pilot, review=_hash(review), terciles=cuts.tolist())
    os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(max_workers=min(len(jobs), 8)) as pool:
        futures = [pool.submit(_page, root, dest, pid, jobs[pid], identity, pilot)
                   for pid in sorted(jobs, key=lambda k: -len(jobs[k]))]
        for f in futures:
            print(f.result(), flush=True)
    recompute_path = (dest / 'checks' if pilot else root / 'checks/a_reliability') / 'mask_recompute.csv'
    for name in ('mask_qc', 'segments', 'variants', 'recompute'):
        output = (dest / 'tables' / (name + '.csv') if name != 'recompute' else recompute_path)
        _combine([dest / 'arrays' / p / (name + '.csv') for p in sorted(jobs)], output, tmp_root)
    _overlay(root, dest, selections)
    summary = Counter(r['method'] for r in _rows(dest/'tables/variants.csv') if r['valid'] == '1')
    _check(summary['exact'] == len(batch), 'mask coverage')
    if not pilot:
        _check(summary['threshold_145'] == 729 and summary['threshold_165'] == 729,
               'threshold pairing coverage')
        _check(summary['threshold_155'] == 729, '155 identity coverage')
        _check(summary['erode_3x3'] == 5560 and summary['dilate_3x3'] == 5561,
               'morphology coverage')
    finished = _finish(root, dest, pilot, batch, audit, summary, jobs, review)
    print('Exact/variant valid:', dict(summary), 'terciles:', cuts,
          'segments eligible/direction:', finished['eligible'], finished['direction'],
          'exceptions/failed:', finished['exceptions'], finished['failed'], flush=True)
    return dict(summary, **finished)
