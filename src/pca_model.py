"""M4: separate character-class shape from personal residual variation.

Each feature is robustly standardised within the same character label, so the
remaining variation describes how a page deviates from the writer's own typical
way of drawing that character. PCA is fitted on training pages only.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .frozen_analysis import table, write, digest

FEATURES = ('aspect', 'complexity', 'holes', 'euler', 'endpoints',
            'junction_pixels', 'branches', 'width_px', 'low', 'high',
            'median_abs_k', 'sign_changes', 'rmse4', 'rmse32')
DISCRETE = ('holes', 'euler', 'endpoints', 'junction_pixels', 'branches')
MIN_PAGES = 5
CLIP = 5.0
OUTLIER_Z = 10.0


def load(math_dir):
    """Merge features.csv with ring-weighted rmse4/rmse32 from spectra.csv."""
    rings = defaultdict(list)
    with (math_dir/'spectra.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['kind'] == 'outer':
                rings[r['sample_id']].append(r)
    rows = []
    with (math_dir/'features.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split'] != 'train':
                raise ValueError(f"holdout row {r['sample_id']}")
            sid = r['sample_id']
            row = dict(sample_id=sid, page_id=r['page_id'],
                       label=r['character_label'])
            for k in FEATURES:
                if k in ('rmse4', 'rmse32'):
                    if rings[sid]:
                        w = [float(s['scale'])**2 for s in rings[sid]]
                        row[k] = float(np.sqrt(np.average(
                            [float(s[k])**2 for s in rings[sid]], weights=w)))
                    else:
                        row[k] = None
                else:
                    v = r.get(k, '')
                    row[k] = None if v in ('', 'None') else float(v)
            rows.append(row)
    return rows


def _page_center_scale(values):
    """Page-equal-weighted median and robust scale for one (label, feature)."""
    pages = defaultdict(list)
    for pid, v in values:
        pages[pid].append(v)
    if len(pages) < MIN_PAGES:
        return None
    med = np.array([np.median(v) for v in pages.values()])
    center = float(np.median(med))
    mad = float(np.median(abs(med - center)))
    scale = 1.4826*mad
    if scale == 0:
        q25, q75 = np.quantile(med, [.25, .75])
        scale = float(q75 - q25)/1.349
    return center, scale, len(pages)


def residualize(rows, min_pages=MIN_PAGES):
    """Return residual matrix, kept rows and diagnostics per label."""
    by_label = defaultdict(list)
    for r in rows:
        by_label[r['label']].append(r)
    stats = {}
    for label, items in by_label.items():
        for k in FEATURES:
            pairs = [(r['page_id'], r[k]) for r in items if r[k] is not None]
            if not pairs:
                stats[label, k] = None
                continue
            stats[label, k] = _page_center_scale(pairs)
    kept, dropped = [], []
    for r in rows:
        label = r['label']
        if any(stats.get((label, k)) is None for k in FEATURES):
            dropped.append([r['sample_id'], 'label_with_missing_feature_or_few_pages'])
            continue
        if any(r[k] is None for k in FEATURES):
            dropped.append([r['sample_id'], 'missing_value'])
            continue
        z = []
        for k in FEATURES:
            center, scale, _ = stats[label, k]
            if scale == 0:
                z.append(0.0)
            else:
                z.append((r[k] - center)/scale)
        kept.append((r, np.array(z)))
    Z = np.array([z for _, z in kept])
    zero_scale = [dict(label=l, feature=k) for (l, k), s in sorted(stats.items())
                  if s is not None and s[1] == 0]
    labels_kept = sorted(set(r['label'] for r, _ in kept))
    return Z, kept, dict(dropped=dropped, zero_scale=zero_scale,
                         labels_kept=labels_kept,
                         labels_total=len(by_label))


def pca(Z):
    """SVD-based PCA. Returns mean, components (rows), ratios and scores."""
    mean = Z.mean(axis=0)
    U, S, Vt = np.linalg.svd(Z - mean, full_matrices=False)
    var = S**2
    ratio = var/var.sum()
    return dict(mean=mean, components=Vt, ratio=ratio, scores=(Z - mean) @ Vt.T)


def clip(Z, limit=CLIP):
    """Winsorise heavy-tailed robust z-scores and report what was clipped."""
    before = np.abs(Z)
    Zc = np.clip(Z, -limit, limit)
    return Zc, dict(entries_clipped=int((before > limit).sum()),
                    samples_clipped=int((before > limit).any(axis=1).sum()),
                    max_abs_before=float(before.max()), limit=limit)


def outliers(Z, kept, threshold=OUTLIER_Z):
    """Rows with any |z| above threshold, one line per offending feature."""
    out = []
    for i, (r, _) in enumerate(kept):
        for j, k in enumerate(FEATURES):
            if abs(Z[i, j]) > threshold:
                out.append(dict(sample_id=r['sample_id'], page_id=r['page_id'],
                                label=r['label'], feature=k, z=float(Z[i, j])))
    return out


def page_means(scores, pages):
    order = sorted(set(pages))
    M = np.array([scores[np.array(pages) == p].mean(axis=0) for p in order])
    return order, M


def kmeans(M, k, seed=0):
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(M)
    sil = float(silhouette_score(M, km.labels_)) if 1 < k < len(M) else None
    return km.labels_.tolist(), sil


def bootstrap_stability(Z, pages, n_boot, seed=0):
    """Resample pages with replacement and compare PC1/PC2 directions to the full fit."""
    full = pca(Z)['components'][:2]
    uniq = sorted(set(pages))
    pages = np.array(pages)
    rng = np.random.default_rng(seed)
    cos = [[], []]
    for _ in range(n_boot):
        draw = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(pages == p) for p in draw])
        if len(idx) < 2:
            continue
        comps = pca(Z[idx])['components'][:2]
        for j in range(2):
            cos[j].append(abs(float(np.dot(comps[j], full[j]))))
    return dict(runs=len(cos[0]),
                **{f'pc{j+1}_abs_cos_median':float(np.median(cos[j])) for j in range(2)},
                **{f'pc{j+1}_abs_cos_q25':float(np.quantile(cos[j], .25)) for j in range(2)})


def page_variance_fraction(scores, pages, n_components=5):
    """Fraction of each PC's variance explained by page identity (between-page SS)."""
    pages = np.array(pages)
    out = []
    for j in range(min(n_components, scores.shape[1])):
        x = scores[:, j]
        grand = x.mean()
        within = sum(float(((x[pages == p] - x[pages == p].mean())**2).sum())
                     for p in sorted(set(pages)))
        total = float(((x - grand)**2).sum())
        out.append(1 - within/total if total > 0 else 0.0)
    return out


def _global_z(rows):
    X = np.array([[r[k] for k in FEATURES] for r in rows])
    med = np.median(X, axis=0)
    mad = 1.4826*np.median(abs(X - med), axis=0)
    mad[mad == 0] = 1.0
    return (X - med)/mad


def run(math_dir, dest, n_boot=200):
    dest.mkdir(parents=True, exist_ok=False)
    rows = load(math_dir)
    Z, kept, info = residualize(rows)
    if len(kept) < len(FEATURES)*3:
        raise ValueError('too few residual rows')
    kept_rows = [r for r, _ in kept]
    pages = [r['page_id'] for r in kept_rows]
    out_rows = outliers(Z, kept)
    Z, clip_info = clip(Z)
    P = pca(Z)
    order, M = page_means(P['scores'], pages)
    clusters = {}
    for k in (2, 3, 4):
        labels, sil = kmeans(M, k)
        clusters[k] = dict(silhouette=sil, pages=order, assignment=labels)
    boot = bootstrap_stability(Z, pages, n_boot)
    page_frac = page_variance_fraction(P['scores'], pages)
    raw = pca(clip(_global_z(kept_rows))[0])
    table(dest/'sample_scores.csv', [
        dict(sample_id=r['sample_id'], page_id=r['page_id'], label=r['label'],
             **{f'pc{i+1}':float(s) for i, s in enumerate(P['scores'][j])})
        for j, (r, _) in enumerate(kept)])
    table(dest/'page_scores.csv', [
        dict(page_id=p, samples=int((np.array(pages) == p).sum()),
             **{f'pc{i+1}':float(v) for i, v in enumerate(M[j])})
        for j, p in enumerate(order)])
    table(dest/'page_clusters.csv', [
        dict(page_id=p, **{f'k{k}':int(clusters[k]['assignment'][j])
                           for k in clusters})
        for j, p in enumerate(order)])
    table(dest/'loadings.csv', [
        dict(feature=f, **{f'pc{i+1}':float(v) for i, v in enumerate(P['components'][:, j])})
        for j, f in enumerate(FEATURES)])
    write(dest/'excluded.json', info)
    if out_rows:
        table(dest/'outliers.csv', out_rows)
    write(dest/'pca.json', dict(
        source=math_dir.name, features=list(FEATURES), discrete=list(DISCRETE),
        min_pages=MIN_PAGES, clip=clip_info, outlier_threshold=OUTLIER_Z,
        outlier_entries=len(out_rows),
        outlier_samples=len(set(o['sample_id'] for o in out_rows)),
        samples=len(kept), pages=len(order),
        labels_kept=len(info['labels_kept']), labels_total=info['labels_total'],
        explained_ratio=P['ratio'].tolist(),
        page_explained_fraction=dict(zip([f'pc{i+1}' for i in range(len(page_frac))],
                                         [float(v) for v in page_frac])),
        raw_global_pca_explained_ratio=raw['ratio'].tolist(),
        clusters={str(k):dict(silhouette=v['silhouette'],
                              sizes=dict(Counter(v['assignment'])))
                  for k, v in clusters.items()},
        bootstrap=boot, bootstrap_runs=n_boot,
        inputs=dict(features=digest(math_dir/'features.csv'),
                    spectra=digest(math_dir/'spectra.csv'))))
    print(dict(samples=len(kept), pages=len(order), pc1=float(P['ratio'][0]),
               pc2=float(P['ratio'][1]), raw_pc1=float(raw['ratio'][0]),
               page_frac=[round(v, 3) for v in page_frac],
               clip=clip_info, outlier_entries=len(out_rows),
               boot=boot, clusters={k:v['silhouette'] for k, v in clusters.items()}))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
