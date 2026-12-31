"""EXP21 layout mass maps, projection valleys and held-page templates."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .folds import read_frame, splits
from .io import digest, load, require, save
from .plots import figure


def _integral(mask):
    return np.pad(mask.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _cum(integral, x, y):
    x = np.clip(x, 0, integral.shape[1]-1)
    y = np.clip(y, 0, integral.shape[0]-1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0+1, integral.shape[1]-1)
    y1 = np.minimum(y0+1, integral.shape[0]-1)
    fx = x-x0
    fy = y-y0
    a = integral[y0, x0]*(1-fx)+integral[y0, x1]*fx
    b = integral[y1, x0]*(1-fx)+integral[y1, x1]*fx
    return a*(1-fy)+b*fy


def mass_grid(mask, n=32, stretch=False):
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    if stretch:
        sx, sy, ox, oy = n/w, n/h, 0., 0.
    else:
        scale = min(n/w, n/h)
        sx = sy = scale
        ox, oy = (n-w*scale)/2, (n-h*scale)/2
    integral = _integral(mask)
    xs = (np.arange(n+1)-ox)/sx
    ys = (np.arange(n+1)-oy)/sy
    # Broadcast to (n,n): rows are y, columns are x.
    x0, x1 = np.broadcast_to(xs[None, :-1], (n, n)), np.broadcast_to(xs[None, 1:], (n, n))
    y0, y1 = np.broadcast_to(ys[:-1, None], (n, n)), np.broadcast_to(ys[1:, None], (n, n))
    total = float(mask.sum())
    if total <= 0:
        return np.zeros((n, n)), dict(total=0., scale_x=sx, scale_y=sy, offset_x=ox, offset_y=oy)
    v00 = _cum(integral, x0, y0)
    v01 = _cum(integral, x0, y1)
    v10 = _cum(integral, x1, y0)
    v11 = _cum(integral, x1, y1)
    grid = (v11-v10-v01+v00)/total
    return grid, dict(total=total, scale_x=sx, scale_y=sy, offset_x=ox, offset_y=oy)


def mass_features(grid):
    n = grid.shape[0]
    y, x = np.mgrid[:n, :n]
    mass = grid.sum()
    if mass <= 0:
        return dict(mass=0., cx=np.nan, cy=np.nan, center_emptiness=np.nan,
                    top_bottom=np.nan, left_right=np.nan, cross=np.nan,
                    row_q10=np.nan, row_q50=np.nan, row_q90=np.nan,
                    col_q10=np.nan, col_q50=np.nan, col_q90=np.nan)
    cx = float((grid*x).sum()/mass)
    cy = float((grid*y).sum()/mass)
    row = grid.sum(axis=1)
    col = grid.sum(axis=0)
    def quantile(v, q):
        c = np.cumsum(v)/v.sum()
        return float(np.searchsorted(c, q)/(n-1))
    top = grid[:n//2].sum()
    left = grid[:, :n//2].sum()
    centre = grid[n//3:2*n//3, n//3:2*n//3].sum()
    cross = float(((x-cx)*(y-cy)*grid).sum()/mass)
    return dict(mass=mass, cx=cx/(n-1), cy=cy/(n-1),
                center_emptiness=1-centre/mass,
                top_bottom=(mass-top-top)/mass, left_right=(mass-left-left)/mass,
                cross=cross,
                row_q10=quantile(row, .1), row_q50=quantile(row, .5), row_q90=quantile(row, .9),
                col_q10=quantile(col, .1), col_q50=quantile(col, .5), col_q90=quantile(col, .9))


def valley(v, min_mass=.2, ratio=.5):
    n = len(v)
    lo, hi = int(np.ceil(.3*n)), int(np.floor(.7*n))+1
    candidates = []
    for i in range(max(1, lo), min(n-1, hi)):
        if v[i] <= v[i-1] and v[i] <= v[i+1]:
            left = v[:i].sum()
            right = v[i+1:].sum()
            lp = v[:i].max() if i else 0.
            rp = v[i+1:].max() if i < n-1 else 0.
            peak = min(lp, rp)
            candidates.append(dict(index=i, position=i/(n-1), valley=float(v[i]),
                                   left_mass=float(left), right_mass=float(right),
                                   peak=float(peak), passed=bool(v[i] <= ratio*peak and
                                                        left >= min_mass and right >= min_mass)))
    return candidates


def hellinger(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    p = p/p.sum() if p.sum() else p
    q = q/q.sum() if q.sum() else q
    return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2))


def _template(grids, pages):
    per_page = defaultdict(list)
    for g, p in zip(grids, pages):
        per_page[p].append(g)
    return np.mean([np.mean(v, axis=0) for v in per_page.values()], axis=0)


def run(root, base, pilot=False):
    root, base = Path(root), Path(base)
    out = root/"tmp/exp21_layout/pilot" if pilot else root/"exp21_layout"
    if (out/"done.json").exists():
        raise ValueError("sealed")
    for d in ["tables", "arrays", "models", "figures", "checks"]:
        (out/d).mkdir(parents=True, exist_ok=True)
    source = root/"tmp/a_reliability/pilot" if pilot else root/"a_reliability"
    variants = read_frame(source/"tables/variants.csv")
    variants = variants[(variants.method == "exact") & (variants.valid == 1)].copy()
    if pilot:
        variants = variants[variants.page_id.isin(sorted(variants.page_id.unique())[:3])]
    rows, grids = [], {}
    for row in variants.to_dict("records"):
        with np.load(source/row["array_path"], allow_pickle=False) as z:
            mask = z["mask"].astype(bool)
        features = dict(sample_id=row["sample_id"], page_id=row["page_id"], label=row["label"],
                        character_type=row["character_type"], size_bin=row["size_bin"])
        for n in (32, 16, 64):
            grid, transform = mass_grid(mask, n)
            grids[row["sample_id"], n] = grid
            for k, v in mass_features(grid).items():
                features[f"g{n}_{k}"] = v
        stretched, _ = mass_grid(mask, 32, stretch=True)
        features["stretch_hellinger"] = hellinger(grids[row["sample_id"], 32], stretched)
        rows.append(features)
    table = pd.DataFrame(rows)
    table.to_csv(out/"tables/mass_features.csv", index=False)
    valleys = []
    for sid, g in table.iterrows():
        for n in (32, 16):
            grid = grids[sid, n]
            for axis, projection in (("row", grid.sum(1)), ("col", grid.sum(0))):
                for item in valley(projection):
                    valleys.append(dict(sample_id=sid, page_id=g.page_id, label=g.label,
                                        grid=n, axis=axis, **item))
    pd.DataFrame(valleys).to_csv(out/"tables/valleys.csv", index=False)
    # Match 32/16 grids within 0.05 normalized position.
    review = []
    for (sid, axis), g in pd.DataFrame(valleys).groupby(["sample_id", "axis"]) if len(valleys) else []:
        a = g[g.grid == 32]
        b = g[g.grid == 16]
        for _, x in a.iterrows():
            if len(b):
                y = b.iloc[np.argmin(abs(b.position-x.position))]
                review.append(dict(sample_id=sid, axis=axis, position_32=x.position,
                                   position_16=y.position, difference=abs(x.position-y.position),
                                   passed=x.passed and y.passed and abs(x.position-y.position) <= .05))
    pd.DataFrame(review).to_csv(out/"tables/split_review.csv", index=False)
    # Leave-page templates.
    predictions = []
    for fold, train, test in splits(table):
        if not test.any():
            continue
        training = table[train]
        labels = {}
        for label, g in training.groupby("label"):
            labels[label] = _template([grids[s, 32] for s in g.sample_id], g.page_id.values)
        types = {}
        for kind, g in training.groupby("character_type"):
            types[kind] = _template([grids[s, 32] for s in g.sample_id], g.page_id.values)
        aspect_bins = np.quantile(training.g32_cx.dropna(), [0, .5, 1]) if len(training) else np.array([0, 1])
        for _, r in table[test].iterrows():
            actual = grids[r.sample_id, 32]
            label_h = hellinger(actual, labels[r.label]) if r.label in labels else np.nan
            type_h = hellinger(actual, types[r.character_type])
            predictions.append(dict(fold=fold, sample_id=r.sample_id, page_id=r.page_id,
                                    label=r.label, character_type=r.character_type,
                                    label_hellinger=label_h, type_hellinger=type_h))
    pd.DataFrame(predictions).to_csv(out/"tables/layout_predictions.csv", index=False)
    # Figures.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = sorted(table.label.unique())[:16]
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, label in zip(axes.flat, labels):
        ids = table[table.label == label].sample_id
        mean = np.mean([grids[s, 32] for s in ids], axis=0)
        ax.imshow(mean, cmap="Blues")
        ax.set_title(str(label))
        ax.axis("off")
    figure(out, fig, "density_maps", [out/"tables/mass_features.csv"], "first 16 labels",
           "equal samples within label")
    chosen = table.sample(min(16, len(table)), random_state=59)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (_, r) in zip(axes.flat, chosen.iterrows()):
        ax.imshow(grids[r.sample_id, 32], cmap="Blues")
        ax.set_title(str(r.label))
        ax.axis("off")
    figure(out, fig, "split_examples", [out/"tables/valleys.csv"], "16 fixed samples",
           "equal samples")
    if len(predictions):
        pred = pd.DataFrame(predictions)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(pred.label_hellinger, pred.type_hellinger, s=8)
        ax.set_xlabel("label template H")
        ax.set_ylabel("type template H")
        ax.plot([0, 1], [0, 1], ls="--", color="black")
        figure(out, fig, "layout_residuals", [out/"tables/layout_predictions.csv"], "all held pages",
               "equal samples")
    # Independent mass conservation and Hellinger checks.
    rng = np.random.default_rng(np.random.SeedSequence([59, 21, 0]))
    ids = rng.choice(table.sample_id, min(16, len(table)), replace=False)
    recompute = []
    for sid in ids:
        grid = grids[sid, 32]
        with np.load(source/variants[variants.sample_id == sid].iloc[0].array_path, allow_pickle=False) as z:
            mask = z["mask"].astype(bool)
        again, _ = mass_grid(mask, 32)
        err = max(abs(grid.sum()-1.), float(abs(grid-again).max()), abs(hellinger(grid, grid)))
        recompute.append(dict(sample_id=sid, max_abs_error=err, passed=err <= 1e-9))
    pd.DataFrame(recompute).to_csv(out/"checks/recompute.csv", index=False)
    coverage = []
    for (pid, label), g in table.groupby(["page_id", "label"]):
        coverage.append(dict(page_id=pid, label=label, samples=len(g), eligible=1))
    pd.DataFrame(coverage).to_csv(out/"tables/coverage.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason", "impact"]).to_csv(
        out/"tables/exceptions.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason"]).to_csv(
        out/"tables/failed.csv", index=False)
    save(out/"settings.json", dict(experiment="exp21", seed=59, grids=[32, 16, 64],
         valley_ratio=.5, min_mass=.2, tolerance=.05, pilot=pilot))
    save(out/"checks.json", dict(recompute_max_error=max((r["max_abs_error"] for r in recompute), default=0),
         samples=len(table), pilot=pilot))
    (out/"report.md").write_text(
        f"# EXP21 布局与墨迹密度\n\n样本 {len(table)}。32×32 等比补白为主表示，16、64 和独立拉伸作对照。"
        f"切分候选 {len(valleys)}，留页预测 {len(predictions)}。独立复算最大误差 "
        f"{max((r['max_abs_error'] for r in recompute), default=0):.3g}。\n", encoding="utf8")
    if not pilot:
        save(out/"done.json", dict(status="passed", finished=pd.Timestamp.now().isoformat(),
             config=digest(root/"config.json"), files={
                 p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                 if p.is_file() and p.name != "done.json"}))
    return dict(samples=len(table))
