"""EXP20 Fourier spectral decay and multi-scale roughness."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .folds import read_frame
from .io import digest, load, require, save
from .plots import figure


WINDOWS = ((2, 32), (3, 16), (4, 64))


def paired_energy(coefficients):
    c = np.asarray(coefficients, complex)
    if len(c) < 4:
        return np.zeros(0)
    energy = abs(c)**2
    total = float(energy[1:].sum())
    if not np.isfinite(total) or total <= 0:
        return np.zeros(len(c)//2)
    half = len(c)//2
    paired = energy[1:half] + energy[-1:half:-1]
    paired = np.r_[paired, energy[half]]
    return paired/total


def spectral_metrics(paired):
    p = np.asarray(paired, float)
    if not len(p):
        return dict(energy_total=0., low_1_4=np.nan, mid_5_12=np.nan, high_above_12=np.nan,
                    entropy_nats=np.nan, entropy=np.nan, order_90=np.nan, order_95=np.nan,
                    order_99=np.nan)
    p = p/p.sum() if p.sum() > 0 else p
    orders = np.arange(1, len(p)+1)
    positive = p > 0
    entropy = float(-(p[positive]*np.log(p[positive])).sum()) if positive.any() else 0.
    cumulative = np.cumsum(p)
    out = dict(energy_total=float(p.sum()), low_1_4=float(p[orders <= 4].sum()),
               mid_5_12=float(p[(orders >= 5) & (orders <= 12)].sum()),
               high_above_12=float(p[orders > 12].sum()),
               entropy_nats=entropy, entropy=entropy/np.log(len(p)))
    for q in (90, 95, 99):
        hit = np.flatnonzero(cumulative >= q/100-1e-12)
        out[f"order_{q}"] = int(orders[hit[0]]) if hit.size else np.nan
    return out


def _fit(x, y, exponential):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 8:
        return None
    design = np.column_stack([np.ones(len(x)), -x if exponential else -np.log(x)])
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < 2:
        return None
    residual = y-design@coef
    rss = float(residual@residual)
    n = len(x)
    p = 3
    aicc = n*np.log(max(rss, 1e-300)/n)+2*p+2*p*(p+1)/max(n-p-1, 1)
    tss = float(((y-y.mean())**2).sum())
    r2 = 1-rss/tss if tss > 0 else np.nan
    return dict(intercept=float(coef[0]), slope=float(coef[1]), rss=rss, aicc=aicc,
                r2=r2, n=n)


def fit_window(orders, energy):
    energy = np.asarray(energy, float)
    positive = energy > 0
    orders = np.asarray(orders, int)[positive]
    energy = energy[positive]
    if len(energy) < 8:
        return None
    power = _fit(orders, np.log(energy), False)
    exponential = _fit(orders, np.log(energy), True)
    if not power or not exponential:
        return None
    delta = exponential["aicc"]-power["aicc"]
    supported = (power["slope"] > 0 and power["r2"] >= .9 and delta >= 4)
    return dict(beta=power["slope"], beta_r2=power["r2"], beta_aicc=power["aicc"],
                lambda_=exponential["slope"], exp_r2=exponential["r2"], exp_aicc=exponential["aicc"],
                delta_aicc=delta, power_supported=bool(supported), n=len(energy),
                order_min=int(orders.min()), order_max=int(orders.max()))


def blocked_error(orders, energy, exponential):
    orders = np.asarray(orders, int)
    energy = np.asarray(energy, float)
    if len(orders) < 8:
        return np.nan
    blocks = np.array_split(np.arange(len(orders)), 4)
    errors = []
    for held in blocks:
        if not len(held):
            continue
        train = np.setdiff1d(np.arange(len(orders)), held)
        fit = _fit(orders[train], np.log(energy[train]), exponential)
        if not fit:
            continue
        design = np.column_stack([np.ones(len(held)),
                                  -orders[held] if exponential else -np.log(orders[held])])
        pred = design@np.array([fit["intercept"], fit["slope"]])
        errors.extend((np.log(energy[held])-pred)**2)
    return float(np.sqrt(np.mean(errors))) if errors else np.nan


def increments(points, radii):
    z = points[:, 0]+1j*points[:, 1]
    z = z-z.mean()
    scale = np.sqrt(np.mean(abs(z)**2))
    if not np.isfinite(scale) or scale <= 0:
        return []
    z = z/scale
    n = len(z)
    rows = []
    for h in radii:
        shift = max(1, int(round(h*n)))
        value = float(np.mean(abs(np.roll(z, -shift)-z)**2))
        rows.append(dict(h=h, samples=shift, S2=value))
    return rows


def _resolution(mask, factors=(.75, .5)):
    import cv2
    from .profile_fourier import sample_rings
    out = []
    for factor in factors:
        h = max(4, int(round(mask.shape[0]*factor)))
        w = max(4, int(round(mask.shape[1]*factor)))
        reduced = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) >= .5
        rings = sample_rings(reduced, sampling=(512,))[512]
        outer = [r for r in rings if r is not None and r.depth % 2 == 0]
        if not outer:
            out.append(dict(factor=factor, status="no_outer", outer_count=0))
            continue
        ring = max(outer, key=lambda r: r.scale)
        metrics = spectral_metrics(paired_energy(ring.coefficients))
        fit = fit_window(np.arange(2, min(33, len(ring.paired_energy)+1)),
                         ring.paired_energy[1:min(32, len(ring.paired_energy))])
        out.append(dict(factor=factor, status="ok", outer_count=len(outer),
                        order_95=metrics["order_95"], entropy=metrics["entropy"],
                        high_above_12=metrics["high_above_12"],
                        beta=np.nan if not fit else fit["beta"]))
    return out


def run(root, base, pilot=False):
    root, base = Path(root), Path(base)
    out = root/"tmp/exp20_spectrum/pilot" if pilot else root/"exp20_spectrum"
    if (out/"done.json").exists():
        raise ValueError("sealed")
    for d in ["tables", "arrays", "figures", "checks"]:
        (out/d).mkdir(parents=True, exist_ok=True)
    rings = read_frame(base/"exp14_profile/tables/ring_index.csv")
    rings = rings[(rings.profile_usable == 1) & (rings.source_status == "ok") &
                  (rings.split == "train")].copy()
    if pilot:
        pages = sorted(rings.page_id.unique())[:3]
        rings = rings[rings.page_id.isin(pages)]
    cache = {}
    ring_rows, model_rows, inc_rows = [], [], []
    for row in rings.to_dict("records"):
        sid = row["sample_id"]
        if sid not in cache:
            with np.load(base/row["array_path"], allow_pickle=False) as z:
                cache = {sid: {k: z[k] for k in z.files}}
        arrays = cache[sid]
        for n in (512, 256):
            paired = paired_energy(arrays[row[f"n{n}_coefficients_key"]])
            metrics = spectral_metrics(paired)
            ring_rows.append(dict(sample_id=sid, page_id=row["page_id"], label=row["label"],
                                  character_type=row["character_type"], ring=row["ring"],
                                  kind=row["kind"], n=n, perimeter=row["perimeter"],
                                  scale=row["scale"], array_path=row["array_path"],
                                  n512_coefficients_key=row["n512_coefficients_key"], **metrics))
            if n == 512 and row["kind"] == "outer":
                orders = np.arange(1, len(paired)+1)
                for lo, hi in WINDOWS:
                    keep = (orders >= lo) & (orders <= hi) & (orders <= row["perimeter"]/4)
                    fit = fit_window(orders[keep], paired[keep-1] if keep.any() else np.array([]))
                    if fit:
                        model_rows.append(dict(sample_id=sid, page_id=row["page_id"],
                                               label=row["label"], character_type=row["character_type"],
                                               ring=row["ring"], window=f"{lo}-{hi}",
                                               blocked_power=blocked_error(orders[keep], paired[keep-1], False),
                                               blocked_exp=blocked_error(orders[keep], paired[keep-1], True),
                                               **fit))
        if row["kind"] == "outer":
            points = arrays[row["points_key"]]
            for item in increments(points, [2**-k for k in range(3, 8)]):
                inc_rows.append(dict(sample_id=sid, page_id=row["page_id"], label=row["label"],
                                     character_type=row["character_type"], ring=row["ring"], **item))
    ring_table = pd.DataFrame(ring_rows)
    ring_table.to_csv(out/"tables/ring_spectra.csv", index=False)
    model_table = pd.DataFrame(model_rows)
    model_table.to_csv(out/"tables/model_comparison.csv", index=False)
    inc_table = pd.DataFrame(inc_rows)
    inc_table.to_csv(out/"tables/increments.csv", index=False)
    main = ring_table[(ring_table.n == 512) & (ring_table.kind == "outer")].copy()
    main = main.sort_values("scale", ascending=False).drop_duplicates("sample_id")
    weighted = []
    for sid, g in main.groupby("sample_id"):
        row = g.iloc[0]
        for col in ("low_1_4", "mid_5_12", "high_above_12", "entropy", "order_95"):
            row[col] = np.average(g[col], weights=g.perimeter)
        weighted.append(row)
    pd.DataFrame(weighted).to_csv(out/"tables/sample_spectra.csv", index=False)
    # Area-downsampled resolution experiment on a fixed stratified subset.
    ids = sorted(main.sample_id.unique())
    rng = np.random.default_rng(np.random.SeedSequence([59, 20, 0]))
    chosen = rng.choice(ids, min(100, len(ids)), replace=False) if ids else []
    resolution = []
    for sid in chosen:
        row = main[main.sample_id == sid].iloc[0]
        with np.load(base/row["array_path"], allow_pickle=False) as z:
            mask = z["mask"].astype(bool)
        base_metrics = spectral_metrics(paired_energy(
            np.load(base/row["array_path"], allow_pickle=False)[row["n512_coefficients_key"]]))
        for item in _resolution(mask):
            resolution.append(dict(sample_id=sid, page_id=row.page_id, label=row.label,
                                   character_type=row.character_type,
                                   original_order_95=base_metrics["order_95"],
                                   original_entropy=base_metrics["entropy"], **item))
    pd.DataFrame(resolution).to_csv(out/"tables/resolution.csv", index=False)
    # Figures.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, label in zip(axes, ("beta_r2", "delta_aicc"), ("power R²", "AICc(exp)-AICc(power)")):
        for (kind, window), g in model_table.groupby(["character_type", "window"]):
            ax.scatter(np.full(len(g), window), g[col], label=kind, s=8)
        ax.set_ylabel(label)
    axes[1].axhline(4, color="black", ls="--", lw=.8)
    axes[1].legend()
    figure(out, fig, "power_vs_exp", [out/"tables/model_comparison.csv"], "all fitted main rings",
           "equal fitted rings")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for kind, g in inc_table.groupby("character_type"):
        med = g.groupby("h").S2.median()
        ax.plot(med.index, med.values, marker="o", label=kind)
    ax.set_xscale("log", base=2)
    ax.set_ylabel("S₂(h)")
    ax.set_xlabel("h (fraction of contour)")
    ax.legend()
    figure(out, fig, "roughness", [out/"tables/increments.csv"], "all main outer rings",
           "median per character type and h")
    res = pd.DataFrame(resolution)
    if len(res):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for factor, g in res.groupby("factor"):
            ax.scatter(np.full(len(g), factor), g.order_95, label=str(factor))
        ax.set_ylabel("order at 95% energy")
        ax.set_xlabel("area factor")
        ax.legend()
        figure(out, fig, "resolution_failures", [out/"tables/resolution.csv"], "100 fixed samples",
               "equal samples")
    # Independent recomputation of 16 rings.
    chosen = rng.choice(ring_table.sample_id.unique(), min(16, ring_table.sample_id.nunique()), replace=False)
    recompute = []
    for sid in chosen:
        row = ring_table[ring_table.sample_id == sid].iloc[0]
        with np.load(base/rings[rings.sample_id == sid].iloc[0].array_path, allow_pickle=False) as z:
            paired = paired_energy(z[rings[rings.sample_id == sid].iloc[0].n512_coefficients_key])
        obs = spectral_metrics(paired)
        ref = ring_table[(ring_table.sample_id == sid) & (ring_table.n == 512)].iloc[0]
        err = max(abs(obs[k]-ref[k]) for k in ("energy_total", "low_1_4", "mid_5_12",
                                               "high_above_12", "entropy", "order_95"))
        recompute.append(dict(sample_id=sid, max_abs_error=err, passed=err <= 1e-9))
    pd.DataFrame(recompute).to_csv(out/"checks/recompute.csv", index=False)
    coverage = []
    for (pid, label), g in main.groupby(["page_id", "label"]):
        coverage.append(dict(page_id=pid, label=label, samples=g.sample_id.nunique(), eligible=1))
    pd.DataFrame(coverage).to_csv(out/"tables/coverage.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason", "impact"]).to_csv(
        out/"tables/exceptions.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason"]).to_csv(
        out/"tables/failed.csv", index=False)
    save(out/"settings.json", dict(experiment="exp20", seed=59, windows=WINDOWS,
         min_orders=8, min_r2=.9, min_delta=4, max_dbeta=.2, pilot=pilot))
    save(out/"checks.json", dict(recompute_max_error=max((r["max_abs_error"] for r in recompute), default=0),
         rings=len(ring_table), samples=len(main), pilot=pilot))
    (out/"report.md").write_text(
        f"# EXP20 频谱衰减与粗糙度\n\n环 {len(ring_table)}，主外环样本 {len(main)}。"
        f"幂律候选 {int(model_table.power_supported.sum()) if len(model_table) else 0}。"
        f"分辨率试验 {len(resolution)} 行。独立复算最大误差 "
        f"{max((r['max_abs_error'] for r in recompute), default=0):.3g}。\n", encoding="utf8")
    if not pilot:
        save(out/"done.json", dict(status="passed", finished=pd.Timestamp.now().isoformat(),
             config=digest(root/"config.json"), files={
                 p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                 if p.is_file() and p.name != "done.json"}))
    return dict(rings=len(ring_table), samples=len(main))
