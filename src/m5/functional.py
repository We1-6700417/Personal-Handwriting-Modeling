"""EXP15 · dimensionless curvature functions, page-wise weighted FPCA and replay.

Inputs are the M5-A exact-mask arrays (sigma = 1.5 samples), the A segment table
and the accepted A matches of the 17 training pages. Every fold derives the
orientation frame, mean, weights and basis from 16 pages only and replays the
held page. ``full_train`` is descriptive and is never scored as validation.
"""
from collections import defaultdict
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import functional_math as fm
from .functional_data import GRIDS, SCALES, aggregate, page_data
from .functional_folds import fold_data, stability
from .folds import intervals, partition, publish, read_frame
from .io import PAGES, digest, git, load, now, require, rows, save
from .matching import q_tables
from .plots import figure

NAME = "exp15_fpca"
FAILED = ["sample_id", "stage", "reason", "affects_downstream"]
EXCEPTIONS = ["stage", "object_key", "issue", "reason", "impact"]
RANKS = (1, 2, 4, 8, 16)
PAGE_CODE = ("functional.py", "functional_math.py", "functional_data.py", "reliability.py",
             "matching.py")
FOLD_CODE = ("functional.py", "functional_math.py", "functional_folds.py", "folds.py")
CODE = ("functional.py", "functional_math.py", "functional_data.py", "functional_folds.py",
        "folds.py", "plots.py", "io.py")


def folders(root, pilot):
    """A pilot reads the sealed A tables when available, else the A pilot shard."""
    root = Path(root)
    a = root / "a_reliability"
    if pilot and not (a / "tables/matches.csv").is_file():
        a = root / "tmp/a_reliability/pilot"
    out = root / ("tmp/exp15_fpca/pilot" if pilot else NAME)
    return root, a, out


def _partition(root, key, code, worker, pilot):
    """Hash-checked shard. A pilot may discard a shard whose numerical source moved."""
    extra = [Path("src/m5") / name for name in code]
    try:
        return partition(root, "exp15", key, Path(__file__), worker, pilot, extra)
    except ValueError as exc:
        if not pilot or "source changed" not in str(exc):
            raise
        stale = root / "checkpoints/exp15_pilot" / (key + ".json")
        stale.rename(stale.with_name(key + ".stale.json"))
        return partition(root, "exp15", key, Path(__file__), worker, pilot, extra)


def _clean(obj):
    """JSON-safe copy: no NaN and no numpy scalars (io.save forbids them)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def stage_inputs(root, a):
    """Exact sigma=1.5 A segments, variant paths and accepted matches per sample."""
    seg = read_frame(a / "tables/segments.csv")
    seg = seg[(seg.method == "exact") & (seg.scale.astype(str) == "1.5")].copy()
    require(len(seg) and set(seg.page_id) <= set(PAGES), "A exact segments missing or outside training")
    train = {r["sample_id"]: r["page_id"] for r in rows(root / "inputs/train_ids.csv")}
    require(all(train.get(s) == p for s, p in zip(seg.sample_id, seg.page_id)), "segment outside whitelist")
    variants = read_frame(a / "tables/variants.csv")
    variants = variants[variants.valid.astype(str) == "1"]
    paths = {(r.sample_id, r.method): r.array_path for r in variants.itertuples()}
    matches = defaultdict(dict)
    table = read_frame(a / "tables/matches.csv")
    for r in table.itertuples():
        if not pd.isna(r.reason) or pd.isna(r.branch_id):
            continue
        pairs = matches[r.sample_id].setdefault(r.method, (paths[r.sample_id, r.method], []))[1]
        pairs.append((int(r.branch_id), int(r.variant_branch_id), int(r.reverse), float(r.phase)))
    return seg, matches


def recompute_ids(seg, limit=16):
    """Fixed-seed training samples covering pages, character types and size bins."""
    eligible = seg[seg.eligible.astype(str) == "1"]
    meta = seg.drop_duplicates("sample_id").set_index("sample_id")
    candidates = sorted(set(eligible.sample_id))
    order = np.random.default_rng(np.random.SeedSequence([59, 15, 93])).permutation(len(candidates))
    chosen, covered = [], set()
    for i in order:
        r = meta.loc[candidates[i]]
        levels = {("page", r.page_id), ("type", r.character_type), ("size", int(r.size_bin))}
        if levels - covered and len(chosen) < limit:
            chosen.append(candidates[i])
            covered |= levels
    for i in order:
        if len(chosen) >= limit:
            break
        if candidates[i] not in chosen:
            chosen.append(candidates[i])
    return sorted(chosen)


def analytic_checks():
    """Acceptance identities on analytic fixtures with the run's own numerics."""
    out = {}
    s = np.linspace(0, 6, 45)
    zero = fm.dimensionless(s, np.zeros_like(s))
    out["line_K_max_abs"] = float(abs(zero).max())
    out["line_endpoint_error"] = float(abs(fm.replay(zero[None], [.3], False)[0][-1] - np.exp(.3j)))
    gap, radius, level = [], [], []
    for sign in (1, -1):
        t = np.linspace(0, 10 * np.pi, 140, endpoint=False)
        k = fm.dimensionless(t, sign * np.ones_like(t) / 5, True)
        level.append(float(abs(k - sign * 2 * np.pi).max()))
        path = fm.replay(k, [np.pi / 2], True)[0]
        gap.append(float(abs(path[-1])))
        radius.append(abs(abs(path[64]) - 1 / np.pi))
    out["circle_K_max_abs"] = max(level)
    out["circle_closure_gap"] = max(gap)
    out["circle_diameter_error"] = max(radius)
    a = np.array([1., 3., 9., -1., 2.])
    out["reverse_twice_max_abs"] = max(
        float(abs(fm.reversed_k(fm.reversed_k(a, c), c) - a).max()) for c in (False, True))
    out["scale_invariance_max_abs"] = float(
        abs(fm.dimensionless(s, np.sin(s)) - fm.dimensionless(2 * s, np.sin(s) / 2)).max())
    basis = fm.comparison_basis(33, True)
    out["fixed_basis_orthonormality"] = float(
        abs((basis * fm.weights(33, True)) @ basis.T - np.eye(33)).max())
    random = np.random.default_rng(59)
    worst = dict(full_error=0., orthogonality=0., max_error_increase=0.)
    for n, closed in ((32, False), (33, True)):
        k = random.normal(size=(17, n))
        p = random.uniform(size=17)
        model = fm.fit(k, p / p.sum(), closed)
        for key in worst:
            worst[key] = max(worst[key], model[key])
    out.update(worst)
    out["passed"] = bool(
        out["line_K_max_abs"] == 0 and out["line_endpoint_error"] < 1e-12
        and out["circle_K_max_abs"] < 1e-10 and out["circle_closure_gap"] < 1e-8
        and out["circle_diameter_error"] < 1e-3 and out["reverse_twice_max_abs"] == 0
        and out["scale_invariance_max_abs"] < 1e-12 and out["fixed_basis_orthonormality"] < 1e-9
        and worst["full_error"] <= 1e-8 and worst["orthogonality"] <= 1e-9
        and worst["max_error_increase"] <= 1e-9)
    return out


def _publish_array(shard, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        require(digest(target) == digest(shard), f"refusing to replace {target}")
    else:
        shutil.copyfile(shard, target)


def _concat_csv(paths, target):
    frames = [read_frame(p) for p in paths if p.is_file()]
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(target, index=False)


def extract(root, a, out, seg, matches, base, pilot, floor, failed):
    """Per-page shards -> arrays/<page>.npz, global functions table and Q tables."""
    selected = {sid: base / "exp06_curvature/arrays" / f"{sid}.npz" for sid in recompute_ids(seg)}
    pages = sorted(seg.page_id.unique())
    frames, blocks, pair_files, exceptions, recompute = [], defaultdict(list), [], [], []
    for pid in pages:
        page = seg[seg.page_id == pid]
        page_rows = page.drop_duplicates("sample_id").to_dict("records")
        page_matches = {r["sample_id"]: matches[r["sample_id"]] for r in page_rows
                        if r["sample_id"] in matches}
        expected = set(page.segment_id)
        def worker(attempt, page_rows=page_rows, page_matches=page_matches, expected=expected):
            page_data(a, page_rows, page_matches, floor, selected, attempt, expected)
        try:
            shard = _partition(root, pid, PAGE_CODE, worker, pilot)
        except Exception as exc:  # the scene stays in tmp; the run fails after logging
            failed.append(dict(sample_id=pid, stage="extract", reason=f"{type(exc).__name__}: {exc}",
                               affects_downstream="page excluded from functions, folds and replay"))
            continue
        for name, sink in (("exceptions.csv", exceptions), ("recompute.csv", recompute)):
            if (shard / name).is_file():
                sink.extend(rows(shard / name))
        _publish_array(shard / "functions.npz", out / "arrays" / f"{pid}.npz")
        if not (shard / "functions.csv").is_file():
            exceptions.append(dict(stage="exp15", object_key=pid, issue="no_eligible_segment",
                                   reason="no A segment with 16 points and 15 px", impact="no K function"))
            continue
        frames.append(read_frame(shard / "functions.csv"))
        pair_files.append(shard / "pairs.csv")
        with np.load(shard / "functions.npz", allow_pickle=False) as z:
            for key in z.files:
                blocks[key].append(z[key])
    require(frames, "no page produced curvature functions")
    offset = 0
    for frame in frames:
        frame.insert(0, "index_global", np.arange(offset, offset + len(frame)))
        offset += len(frame)
    functions = pd.concat(frames, ignore_index=True)
    data = {k: np.concatenate(v) for k, v in blocks.items()}
    require(len(functions) == len(data["K128"]) == len(data["xy"]), "function array mismatch")
    t = out / "tables"
    functions.to_csv(t / "functions.csv", index=False)
    pairs = pd.concat([read_frame(p) for p in pair_files if p.is_file()], ignore_index=True)
    primary, changes = aggregate(functions, pairs)
    primary.to_csv(t / "primary.csv", index=False)
    changes.to_csv(t / "paired_changes.csv", index=False)
    pairs.to_csv(t / "pairs.csv", index=False)
    _q_tables(a, out)
    pd.DataFrame(exceptions, columns=EXCEPTIONS).to_csv(t / "exceptions.csv", index=False)
    if recompute:
        pd.DataFrame(recompute).to_csv(out / "checks/recompute.csv", index=False)
    return functions, data, dict(selected=selected, pages=pages, recompute=recompute)


def _q_tables(a, out):
    """Measurement ratio Q for every disturbance (same definition as A)."""
    variants = read_frame(a / "tables/variants.csv")
    frame = variants.loc[variants.method == "exact", ["sample_id", "label", "page_id", "size_bin"]]
    t = out / "tables"
    primary = read_frame(t / "primary.csv")
    exact = frame.merge(primary[primary.scale.astype(str) == "1.5"][["sample_id", "value"]],
                        how="left", validate="1:1")
    stats, cross, pairs = q_tables(exact.to_dict("records"),
                                   read_frame(t / "paired_changes.csv").to_dict("records"))
    for name, records in zip(["measurement", "cross_pairs", "paired_support"], [stats, cross, pairs]):
        pd.DataFrame(records or [], columns=list(records[0]) if records else ["method"]).to_csv(
            t / (name + ".csv"), index=False)
    return stats


def fit_folds(root, out, functions, data, pilot, folds, failed):
    models = out / "models"
    shards = []
    for fold in folds:
        def worker(attempt, fold=fold):
            fold_data(functions, data, fold, attempt)
        try:
            shard = _partition(root, "fold_" + fold, FOLD_CODE, worker, pilot)
        except Exception as exc:
            failed.append(dict(sample_id=fold, stage="fold", reason=f"{type(exc).__name__}: {exc}",
                               affects_downstream="no model or held replay for this fold"))
            continue
        publish(shard, models / fold)
        shards.append(models / fold)
    t = out / "tables"
    _concat_csv([s / "alignment.csv" for s in shards], t / "alignment.csv")
    _concat_csv([s / "scores.csv" for s in shards], t / "scores.csv")
    _concat_csv([s / "reconstruction.csv" for s in shards], t / "reconstruction.csv")
    if (t / "alignment.csv").is_file():
        al = read_frame(t / "alignment.csv")
        al[al.n_grid == 128].to_csv(t / "alignment.csv", index=False)
    return shards


def bootstrap(root, out, functions, data, pilot, refits, failed):
    """Page-block refits in shards of 20 replicates; draws and modes are merged."""
    full = dict(np.load(out / "models/full_train/basis.npz", allow_pickle=False))
    stability_rows, draws, modes = [], [], defaultdict(list)
    for start in range(0, refits, 20):
        stop = min(refits, start + 20)
        def worker(attempt, start=start, stop=stop):
            stability(functions, data, full, start, stop, attempt)
        try:
            shard = _partition(root, f"boot_{start:03d}", FOLD_CODE, worker, pilot)
        except Exception as exc:
            failed.append(dict(sample_id=f"replicates_{start}_{stop}", stage="bootstrap",
                               reason=f"{type(exc).__name__}: {exc}",
                               affects_downstream="axis stability without these replicates"))
            continue
        if (shard / "stability.csv").is_file():
            stability_rows.append(read_frame(shard / "stability.csv"))
        draws.extend(load(shard / "draws.json"))
        with np.load(shard / "modes.npz", allow_pickle=False) as z:
            for key in z.files:
                modes[key].append(z[key])
    t = out / "tables"
    if stability_rows:
        pd.concat(stability_rows, ignore_index=True).to_csv(t / "axis_stability.csv", index=False)
    pd.DataFrame([dict(replicate=b, draw=i, page_id=p) for b, d in enumerate(draws)
                  for i, p in enumerate(d)]).to_csv(t / "bootstrap_draws.csv", index=False)
    np.savez(out / "arrays/bootstrap_modes.npz", **{k: np.concatenate(v) for k, v in modes.items()})
    return


def page_values(frame, column):
    """Page loss: equal-weight median over labels of per-label medians (route §2.4)."""
    per_label = frame.groupby(["page_id", "label"], sort=True)[column].median()
    return per_label.groupby("page_id", sort=True).median()


def held_summary(recon, draws, streams):
    """Cross-page medians, IQR and page-block bootstrap intervals of the paired gains."""
    out = []
    def sort_key(k):
        try:
            rule = int(k[2])
        except ValueError:
            rule = 0
        return (k[0], k[1], k[2] not in ("mean", "r95"), rule, k[3])
    groups = sorted(recon.groupby(["closed", "n_grid", "rank_rule", "rank"], sort=True).groups,
                    key=sort_key)
    for closed, n, rule, rank in groups:
        g = recon[(recon.closed == closed) & (recon.n_grid == n) & (recon.rank_rule == rule)
                  & (recon["rank"] == rank)]
        for kind in ("mean", "fixed"):
            values = page_values(g, f"gain_{kind}")
            key = (int(closed), int(n), rule, int(rank), kind)
            stats = intervals(values.values, 15, streams.setdefault(key, len(streams)), draws)
            out.append(dict(closed=int(closed), n_grid=int(n), rank_rule=rule, rank=int(rank), baseline=kind,
                            n_held=len(g), n_pages=len(values),
                            segment_median_rmse=float(g.rmse.median()),
                            segment_median_baseline=float(g["mean_rmse" if kind == "mean" else "fixed_rmse"].median()),
                            page_median=stats["median"], page_iqr=stats["iqr"], interval=stats["interval"],
                            positive_pages=stats["positive"], reverse_pages=int((values < 0).sum()),
                            status=stats["status"],
                            lower_bound_positive=bool(stats["interval"] and stats["interval"][0] > 0)))
    return pd.DataFrame(out)


def axis_summary(stability_table):
    out = []
    if stability_table is None:
        return pd.DataFrame(out)
    for (closed, axis), g in stability_table.groupby(["closed", "axis"], sort=True):
        dots = g.abs_dot.astype(float)
        angles = g.max_principal_angle_rad.astype(float)
        valid = dots[np.isfinite(dots)]
        out.append(dict(closed=int(closed), axis=int(axis), n_replicates=len(g), n_valid=len(valid),
                        median_abs_dot=float(valid.median()) if len(valid) else None,
                        q10_abs_dot=float(valid.quantile(.1)) if len(valid) else None,
                        share_above_0_9=float((valid >= .9).mean()) if len(valid) else None,
                        matched_axis_mode=int(g.matched_axis.dropna().astype(int).mode().iloc[0])
                        if g.matched_axis.notna().any() else None,
                        group_start=int(g.group_start.min()), group_end=int(g.group_end.max()),
                        median_principal_angle_rad=float(angles.median()) if angles.notna().any() else None,
                        valid_fraction=len(valid) / len(g) if len(g) else 0.,
                        interpretable=bool(len(valid) and valid.median() >= .9
                                           and len(valid) >= .9 * len(g))))
    return pd.DataFrame(out)


def coverage_table(functions, alignment, config):
    """Raw, oriented and held counts per closed type and grid, overall and per label."""
    main, high, relaxed = config["eligibility"]["main"], config["eligibility"]["high_pages"], \
        config["eligibility"]["relaxed"]
    full = alignment[alignment.fold == "full_train"] if len(alignment) else alignment
    held = alignment[alignment.fold != "full_train"] if len(alignment) else alignment
    out = []

    def layer(pages, samples):
        if pages >= high and samples >= main[1]:
            return "high"
        if pages >= main[0] and samples >= main[1]:
            return "main"
        if pages >= relaxed[0] and samples >= relaxed[1]:
            return "relaxed"
        return "insufficient"

    def add(scope, label, closed, n, g, u, h):
        pages, samples = g.page_id.nunique(), g.sample_id.nunique()
        out.append(dict(scope=scope, label=label, closed=int(closed), n_grid=int(n), n_raw=len(g),
                        n_usable=int(u.usable.sum()) if len(u) else 0,
                        n_held=int(h.usable.sum()) if len(h) else 0,
                        n_pages=pages, n_labels=g.label.nunique(), n_samples=samples,
                        n_size_bins=g.size_bin.nunique(), layer=layer(pages, samples)))
    for closed in (0, 1):
        g = functions[functions.closed == closed]
        for n in GRIDS:
            add("overall", "", closed, n, g,
                alignment[(alignment.closed == closed) & (alignment.n_grid == n)
                          & (alignment.fold == "full_train")],
                alignment[(alignment.closed == closed) & (alignment.n_grid == n)
                          & (alignment.fold != "full_train")])
        u = full[full.closed == closed]
        h = held[held.closed == closed]
        for label in sorted(g.label.unique()):
            add("label", label, closed, 128, g[g.label == label], u[u.label == label], h[h.label == label])
    return pd.DataFrame(out)


def fold_exceptions(out, folds, exceptions):
    for fold in folds:
        path = out / "models" / fold / "settings.json"
        if not path.is_file():
            continue
        for prefix, level in load(path)["levels"].items():
            if "reason" in level:
                exceptions.append(dict(stage="exp15", object_key=f"{fold}/{prefix}",
                                       issue="no_oriented_training_support", reason=level["reason"],
                                       impact="no model or held replay at this level"))
            elif level.get("ties"):
                exceptions.append(dict(stage="exp15", object_key=f"{fold}/{prefix}",
                                       issue="ambiguous_loop_alignment",
                                       reason=f"{level['ties']} training loops tied",
                                       impact="tied loops excluded from fit and held replay"))


def orient(k, reverse, shift, closed):
    """2-D version of fm.transform for curvature rows (last axis is u)."""
    k = np.atleast_2d(np.asarray(k, float))
    reverse = np.asarray(reverse, bool)
    shift = np.asarray(shift, int)
    out = np.where(reverse[:, None], fm.reversed_k(k, closed), k)
    if closed:
        index = (np.arange(k.shape[1]) - shift[:, None]) % k.shape[1]
        out = np.take_along_axis(out, index, axis=1)
    return out


def orient_complex(a, reverse, shift, closed, odd=False):
    """Same reindexing as orient() for points and tangents (tangent is odd)."""
    a = np.atleast_2d(np.asarray(a, complex))
    reverse = np.asarray(reverse, bool)
    shift = np.asarray(shift, int)
    out = np.where(reverse[:, None], a[:, ::-1], a)
    if odd:
        out = out * np.where(reverse[:, None], -1, 1)
    if closed:
        rolled = np.where(reverse[:, None], np.roll(out, 1, axis=1), out)
        index = (np.arange(a.shape[1]) - shift[:, None]) % a.shape[1]
        out = np.take_along_axis(rolled, index, axis=1)
    return out


def audit_models(out, functions, data, alignment, scores, recon):
    """Recompute published held errors and scores from basis.npz and the page arrays."""
    lookup = functions.set_index("segment_id")
    out_rows, worst = [], dict(rmse=0., scores=0.)
    for folder in sorted((out / "models").glob("*/")):
        if not (folder / "reconstruction.csv").is_file():
            continue
        with np.load(folder / "basis.npz", allow_pickle=False) as z:
            table = read_frame(folder / "reconstruction.csv")
            al = read_frame(folder / "alignment.csv")
            sc = read_frame(folder / "scores.csv").set_index(["segment_id", "n_grid", "closed"])
            require(sc.index.is_unique, f"duplicate held scores in {folder}")
            for (closed, n), g in table.groupby(["closed", "n_grid"]):
                g = g[g.rank_rule == "r95"] if (g.rank_rule == "r95").any() else g[g["rank"] == g["rank"].max()]
                row = g.iloc[len(g) // 2]
                prefix = f"{'closed' if closed else 'open'}_{n}_"
                mu, phi, w = z[prefix + "mean"], z[prefix + "phi"], z[prefix + "weights"]
                seg = lookup.loc[row.segment_id]
                a = al[(al.segment_id == row.segment_id) & (al.n_grid == n)
                       & (al.closed == closed)].iloc[0]
                x = orient(data[f"K{n}"][seg.index_global:seg.index_global + 1], [int(a.reverse)],
                           [int(a["shift"])], bool(closed))[0]
                pred_scores = (x - mu) @ (phi * w).T
                rank = int(row["rank"])
                pred = mu + pred_scores[:rank] @ phi[:rank]
                rmse = float(np.sqrt(((pred - x) ** 2) @ w))
                fixed = fm.comparison_basis(n, bool(closed))
                comp = mu + ((x - mu) @ (fixed * w).T)[:rank] @ fixed[:rank]
                fixed_rmse = float(np.sqrt(((comp - x) ** 2) @ w))
                stored = np.asarray(json.loads(sc.loc[(row.segment_id, n, closed), "scores"]), float)
                score_error = float(abs(stored - pred_scores[:len(stored)]).max()) if len(stored) else 0.
                error = max(abs(rmse - float(row.rmse)), abs(fixed_rmse - float(row.fixed_rmse)))
                worst["rmse"] = max(worst["rmse"], error)
                worst["scores"] = max(worst["scores"], score_error)
                out_rows.append(dict(fold=folder.name, n_grid=int(n), closed=int(closed),
                                     segment_id=row.segment_id, rank_rule=row.rank_rule, rank=rank,
                                     rmse_table=float(row.rmse), rmse_recomputed=rmse,
                                     fixed_rmse_recomputed=fixed_rmse, abs_error=error,
                                     scores_max_error=score_error,
                                     status="pass" if max(error, score_error) <= 1e-9 else "fail"))
    frame = pd.DataFrame(out_rows)
    if len(frame):
        frame.to_csv(out / "checks/recompute_folds.csv", index=False)
    return dict(rows=len(frame), max_rmse_error=worst["rmse"], max_scores_error=worst["scores"],
                passed=bool(len(frame) and (frame.status == "pass").all()))


def _font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_modes(out):
    plt = _font()
    z = np.load(out / "models/full_train/basis.npz", allow_pickle=False)
    settings = load(out / "models/full_train/settings.json")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    for r, closed in enumerate((False, True)):
        for c, n in enumerate(GRIDS):
            ax = axes[r, c]
            prefix = f"{'closed' if closed else 'open'}_{n}_"
            if prefix + "phi" not in z.files:
                ax.set_visible(False)
                continue
            w, mu, phi, power = (z[prefix + "weights"], z[prefix + "mean"], z[prefix + "phi"],
                                 z[prefix + "power"])
            u = np.linspace(0, 1, n, endpoint=not closed)
            level = settings["levels"][prefix[:-1]]
            curves = [mu] + [mu + s * np.sqrt(power[j]) * phi[j]
                             for j in range(min(3, len(phi))) for s in (1, -1)]
            lo, hi = np.percentile(np.concatenate(curves), [.5, 99.5])
            ax.plot(u, mu, color="black", lw=1.8, label="训练均值")
            for j in range(min(3, len(phi))):
                sd = np.sqrt(power[j])
                ax.plot(u, mu + sd * phi[j], lw=1.1,
                        label=f"第{j + 1}轴 ±√λ，解释 {power[j] / power.sum():.0%}")
                ax.plot(u, mu - sd * phi[j], lw=1.1, ls="--")
            ax.set_ylim(lo, hi)
            ax.set_title(f"{'闭环' if closed else '开放'} n={n}  N={level.get('n_train')}  "
                         f"秩={level.get('rank')}  r95={level.get('r95')}", fontsize=10)
            ax.set_xlabel("u（弧长比例）")
            ax.set_ylabel("K(u)=Lκ（无量纲）")
            if r == 0 and c == 0:
                ax.legend(fontsize=8, frameon=False)
    z.close()
    fig.suptitle("EXP15 full_train 均值曲率函数与前三轴（描述用，非验证）", fontsize=12)
    fig.tight_layout()
    figure(out, fig, "mean_modes", [out / "models/full_train/basis.npz",
                                    out / "models/full_train/settings.json"],
           "full_train fold, all oriented training segments", "page/sample/segment balanced",
           grids=GRIDS, loop_frame="training medoid", modes=3)


def plot_errors(out, recon):
    plt = _font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), sharex=True)
    for r, closed in enumerate((0, 1)):
        for c, n in enumerate(GRIDS):
            ax = axes[r, c]
            g = recon[(recon.closed == closed) & (recon.n_grid == n) &
                      (recon.rank_rule != "r95") & (recon["rank"] > 0)]
            if not len(g):
                ax.set_visible(False)
                continue
            ranks = sorted(int(r) for r in g["rank"].unique())
            for column, colour, label in (("rmse", "#0059e6", "FPCA 基"),
                                          ("fixed_rmse", "#d02614", "同维固定基")):
                med, lo, hi = [], [], []
                for rank in ranks:
                    values = page_values(g[g["rank"] == rank], column)
                    med.append(np.median(values))
                    lo.append(np.percentile(values, 25))
                    hi.append(np.percentile(values, 75))
                ax.plot(ranks, med, "o-", color=colour, label=label, ms=4)
                ax.fill_between(ranks, lo, hi, color=colour, alpha=.12, lw=0)
            values = page_values(g[g["rank"] == ranks[0]], "mean_rmse")
            ax.axhline(np.median(values), color="#444444", ls="--", lw=1.2, label="均值函数")
            ax.set_xscale("log", base=2)
            ax.set_xticks(ranks, [str(r) for r in ranks])
            ax.set_title(f"{'闭环' if closed else '开放'} n={n}  留页段数={len(g[g['rank'] == ranks[0]])}  "
                         f"页数={g.page_id.nunique()}", fontsize=10)
            ax.set_xlabel("保留项数")
            ax.set_ylabel("留页 K RMSE 的跨页中位数（页内标签等权）")
            if r == 0 and c == 0:
                ax.legend(fontsize=8, frameon=False)
    fig.suptitle("EXP15 留页函数误差随秩变化（17 折固定预测，阴影为页间 IQR）", fontsize=12)
    fig.tight_layout()
    figure(out, fig, "error_by_rank", [out / "tables/reconstruction.csv"],
           "held segments of the page folds, fixed ranks only",
           "page = equal-weight median over labels of label medians", grids=GRIDS, ranks=RANKS)


def plot_unstable(out, modes, summary):
    plt = _font()
    z = np.load(out / "models/full_train/basis.npz", allow_pickle=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for r, closed in enumerate((0, 1)):
        kind = "closed" if closed else "open"
        prefix = kind + "_128_"
        u = np.linspace(0, 1, 128, endpoint=not closed)
        for c in range(4):
            ax = axes[r, c]
            if prefix + "phi" not in z.files or len(z[prefix + "phi"]) <= c:
                ax.set_visible(False)
                continue
            phi = z[prefix + "phi"]
            for rep, axis, mode in zip(modes.get(kind + "_replicate", []), modes.get(kind + "_axis", []),
                                       modes.get(kind + "_phi", [])):
                if axis == c:
                    ax.plot(u, mode, color="#9aa7b4", lw=.7, alpha=.35)
            ax.plot(u, phi[c], color="black", lw=1.8)
            s = summary[(summary.closed == closed) & (summary.axis == c + 1)]
            dot = float(s.median_abs_dot.iloc[0]) if len(s) and pd.notna(s.median_abs_dot.iloc[0]) else np.nan
            angle = s.median_principal_angle_rad.iloc[0] if len(s) else np.nan
            ax.set_title(f"{'闭环' if closed else '开放'} 第{c + 1}轴  |cos|中位={dot:.3f}"
                         + (f"  子空间角={np.degrees(angle):.1f}°" if pd.notna(angle) else ""),
                         fontsize=10)
            ax.set_xlabel("u")
            ax.set_ylabel("Φ(u)")
    z.close()
    fig.suptitle("EXP15 页块重抽样轴稳定性（灰：各次重拟合，已对齐符号与闭环相位；黑：full_train）",
                 fontsize=12)
    fig.tight_layout()
    figure(out, fig, "unstable_modes",
           [out / "arrays/bootstrap_modes.npz", out / "tables/axis_stability.csv"],
           "first four axes of the 128-point functions, all valid replicates",
           "one line per page-block refit", grids=[128], axes_shown=4)


def plot_replay(out, functions, data, recon, scores):
    plt = _font()
    t = recon[(recon.n_grid == 128) & (recon.closed == 0)]
    chosen = []
    if len(t):
        r95 = t[t.rank_rule == "r95"] if (t.rank_rule == "r95").any() else t[t["rank"] == t["rank"].max()]
        fold = page_values(r95, "gain_mean").sort_values().index[len(page_values(r95, "gain_mean")) // 2]
        g = r95[r95.page_id == fold]
        chosen += [("最近中位", g.iloc[(g.gain_mean - g.gain_mean.median()).abs().argsort().iloc[0]]),
                   ("尾部误差", g.loc[g.rmse.idxmax()]), ("失败/反向", g.loc[g.gain_mean.idxmin()])]
        rev = scores[(scores.n_grid == 128) & (scores.closed == 0) & (scores.reverse == 1)
                     & scores.segment_id.isin(g.segment_id)]
        if len(rev):
            chosen.append(("弦向反向", g[g.segment_id == rev.segment_id.iloc[0]].iloc[0]))
    loops = recon[(recon.n_grid == 128) & (recon.closed == 1) & (recon.rank_rule == "r95")]
    if len(loops):
        chosen += [("闭环中位", loops.iloc[(loops.gain_mean - loops.gain_mean.median()).abs().argsort().iloc[0]]),
                   ("闭环尾部", loops.loc[loops.rmse.idxmax()]),
                   ("闭环失败", loops.loc[loops.gain_mean.idxmin()])]
    chosen = chosen[:6]
    if not chosen:
        return
    lookup = functions.set_index("segment_id")
    cache = {}
    fig, axes = plt.subplots(2, len(chosen), figsize=(3.4 * len(chosen), 7.2), squeeze=False)
    members = []
    for c, (role, row) in enumerate(chosen):
        fold = row.fold
        if fold not in cache:
            cache[fold] = (np.load(out / "models" / fold / "basis.npz", allow_pickle=False),
                           read_frame(out / "models" / fold / "alignment.csv"))
        z, al = cache[fold]
        closed, n, rank = bool(row.closed), 128, int(row["rank"])
        prefix = f"{'closed' if closed else 'open'}_{n}_"
        mu, phi, w = z[prefix + "mean"], z[prefix + "phi"], z[prefix + "weights"]
        seg = lookup.loc[row.segment_id]
        a = al[(al.segment_id == row.segment_id) & (al.n_grid == n) & (al.closed == row.closed)].iloc[0]
        rev, off = [int(a.reverse)], [int(a["shift"])]
        x = orient(data[f"K{n}"][seg.index_global:seg.index_global + 1], rev, off, closed)[0]
        xy = orient_complex(data["xy"][seg.index_global:seg.index_global + 1], rev, off, closed)[0]
        tan = orient_complex(data["tangent"][seg.index_global:seg.index_global + 1], rev, off, closed, True)[0]
        truth = (xy - xy[0]) / seg.length
        if closed:
            truth = np.r_[truth, truth[0]]
        theta = np.angle(tan[0])
        pred = mu + (((x - mu) @ (phi * w).T)[:rank]) @ phi[:rank]
        path, native = fm.replay(pred, [theta], closed)[0], fm.replay(x, [theta], closed)[0]
        u = np.linspace(0, 1, n, endpoint=not closed)
        top, bottom = axes[0, c], axes[1, c]
        top.plot(u, x, color="#555555", lw=1.3, label="被测 K")
        top.plot(u, pred, color="#0059e6", lw=1.1, label=f"{rank} 项重构")
        top.plot(u, mu, color="#999999", lw=.8, ls="--", label="训练均值")
        top.set_title(f"{role}  {seg.label}  {seg.page_id}\nL={seg.length:.0f}px  "
                      f"RMSE={row.rmse:.3f}  增益={row.gain_mean:.3f}", fontsize=9)
        top.legend(fontsize=7, frameon=False)
        bottom.plot(truth.real, truth.imag, color="#555555", lw=2.2, label="真实中心线")
        bottom.plot(native.real, native.imag, color="black", lw=1, ls=":", label="原始 K 回放")
        bottom.plot(path.real, path.imag, color="#0059e6", lw=1.2, label="重构 K 回放")
        bottom.plot(truth[0].real, truth[0].imag, "o", color="#d02614", ms=4)
        bottom.set_aspect("equal")
        bottom.set_xlabel(r"$(r-r_0)/L$")
        bottom.set_title(f"位置RMSE={row.position_rmse:.4f}  原始={row.original_position_rmse:.4f}"
                         + (f"  缺口={row.closure_gap:.4f}" if closed else ""), fontsize=9)
        if c == 0:
            bottom.legend(fontsize=7, frameon=False)
        members.append(dict(role=role, fold=fold, segment_id=row.segment_id, sample_id=row.sample_id,
                            label=seg.label, page_id=seg.page_id, closed=int(closed), rank=rank,
                            rmse=float(row.rmse), gain_mean=float(row.gain_mean),
                            basis=f"models/{fold}/basis.npz", array=f"arrays/{seg.page_id}.npz"))
    for z, _ in cache.values():
        z.close()
    fig.suptitle(r"EXP15 留页曲率函数与中心线回放（统一初值 $\theta_0$、$r_0$；闭环为训练 medoid 相位）", fontsize=12)
    fig.tight_layout()
    figure(out, fig, "curve_replay",
           [out / "tables/reconstruction.csv", out / "tables/functions.csv"],
           members, "one held segment per panel; nearest median, tail, failure, reversed chord",
           n_grid=128, initial_condition="held segment start tangent and position")


def make_report(out, checks, settings, held, axis):
    s = checks["segments"]
    lines = [f"# EXP15 无量纲曲率函数与 FPCA（{'试跑' if settings['pilot'] else '训练页'}）", "",
             f"运行 `{settings['run_id']}`，来源 `{settings['a_folder']}`，按训练页留出，"
             f"折内确定方向、均值、权重与基。主尺度 σ=1.5 采样点，峰值死区 {settings['deadband']:.6f} px⁻¹，"
             f"网格 {list(GRIDS)}。", "",
             "## 数据与覆盖", "",
             f"A 合格段 {s['raw']} 条（{s['samples']} 例，{s['pages']} 页），开放 {s['open']}、闭环 {s['closed']}。"
             f"方向唯一可用于拟合的段在 full_train 为 {s['usable_full_train']} 条；"
             f"各折留页回放共 {s['held_rows']} 行（含网格与秩）。"
             f"标签层：高覆盖 {checks['coverage_layers'].get('high', 0)}、主层 {checks['coverage_layers'].get('main', 0)}、"
             f"放宽 {checks['coverage_layers'].get('relaxed', 0)}、不足 {checks['coverage_layers'].get('insufficient', 0)}。"
             "逐项见 `tables/coverage.csv`、`tables/exceptions.csv`、`tables/failed.csv`。", ""]
    if checks["exceptions"]:
        lines += [f"异常 {checks['exceptions']} 条：弦长/L<0.1 的不可定向段只保留不变量，闭环相位并列的段不进入拟合。", ""]
    a = checks["analytic"]
    lines += ["## 数值验收", "",
              f"解析夹具（运行内复算）：直线 K 最大 {a['line_K_max_abs']:.1e}，圆 K 误差 {a['circle_K_max_abs']:.1e}，"
              f"闭环缺口 {a['circle_closure_gap']:.1e}，两次反向 {a['reverse_twice_max_abs']:.1e}，"
              f"等比缩放 {a['scale_invariance_max_abs']:.1e}，固定基正交 {a['fixed_basis_orthonormality']:.1e}，"
              f"通过={a['passed']}。", "",
              f"全部 {checks['fold_audit']['levels']} 个折层：满秩重构最大误差 {checks['fold_audit']['full_error']:.2e}，"
              f"ΦᵀWΦ 最大偏差 {checks['fold_audit']['orthogonality']:.2e}，训练误差随秩最大增量 "
              f"{checks['fold_audit']['max_error_increase']:.2e}。折模型回算 {checks['recompute_folds']['rows']} 行，"
              f"最大误差 {checks['recompute_folds']['max_rmse_error']:.2e}，状态 {checks['recompute_folds']['status']}。"
              f"EXP06 结点独立复算 {checks['recompute']['n']} 例，最大误差 {checks['recompute']['max_error']:.2e}。", ""]
    lines += ["## 留页重构与压缩收益", ""]
    if len(held):
        lines += ["|闭环|n|秩|基线|留页段|页|页中位增益|IQR|95% 页块区间|正向页|反向页|结论|",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in held.itertuples():
            if r.rank_rule == "r95":
                continue
            verdict = "有压缩收益" if r.lower_bound_positive else ("反向" if r.page_median < 0 else "区间含零")
            lines.append(f"|{r.closed}|{r.n_grid}|{r.rank}|{r.baseline}|{r.n_held}|{r.n_pages}|"
                         f"{r.page_median:.4f}|{r.page_iqr[0]:.4f}–{r.page_iqr[1]:.4f}|"
                         f"{r.interval[0]:.4f}–{r.interval[1]:.4f}|{r.positive_pages}|{r.reverse_pages}|{verdict}|")
        lines += ["", "增益 = 基线误差 − FPCA 误差，按页内标签等权中位数再跨页中位数；区间为固定折预测的页块 bootstrap。"
                  "r95 行见 `tables/held_summary.csv`。", ""]
    else:
        lines += ["没有可用的留页重构行。", ""]
    lines += ["## 采样网格与尺度对照", "",
              "`tables/measurement.csv` 给出各扰动与跨页距离的 Q；`tables/pairs.csv` 保存原路径共同有效区间上的 "
              "∫|K| 与无向 L² 距离。64 与 256 点为对照，结论以 128 点为主。", "",
              "## 轴稳定性", ""]
    if len(axis):
        lines += ["|闭环|轴|有效重抽样|\\|cos\\|中位|≥0.9 比例|子空间角(°)|可单独解释|", "|---|---|---|---|---|---|---|"]
        for r in axis.itertuples():
            angle = (f"{np.degrees(r.median_principal_angle_rad):.1f}"
                     if pd.notna(r.median_principal_angle_rad) else "—")
            dot = f"{r.median_abs_dot:.3f}" if pd.notna(r.median_abs_dot) else "—"
            share = "—" if pd.isna(r.share_above_0_9) else f"{r.share_above_0_9:.2f}"
            lines.append(f"|{r.closed}|{r.axis}|{r.n_valid}/{r.n_replicates}|{dot}|{share}|{angle}|"
                         f"{'是' if r.interpretable else '否'}|")
        lines += ["", f"有效重抽样比例最低为 {checks['bootstrap']['min_valid_fraction']}，"
                  f"要求 ≥{checks['bootstrap']['required']}；状态 {checks['bootstrap']['status']}。"
                  "近重根轴按子空间主角度比较，不单独解释。", ""]
    else:
        lines += ["没有页块重抽样结果。", ""]
    lines += ["## 原生视觉复核", "",
              f"{checks.get('native_visual_review', 'pending')}。待原生查看 `figures/` 四张图及同名 JSON 来源后，"
              "用 `src.m5.functional.record_visual_review` 登记并刷新 `checks.json`、`done.json`。", "",
              "## 限制", "",
              "- 留页投影使用被测曲线自身，属于重构实验，不是从字形预测曲率。",
              "- 闭环相位由训练折 medoid 决定，相位并列的段不进入拟合；不同折的函数得分不能直接堆叠，须连同 basis_id 与方向约定使用。",
              "- 各折训练集重叠，区间只描述现有折预测的页间变化，不是独立试验。", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf8")


def _record(path, root, role, source=""):
    path = Path(path)
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        try:
            rel = Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
            source = source or "base"
        except ValueError:
            rel = path.resolve().as_posix()
            source = source or "external_fixture"
    return dict(path=rel, role=role, source=source, bytes=path.stat().st_size, sha256=digest(path))


def finish(root, out, checks, settings, inputs, pilot):
    save(out / "checks.json", _clean(checks))
    if pilot or checks["status"] != "passed":
        return
    code = [dict(path=p.as_posix(), sha256=digest(p)) for p in [Path("src/m5") / n for n in CODE]]
    outputs = [_record(p, root, "experiment_output") for p in sorted(out.rglob("*"))
               if p.is_file() and p.name != "done.json"]
    save(out / "done.json", dict(
        status="passed", finished=now(), pilot=False, config_sha256=digest(root / "config.json"),
        inputs=inputs, outputs=outputs, code=code,
        git=dict(head=git("rev-parse", "HEAD"), status=git("status", "--short")),
        conclusion=_clean(checks.get("conclusion", {})),
        native_visual_review=checks.get("native_visual_review", "pending")))


def record_visual_review(root, decisions, summary, pilot=False):
    """Attach native inspection of the four figures without touching numerical outputs.

    decisions: rows with figure, key, sample_id, issue, disposition (one per panel/cell).
    """
    root, _, out = folders(root, pilot)
    table = out / "checks/visual_review.csv" if pilot else root / "checks" / NAME / "visual_review.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decisions, columns=["figure", "key", "sample_id", "issue", "disposition"]).to_csv(
        table, index=False)
    checks = load(out / "checks.json")
    checks["native_visual_review"] = summary
    checks["visual_review_rows"] = len(decisions)
    inputs = load(out / "done.json")["inputs"] if (out / "done.json").is_file() else []
    for decision in decisions:
        path = out / "figures" / (Path(decision["figure"]).stem + ".json")
        if path.is_file():
            data = load(path)
            data.update(native_visual_review=summary, visual_issue=decision.get("issue", ""))
            save(path, data)
    with (out / "report.md").open("a", encoding="utf8") as stream:
        stream.write(f"\n## 原生视觉复核\n\n{summary}。逐项记录见 `{table.relative_to(root).as_posix()}`。\n")
    finish(root, out, checks, load(out / "settings.json"), inputs, pilot)


def run(root, base, pilot=False):
    root, a, out = folders(root, pilot)
    base = Path(base)
    require(Path(load(root / "source.json")["base"]).resolve() == base.resolve(), "base mismatch")
    require(not (out / "done.json").exists(), "sealed experiment")
    config = load(root / "config.json")
    started = now()
    for d in ("", "tables", "arrays", "models", "figures", "checks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    pd.DataFrame([], columns=FAILED).to_csv(out / "tables/failed.csv", index=False)
    seg, matches = stage_inputs(root, a)
    if pilot:
        pilot_segments = root / "tmp/a_reliability/pilot/tables/segments.csv"
        require(pilot_segments.is_file(), "A pilot segment whitelist missing")
        pilot_ids = set(read_frame(pilot_segments).sample_id)
        seg = seg[seg.sample_id.isin(pilot_ids)].copy()
        require(len(seg) > 0, "pilot has no exact segments")
    floor = float(load(base / "exp06_curvature/noise_floor.json")["1.5"]["deadband"])
    refits = 20 if pilot else int(config["refits"])
    draws = 200 if pilot else int(config["bootstrap"])
    failed = []
    analytic = analytic_checks()
    functions, data, extracted = extract(root, a, out, seg, matches, base, pilot, floor, failed)
    settings = dict(experiment=NAME, run_id=root.name, pilot=bool(pilot), started=started,
                    config_sha256=digest(root / "config.json"),
                    a_folder=a.resolve().relative_to(root.resolve()).as_posix(),
                    base=base.as_posix(), grids=list(GRIDS), scales=list(SCALES), deadband=floor,
                    folds="leave one training page out; full_train descriptive only",
                    orientation="open: right half-plane, vertical up, chord/L<0.1 invariant only; "
                                "closed: training medoid, reversal and all shifts, no mirror",
                    weighting="equal pages, equal samples within page, equal segments within sample",
                    ranks=[*RANKS, "r95"], axis_threshold=float(config["fpca"]["axis"]),
                    bootstrap_draws=draws, refits=refits, refit_batch=20, seed=59,
                    recompute_ids=sorted(extracted["selected"]), pages=extracted["pages"],
                    samples=int(functions.sample_id.nunique()), segments=int(len(functions)))
    folds = [*sorted(functions.page_id.unique()), "full_train"]
    shards = fit_folds(root, out, functions, data, pilot, folds, failed)
    bootstrap(root, out, functions, data, pilot, refits, failed)
    t = out / "tables"
    alignment = read_frame(t / "alignment.csv") if (t / "alignment.csv").is_file() else pd.DataFrame(
        columns=["fold", "segment_id", "n_grid", "closed", "label", "usable", "reverse", "shift"])
    if len(alignment):
        alignment = alignment.drop(columns=[c for c in ("label",) if c in alignment]).merge(
            functions[["segment_id", "label"]], on="segment_id", how="left", validate="m:1")
    scores = read_frame(t / "scores.csv") if (t / "scores.csv").is_file() else pd.DataFrame()
    recon = read_frame(t / "reconstruction.csv") if (t / "reconstruction.csv").is_file() else pd.DataFrame(
        columns=["closed", "n_grid", "rank_rule", "rank", "page_id", "label", "rmse", "gain_mean"])
    stability_table = read_frame(t / "axis_stability.csv") if (t / "axis_stability.csv").is_file() else None
    exceptions = rows(t / "exceptions.csv") if (t / "exceptions.csv").is_file() else []
    fold_exceptions(out, folds, exceptions)
    pd.DataFrame(exceptions, columns=EXCEPTIONS).to_csv(t / "exceptions.csv", index=False)
    pd.DataFrame(failed, columns=FAILED).to_csv(t / "failed.csv", index=False)
    held = held_summary(recon, draws, {}) if len(recon) else pd.DataFrame()
    if len(held):
        held.to_csv(t / "held_summary.csv", index=False)
    axis = axis_summary(stability_table)
    if len(axis):
        axis.to_csv(t / "axis_stability_summary.csv", index=False)
    coverage = coverage_table(functions, alignment, config)
    coverage.to_csv(t / "coverage.csv", index=False)
    models_audit = audit_models(out, functions, data, alignment, scores, recon)
    levels = [level for folder in shards for level in load(folder / "settings.json")["levels"].values()
              if "full_error" in level]
    recompute = extracted["recompute"]
    valid = [len(g[np.isfinite(g.abs_dot.astype(float))]) / len(g)
             for _, g in stability_table.groupby(["closed", "replicate"])] if stability_table is not None else []
    bootstrap_status = ("no_support" if not valid else
                        "sufficient" if min(valid) >= config["min_valid_fraction"] else "insufficient")
    if len(functions):
        plot_modes(out)
        plot_errors(out, recon)
        if stability_table is not None and (out / "arrays/bootstrap_modes.npz").is_file():
            with np.load(out / "arrays/bootstrap_modes.npz", allow_pickle=False) as z:
                plot_unstable(out, {k: z[k] for k in z.files}, axis)
        plot_replay(out, functions, data, recon, scores)
    layers = coverage[coverage.scope == "label"].layer.value_counts().to_dict()
    full_align = alignment[alignment.fold == "full_train"] if len(alignment) else alignment
    checks = dict(
        status="passed" if not failed else "failed", pilot=bool(pilot), started=started, finished=now(),
        pages=int(functions.page_id.nunique()), folds=len(folds),
        segments=dict(raw=int(len(functions)), samples=int(functions.sample_id.nunique()),
                      pages=int(functions.page_id.nunique()),
                      open=int((functions.closed == 0).sum()), closed=int((functions.closed == 1).sum()),
                      usable_full_train=int(full_align.usable.sum()) if len(full_align) else 0,
                      held_rows=int(len(recon))),
        coverage_layers={k: int(v) for k, v in layers.items()},
        exceptions=len(exceptions), failed=len(failed), analytic=analytic,
        fold_audit=dict(levels=len(levels),
                        full_error=max((x["full_error"] for x in levels), default=None),
                        orthogonality=max((x["orthogonality"] for x in levels), default=None),
                        max_error_increase=max((x["max_error_increase"] for x in levels), default=None),
                        leakage="sample ids asserted disjoint in every fold"),
        recompute_folds=dict(models_audit, status="pass" if models_audit["passed"] else "fail"),
        recompute=dict(n=len(recompute),
                       max_error=max((float(r["max_error"]) for r in recompute), default=None)),
        bootstrap=dict(replicates=refits, draws=draws, status=bootstrap_status,
                       min_valid_fraction=min(valid) if valid else None,
                       required=float(config["min_valid_fraction"])),
        held_gain=dict(
            compression_benefit=[dict(closed=int(r.closed), n_grid=int(r.n_grid), rank_rule=r.rank_rule,
                                      rank=int(r.rank), interval=r.interval)
                                 for r in held.itertuples() if r.baseline == "mean" and r.lower_bound_positive],
            better_than_fixed=[dict(closed=int(r.closed), n_grid=int(r.n_grid), rank_rule=r.rank_rule,
                                    rank=int(r.rank), interval=r.interval)
                               for r in held.itertuples() if r.baseline == "fixed" and r.lower_bound_positive]),
        axis_interpretable=[dict(closed=int(r.closed), axis=int(r.axis), median_abs_dot=r.median_abs_dot)
                            for r in axis.itertuples() if r.interpretable],
        conclusion=dict(status="exploratory_training_pages_only",
                        compression_benefit=bool(len(held) and (held.lower_bound_positive
                                                                & (held.baseline == "mean")).any()),
                        better_than_fixed=bool(len(held) and (held.lower_bound_positive
                                                              & (held.baseline == "fixed")).any()),
                        stable_axes=int(((axis.valid_fraction >= config["min_valid_fraction"])
                                         & (axis.median_abs_dot >= config["fpca"]["axis"])).sum()) if len(axis) else 0),
        native_visual_review="pending")
    save(out / "settings.json", _clean(settings))
    make_report(out, checks, settings, held, axis)
    inputs = [_record(root / "config.json", root, "experiment_input"),
              _record(root / "inputs/train_ids.csv", root, "experiment_input"),
              _record(a / "tables/segments.csv", root, "experiment_input"),
              _record(a / "tables/variants.csv", root, "experiment_input"),
              _record(a / "tables/matches.csv", root, "experiment_input"),
              _record(base / "exp06_curvature/noise_floor.json", root, "experiment_input")]
    inputs += [_record(p, root, "experiment_input") for p in extracted["selected"].values() if p.is_file()]
    finish(root, out, checks, settings, inputs, pilot)
    if failed:
        raise ValueError(f"{len(failed)} EXP15 shard(s) failed; see {out / 'tables/failed.csv'}")
    return checks
