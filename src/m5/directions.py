"""EXP17 axial inclination, direction fields and axial-mixture models."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import axial
from .folds import intervals, read_frame, splits
from .io import digest, load, require, save
from .matching import q_tables
from .plots import figure
from .reliability import load_branches


META = ["sample_id", "page_id", "label", "character_type", "size_bin"]
LOCAL = ["segment_id", "branch_id", "closed", "length", "step", "start", "stop"]


def angle_weights(branch, start, stop, closed):
    index = np.arange(int(start), int(stop))
    tangent = branch["tangent"][index]
    theta = np.arctan2(tangent[:, 1], tangent[:, 0]) % np.pi
    weight = np.full(len(index), float(branch["step"]))
    if not closed:
        weight[[0, -1]] *= 0.5
    return index, theta, weight


def stats_all(theta, weight):
    """Conditional offsets at the preregistered 15/20/25 degree windows."""
    theta, weight = np.asarray(theta, float), np.asarray(weight, float)
    out = axial.stats(theta, weight)
    signs = []
    for window in (15, 25):
        for key, angle in (("horizontal", 0), ("vertical", np.pi/2)):
            x = axial.wrap(theta-angle)
            ok = np.abs(x) <= np.radians(window)+1e-12
            mu, r, _ = axial.moment(x[ok], weight[ok])
            out[f"{key}_{window}"], out[f"{key}_{window}_R2"] = mu, r
            out[f"{key}_{window}_length"] = weight[ok].sum()
    for window, key in ((15, "horizontal_15"), (20, "horizontal"), (25, "horizontal_25")):
        mu = out[key]
        if np.isfinite(mu) and out[key+"_length"] > 0 and abs(mu) > 1e-12:
            signs.append(int(np.sign(mu)))
    out["horizontal_three_window_same"] = int(len(signs) == 3 and len(set(signs)) == 1)
    return out


def segment_row(row, branch):
    index, theta, weight = angle_weights(branch, row["start"], row["stop"], bool(row["closed"]))
    values = stats_all(theta, weight)
    return dict(row, **values, theta=json.dumps(theta.tolist()),
                weight=json.dumps(weight.tolist())), index, theta, weight


def sample_grid(points, theta, weight, shape, n):
    """Integrate each line piece into original tight-box cells (top row origin)."""
    p = points[:-1]
    q = points[1:]
    length = np.linalg.norm(q-p, axis=1)
    theta = np.arctan2(q[:, 1]-p[:, 1], q[:, 0]-p[:, 0]) % np.pi
    u, v = (p+0.5)/shape[1], (-p+0.5)/shape[0]
    u1, v1 = (q+0.5)/shape[1], (-q+0.5)/shape[0]
    cell = axial.grid(np.stack([u[:, 0], v[:, 1]], axis=1),
                      np.stack([u1[:, 0], v1[:, 1]], axis=1), theta, length, n)
    mass = cell[:, 0]
    total = mass.sum()
    if total <= 0:
        return np.column_stack([np.zeros(n*n), np.full((n*n, 2), np.nan), np.zeros(n*n)])
    resultant = np.hypot(cell[:, 1], cell[:, 2])/np.maximum(mass, 1e-300)
    axis = np.arctan2(cell[:, 2], cell[:, 1])/2
    resultant[mass <= 0] = np.nan
    axis[mass <= 0] = np.nan
    return np.column_stack([mass/total, resultant, axis, mass])


def combine_grids(blocks, n):
    """Sum line mass and axial vectors before deriving sample-level R2 and axis."""
    if not blocks:
        raise ValueError("no grid blocks")
    a = np.stack(blocks)
    mass = a[:, :, 3].sum(axis=0)
    present = a[:, :, 3] > 0
    r = np.where(present, a[:, :, 1], 0.)
    angle = np.where(present, a[:, :, 2], 0.)
    cosine = np.sum(a[:, :, 3]*r*np.cos(2*angle), axis=0)
    sine = np.sum(a[:, :, 3]*r*np.sin(2*angle), axis=0)
    total = mass.sum()
    share = mass/total if total > 0 else np.zeros(n*n)
    resultant = np.full(n*n, np.nan)
    axis = np.full(n*n, np.nan)
    ok = mass > 0
    resultant[ok] = np.hypot(cosine[ok], sine[ok])/mass[ok]
    axis[ok] = np.arctan2(sine[ok], cosine[ok])/2
    if abs(mass.sum()-sum(np.sum(b[:, 3]) for b in blocks)) > 1e-8:
        raise ArithmeticError("combined grid mass")
    return np.column_stack([share, resultant, axis, mass])


def numeric(frame, key):
    return np.concatenate([np.array(json.loads(v), float) for v in frame[key]])


def balanced_weights(frame):
    """Equal pages, then samples within page, then segments within sample."""
    if not len(frame):
        return np.array([])
    pages = frame.page_id.nunique()
    samples = frame.groupby("page_id").sample_id.transform("nunique")
    segments = frame.groupby(["page_id", "sample_id"]).segment_id.transform("size")
    rows = 1./(pages*samples*segments)
    return np.concatenate([np.asarray(json.loads(r.theta), float)*0 +
                           np.asarray(json.loads(r.weight), float)/sum(json.loads(r.weight))*w
                           for r, w in zip(frame.itertuples(), rows)])


def _hist(theta, weight, bins=180):
    edges = np.linspace(0, np.pi, bins+1)
    mass, _ = np.histogram(theta, bins=edges, weights=weight)
    centres = (edges[:-1]+edges[1:])/2
    return centres, mass


def fit_models(theta, weight, units=None):
    centres, mass = _hist(theta, weight)
    if mass.sum() <= 0:
        return None
    models = dict(uniform=dict(mu=[0.], k=[0.], mix=[1.], converged=True, iterations=0))
    for components in (1, 2):
        models[f"mixture{components}"] = axial.fit(centres, mass, components)
    # Page/sample/segment weights sum to one. AIC needs a sample-size scale;
    # use the Kish effective sample size of those normalized weights.
    units = weight if units is None else units
    normalized = np.asarray(units, float) / np.sum(units)
    effective_n = float(1 / np.sum(normalized**2))
    parameters = dict(uniform=0, mixture1=2, mixture2=5)
    for name, model in models.items():
        if name == "uniform":
            mean_ll = -np.log(np.pi)
        else:
            mean_ll = float(np.sum(mass * axial.log_mix(centres, model)) / mass.sum())
        model["mean_log_likelihood"] = mean_ll
        model["effective_n"] = effective_n
        model["log_likelihood"] = effective_n * mean_ll
        model["free_parameters"] = parameters[name]
        model["aic"] = 2 * parameters[name] - 2 * model["log_likelihood"]
    return models


def _scores(theta, weight, models):
    return {name: (np.log(np.pi) if name == "uniform" else
                   -float(np.sum(weight*axial.log_mix(theta, model))/weight.sum()))
            for name, model in models.items()}


def _center(theta, weight):
    return axial.moment(theta, weight)[:2]


def _error(a, b):
    if not np.isfinite(a) or not np.isfinite(b):
        return np.nan
    return abs(axial.wrap(a-b))


def _page_values(frame, column):
    return frame.groupby(["page_id", "label"])[column].median().groupby("page_id").median()


def _q_tables(a, out, samples):
    """Direction-specific measurement ratios from A's common-arc axial pairs."""
    variants = read_frame(a/"tables/variants.csv")
    exact = variants.loc[variants.method == "exact", ["sample_id", "label", "page_id", "size_bin"]]
    primary = samples[["sample_id", "axis"]].rename(columns={"axis": "value"})
    primary["scale"] = "1.5"
    exact = exact.merge(primary, on="sample_id", how="left", validate="1:1")
    changes = read_frame(a/"tables/paired_changes.csv")
    changes = changes[changes.feature == "axis"].copy()
    stats, cross, pairs = q_tables(exact.to_dict("records"), changes.to_dict("records"), axial=True)
    for name, records in (("measurement", stats), ("cross_pairs", cross), ("paired_support", pairs)):
        pd.DataFrame(records or [], columns=list(records[0]) if records else ["method"]).to_csv(
            out/"tables"/f"{name}.csv", index=False)
    changes.to_csv(out/"tables/paired_changes.csv", index=False)
    exact.to_csv(out/"tables/primary.csv", index=False)


def run(root, base, pilot=False):
    root = Path(root)
    source = root/"tmp/a_reliability/pilot" if pilot else root/"a_reliability"
    out = root/"tmp/exp17_direction/pilot" if pilot else root/"exp17_direction"
    require(not (out/"done.json").exists(), "sealed experiment")
    for d in ["tables", "arrays", "models", "figures", "checks"]:
        (out/d).mkdir(parents=True, exist_ok=True)
    segments = read_frame(source/"tables/segments.csv")
    exact = segments[(segments.method == "exact") & (segments.scale.astype(str) == "1.5") &
                     (segments.eligible == 1) & (segments.direction_eligible == 1)].copy()
    require(len(exact) > 0, "no eligible direction segments")
    rows, raw = [], defaultdict(list)
    page_arrays = defaultdict(list)
    page_fields = defaultdict(dict)
    cache = {}
    for row in exact.to_dict("records"):
        sid = row["sample_id"]
        if sid not in cache:
            with np.load(source/row["array_path"], allow_pickle=False) as z:
                cache[sid] = (load_branches(z), z["mask"].shape)
        branches, shape = cache[sid]
        branch = branches[int(row["branch_id"])]
        values, index, theta, weight = segment_row(row, branch)
        rows.append(values)
        raw[sid].append((branch["points"][index], theta, weight, bool(row["closed"])))
    table = pd.DataFrame(rows)
    table.to_csv(out/"tables/segment_angles.csv", index=False)
    sample_rows = []
    for sid, parts in raw.items():
        theta = np.concatenate([p[1] for p in parts])
        weight = np.concatenate([p[2] for p in parts])
        meta = exact[exact.sample_id == sid].iloc[0]
        sample_rows.append(dict(sample_id=sid, page_id=meta.page_id, label=meta.label,
                                character_type=meta.character_type, size_bin=meta.size_bin,
                                segment_count=len(parts), **stats_all(theta, weight)))
    samples = pd.DataFrame(sample_rows)
    samples.to_csv(out/"tables/sample_angles.csv", index=False)
    for sid, parts in raw.items():
        meta = exact[exact.sample_id == sid].iloc[0]
        arrays = {}
        for n in (3, 5):
            blocks = [sample_grid(np.vstack([p,p[0]]) if closed else p, t, w, cache[sid][1], n)
                      for p, t, w, closed in parts]
            arrays[f"grid{n}"] = combine_grids(blocks, n)
        page_fields[meta.page_id][sid] = arrays
        page_arrays[meta.page_id].append(sid)
    for pid, fields in page_fields.items():
        np.savez(out/"arrays"/f"{pid}.npz",
                 **{f"{sid}_{k}": v for sid, values in fields.items() for k, v in values.items()})
    grid_rows = []
    for pid, ids in page_arrays.items():
        with np.load(out/"arrays"/f"{pid}.npz", allow_pickle=False) as z:
            for sid in ids:
                meta = exact[exact.sample_id == sid].iloc[0]
                for n in (3, 5):
                    g = z[f"{sid}_grid{n}"]
                    for cell, (share, resultant, axis, mass) in enumerate(g):
                        grid_rows.append(dict(sample_id=sid, page_id=pid, label=meta.label,
                                              character_type=meta.character_type, size_bin=meta.size_bin,
                                              grid=n, cell=cell, row=cell//n, col=cell%n,
                                              length_share=share, R2=resultant, axis=axis, mass=mass))
    pd.DataFrame(grid_rows).to_csv(out/"tables/grid.csv", index=False)
    page_offsets = []
    for window in (15, 20, 25):
        key = "horizontal" if window == 20 else f"horizontal_{window}"
        for (pid, kind), g in samples.groupby(["page_id", "character_type"]):
            ok = np.isfinite(g[key]) & (g[key+"_length"] > 0)
            if not ok.any():
                continue
            mu, r = _center(g.loc[ok, key].to_numpy(), g.loc[ok, key+"_length"].to_numpy())
            page_offsets.append(dict(page_id=pid, character_type=kind, window=window,
                horizontal_offset=mu, horizontal_offset_deg=np.degrees(mu), R2=r,
                samples=int(ok.sum()), length=float(g.loc[ok, key+"_length"].sum())))
    offsets = pd.DataFrame(page_offsets)
    offsets.to_csv(out/"tables/page_offsets.csv", index=False)
    fits, held = [], []
    for fold, train, test in splits(table):
        if not test.any() and fold != "full_train":
            continue
        bw = balanced_weights(table[train])
        all_theta = numeric(table[train], "theta")
        counts = table[train].drop_duplicates("sample_id").groupby("page_id").size()
        models = fit_models(all_theta, bw, np.repeat(1./counts.values, counts.values))
        if models is None:
            continue
        folder = out/"models"/fold
        folder.mkdir(parents=True, exist_ok=True)
        save(folder/"mixture.json", dict(fold=fold, train_pages=sorted(set(table.page_id[train])),
                                         weighting="page/sample/segment; arc length within segment",
                                         models=models))
        eligible = [name for name, model in models.items() if model["converged"]]
        selected = min(eligible, key=lambda k: models[k]["aic"])
        for name, model in models.items():
            fits.append(dict(fold=fold, model=name, log_likelihood=model["log_likelihood"],
                             mean_log_likelihood=model["mean_log_likelihood"],
                             effective_n=model["effective_n"], free_parameters=model["free_parameters"],
                             aic=model["aic"], converged=model["converged"], selected=name == selected,
                             n_train=int(train.sum()), components=len(model["mix"])))
        if test.any():
            for sid, g in table[test].groupby("sample_id"):
                scores = _scores(numeric(g, "theta"), numeric(g, "weight"), models)
                meta = g.iloc[0]
                held.append(dict(fold=fold, sample_id=sid, page_id=meta.page_id,
                                 label=meta.label, character_type=meta.character_type,
                                 selected_model=selected, selected_nll=scores[selected], **scores))
    pd.DataFrame(fits).to_csv(out/"tables/density_fits.csv", index=False)
    held = pd.DataFrame(held)
    held.to_csv(out/"tables/held_scores.csv", index=False)
    density = []
    for model in ("uniform", "mixture1", "mixture2", "selected"):
        column = model if model != "selected" else "selected_nll"
        if column not in held:
            continue
        for baseline in ("uniform", "mixture1"):
            if baseline == column:
                continue
            gain = (held[baseline]-held[column]).rename("gain")
            g = held[["page_id", "label"]].assign(gain=gain)
            values = _page_values(g, "gain")
            stats = intervals(values.values, 17, 100+len(density), draws=200 if pilot else 1000)
            density.append(dict(model=model, baseline=baseline, n_held=len(held), n_pages=len(values),
                                page_median=stats.get("median"), interval=stats.get("interval"),
                                positive_pages=stats.get("positive"), status=stats["status"]))
    pd.DataFrame(density).to_csv(out/"tables/density_summary.csv", index=False)
    predictions = []
    for fold, train, test in splits(samples):
        if not test.any():
            continue
        training = samples[train]
        for window in (15, 20, 25):
            key = "horizontal" if window == 20 else f"horizontal_{window}"
            def centre(g):
                ok = np.isfinite(g[key]) & (g[key+"_length"] > 0)
                return _center(g.loc[ok, key], g.loc[ok, key+"_length"]) if ok.any() else (np.nan, np.nan)
            label_centres, label_pages, label_n = {}, {}, {}
            for label, g in training.groupby("label"):
                label_centres[label], label_pages[label], label_n[label] = (
                    centre(g)[0], g.page_id.nunique(), len(g))
            type_centres = {kind: centre(g)[0] for kind, g in training.groupby("character_type")}
            unconditional = centre(training)[0]
            others = {}
            for _, r in samples[test].iterrows():
                if r.label not in others:
                    remaining = training[training.label != r.label]
                    others[r.label] = centre(remaining[remaining.character_type == r.character_type])[0], centre(remaining)[0]
                et, ea = others[r.label]
                if not np.isfinite(r[key]) or r[key+"_length"] <= 0:
                    continue
                lp, tp = label_centres.get(r.label, np.nan), type_centres.get(r.character_type, np.nan)
                predictions.append(dict(fold=fold, window=window, sample_id=r.sample_id, page_id=r.page_id,
                    label=r.label, character_type=r.character_type, observed=r[key],
                    excluded_type=et, excluded_all=ea,
                    excluded_gain=_error(r[key], ea)-_error(r[key], et), label_prediction=lp, type_prediction=tp, unconditional_prediction=unconditional,
                    label_error=_error(r[key], lp), type_error=_error(r[key], tp),
                    unconditional_error=_error(r[key], unconditional), label_supported=np.isfinite(lp),
                    label_pages=label_pages.get(r.label, 0), label_samples=label_n.get(r.label, 0)))
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(out/"tables/held_direction_errors.csv", index=False)
    tilt = []
    for window in (15, 20, 25):
        for kind, g in offsets[offsets.window == window].groupby("character_type"):
            values = g.set_index("page_id").horizontal_offset
            stats = intervals(values.values, 17, 200+len(tilt), draws=200 if pilot else 1000)
            p = predictions[(predictions.window == window) & (predictions.character_type == kind)]
            gain = p[["page_id", "label"]].assign(gain=p.excluded_gain)
            page_gain = _page_values(gain, "gain") if len(gain) else pd.Series(dtype=float)
            wide = offsets[(offsets.character_type == kind)].pivot_table(
                index="page_id", columns="window", values="horizontal_offset")
            signs = np.sign(wide)
            three = bool(len(wide) and (signs != 0).all().all() and
                         (signs.nunique(axis=1) == 1).all())
            positive = float((page_gain > 0).mean()) if len(page_gain) else np.nan
            interval = stats.get("interval")
            excludes = bool(interval and (interval[0] > 0 or interval[1] < 0))
            tilt.append(dict(character_type=kind, window=window, pages=len(values),
                median_offset=stats.get("median"), interval=interval, three_window_same=three,
                held_label_better_page_fraction=positive, interval_excludes_zero=excludes,
                trend_reportable=bool(excludes and three and np.isfinite(positive) and positive >= .75),
                status=stats["status"]))
    pd.DataFrame(tilt).to_csv(out/"tables/tilt_summary.csv", index=False)
    from .horizontal import measure
    measure(source, out, samples)
    z = np.exp(2j*samples.horizontal.fillna(0))*samples.horizontal_length
    other = z.groupby(samples.page_id).transform("sum")-z
    corrected = axial.wrap(samples.horizontal-np.angle(other)/2)
    corrected = pd.Series(corrected, index=samples.index).where(abs(other) > 1e-10)
    samples[["sample_id","page_id"]].assign(corrected=corrected).to_csv(
        out/"tables/rotation_control.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(7, 6))
    for kind, g in samples.groupby("character_type"):
        selected = table[table.sample_id.isin(g.sample_id)]
        theta, weight = numeric(selected, "theta"), numeric(selected, "weight")
        centres, mass = _hist(theta, weight)
        ax.plot(centres, mass/max(mass.sum(), 1e-300), label=kind)
    radial_max = ax.get_ylim()[1]
    radial_ticks = np.linspace(0, radial_max, 5)[1:]
    ax.set_yticks(radial_ticks)
    ax.set_yticklabels([f"{value:.2f}" for value in radial_ticks], fontsize=8)
    ax.set_title("Axial direction rose (length weighted)")
    ax.set_theta_zero_location("E")
    ax.set_thetamax(180)
    ax.legend()
    figure(out, fig, "rose", [out/"tables/segment_angles.csv"], "all eligible segments",
           "arc length within character type")
    han = samples[samples.character_type == "han"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, n in zip(axes, (3, 5)):
        shares, resultants = [], []
        for pid, ids in page_arrays.items():
            with np.load(out/"arrays"/f"{pid}.npz", allow_pickle=False) as z:
                for sid in ids:
                    if sid in set(han.sample_id):
                        shares.append(z[f"{sid}_grid{n}"][:, 0])
                        resultants.append(z[f"{sid}_grid{n}"][:, 1])
        def mean_present(values):
            a = np.stack(values)
            count = np.isfinite(a).sum(axis=0)
            out = np.where(np.isfinite(a), a, 0.).sum(axis=0)/np.maximum(count, 1)
            out[count == 0] = np.nan
            return out
        share = mean_present(shares).reshape(n, n)
        resultant = mean_present(resultants).reshape(n, n)
        im = ax.imshow(share, origin="upper", cmap="Blues")
        for i in range(n):
            for j in range(n):
                text = "—" if not np.isfinite(resultant[i, j]) else f"{resultant[i, j]:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=8)
        ax.set_title(f"Mean length share, {n}x{n}; cell text R2")
        fig.colorbar(im, ax=ax)
    figure(out, fig, "field", [out/"tables/grid.csv"], "han samples",
           "equal samples; line mass summed within sample; R2 derived from summed axial vectors")
    fig, ax = plt.subplots(figsize=(11, 4.7))
    main = offsets[offsets.window == 20].copy()
    for k, (kind, g) in enumerate(main.groupby("character_type")):
        x = g.page_id.map({p: i+(k-len(main.character_type.unique())/2)*.12
                           for i, p in enumerate(sorted(main.page_id.unique()))})
        ax.scatter(x, g.horizontal_offset_deg, label=kind, s=32)
    ax.set_ylabel("Horizontal offset (degrees)")
    ax.set_title("Training-page horizontal axial offsets (20 degree window)")
    ax.set_xticks(range(len(main.page_id.unique())), sorted(main.page_id.unique()), rotation=70)
    ax.legend()
    figure(out, fig, "tilt_by_page", [out/"tables/page_offsets.csv", out/"tables/tilt_summary.csv"],
           "all training pages", "horizontal conditional arc length; 20 degree window")
    rng = np.random.default_rng(np.random.SeedSequence([59, 17, 0]))
    chosen = rng.choice(table.sample_id.unique(), min(16, table.sample_id.nunique()), replace=False)
    recompute = []
    for sid in chosen:
        g = table[table.sample_id == sid]
        parts = raw[sid]
        theta = np.concatenate([p[1] for p in parts])
        weight = np.concatenate([p[2] for p in parts])
        values = stats_all(theta, weight)
        ref = samples[samples.sample_id == sid].iloc[0]
        err = max(abs(values[k]-ref[k]) for k in ("R2", "horizontal", "vertical") if np.isfinite(ref[k]))
        pid = ref.page_id
        with np.load(out/"arrays"/f"{pid}.npz", allow_pickle=False) as z:
            for n in (3, 5):
                replay = combine_grids([sample_grid(np.vstack([p,p[0]]) if closed else p, t, w, cache[sid][1], n)
                      for p, t, w, closed in parts], n)
                err = max(err, float(np.nanmax(abs(replay-z[f"{sid}_grid{n}"]))))
        recompute.append(dict(sample_id=sid, max_abs_error=err, passed=err <= 1e-9))
    pd.DataFrame(recompute).to_csv(out/"checks/recompute.csv", index=False)
    coverage = []
    for (pid, label), g in exact.groupby(["page_id", "label"]):
        coverage.append(dict(page_id=pid, label=label, segments=len(g), samples=g.sample_id.nunique(), eligible=1))
    pd.DataFrame(coverage).to_csv(out/"tables/coverage.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason", "impact"]).to_csv(
        out/"tables/exceptions.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason"]).to_csv(out/"tables/failed.csv", index=False)
    save(out/"settings.json", dict(experiment="exp17", seed=59, windows=[20, 15, 25], grids=[3, 5],
         resultant_threshold=0.1, weighting="page/sample/segment; arc length within segment",
         fold_pages=sorted(set(exact.page_id)), pilot=pilot, source_folder=source.relative_to(root).as_posix(),
         aic_weight_scale="descriptive pseudo-AIC, Kish over character weights",
         aic_free_parameters=dict(uniform=0, mixture1=2, mixture2=5),
         mixture_iterations=2000, mixture_tolerance=1e-12))
    unavailable = pd.read_csv(out/"tables/paired_unavailable.csv")
    checks = dict(recompute_max_error=max((r["max_abs_error"] for r in recompute), default=0),
                  recompute_all_pass=all(r["passed"] for r in recompute), segments=len(table),
                  samples=len(samples), paired_unavailable_rows=len(unavailable), pilot=pilot,
                  native_visual_review="pending")
    save(out/"checks.json", checks)
    (out/"report.md").write_text(
        f"# EXP17 方向场\n\n训练段 {len(table)}，字 {len(samples)}。"
        "方向不可辨（R2<0.1）保留为缺失。方向场先按线段长度累计轴向向量，再计算 R2；"
        "15、20、25 度窗口、留页密度、留标签方向误差及测量 Q 分别见 tables。"
        "描述性伪 AIC 使用字级 Kish 有效样本量缩放归一化加权似然，未收敛模型不参与自动选择。"
        f"独立复算最大误差 {checks['recompute_max_error']:.3g}。"
        f"固定尺度或匹配曲线没有重采样点的记录共 {len(unavailable)} 条，单列于 tables/paired_unavailable.csv，未按零值处理。"
        "倾斜趋势只有同时满足页区间、"
        "三窗口同号和留标签改善条件才标记，否则只作描述。\n", encoding="utf8")
    _finish(root, out, pilot, checks)
    return dict(segments=len(table), samples=len(samples), recompute=checks)


def _finish(root, out, pilot, checks):
    if pilot:
        return
    save(out/"done.json", dict(status="computed" if checks.get("native_visual_review") == "pending" else "passed",
         finished=pd.Timestamp.now().isoformat(), config=digest(root/"config.json"),
         native_visual_review=checks.get("native_visual_review", "pending"),
         files={p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                if p.is_file() and p.name != "done.json"}))


def record_visual_review(root, decisions, summary, pilot=False):
    root = Path(root)
    out = root/"tmp/exp17_direction/pilot" if pilot else root/"exp17_direction"
    table = root/"checks/exp17_direction"/("pilot_visual_review.csv" if pilot else "visual_review.csv")
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decisions, columns=["figure", "key", "sample_id", "issue", "disposition"]).to_csv(table, index=False)
    checks = load(out/"checks.json")
    checks.update(native_visual_review=summary, visual_review_rows=len(decisions))
    for decision in decisions:
        path = out/"figures"/(Path(decision["figure"]).stem+".json")
        if path.is_file():
            data = load(path)
            data.update(native_visual_review=summary, visual_issue=decision.get("issue", ""))
            save(path, data)
    save(out/"checks.json", checks)
    with (out/"report.md").open("a", encoding="utf8") as f:
        f.write(f"\n## 原生视觉复核\n\n{summary}。逐项记录见 `{table.relative_to(root).as_posix()}`。\n")
    _finish(root, out, pilot, checks)
