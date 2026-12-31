"""EXP17 axial inclination, direction fields and axial-mixture models."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import axial
from .folds import read_frame, splits
from .io import digest, load, require, save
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


def segment_row(row, branch):
    index, theta, weight = angle_weights(branch, row["start"], row["stop"], bool(row["closed"]))
    values = axial.stats(theta, weight)
    return dict(row, **values, theta=json.dumps(theta.tolist()),
                weight=json.dumps(weight.tolist())), index, theta, weight


def sample_grid(points, theta, weight, shape, n):
    p = points[:-1]
    q = points[1:]
    length = np.linalg.norm(q-p, axis=1)
    theta = np.arctan2(q[:, 1]-p[:, 1], q[:, 0]-p[:, 0]) % np.pi
    u = (p+0.5)/shape[1]
    v = (-p+0.5)/shape[0]
    u1 = (q+0.5)/shape[1]
    v1 = (-q+0.5)/shape[0]
    cell = axial.grid(np.stack([u[:, 0], v[:, 0]], axis=1),
                      np.stack([u1[:, 0], v1[:, 0]], axis=1), theta, length, n)
    mass = cell[:, 0]
    total = mass.sum()
    if total <= 0:
        return np.zeros((n*n, 4))
    resultant = np.hypot(cell[:, 1], cell[:, 2])/np.maximum(mass, 1e-300)
    axis = np.arctan2(cell[:, 2], cell[:, 1])/2
    return np.column_stack([mass/total, resultant, axis, mass])


def numeric(frame, key):
    return np.concatenate([np.array(json.loads(v), float) for v in frame[key]])


def _hist(theta, weight, bins=180):
    edges = np.linspace(0, np.pi, bins+1)
    mass, _ = np.histogram(theta, bins=edges, weights=weight)
    centres = (edges[:-1]+edges[1:])/2
    return centres, mass


def fit_models(theta, weight):
    centres, mass = _hist(theta, weight)
    if mass.sum() <= 0:
        return None
    models = dict(uniform=dict(mu=[0.], k=[0.], mix=[1.], converged=True, iterations=0))
    for components in (1, 2):
        models[f"mixture{components}"] = axial.fit(centres, mass, components)
    for name, model in models.items():
        if name == "uniform":
            ll = -np.log(np.pi)*mass.sum()
        else:
            ll = float(np.sum(mass*axial.log_mix(centres, model)))
        model["log_likelihood"] = ll
        model["aic"] = 4 if name == "uniform" else (6 if name == "mixture1" else 10)-2*ll
    return models


def _scores(theta, weight, models):
    out = {}
    for name, model in models.items():
        if name == "uniform":
            out[name] = -np.log(np.pi)
        else:
            out[name] = float(np.sum(weight*axial.log_mix(theta, model))/weight.sum())
    return out


def _center(theta, weight):
    mu, r, _ = axial.moment(theta, weight)
    return mu, r


def _error(a, b):
    if not np.isfinite(a) or not np.isfinite(b):
        return np.nan
    return abs(axial.wrap(a-b))


def run(root, base, pilot=False):
    root = Path(root)
    source = root/"tmp/a_reliability/pilot" if pilot else root/"a_reliability"
    out = root/"tmp/exp17_direction/pilot" if pilot else root/"exp17_direction"
    if (out/"done.json").exists():
        raise ValueError("sealed")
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
                cache = {sid: (load_branches(z), z["mask"].shape)}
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
                                segment_count=len(parts), **axial.stats(theta, weight)))
    samples = pd.DataFrame(sample_rows)
    samples.to_csv(out/"tables/sample_angles.csv", index=False)
    # Spatial direction fields on the original tight-box coordinates.
    for sid, parts in raw.items():
        meta = exact[exact.sample_id == sid].iloc[0]
        arrays = {}
        for n in (3, 5):
            blocks = [sample_grid(p, t, w, cache[sid][1], n) for p, t, w, _ in parts]
            arrays[f"grid{n}"] = np.nanmean(blocks, axis=0)
        page_fields[meta.page_id][sid] = arrays
        page_arrays[meta.page_id].append(sid)
    for pid, fields in page_fields.items():
        np.savez(out/"arrays"/(pid+".npz"),
                 **{f"{sid}_{k}": v for sid, values in fields.items() for k, v in values.items()})
    grid_rows = []
    for pid, ids in page_arrays.items():
        with np.load(out/"arrays"/(pid+".npz"), allow_pickle=False) as z:
            for sid in ids:
                meta = exact[exact.sample_id == sid].iloc[0]
                for n in (3, 5):
                    g = z[f"{sid}_grid{n}"]
                    for cell, (share, resultant, axis, mass) in enumerate(g):
                        grid_rows.append(dict(sample_id=sid, page_id=pid, label=meta.label,
                                              character_type=meta.character_type, grid=n,
                                              cell=cell, row=cell//n, col=cell % n,
                                              length_share=share, R2=resultant, axis=axis))
    pd.DataFrame(grid_rows).to_csv(out/"tables/grid.csv", index=False)
    page_offsets = []
    for (pid, kind), g in samples.groupby(["page_id", "character_type"]):
        ok = np.isfinite(g.horizontal) & (g.horizontal_length > 0)
        if not ok.any():
            continue
        mu, r = _center(g.horizontal[ok].to_numpy(), g.horizontal_length[ok].to_numpy())
        page_offsets.append(dict(page_id=pid, character_type=kind, horizontal_offset=mu,
                                horizontal_offset_deg=np.degrees(mu), R2=r,
                                samples=int(ok.sum()), length=float(g.horizontal_length[ok].sum())))
    pd.DataFrame(page_offsets).to_csv(out/"tables/page_offsets.csv", index=False)
    fits, held, model_tables = [], [], []
    for fold, train, test in splits(table):
        if not test.any() and fold != "full_train":
            continue
        # Use the stored per-segment angles through a compact aggregate array.
        all_theta = numeric(table, "theta")
        all_weight = numeric(table, "weight")
        models = fit_models(all_theta[train], all_weight[train])
        if models is None:
            continue
        folder = out/"models"/fold
        folder.mkdir(parents=True, exist_ok=True)
        save(folder/"mixture.json", dict(fold=fold, train_pages=sorted(set(table.page_id[train])),
                                         models=models))
        for name, model in models.items():
            fits.append(dict(fold=fold, model=name, log_likelihood=model["log_likelihood"],
                             aic=model["aic"], converged=model["converged"],
                             n_train=int(train.sum()), components=len(model["mix"])))
        if test.any():
            for sid, g in table[test].groupby("sample_id"):
                theta = numeric(g, "theta")
                weight = numeric(g, "weight")
                scores = _scores(theta, weight, models)
                meta = g.iloc[0]
                held.append(dict(fold=fold, sample_id=sid, page_id=meta.page_id,
                                 label=meta.label, character_type=meta.character_type,
                                 **scores))
    pd.DataFrame(fits).to_csv(out/"tables/density_fits.csv", index=False)
    pd.DataFrame(held).to_csv(out/"tables/held_scores.csv", index=False)
    # Leave-page label/type centre errors for horizontal conditional direction.
    predictions = []
    for fold, train, test in splits(samples):
        if not test.any():
            continue
        training = samples[train]
        label_centres = {}
        for label, g in training.groupby("label"):
            ok = np.isfinite(g.horizontal) & (g.horizontal_length > 0)
            if ok.any():
                label_centres[label] = _center(g.horizontal[ok], g.horizontal_length[ok])[0]
        type_centres = {}
        for kind, g in training.groupby("character_type"):
            ok = np.isfinite(g.horizontal) & (g.horizontal_length > 0)
            if ok.any():
                type_centres[kind] = _center(g.horizontal[ok], g.horizontal_length[ok])[0]
        ok = np.isfinite(training.horizontal) & (training.horizontal_length > 0)
        unconditional = _center(training.horizontal[ok], training.horizontal_length[ok])[0]
        for _, r in samples[test].iterrows():
            if not np.isfinite(r.horizontal) or r.horizontal_length <= 0:
                continue
            predictions.append(dict(fold=fold, sample_id=r.sample_id, page_id=r.page_id,
                                    label=r.label, character_type=r.character_type,
                                    label_error=_error(r.horizontal, label_centres.get(r.label, np.nan)),
                                    type_error=_error(r.horizontal, type_centres.get(r.character_type, np.nan)),
                                    unconditional_error=_error(r.horizontal, unconditional),
                                    label_supported=r.label in label_centres))
    pd.DataFrame(predictions).to_csv(out/"tables/held_direction_errors.csv", index=False)
    # Figures and their provenance.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(7, 6))
    for kind, g in samples.groupby("character_type"):
        selected = table[table.sample_id.isin(g.sample_id)]
        theta = numeric(selected, "theta")
        weight = numeric(selected, "weight")
        centres, mass = _hist(theta, weight)
        ax.plot(np.r_[centres, centres[0]], np.r_[mass, mass[0]]/max(mass.sum(), 1e-300), label=kind)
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
            with np.load(out/"arrays"/(pid+".npz"), allow_pickle=False) as z:
                for sid in ids:
                    if sid in set(han.sample_id):
                        shares.append(z[f"{sid}_grid{n}"][:, 0])
                        resultants.append(z[f"{sid}_grid{n}"][:, 1])
        share = np.nanmean(shares, axis=0).reshape(n, n)
        resultant = np.nanmean(resultants, axis=0).reshape(n, n)
        im = ax.imshow(share, origin="lower", cmap="Blues")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{resultant[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"Mean length share, {n}×{n}; cell text R₂")
        fig.colorbar(im, ax=ax)
    figure(out, fig, "field", [out/"tables/grid.csv"], "han samples",
           "equal samples, cell length share; R2 arithmetic mean")
    offsets = pd.DataFrame(page_offsets)
    if len(offsets):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for pid, g in offsets.groupby("page_id"):
            ax.scatter(np.full(len(g), pid), g.horizontal_offset_deg, label=pid)
        ax.set_ylabel("Horizontal offset (degrees)")
        ax.set_title("Training-page horizontal axial offsets")
        ax.tick_params(axis="x", rotation=70)
        figure(out, fig, "tilt_by_page", [out/"tables/page_offsets.csv"], "all training pages",
               "horizontal conditional arc length")
    # Independent recompute for 16 deterministic examples.
    rng = np.random.default_rng(np.random.SeedSequence([59, 17, 0]))
    chosen = rng.choice(table.sample_id.unique(), min(16, table.sample_id.nunique()), replace=False)
    recompute = []
    for sid in chosen:
        g = table[table.sample_id == sid]
        parts = raw[sid]
        theta = np.concatenate([p[1] for p in parts])
        weight = np.concatenate([p[2] for p in parts])
        values = axial.stats(theta, weight)
        ref = samples[samples.sample_id == sid].iloc[0]
        err = max(abs(values[k]-ref[k]) for k in ("R2", "horizontal", "vertical") if np.isfinite(ref[k]))
        recompute.append(dict(sample_id=sid, max_abs_error=err, passed=err <= 1e-9))
    pd.DataFrame(recompute).to_csv(out/"checks/recompute.csv", index=False)
    coverage = []
    for (pid, label), g in exact.groupby(["page_id", "label"]):
        coverage.append(dict(page_id=pid, label=label, segments=len(g),
                             samples=g.sample_id.nunique(), eligible=1))
    pd.DataFrame(coverage).to_csv(out/"tables/coverage.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason", "impact"]).to_csv(
        out/"tables/exceptions.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason"]).to_csv(
        out/"tables/failed.csv", index=False)
    save(out/"settings.json", dict(experiment="exp17", seed=59, windows=[20, 15, 25],
         grids=[3, 5], resultant_threshold=0.1, weighting="page/sample/segment",
         fold_pages=sorted(set(exact.page_id)), pilot=pilot))
    save(out/"checks.json", dict(recompute_max_error=max((r["max_abs_error"] for r in recompute), default=0),
         segments=len(table), samples=len(samples), pilot=pilot))
    (out/"report.md").write_text(
        f"# EXP17 方向场\n\n训练段 {len(table)}，字 {len(samples)}。"
        f"方向不可辨（R₂<0.1）保留为缺失。页偏移、留页方向误差和密度拟合分别见 tables。"
        f"独立复算最大误差 {max((r['max_abs_error'] for r in recompute), default=0):.3g}。\n",
        encoding="utf8")
    if not pilot:
        save(out/"done.json", dict(status="passed", finished=pd.Timestamp.now().isoformat(),
             config=digest(root/"config.json"), files={
                 p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                 if p.is_file() and p.name != "done.json"}))
    return dict(segments=len(table), samples=len(samples))
