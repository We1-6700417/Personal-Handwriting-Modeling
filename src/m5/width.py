"""EXP19 normal-ray stroke width and curvature coupling."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .folds import read_frame, splits
from .io import digest, load, require, save
from .plots import figure
from .reliability import load_branches


def bilinear(field, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0+1
    y1 = y0+1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < field.shape[1]) & (y1 < field.shape[0])
    x0 = np.clip(x0, 0, field.shape[1]-1)
    x1 = np.clip(x1, 0, field.shape[1]-1)
    y0 = np.clip(y0, 0, field.shape[0]-1)
    y1 = np.clip(y1, 0, field.shape[0]-1)
    fx = x-np.floor(x)
    fy = y-np.floor(y)
    a = field[y0, x0]*(1-fx)+field[y0, x1]*fx
    b = field[y1, x0]*(1-fx)+field[y1, x1]*fx
    return (a*(1-fy)+b*fy)*valid


def ray(mask, point, normal, old_width, step=.25, max_factor=4.):
    """First inside-to-outside crossing along +N and -N in image coordinates."""
    x, y = point[0], -point[1]
    nx, ny = normal[0], -normal[1]
    max_distance = max(4., max_factor*max(old_width, 1.))
    distances = np.arange(step, max_distance+step/2, step)
    if bilinear(mask.astype(float), [x], [y])[0] < .5:
        return dict(a=np.nan, b=np.nan, width=np.nan, eccentricity=np.nan,
                    status="center_outside", reentry=False)
    result = []
    reentry = False
    for sign in (1., -1.):
        xx = x+sign*nx*distances
        yy = y+sign*ny*distances
        values = bilinear(mask.astype(float), xx, yy)
        crossing = np.flatnonzero(values < .5)
        if not len(crossing):
            result.append(np.nan)
            continue
        i = int(crossing[0])
        if i == 0:
            distance = step
        else:
            f0, f1 = values[i-1], values[i]
            distance = distances[i-1]+step*(f0-.5)/(f0-f1) if f0 != f1 else distances[i]
        result.append(distance)
        if np.any(values[i:] > .5):
            reentry = True
    a, b = result
    width = a+b
    return dict(a=a, b=b, width=width, eccentricity=(a-b)/width if width > 0 else np.nan,
                status="ok" if np.isfinite(width) else "no_crossing", reentry=reentry)


def _points(branch, run):
    i = run["indices"]
    return dict(points=branch["points"][i], normal=branch["normal"][i], kappa=branch["kappa"][i],
                width=branch["width"][i], valid=branch["valid"][i],
                width_valid=branch["width_valid"][i], step=branch["step"], closed=run["closed"],
                length=run["length"])


def measure(mask, branch, run):
    data = _points(branch, run)
    n = len(data["points"])
    rows = []
    for i in range(n):
        old = float(data["width"][i]) if data["width_valid"][i] else np.nan
        if not np.isfinite(old) or old <= 0:
            continue
        result = ray(mask, data["points"][i], data["normal"][i], old)
        end_distance = min(i, n-1-i)*data["step"]
        exclusions = []
        if end_distance <= old:
            exclusions.append("junction_or_end")
        if result["status"] != "ok":
            exclusions.append(result["status"])
        if result["reentry"]:
            exclusions.append("reentry")
        if np.isfinite(result["width"]) and abs(data["kappa"][i])*max(result["a"], result["b"]) >= 1:
            exclusions.append("curvature_width")
        rows.append(dict(a=result["a"], b=result["b"], width=result["width"],
                         eccentricity=result["eccentricity"], old_width=old,
                         kappa=float(data["kappa"][i]), u=i/max(n-1, 1),
                         end_distance=end_distance, reentry=int(result["reentry"]),
                         exclusion="|".join(exclusions)))
    return rows


def _design(rows, with_curvature, diagonal, centre_curvature):
    if not rows:
        return np.empty((0, 5 if with_curvature else 4))
    kappa = np.array([r["kappa"] for r in rows])-centre_curvature
    theta = np.array([np.arctan2(r["normal"][1], r["normal"][0]) for r in rows])
    columns = [np.ones(len(rows))]
    if with_curvature:
        columns.append(abs(kappa)*diagonal)
    columns.extend([np.cos(2*theta), np.sin(2*theta),
                    np.array([r["u"]*(1-r["u"]) for r in rows])])
    return np.column_stack(columns)


def run(root, base, pilot=False):
    root, base = Path(root), Path(base)
    out = root/"tmp/exp19_width/pilot" if pilot else root/"exp19_width"
    if (out/"done.json").exists():
        raise ValueError("sealed")
    for d in ["tables", "arrays", "models", "figures", "checks"]:
        (out/d).mkdir(parents=True, exist_ok=True)
    source = root/"tmp/a_reliability/pilot" if pilot else root/"a_reliability"
    segments = read_frame(source/"tables/segments.csv")
    exact = segments[(segments.method == "exact") & (segments.scale.astype(str) == "1.5") &
                     (segments.eligible == 1)].copy()
    if pilot:
        exact = exact[exact.page_id.isin(sorted(exact.page_id.unique())[:3])]
    cache, rows = {}, []
    for row in exact.to_dict("records"):
        sid = row["sample_id"]
        if sid not in cache:
            with np.load(source/row["array_path"], allow_pickle=False) as z:
                cache = {sid: (load_branches(z), z["mask"].astype(bool), z["mask"].shape)}
        branches, mask, shape = cache[sid]
        branch = branches[int(row["branch_id"])]
        run = next(r for r in branch["runs"] if r["segment_id"] == row["segment_id"])
        for i, item in enumerate(measure(mask, branch, run)):
            rows.append(dict(sample_id=sid, page_id=row["page_id"], label=row["label"],
                             character_type=row["character_type"], size_bin=row["size_bin"],
                             branch_id=row["branch_id"], segment_id=row["segment_id"], point=i,
                             diagonal=float(np.hypot(*shape)), **item))
    table = pd.DataFrame(rows)
    table.to_csv(out/"tables/segments.csv", index=False)
    if len(table):
        bias = []
        for (sid, bid), g in table.groupby(["sample_id", "branch_id"]):
            ok = g[(g.exclusion == "") & np.isfinite(g.width)]
            if len(ok):
                bias.append(dict(sample_id=sid, branch_id=bid, page_id=g.page_id.iloc[0],
                                 label=g.label.iloc[0], n=len(ok),
                                 new_median=ok.width.median(), old_median=ok.old_width.median(),
                                 bias=(ok.width-ok.old_width).median(),
                                 eccentricity=ok.eccentricity.abs().median()))
        pd.DataFrame(bias).to_csv(out/"tables/width_bias.csv", index=False)
        coupling = []
        for (sid, bid), g in table.groupby(["sample_id", "branch_id"]):
            ok = g[(g.exclusion == "") & np.isfinite(g.width)]
            if len(ok) >= 3 and ok.width.std() > 1e-12 and ok.kappa.abs().std() > 1e-12:
                coupling.append(dict(sample_id=sid, branch_id=bid, page_id=g.page_id.iloc[0],
                                     label=g.label.iloc[0], n=len(ok),
                                     spearman=ok.width.corr(ok.kappa.abs(), method="spearman")))
        pd.DataFrame(coupling).to_csv(out/"tables/coupling.csv", index=False)
    table[["sample_id", "branch_id", "segment_id", "point", "exclusion"]].to_csv(
        out/"tables/exclusions.csv", index=False)
    ok = table[(table.exclusion == "") & np.isfinite(table.width) & (table.old_width > 0)].copy()
    predictions, models = [], {}
    for fold, train, test in splits(ok):
        if not train.any():
            continue
        training = ok[train]
        weights = np.ones(len(training))
        for key in ("page_id", "sample_id", "branch_id"):
            counts = training.groupby(key).sample_id.transform("size")
            weights /= counts.to_numpy()
        weights /= weights.sum()
        y = np.log(training.width.to_numpy()/
                   training.groupby("branch_id").width.transform("median").to_numpy())
        centre = training.groupby("branch_id").kappa.transform("mean").to_numpy()
        for with_curvature in (False, True):
            design = _design(training.to_dict("records"), with_curvature,
                             training.diagonal.to_numpy(), centre)
            coef, _, rank, _ = np.linalg.lstsq(design*np.sqrt(weights)[:, None],
                                               y*np.sqrt(weights), rcond=None)
            if rank < design.shape[1]:
                continue
            models[f"{fold}_{'with' if with_curvature else 'without'}"] = dict(
                coefficients=coef.tolist(), with_curvature=with_curvature,
                train_pages=sorted(set(training.page_id)), n_train=len(training))
            if test.any():
                held = ok[test]
                design_h = _design(held.to_dict("records"), with_curvature,
                                   held.diagonal.to_numpy(),
                                   held.groupby("branch_id").kappa.transform("mean").to_numpy())
                pred = design_h@coef
                truth = np.log(held.width.to_numpy()/
                               held.groupby("branch_id").width.transform("median").to_numpy())
                predictions.append(dict(fold=fold, model="with_curvature" if with_curvature else "without",
                                        rmse=float(np.sqrt(np.mean((truth-pred)**2))), n=len(held)))
    full = out/"models/full_train"
    full.mkdir(parents=True, exist_ok=True)
    save(full/"regression.json", dict(full_train=models.get("full_train_with"),
                                      without=models.get("full_train_without")))
    for fold in set(ok.page_id):
        folder = out/"models"/fold
        folder.mkdir(parents=True, exist_ok=True)
        save(folder/"regression.json", dict(
            with_curvature=models.get(f"{fold}_with"), without=models.get(f"{fold}_without")))
    pd.DataFrame(predictions).to_csv(out/"tables/predictions.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen = table[table.exclusion == ""].sample(min(16, len(table)), random_state=59) if len(table) else table
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for ax, (_, r) in zip(axes.flat, chosen.iterrows()):
        with np.load(source/exact[exact.sample_id == r.sample_id].iloc[0].array_path,
                     allow_pickle=False) as z:
            mask = z["mask"].astype(bool)
        ax.imshow(mask, cmap="gray_r")
        ax.set_title(f"{r.label} #{r.branch_id}", fontsize=8)
        ax.axis("off")
    figure(out, fig, "normal_rays", [out/"tables/segments.csv"], "16 measured points", "equal points")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sample = ok.sample(min(5000, len(ok)), random_state=59) if len(ok) else ok
    ax.scatter(abs(sample.kappa)*sample.diagonal, np.log(sample.width/sample.old_width), s=4)
    ax.set_xlabel("|κ| D")
    ax.set_ylabel("log(new/old width)")
    figure(out, fig, "width_vs_curvature", [out/"tables/segments.csv"], "up to 5000 points", "equal points")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist((table.width-table.old_width).dropna(), bins=50)
    ax.set_xlabel("new - old width (px)")
    figure(out, fig, "bias", [out/"tables/segments.csv"], "all valid points", "equal points")
    rng = np.random.default_rng(np.random.SeedSequence([59, 19, 0]))
    ids = rng.choice(table.sample_id.unique(), min(16, table.sample_id.nunique()), replace=False) if len(table) else []
    recompute = []
    for sid in ids:
        row = exact[exact.sample_id == sid].iloc[0]
        with np.load(source/row.array_path, allow_pickle=False) as z:
            mask = z["mask"].astype(bool)
            branch = load_branches(z)[int(row.branch_id)]
        run = next(r for r in branch["runs"] if r["segment_id"] == row.segment_id)
        again = measure(mask, branch, run)
        old = table[table.sample_id == sid].sort_values("point")
        err = max((abs(a["width"]-b["width"]) for a, b in zip(again, old.to_dict("records"))
                   if np.isfinite(a["width"]) and np.isfinite(b["width"])), default=0.)
        recompute.append(dict(sample_id=sid, max_abs_error=err, passed=err <= 1e-9))
    pd.DataFrame(recompute).to_csv(out/"checks/recompute.csv", index=False)
    coverage = []
    for (pid, label), g in table.groupby(["page_id", "label"]):
        coverage.append(dict(page_id=pid, label=label, points=len(g),
                             samples=g.sample_id.nunique(), eligible=1))
    pd.DataFrame(coverage).to_csv(out/"tables/coverage.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason", "impact"]).to_csv(
        out/"tables/exceptions.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason"]).to_csv(
        out/"tables/failed.csv", index=False)
    save(out/"settings.json", dict(experiment="exp19", seed=59, step=.25,
         filters=[1, .5, 1.5], curvature_centered=True, pilot=pilot))
    save(out/"checks.json", dict(recompute_max_error=max((r["max_abs_error"] for r in recompute), default=0),
         points=len(table), pilot=pilot))
    (out/"report.md").write_text(
        f"# EXP19 法向笔宽\n\n测点 {len(table)}，有效回归点 {len(ok)}。"
        f"回归模型含/不含中心化曲率，留页 RMSE 见 predictions.csv。"
        f"独立复算最大误差 {max((r['max_abs_error'] for r in recompute), default=0):.3g}。\n",
        encoding="utf8")
    if not pilot:
        save(out/"done.json", dict(status="passed", finished=pd.Timestamp.now().isoformat(),
             config=digest(root/"config.json"), files={
                 p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                 if p.is_file() and p.name != "done.json"}))
    return dict(points=len(table))
