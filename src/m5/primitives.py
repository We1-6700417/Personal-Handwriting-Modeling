"""EXP16 geometric primitives, local Bezier fits and fold-specific templates."""
from functools import lru_cache
from scipy.signal import find_peaks
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from . import functional_math as fm
from .folds import read_frame, splits, intervals
from .io import PAGES, digest, load, require, save
from .matching import common_ranges, q_tables
from .plots import figure
from .reliability import load_branches


META = ["sample_id", "page_id", "label", "character_type", "size_bin", "segment_id",
        "branch_id", "closed", "length"]
MODELS = ("line", "quadratic", "cubic", "two_cubic")


def bezier(points, t):
    t = np.asarray(t, float)
    p = np.asarray(points, float)
    return ((1-t)[:, None]**3*p[0] + 3*((1-t)**2*t)[:, None]*p[1]
            + 3*((1-t)*t*t)[:, None]*p[2] + (t**3)[:, None]*p[3])


def fit_cubic(points, t):
    """Fixed endpoints, two free control points; known-t recovery is exact in exact arithmetic."""
    p = np.asarray(points, float)
    t = np.asarray(t, float)
    b0, b1, b2, b3 = (1-t)**3, 3*(1-t)**2*t, 3*(1-t)*t*t, t**3
    design = np.column_stack([b1, b2])
    target = p-b0[:, None]*p[0]-b3[:, None]*p[-1]
    free, *_ = np.linalg.lstsq(design, target, rcond=None)
    controls = np.vstack([p[0], free, p[-1]])
    return controls, float(np.sqrt(np.mean((bezier(controls, t)-p)**2)))


def quadratic_bezier(points, t):
    t = np.asarray(t, float)
    p = np.asarray(points, float)
    return ((1-t)[:, None]**2*p[0]+(2*(1-t)*t)[:, None]*p[1]+(t*t)[:, None]*p[2])


def fit_quadratic(points, t):
    p = np.asarray(points, float)
    t = np.asarray(t, float)
    design = 2*(1-t)*t
    target = p-(1-t)[:, None]**2*p[0]-(t*t)[:, None]*p[-1]
    free, *_ = np.linalg.lstsq(design[:, None], target, rcond=None)
    return np.vstack([p[0], free[0], p[-1]])


def fit_two(points, t):
    """Two C0 cubic pieces with a shared observed boundary point."""
    p = np.asarray(points, float)
    t = np.asarray(t, float)
    candidates = np.flatnonzero((t >= .25) & (t <= .75))
    candidates = candidates[(candidates >= 8) & (len(p)-1-candidates >= 8)]
    if not len(candidates):
        raise ValueError("two cubic needs at least eight points on each side")
    distance = abs(t[candidates]-.5)
    k = candidates[distance <= distance.min()+1e-12][-1]
    first = fit_cubic(p[:k+1], t[:k+1]/t[k])[0]
    second = fit_cubic(p[k:], (t[k:]-t[k])/(1-t[k]))[0]
    curve = np.vstack([bezier(first, t[:k+1]/t[k]),
                       bezier(second, (t[k:]-t[k])/(1-t[k]))[1:]])
    return [first, second], curve, int(k)


def _parameters(points):
    p = np.asarray(points, float)
    t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if not np.isfinite(t[-1]) or t[-1] <= 0:
        raise ValueError("degenerate arc")
    return t/t[-1]


def fit_all(points):
    """Full fits plus five interleaved holdouts; endpoints are never scored in CV."""
    p = np.asarray(points, float)
    t = _parameters(p)
    local = p[0]+t[:, None]*(p[-1]-p[0])
    full = dict(line=float(np.sqrt(np.mean((p-local)**2))),
                quadratic=float(np.sqrt(np.mean((p-quadratic_bezier(fit_quadratic(p, t), t))**2))))
    cubic, error = fit_cubic(p, t)
    full["cubic"] = error
    try:
        two, stitched, split = fit_two(p, t)
        full["two_cubic"] = float(np.sqrt(np.mean((p-stitched)**2)))
    except ValueError:
        two, split = None, None
    cv = {m: [] for m in MODELS}
    sizes = []
    for offset in range(5):
        test = np.zeros(len(p), bool)
        test[np.arange(offset, len(p), 5)] = True
        test[[0, -1]] = False
        train = ~test
        if not test.any():
            continue
        sizes.append(int(test.sum()))
        tt, te = t[train], t[test]
        line = local[test]
        cv["line"].append(float(np.sqrt(np.mean((p[test]-line)**2))))
        quadratic = fit_quadratic(p[train], tt)
        cv["quadratic"].append(float(np.sqrt(np.mean((p[test]-quadratic_bezier(quadratic, te))**2))))
        cc = fit_cubic(p[train], tt)[0]
        cv["cubic"].append(float(np.sqrt(np.mean((p[test]-bezier(cc, te))**2))))
        try:
            pieces = fit_two(p[train], tt)
            k = pieces[2]
            split_t = tt[k]
            pred = np.empty((len(te), 2))
            first = te <= split_t
            pred[first] = bezier(pieces[0][0], te[first]/split_t)
            pred[~first] = bezier(pieces[0][1], (te[~first]-split_t)/(1-split_t))
            cv["two_cubic"].append(float(np.sqrt(np.mean((p[test]-pred)**2))))
        except ValueError:
            pass
    cv = {m: float(np.sqrt(np.average(np.square(v), weights=sizes))) if len(v)==5 else np.nan for m, v in cv.items()}
    selected, reason = "line", ""
    if not np.isfinite(cv["line"]):
        selected, reason = "line", "insufficient_validation"
    else:
        for model in ("quadratic", "cubic", "two_cubic"):
            if cv[selected] > 1e-12 and np.isfinite(cv[model]) and cv[model] <= .9*cv[selected]:
                selected = model
    return dict(quadratic=fit_quadratic(p,t), controls=cubic, two=two, split=split, t=t, full=full, cv=cv,
                selected=selected, reason=reason)


def orient(points):
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    flip = fm.orientation(points, length)
    reverse = -1 if flip is None else int(flip)
    p = points[::-1] if flip else points
    return p, reverse, length


def primitive_metrics(points, tangent=None):
    p = np.asarray(points, float)
    chord = p[-1]-p[0]
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    c = float(np.linalg.norm(chord))
    e = chord/c if c > 0 else np.array([1., 0.])
    n = np.array([-e[1], e[0]])
    q = p-p[0]
    across = q@n
    k = int(np.argmax(abs(across)))
    if tangent is None:
        tangent = np.gradient(p, axis=0)
    a = np.arctan2(tangent[-1, 1], tangent[-1, 0])-np.arctan2(tangent[0, 1], tangent[0, 0])
    a = abs(a)
    endpoint = min(a, 2*np.pi-a)
    return dict(length=length, chord_ratio=c/length if length else np.nan,
                bow_signed=float(across[k]/length), bow_abs=float(abs(across[k])/length),
                max_orthogonal_ratio=float(abs(across).max()/length), line_rmse_ratio=float(np.sqrt(np.mean(across**2))/length),
                endpoint_tangent_angle=endpoint, axis=float(np.arctan2(chord[1], chord[0]) % np.pi),
                _start=p[0], _chord=e, _normal=n)


def classify(row, kappa, step):
    if row["closed"]:
        return "closed"
    if row["chord_ratio"] >= .9:
        angle = row["axis"]
        if abs(axial_distance(angle, 0)) <= np.radians(20):
            return "straight_horizontal"
        if abs(axial_distance(angle, np.pi/2)) <= np.radians(20):
            return "straight_vertical"
        return "straight_diagonal"
    w = np.full(len(kappa), step)
    w[[0, -1]] *= .5
    pos = float(np.sum(np.maximum(kappa, 0)*w))
    neg = float(np.sum(np.maximum(-kappa, 0)*w))
    if min(pos, neg)/max(pos, neg, 1e-300) < .05:
        return "curved_positive" if pos > neg else "curved_negative"
    return "curved_mixed"


def axial_distance(a, b):
    return abs(np.angle(np.exp(2j*(a-b))))/2


def local_coordinates(points, tangent=None):
    p, reverse, length = orient(points)
    m = primitive_metrics(p, -tangent[::-1] if tangent is not None and reverse == 1 else tangent)
    local = np.column_stack([(p-p[0])@m["_chord"], (p-p[0])@m["_normal"]])/length
    return p, local, reverse, m


def _weights(g):
    """Equal pages, labels within page and segments within label for P1/P2 controls."""
    pages = sorted(g.page_id.unique())
    per_label = g.groupby(["page_id", "label"]).size()
    per_page = g.groupby("page_id").label.nunique()
    weights = np.array([1./(len(pages)*per_page[p]*per_label[p, label])
                        for p, label in zip(g.page_id, g.label)])
    return weights/weights.sum(), pages


def balanced_template(g):
    weights, pages = _weights(g)
    x = g[["p1x", "p1y", "p2x", "p2y"]].to_numpy(float)
    mean = np.average(x, axis=0, weights=weights)
    delta = x-mean
    cov = (delta*weights[:, None]).T@delta
    return mean.reshape(2, 2), cov.reshape(4, 4), pages, g.label.nunique()


def component_features(mask):
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    rows = []
    for k in range(1, n+1):
        y, x = np.nonzero(labels == k)
        area = len(x)
        if area > 80 or area > .2*mask.sum():
            continue
        xy = np.column_stack([x, -y])
        centre = xy.mean(axis=0)
        cov = np.cov(xy.T, bias=True) if area > 1 else np.zeros((2, 2))
        values, vectors = np.linalg.eigh(cov)
        major = vectors[:, -1]
        rows.append(dict(component=k, area=area, cx=centre[0], cy=centre[1],
                         axis=float(np.arctan2(major[1], major[0]) % np.pi) if values[1] > values[0] else np.nan,
                         eccentricity=float(np.sqrt(max(0., 1-values[0]/values[1]))) if values[1] > 0 else np.nan))
    return rows


def _paired(source, originals, out):
    """Common-arc bow and line residual changes for accepted A matches."""
    paths = {(r.sample_id, r.method): r.array_path for r in originals.itertuples() if r.valid == 1}
    matches = read_frame(source/"tables/matches.csv")
    records = []
    @lru_cache(4)
    def branches(sid, method):
        return load_branches(source/paths[sid, method])
    for r in matches.itertuples():
        if not pd.isna(r.reason) or pd.isna(r.branch_id) or (r.sample_id, r.method) not in paths:
            continue
        sid = r.sample_id
        a, b = branches(sid, "exact"), branches(sid, r.method)
        x, y = a[int(r.branch_id)], b[int(r.variant_branch_id)]
        if not x["runs"] or not y["runs"]:
            continue
        for i, j in common_ranges(x, y, int(r.reverse), float(r.phase)):
            if min(len(i), len(j)) < 16 or min((len(i)-1)*x["step"], (len(j)-1)*y["step"]) < 15:
                continue
            if any(z["closed"] and len(idx) == len(z["valid"]) for z, idx in [(x, i), (y, j)]):
                continue
            left = a[int(r.branch_id)]["points"][i]
            right = b[int(r.variant_branch_id)]["points"][j]
            flip = fm.orientation(left, float(np.linalg.norm(np.diff(left, axis=0), axis=1).sum()))
            if flip is None or fm.orientation(right, np.linalg.norm(np.diff(right, axis=0), axis=1).sum()) is None:
                continue
            if flip:
                left, right = left[::-1], right[::-1]
            ma, mb = primitive_metrics(left), primitive_metrics(right)
            records.append(dict(sample_id=sid, method=r.method, feature="bow_abs",
                                original=ma["bow_abs"], variant=mb["bow_abs"], length=ma["length"]))
            records.append(dict(sample_id=sid, method=r.method, feature="line_rmse_ratio",
                                original=ma["line_rmse_ratio"], variant=mb["line_rmse_ratio"], length=ma["length"]))
    paired = []
    if not records:
        pd.DataFrame(paired, columns=["sample_id", "method", "feature", "original", "variant"]).to_csv(out/"tables/paired_changes.csv", index=False)
        return paired
    for (sid, method, feature), g in pd.DataFrame(records).groupby(["sample_id", "method", "feature"]):
        x, y = np.average(g[["original", "variant"]], axis=0, weights=g.length)
        paired.append(dict(sample_id=sid, method=method, feature=feature, original=x, variant=y))
    pd.DataFrame(paired, columns=["sample_id", "method", "feature", "original", "variant"]).to_csv(
        out/"tables/paired_changes.csv", index=False)
    return paired




CP = ["p1x", "p1y", "p2x", "p2y"]
FEATURES = ["bow_abs", "line_rmse_ratio"]


def _curves(local, fit):
    t = fit["t"]
    curves = dict(line=local[0]+t[:, None]*(local[-1]-local[0]),
                  quadratic=quadratic_bezier(fit["quadratic"], t),
                  cubic=bezier(fit["controls"], t))
    if fit["two"] is not None:
        a, b = fit["two"]
        k = fit["split"]
        curves["two_cubic"] = np.vstack([bezier(a, t[:k+1]/t[k]),
                                         bezier(b, (t[k+1:]-t[k])/(1-t[k]))])
    return curves


def _template_predictions(out, frame, arrays):
    scores, stability = [], []
    rng = np.random.default_rng(59)
    for fold, train, test in splits(frame):
        training = frame[train & (frame.template_eligible == 1)]
        means, covs, bands, support = {}, [], [], []
        for group, g in training.groupby("template_group"):
            if len(g) < 30 or g.page_id.nunique() < 5 or g.label.nunique() < 5:
                continue
            mean, cov, pages, labels = balanced_template(g)
            means[group] = mean
            covs.append(cov)
            weights, _ = _weights(g)
            quantiles = []
            for col in CP:
                x = g[col].to_numpy()
                order = np.argsort(x)
                idx = np.searchsorted(weights[order].cumsum(), [.025, .975])
                quantiles.append(x[order[idx]])
            bands.append(np.array(quantiles).T)
            support.append(dict(group=group, segments=len(g), pages=len(pages), labels=int(labels)))
            if fold == "full_train":
                cells = g.groupby(["page_id", "label"])[CP].mean()
                by_page = cells.groupby(level=0).mean().to_numpy()
                counts = g.groupby("page_id").size().to_numpy()
                names = [set(cells.loc[p].index) for p in pages]
                draws = rng.integers(len(pages), size=(200, len(pages)))
                valid = [d for d in draws if len(set(d)) >= 5 and counts[d].sum() >= 30
                         and len(set.union(*(names[i] for i in d))) >= 5]
                stability.append(dict(group=group, valid=len(valid), draws=200,
                    status="descriptive" if len(valid) >= 180 else "insufficient",
                    interval=np.percentile(by_page[valid].mean(axis=1), [2.5, 97.5], axis=0).tolist()
                    if valid else None))
        folder = out/"models"/fold
        folder.mkdir(parents=True, exist_ok=True)
        cov = np.asarray(covs).reshape(-1, 4, 4)
        sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        den = sd[:, :, None]*sd[:, None, :]
        np.savez(folder/"templates.npz", groups=np.asarray(list(means), str),
                 means=np.asarray(list(means.values())).reshape(-1, 2, 2), covariances=cov,
                 correlations=np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0),
                 quantiles=np.asarray(bands).reshape(-1, 2, 4), support=np.asarray(json.dumps(support)))
        save(folder/"settings.json", dict(fold=fold, train_pages=sorted(set(training.page_id)),
             minimum=dict(segments=30, pages=5, labels=5), support=support,
             weighting="page/label/segment", quantiles=[.025, .975], control_order=CP))
        for r in frame[test & (frame.template_eligible == 1)].itertuples():
            local, fitted = arrays[r.segment_id]
            t = _parameters(local)
            def error(pred):
                return float(np.sqrt(np.mean((pred[1:-1]-local[1:-1])**2)))
            mean = means.get(r.template_group)
            scores.append(dict(fold=fold, sample_id=r.sample_id, segment_id=r.segment_id,
                page_id=r.page_id, label=r.label, template_group=r.template_group, length=r.length,
                template_rmse_ratio=error(bezier(np.vstack([local[0], mean, local[-1]]), t))
                if mean is not None else np.nan, same_segment_rmse_ratio=error(fitted),
                line_rmse_ratio=error(t[:, None]*local[-1]), supported=int(mean is not None)))
    table = pd.DataFrame(scores, columns=["fold", "sample_id", "segment_id", "page_id", "label",
        "template_group", "length", "template_rmse_ratio", "same_segment_rmse_ratio", "line_rmse_ratio", "supported"])
    table.to_csv(out/"tables/template_scores.csv", index=False)
    page_rows = []
    for (pid, label, sid), g in table[table.supported == 1].groupby(["page_id", "label", "sample_id"]):
        x, y, z = np.average(g[["template_rmse_ratio", "same_segment_rmse_ratio", "line_rmse_ratio"]],
                             weights=g.length, axis=0)
        page_rows.append(dict(page_id=pid, label=label, sample_id=sid, template=x,
                              same_segment=y, line=z, improvement=z-x))
    samples = pd.DataFrame(page_rows, columns=["page_id", "label", "sample_id", "template",
                                               "same_segment", "line", "improvement"])
    summary = {}
    for level, pages, n in [("all", 1, 1), ("relaxed", 2, 4), ("main", 5, 10), ("high", 10, 10)]:
        g = samples.groupby("label").filter(lambda v: v.page_id.nunique() >= pages and len(v) >= n)
        losses = g.groupby(["page_id", "label"])[["template", "same_segment", "line", "improvement"]].median()
        page = losses.groupby(level=0).median()
        page.to_csv(out/"tables"/f"page_loss_{level}.csv")
        summary[level] = dict(samples=len(g), labels=int(g.label.nunique()),
            reverse_pages=page.index[page.improvement < 0].tolist(),
            sample_median=float(g.improvement.median()) if len(g) else None,
            **intervals(page.improvement, 16))
    save(out/"comparison.json", dict(page_loss=summary, full_train_refit=stability))
    with np.load(out/"models/full_train/templates.npz", allow_pickle=False) as z:
        np.savez(out/"arrays/control_covariance.npz", **z)
    return summary


def _sample_metrics(primitives):
    g = primitives.dropna(subset=FEATURES)
    total = g.groupby("sample_id").length.sum()
    return g[FEATURES].mul(g.length, axis=0).groupby(g.sample_id).sum().div(total, axis=0).reset_index()


def _references(root, base, pilot, frame, out):
    paths = [base/"exp10_curves/tables"/(n+".csv") for n in ("selection", "bezier", "clusters")]
    angle = root/("tmp/exp17_direction/pilot" if pilot else "exp17_direction")/"tables/segment_angles.csv"
    if angle.exists() or not pilot:
        angles = read_frame(angle)
        frame = frame.merge(angles[["segment_id", "axis"]].rename(columns={"axis": "axis_exp17"}),
                            on="segment_id", how="left", validate="1:1")
    if all(p.exists() for p in paths) or not pilot:
        old, bez, clusters = map(read_frame, paths)
        require(set(old.page_id) <= set(PAGES) and set(old.split) == {"train"}, "legacy boundary")
        old = old.merge(bez.groupby("curve_id").normalized_rmse.mean(), on="curve_id", how="left")
        old = old.merge(clusters[["curve_id", "k", "cluster"]], on="curve_id", how="left")
        frame[["sample_id", "branch_id", "segment_id", "template_group", "selected_rmse"]].merge(
            old, on=["sample_id", "branch_id"]).to_csv(out/"tables/legacy_comparison.csv", index=False)
    return frame, {str(p): digest(p) for p in [angle, *paths] if p.is_file()}


def _stratified(g, count):
    g = g.sample(frac=1, random_state=59).copy()
    g["rank"] = g.groupby(["page_id", "character_type", "size_bin"]).cumcount()
    g["page_rank"] = g.sort_values("rank", kind="stable").groupby("page_id").cumcount()
    return g.sort_values(["page_rank", "rank"], kind="stable").head(count)



def run(root, base, pilot=False):
    root, base = Path(root), Path(base)
    source = root/("tmp/a_reliability/pilot" if pilot else "a_reliability")
    out = root/("tmp/exp16_primitives/pilot" if pilot else "exp16_primitives")
    require(not (out/"done.json").exists(), "sealed experiment")
    for d in ("tables", "arrays", "models", "figures", "checks"):
        (out/d).mkdir(parents=True, exist_ok=True)
    tables = out/"tables"
    variants = read_frame(source/"tables/variants.csv")
    ids = read_frame(root/"inputs/train_ids.csv").set_index("sample_id", verify_integrity=True)
    require(set(ids.page_id) <= set(PAGES) and (ids.split == "train").all(), "training pages")
    require(variants.page_id.eq(variants.sample_id.map(ids.page_id)).all()
            and variants.label.eq(variants.sample_id.map(ids.label)).all(), "sample identity")
    require(not variants.duplicated(["sample_id", "method"]).any(), "duplicate variant")
    for r in variants[variants.valid == 1].itertuples():
        file = source/r.array_path
        require(file.resolve().is_relative_to(source.resolve()) and digest(file) == r.sha256, str(file))
    originals = variants[variants.method == "exact"]
    segments = read_frame(source/"tables/segments.csv")
    raw = segments[(segments.method == "exact") & (segments.scale.astype(str) == "1.5")]
    exact = raw[raw.eligible == 1]
    require(exact.segment_id.is_unique and len(exact), "missing or duplicate segment")
    grouped = {sid: g for sid, g in exact.groupby("sample_id")}
    arrays, rows, fits, controls, transforms, exceptions, components = {}, [], [], [], [], [], []
    for sample in originals.itertuples():
        sid = sample.sample_id
        with np.load(source/sample.array_path, allow_pickle=False) as z:
            require(str(z["sample_id"].item()) == sid and z["method"].item() == "exact", sid)
            components.extend(dict(sample_id=sid, page_id=sample.page_id, **c)
                              for c in component_features(z["mask"].astype(bool)))
            if sid not in grouped:
                continue
            branches = load_branches(z)
        for r in grouped[sid].itertuples():
            key = r.segment_id
            branch = branches[int(r.branch_id)]
            run = next(q for q in branch["runs"] if q["segment_id"] == key)
            require(run["eligible"] and sample.array_path == r.array_path and sample.label == r.label
                    and sample.page_id == r.page_id, key)
            index = run["indices"]
            points, kappa, tangent = (branch[k][index] for k in ("points", "kappa", "tangent"))
            meta = {k: getattr(r, k) for k in META}
            meta.update(array_path=r.array_path, step=branch["step"], raw_points=len(branch["xy"]),
                        raw_length=branch["raw_length"], source_length=run["length"])
            row = dict(meta, template_eligible=0, reverse=-1, selected_model="not_fitted",
                       selected_rmse=np.nan, reason="", peaks=len(find_peaks(abs(kappa))[0]),
                       periodic_rmse_ratio=np.nan, chord_ratio=np.nan, bow_signed=np.nan,
                       bow_abs=np.nan, max_orthogonal_ratio=np.nan, line_rmse_ratio=np.nan,
                       endpoint_tangent_angle=np.nan, axis=np.nan)
            rows.append(row)
            if run["closed"]:
                # A periodic first harmonic is an ellipse with no distinguished chord.
                t = np.arange(len(points))*2*np.pi/len(points)
                design = np.column_stack([np.ones_like(t), np.sin(t), np.cos(t)])
                pred = design@np.linalg.lstsq(design, points, rcond=None)[0]
                row.update(template_group="closed", selected_model="periodic_harmonic",
                           periodic_rmse_ratio=float(np.sqrt(np.mean((pred-points)**2))/run["length"]),
                           reason="periodic_no_chord")
                arrays[key] = (points, pred)
            else:
                p, local, reverse, m = local_coordinates(points, tangent)
                row.update(length=m["length"], chord_ratio=m["chord_ratio"], reverse=reverse)
                if reverse < 0:
                    row.update(template_group="indeterminate", reason="indeterminate_orientation")
                    arrays[key] = (points, None)
                else:
                    row.update({k: v for k, v in m.items() if not k.startswith("_")})
                    group = classify(row, -kappa[::-1] if reverse else kappa, branch["step"])
                    if group.startswith("curved"):
                        group += "_"+("multi" if row["peaks"] > 1 else str(row["peaks"]))
                    row.update(template_group=group)
                    try:
                        fit = fit_all(local)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        row.update(reason="fit_failed", detail=str(exc))
                        arrays[key] = (points, None)
                    else:
                        model = fit["selected"]
                        row.update(template_eligible=1, selected_model=model,
                                   selected_rmse=fit["full"][model], reason=fit["reason"])
                        arrays[key] = (local, _curves(local, fit)[model])
                        meta.update(length=m["length"])
                        for name in MODELS:
                            fits.append(dict(meta, model=name, full_rmse=fit["full"].get(name, np.nan),
                                cv_rmse=fit["cv"][name], selected=int(name == model),
                                reason="" if np.isfinite(fit["cv"][name]) else "insufficient_support"))
                        controls.append(dict(meta, group=group, **dict(zip(CP, fit["controls"][1:3].ravel())),
                            quadratic=json.dumps(fit["quadratic"].tolist()),
                            pieces=json.dumps(np.asarray(fit["two"]).tolist()), split=fit["split"]))
                        transforms.append(dict(meta, group=group, reverse=reverse,
                            start_x=p[0, 0], start_y=p[0, 1], chord_x=m["_chord"][0], chord_y=m["_chord"][1],
                            normal_x=m["_normal"][0], normal_y=m["_normal"][1],
                            rotation_rad=np.arctan2(m["_chord"][1], m["_chord"][0])))
            if row["reason"]:
                exceptions.append(dict(stage="exp16", object_key=key, issue=row["reason"],
                    reason=row.get("detail", row["reason"]), impact="local fit or selection unavailable"))
    require(len(rows) == len(exact), "segment coverage")
    frame, inputs = _references(root, base, pilot, pd.DataFrame(rows), out)
    for file in [root/"inputs/train_ids.csv", *(source/"tables"/(n+".csv") for n in ["variants","matches","segments"])]:
        inputs[str(file)] = digest(file)
    frame.to_csv(tables/"primitives.csv", index=False)
    cp = pd.DataFrame(controls) if controls else pd.DataFrame(columns=META+["group", *CP])
    cp.to_csv(tables/"control_points.csv", index=False)
    pd.DataFrame(fits or [], columns=None if fits else META+["model", "full_rmse", "cv_rmse"]).to_csv(
        tables/"fit_errors.csv", index=False)
    pd.DataFrame(transforms, columns=None if transforms else META+["group", "reverse"]).to_csv(
        tables/"transforms.csv", index=False)
    pd.DataFrame(components, columns=["sample_id", "page_id", "component", "area", "cx", "cy", "axis",
                                      "eccentricity"]).to_csv(tables/"components.csv", index=False)
    issues = pd.DataFrame(exceptions, columns=["stage", "object_key", "issue", "reason", "impact"])
    issues.to_csv(tables/"exceptions.csv", index=False)
    issues[issues.issue == "fit_failed"].to_csv(tables/"failed.csv", index=False)
    np.savez_compressed(out/"arrays/local.npz", **{k: arrays[k][0] for k in cp.segment_id})
    set_of_controls = set(cp.segment_id)
    unaligned = {k: v[0] for k, v in arrays.items() if v[1] is None or k not in set_of_controls}
    np.savez_compressed(out/"arrays/unaligned.npz", **unaligned)
    summary = _template_predictions(out, frame.merge(cp[["segment_id", *CP]], how="left",
                                      on="segment_id", validate="1:1"), arrays)
    paired = _paired(source, variants, out)
    primary = originals.merge(_sample_metrics(frame), how="left", on="sample_id", validate="1:1")
    primary[["sample_id", *FEATURES]].to_csv(tables/"primary.csv", index=False)
    collected = {"measurement": [], "cross_pairs": [], "paired_support": []}
    for feature in FEATURES:
        records = primary.rename(columns={feature: "value"}).to_dict("records")
        result = q_tables(records, [r for r in paired if r["feature"] == feature])
        for values, data in zip(collected.values(), result):
            values.extend(dict(feature=feature, **r) for r in data)
    for name, records in collected.items():
        pd.DataFrame(records, columns=None if records else ["feature", "method"]).to_csv(tables/f"{name}.csv", index=False)
    cover = originals[["sample_id", "page_id", "label", "size_bin"]].copy()
    cover["raw"] = cover.sample_id.map(raw.groupby("sample_id").size()).fillna(0)
    cover["eligible"] = cover.sample_id.map(frame.groupby("sample_id").size()).fillna(0)
    cover["fitted"] = cover.sample_id.map(frame.groupby("sample_id").template_eligible.sum()).fillna(0)
    cover["matched"] = cover.sample_id.isin({r["sample_id"] for r in paired})
    cover["failed"] = cover.sample_id.map(frame[frame.reason == "fit_failed"].groupby("sample_id").size()).fillna(0)
    cover.to_csv(tables/"coverage.csv", index=False)
    recompute = []
    for r in _stratified(frame[frame.template_eligible == 1].drop_duplicates("sample_id"), 16).itertuples():
        branch = load_branches(source/r.array_path)[int(r.branch_id)]
        idx = next(q["indices"] for q in branch["runs"] if q["segment_id"] == r.segment_id)
        p, local, _, m = local_coordinates(branch["points"][idx])
        fit = fit_all(local)
        rebuilt = m["_start"]+m["length"]*(local[:, :1]*m["_chord"]+local[:, 1:]*m["_normal"])
        err = max(float(fit["selected"] != r.selected_model), abs(m["bow_abs"]-r.bow_abs),
                  abs(m["line_rmse_ratio"]-r.line_rmse_ratio), np.max(abs(rebuilt-p)),
                  abs(fit["full"][r.selected_model]-r.selected_rmse))
        recompute.append(dict(sample_id=r.sample_id, segment_id=r.segment_id, max_abs_error=float(err), passed=err <= 1e-9))
    checks = pd.DataFrame(recompute, columns=["sample_id", "segment_id", "max_abs_error", "passed"])
    checks.to_csv(out/"checks/recompute.csv", index=False)
    require(checks.passed.all(), "recomputation failed")
    save(out/"settings.json", dict(experiment="exp16", seed=59, straight_ratio=.9, improvement=.1,
         minimum=dict(segments=30, pages=5, labels=5), pilot=pilot, inputs=inputs,
         small_components="area<=80 px and <=20% of mask, (x,-y)", cv="five interleaved holdouts, fixed endpoints",
         error="coordinate RMSE/L, interior points in template_scores, orthogonal RMS/L in primitives",
         grouping="20 degree window, unsigned curvature local maxima, minority turn fraction 0.05",
         weighting="page/label/segment", split="nearest feasible midpoint on training arc"))
    _figures(out, frame, cp, arrays)
    maximum = max((r["max_abs_error"] for r in recompute), default=None)
    save(out/"checks.json", dict(segments=len(frame), fits=len(fits), components=len(components),
         recompute_max_error=maximum, pilot=pilot, native_visual_review="pending"))
    (out/"report.md").write_text(f"# EXP16 几何基元\n\n共 {len(frame)} 段，局部拟合 {len(cp)} 段，"
        f"闭环 {frame.closed.sum()} 段另用周期一阶谐波对照。小组件 {len(components)} 个。"
        f"独立复算 {len(checks)} 例，最大误差 {maximum}。\n\n页外模板按被测段分组及边界条件预测，"
        "同段误差仅描述拟合。正改善表示优于直线。主层结果如下，其他层和重拟合见 comparison.json。\n\n"
        +json.dumps(summary["main"], ensure_ascii=False)+"\n", encoding="utf8")
    return dict(segments=len(frame), fits=len(fits))



def _figures(out, frame, cp, arrays):
    import matplotlib.pyplot as plt
    selected = []
    for name, limit in [("primitive_atlas", 20), ("bad_fits", 5)]:
        rows = []
        for _, g in frame.groupby("template_group"):
            if name == "bad_fits":
                g = g.assign(err=g.selected_rmse.fillna(g.periodic_rmse_ratio)).dropna(subset=["err"])
                rows.extend(g.nlargest(limit, "err").to_dict("records"))
            else:
                rows.extend(_stratified(g, limit).to_dict("records"))
        # Thirty panels per page keep labels and sample keys legible at native size.
        for page, offset in enumerate(range(0, max(1, len(rows)), 30), 1):
            chunk = rows[offset:offset+30]
            stem = name if page == 1 else f"{name}_{page:02d}"
            n = max(1, (len(chunk)+4)//5)
            fig, axes = plt.subplots(n, 5, figsize=(15, 2.25*n), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            if not chunk:
                axes.flat[0].text(.1, .5, "No eligible fits")
            for ax, r in zip(axes.flat, chunk):
                key = r["segment_id"]
                x, pred = arrays[key]
                ax.plot(*x.T, color="#555555", lw=2)
                if pred is not None:
                    ax.plot(*pred.T, color="#0059e6" if name == "primitive_atlas" else "#d02614", lw=1)
                error = r["periodic_rmse_ratio"] if r["closed"] else r["selected_rmse"]
                ax.set_title(f"{r['template_group']} | {r['selected_model']} {error:.4f}\n{key}", fontsize=7)
                ax.set_aspect("equal")
                selected.append(dict(group=r["template_group"], sample_id=r["sample_id"], segment_id=key,
                    geometric_name=r["template_group"], visual_hypothesis="", uncertainty="pending", figure=stem))
            fig.tight_layout()
            figure(out, fig, stem, [out/"tables/primitives.csv", out/"tables/control_points.csv",
                out/"arrays/local.npz", out/"arrays/unaligned.npz", out/"settings.json"],
                [r["segment_id"] for r in chunk], "page/type/size strata" if limit == 20 else "largest RMSE/L",
                limit=limit, page=page, normalization="chord frame / L for fitted open segments, otherwise (x,-y) px")
    pd.DataFrame(selected).to_csv(out/"tables/semantic_review.csv", index=False)
    with np.load(out/"arrays/control_covariance.npz", allow_pickle=False) as z:
        groups, means, covs = z["groups"], z["means"], z["covariances"]
    n = max(1, (len(groups)+2)//3)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5*n), squeeze=False)
    if not len(groups):
        axes.flat[0].text(.1, .5, "No supported control group")
    for ax, group, mean, cov in zip(axes.flat, groups, means, covs):
        g = cp[cp.group == group]
        for j, colour in [(0, "#0059e6"), (2, "#d02614")]:
            ax.scatter(*g[CP[j:j+2]].to_numpy().T, s=5, color=colour, alpha=.2, label="P"+str(1+j//2))
            values, vectors = np.linalg.eigh(cov[j:j+2, j:j+2])
            theta = np.linspace(0, 2*np.pi, 100)
            ellipse = 2*np.sqrt(np.maximum(values, 0))[:, None]*np.array([np.cos(theta), np.sin(theta)])
            ax.plot(*(mean[j//2, :, None]+vectors@ellipse), color=colour)
        ax.set_title(f"{group} | n={len(g)} | 2 SD", fontsize=9)
        ax.legend(fontsize=7)
        ax.set_aspect("equal", adjustable="datalim")
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.tight_layout()
    figure(out, fig, "control_ellipses", [out/"tables/control_points.csv", out/"arrays/control_covariance.npz"],
           groups.tolist(), "page/label/segment weighted covariance, two standard deviations")


def _finish(root, out, pilot, checks):
    if not pilot and checks.get("native_visual_review") != "pending":
        save(out/"done.json", dict(status="passed", finished=pd.Timestamp.now().isoformat(),
             config=digest(root/"config.json"), code=digest(__file__), inputs=load(out/"settings.json")["inputs"],
             conclusion="descriptive", native_visual_review=checks["native_visual_review"],
             files={p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*") if p.is_file() and p.name != "done.json"}))


def record_visual_review(root, decisions, summary, pilot=False):
    root = Path(root)
    out = root/"tmp/exp16_primitives/pilot" if pilot else root/"exp16_primitives"
    require(not (out/"done.json").exists(), "sealed experiment")
    require({p.stem for p in (out/"figures").glob("*.png")} <=
            {Path(d["figure"]).stem for d in decisions}, "review all figures")
    table = root/"checks/exp16_primitives"/("pilot_visual_review.csv" if pilot else "visual_review.csv")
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
