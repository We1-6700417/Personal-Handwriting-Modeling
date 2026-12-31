"""EXP18. Window-local geometry on contiguous training arcs, in mathematical xy."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import textwrap

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment

from .folds import partition, read_frame, rng
from .io import PAGES, digest, load, require, save
from .matching import META, THRESHOLDS, common_ranges, q_tables
from .plots import figure
from .reliability import SCALES, load_branches, replay

MAIN = (30, 1.5)
GAPS = ["position_gap", "tangent_angle", "curvature_gap"]
METRICS = ["delta_abs", "radius_w", "radius_q95", "b_w", "asymmetry", *GAPS]


def _window(peak, radius, n, closed):
    """Sample the two exact fractional endpoints without bridging invalid gaps."""
    left, right = peak-radius, peak+radius
    if not closed:
        left, right = max(0., left), min(n-1., right)
    return np.r_[left, np.arange(np.floor(left)+1, np.ceil(right)), right]


def _interp(arr, u):
    lo = np.floor(u).astype(int)
    t = u-lo
    if arr.ndim == 2:
        t = t[:, None]
    return arr[lo % len(arr)]*(1-t) + arr[(lo+1) % len(arr)]*t


def detect(kappa, step, width, deadband, threshold=30., width_factor=1.5, closed=False):
    k = np.asarray(kappa, float)
    n = len(k)
    if n < 5 or not np.isfinite(width) or width <= 0:
        return [], []
    require(step > 0 and np.isfinite(k).all(), "invalid arc")
    radius = max(3., width_factor*width)/step
    signal = np.tile(abs(k), 3) if closed else np.r_[-np.inf, abs(k), -np.inf]
    peaks = find_peaks(signal, height=deadband)[0] - (n if closed else 1)
    accepted, rejected, candidates = [], [], []
    for p in peaks[(peaks >= 0) & (peaks < n)]:
        p = int(p)
        reason = ""
        if closed and 2*radius >= n:
            reason = "short_cycle"
        if not closed and (p < radius or p+radius > n-1):
            reason = "short_endpoint"
        u = _window(p, min(radius, n/2) if closed else radius, n, closed)
        values = _interp(k, u)
        delta, total = (float(trapezoid(v, u*step)) for v in (values, abs(values)))
        ratio = abs(delta)/total if total else 0.
        if not reason:
            if ratio < .8:
                reason = "opposite_turn"
            elif abs(delta) < np.deg2rad(threshold):
                reason = "below_angle"
        item = dict(peak=p, lo=float(u[0]), hi=float(u[-1]), delta=delta,
                    absolute=total, coherence=ratio, passed=not reason, reason=reason)
        (rejected if reason else candidates).append(item)
    for item in sorted(candidates, key=lambda e: -e["absolute"]):
        for prior in accepted:
            d = abs(prior["peak"]-item["peak"])
            if (min(d, n-d) if closed else d) <= 2*radius:
                item.update(reason="overlap", suppressed_by=prior["peak"], passed=False)
                rejected.append(item)
                break
        else:
            accepted.append(item)
    return sorted(accepted, key=lambda e: e["peak"]), rejected


def _seam(s, points, seam, width):
    fits = []
    for sign in (-1, 1):
        t = s-seam
        use = (sign*t >= -1e-10) & (sign*t <= 8.)
        if use.sum() < 4:
            return dict.fromkeys(GAPS, np.nan)
        a, v, pos = np.polyfit(t[use], points[use], 2)
        speed = np.linalg.norm(v)
        if speed <= 1e-12:
            return dict.fromkeys(GAPS, np.nan)
        curvature = 2*(v[0]*a[1]-v[1]*a[0])/speed**3
        fits.append((pos, v/speed, curvature))
    (p, u, c), (q, v, d) = fits
    return dict(position_gap=np.linalg.norm(p-q)/width,
                tangent_angle=abs(np.arctan2(u[0]*v[1]-u[1]*v[0], u@v)),
                curvature_gap=abs(c-d)*width)


def transition(kappa, points, step, width, closed=False, deadband=0., s=None):
    k, points = np.asarray(kappa, float), np.asarray(points, float)
    if len(k) < 5 or not np.isfinite(width) or width <= 0:
        return {}
    require(step > 0 and np.isfinite(step), "invalid arc")
    if closed:
        if s is not None:
            s = np.asarray(s, float)
            if len(s) == len(k):
                s = np.r_[s, s[-1]+step]
            require(len(s) == len(k)+1 and np.all(np.diff(s) > 0), "closed arc coordinates")
        k, points = np.r_[k, k[0]], np.vstack([points, points[0]])
    s = np.arange(len(k))*step if s is None else np.asarray(s)
    require(len(s) == len(k) and np.all(np.diff(s) > 0), "arc coordinates")
    cum = cumulative_trapezoid(abs(k), s, initial=0.)
    if cum[-1] <= 0:
        return {}
    s10, s50, s90 = np.interp(cum[-1]*np.array([.1, .5, .9]), cum, s)
    b = s90-s10
    inner = np.r_[s10, s[(s > s10) & (s < s90)], s90]
    delta = trapezoid(np.interp(inner, s, k), inner)
    q = np.percentile(abs(k[:-1] if closed else k), 95)
    radius = b/abs(delta) if b > 0 and abs(delta) > max(1e-12, deadband*b) else np.nan
    inverse = 1/q if q > deadband else np.nan
    return dict(s10=s10, s50=s50, s90=s90, b=b, b_w=b/width,
                asymmetry=abs((s90+s10-2*s50)/b) if b > 0 else np.nan,
                delta_b=delta, radius=radius,
                radius_w=radius/width, radius_q95_px=inverse, radius_q95=inverse/width,
                **_seam(s, points, s50, width))


def _features(branch, index, floor, params=MAIN, junction=None, reverse=False):
    step = branch["step"]
    index = np.asarray(index)
    reverse = bool(reverse or (len(index) > 1 and np.all(np.diff(index) < 0)))
    closed = branch["closed"] and len(index) == len(branch["s"])
    valid = index[branch["width_valid"][index]]
    width = float(np.median(branch["width"][valid])) if len(valid) else np.nan
    k = (-1. if reverse else 1.)*branch["kappa"][index]
    found, lost = detect(k, step, width, floor, *params, closed)
    for e in [*found, *lost]:
        p = e["peak"]
        e.update(width=width, peak_index=index[p], raw_s=branch["raw_s"][index[p]],
                 delta_rad=e["delta"], absolute_rad=e["absolute"], delta_abs=abs(e["delta"]),
                 peak_u=branch["raw_s"][index[p]]/branch["raw_length"])
        if e["reason"] == "short_endpoint" and junction is not None:
            reach = max(3., params[1]*width)/step
            endpoints = [branch["xy"][i] for i, test in
                         ((0, p < reach), (-1, p+reach > len(k)-1)) if test]
            if any(junction[y, x] for x, y in endpoints):
                e["reason"] = "junction"
        if e["passed"]:
            u = _window(p, max(3., params[1]*width)/step, len(k), closed)
            xy, v, s = _interp(branch["points"][index], u), _interp(k, u), (u-u[0])*step
            e.update(transition(v, xy, step, width, deadband=floor, s=s))
            e["window"] = np.column_stack([s, xy, v, (u-p)*step])
    return found, lost


def _qualifies(b, idx):
    return len(idx) >= 16 and (len(idx)-1+int(b["closed"] and len(idx)==len(b["s"])))*b["step"] >= 15


def _floor(b, scale, noise):
    if scale != "relative_width":
        return noise[scale]["deadband"]
    key = min((k for k in noise if k.startswith("relative_")),
              key=lambda k: abs(float(k[9:])-b["sigma_samples"]))
    return noise[key]["deadband"]


def _assign(main, alt, length, closed):
    """Maximum cardinality, then nearest one-to-one match within w and same sign."""
    if not main or not alt:
        return {}
    d = np.abs(np.subtract.outer([a["raw_s"] for a in main], [b["raw_s"] for b in alt]))
    if closed:
        d = np.minimum(d, length-d)
    sign = np.multiply.outer([a["delta"] for a in main], [b["delta"] for b in alt]) > 0
    valid = sign & (d <= np.array([a["width"] for a in main])[:, None])
    i, j = linear_sum_assignment(np.where(valid, d, (length+1)*(len(main)+1)))
    return {a: (b, d[a,b]) for a,b in zip(i,j) if valid[a,b]}


def _aggregate(events):
    result = {}
    for key in METRICS:
        ok = [e for e in events if np.isfinite(e[key])]
        result[key] = np.average([e[key] for e in ok], weights=[e["b"] for e in ok]) if ok else np.nan
    return result


def _within(event, index):
    return set(event["support"]).issubset(index)


def _compare(a, b, main, scale, noise):
    records, pairs = [], []
    pending = {e["event_id"]: dict(event_id=e["event_id"], scale=scale,
               sample_id=e["sample_id"], branch_id=e["branch_id"], segment_id=e["segment_id"],
               peak_u_main=e["peak_u"], matched=0, common=0, reason="outside_common") for e in main}
    if b["runs"]:
        for ix, iy in common_ranges(a, b):
            if not (_qualifies(a, ix) and _qualifies(b, iy)):
                continue
            here = [e for e in main if _within(e, ix)]
            if not here:
                continue
            alt, lost = _features(b, iy, _floor(b, scale, noise))
            assigned = _assign(here, alt, a["raw_length"], a["closed"])
            for i, e in enumerate(here):
                row = pending[e["event_id"]]
                row.update(sigma=b["sigma_samples"], reason="no_peak", candidates=len(alt), common=1)
                if alt:
                    dist = abs(np.array([f["raw_s"] for f in alt])-e["raw_s"])
                    if a["closed"]:
                        dist = np.minimum(dist, a["raw_length"]-dist)
                    j = assigned[i][0] if i in assigned else int(np.argmin(dist))
                    other = alt[j]
                    agree = int(e["delta"]*other["delta"] > 0)
                    row.update(peak_u_alt=other["peak_u"], distance_px=dist[j],
                               distance_w=dist[j]/e["width"], sign_agree=agree,
                               reason="opposite" if not agree else "far_or_taken")
                    if i in assigned:
                        row.update(matched=1, reason="matched")
                        pairs.append((e, other))
                        if np.isfinite(b["sigma_samples"]) and not np.isclose(
                                b["sigma_samples"], a["sigma_samples"]):
                            e["stable"] = 1
                elif lost:
                    row["reason"] = "no_accepted_peak"
                    row["strongest_rejected_rad"] = max(abs(f["delta"]) for f in lost)
                if lost:
                    row["rejected_reasons"] = "|".join(sorted({f["reason"] for f in lost}))
    for row in pending.values():
        row["peak_lost"] = int(row["common"] and not row["matched"] and
                               row["reason"] in ("no_peak", "no_accepted_peak"))
    return list(pending.values()), pairs


def _threshold_pairs(branches, main, other, links, noise):
    pairs = []
    for link in links:
        bid, vid = int(link.branch_id), int(link.variant_branch_id)
        if not main.get(bid):
            continue
        a, b = branches[bid], other[vid]
        for ix, iy in common_ranges(a, b, link.reverse, link.phase):
            if not (_qualifies(a, ix) and _qualifies(b, iy)):
                continue
            here = [e for e in main[bid] if e["stable"] and _within(e, ix)]
            if not here:
                continue
            alt, _ = _features(b, iy, _floor(b, "1.5", noise), reverse=bool(link.reverse))
            for e in alt:
                u = e["peak_u"]
                if b["closed"]:
                    u = ((u-link.phase)*(-1 if link.reverse else 1)) % 1.
                elif link.reverse:
                    u = 1-u
                e["raw_s"] = u*a["raw_length"]
            match = _assign(here, alt, a["raw_length"], a["closed"])
            pairs.extend((here[i], alt[j]) for i,(j,_) in match.items())
    return pairs


def _load(source, row, scales):
    path = source/row.array_path
    require(path.resolve().is_relative_to((source/"arrays").resolve())
            and digest(path) == row.sha256, row.sample_id)
    with np.load(path, allow_pickle=False) as z:
        require(z["sample_id"].item() == row.sample_id and z["method"].item() == row.method,
                "array identity")
        return {scale: load_branches(z, scale) for scale in scales}, z["junction_mask"]


def _page(dest, source, base, variants, links, noise, legacy, energy, cfg):
    events, lost, matches, samples, changes, windows = [], [], [], [], [], []
    offset = 0
    for sid, group in variants.groupby("sample_id"):
        methods = {r.method:r for r in group.itertuples()}
        row = methods["exact"]
        meta = {key:getattr(row, key) for key in META}
        scales, junction = _load(source, row, SCALES)
        branches = scales["1.5"]
        main = {}
        paired = {"scale_"+s:[] for s in SCALES[1:]}
        eligible = 0
        oldpath, keys = legacy[sid]
        path = base/oldpath
        require(path.resolve().is_relative_to((base/"exp06_curvature/arrays").resolve())
                and path.stem == sid, sid)
        with np.load(path, allow_pickle=False) as old:
            for bid, branch in branches.items():
                runs = [r for r in branch["runs"] if r["eligible"]]
                if not runs:
                    continue
                eligible += len(runs)
                key = f"branch{bid}_kappa"
                if not branch["restored_cycle"]:
                    require(key in keys, key)
                    np.testing.assert_allclose(branch["kappa"], old[key], atol=1e-9, rtol=1e-9)
                main[bid] = []
                for run in runs:
                    index = run["indices"]
                    segment = dict(meta, branch_id=bid, segment_id=run["segment_id"],
                                   length=run["length"], closed=int(run["closed"]),
                                   step=branch["step"], restored_cycle=int(branch["restored_cycle"]),
                                   exp08_energy=energy.get((sid,bid), np.nan))
                    for degree in cfg["degrees"]:
                        for factor in cfg["widths"]:
                            params = (degree, factor)
                            accepted, rejected = _features(branch, index, noise["1.5"]["deadband"],
                                                           params, junction)
                            extra = dict(segment, threshold=degree, width_factor=factor)
                            lost.extend(dict(extra, **e) for e in rejected)
                            for e in accepted:
                                event_id = f"{run['segment_id']}:{e['peak']}:{degree}:{factor}"
                                data = e.pop("window")
                                windows.append(data)
                                e.update(extra, event_id=event_id, stable=0, main=int(params==MAIN),
                                         start=offset, stop=offset+len(data))
                                offset += len(data)
                                events.append(e)
                                if params == MAIN:
                                    n = len(index)
                                    e["support"] = index[np.arange(int(np.floor(e["lo"])),
                                                                    int(np.ceil(e["hi"]))+1)%n]
                                    main[bid].append(e)
                if main[bid]:
                    for scale in SCALES[1:]:
                        rows, pairs = _compare(branch, scales[scale][bid], main[bid], scale, noise)
                        matches.extend(rows)
                        paired["scale_"+scale].extend(pairs)
        for method in THRESHOLDS:
            pairs = []
            accepted = links.get((sid,method), [])
            if accepted:
                variant, _ = _load(source, methods[method], ["1.5"])
                pairs = _threshold_pairs(branches, main, variant["1.5"], accepted, noise)
            paired[method] = pairs
        all_main = [e for group in main.values() for e in group]
        stable = [e for e in all_main if e["stable"]]
        for e in all_main:
            e.pop("support")
        samples.append(dict(meta, raw=len(branches), eligible=eligible, events=len(all_main),
                            matched=len(stable), failed=len(all_main)-len(stable), **_aggregate(stable)))
        for method, pairs in paired.items():
            orig = _aggregate([a for a,b in pairs])
            var = _aggregate([b for a,b in pairs])
            for key in METRICS:
                changes.append(dict(sample_id=sid, method=method, feature=key, n_events=len(pairs),
                                    original=orig[key], variant=var[key]))
    for name, rows in dict(events=events, suppressed=lost, scale_matches=matches,
                           samples=samples, paired_changes=changes).items():
        pd.DataFrame(rows).to_csv(dest/(name+".csv"), index=False)
    np.save(dest/"windows.npy", np.vstack(windows) if windows else np.empty((0,5)))


def _simulations():
    """Rasterize analytically defined strokes with tangent extensions at both ends."""
    y,x = np.mgrid[-64:65, -64:65]
    points = [(-42,0),(-12,0),(0,6),(12,0),(42,0)]
    distance = np.full((129,129), np.inf)
    grid = np.stack([x,y], axis=-1)
    for a,b in zip(points[:-1],points[1:]):
        a,b = np.asarray(a,float),np.asarray(b,float)
        delta = b-a
        t = np.clip(((grid-a)@delta)/(delta@delta), 0., 1.)
        distance = np.minimum(distance,np.linalg.norm(grid-(a+t[...,None]*delta),axis=-1))
    yield 0, -1, distance <= 2.5
    for angle in range(0, 180, 30):
        c,s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        u,v = x*c+y*s, y*c-x*s
        for r in (None, 0, 5, 10, 16):
            if r is None:
                dist = np.hypot(v, np.maximum(abs(u)-45, 0))
            else:
                d1 = np.hypot(v+r, u-np.clip(u,-42,0))
                d2 = np.hypot(u-r, v-np.clip(v,0,42))
                arc = np.where((u >= 0) & (v <= 0), abs(np.hypot(u,v)-r), np.inf)
                dist = np.minimum(np.minimum(d1,d2),arc)
            yield angle, r, dist <= 2.5


def _simulation_table(noise):
    rows = []
    for angle, radius, mask in _simulations():
        arrays, _, _ = replay(mask, "simulation", "exact", [0,0,*mask.shape])
        for scale in SCALES:
            found, total, straight, sigmas = [], 0., {}, []
            rejected = []
            for b in load_branches(arrays, scale).values():
                for r in b["runs"]:
                    if not r["eligible"]:
                        continue
                    if "sigma_samples" in b:
                        sigmas.append(b["sigma_samples"])
                    ix = r["indices"]
                    events, lost = _features(b, ix, _floor(b,scale,noise))
                    found.extend(events)
                    rejected.extend(lost)
                    total += abs(trapezoid(b["kappa"][ix], dx=b["step"]))
                    if radius is None:
                        s = np.arange(len(ix))*b["step"]
                        straight = _seam(s, b["points"][ix], s[-1]/2, np.median(b["width"][ix]))
            target = 0 if radius is None else np.pi/2
            narrow = radius is not None and radius < 0
            if narrow:
                target = np.nan
            center = np.array([64.,-64.])
            if radius is not None and radius > 0:
                phi = np.deg2rad(angle-45)
                center += radius*np.array([np.cos(phi),-np.sin(phi)])
            near = found if narrow else [e for e in found if np.linalg.norm(
                     e["window"][np.argmin(abs(e["window"][:,4])),1:3]-center) <= e["width"]]
            best = max(near, key=lambda e:e["delta_abs"], default=straight)
            detected_turn = best.get("delta_abs", 0. if radius is None else np.nan)
            kind = ("line" if radius is None else "narrow_v" if narrow else
                    "corner" if not radius else "arc")
            rows.append(dict(simulation=kind, shape_key=f"{kind}:{radius}:{angle}",
                             radius_px=np.nan if narrow else radius,
                             orientation_deg=angle, scale=scale, events=len(found),
                             missed=int(radius is not None and not near),
                             false_positive=0 if narrow else len(found)-
                             int(bool(near) and radius is not None), total_turn=total,
                             expected_turn=target, detected=int(bool(near)), rejected=len(rejected),
                             detected_turn=detected_turn,
                             angle_error=np.nan if narrow else detected_turn-target,
                             path_angle_error=total-target, sigma_samples=np.median(sigmas) if sigmas else np.nan,
                             radius_error=(best.get("radius", np.nan)-radius
                                           if radius is not None and radius > 0 else np.nan),
                             **{key:best.get(key,np.nan) for key in GAPS}))
    sim = pd.DataFrame(rows)
    main = sim.loc[sim.scale=="1.5", ["shape_key", "detected"]].rename(
        columns={"detected":"main_detected"})
    sim = sim.merge(main, on="shape_key", validate="m:1")
    stronger = sim.sigma_samples > 1.5+1e-12
    sim["peak_swallowed"] = (sim.main_detected.eq(1) & sim.missed.eq(1) &
                             sim.events.eq(0) & stronger).astype(int)
    sim["counterexample"] = np.where(sim.peak_swallowed.eq(1), "strong_smoothing_peak_loss", "")
    return sim


def _inputs(root, source, base):
    t = source/"tables"
    paths = [t/"variants.csv", t/"matches.csv", base/"exp06_curvature/noise_floor.json",
             base/"exp06_curvature/tables/array_index.csv", base/"exp08_bending/tables/branch_energy.csv",
             root/"inputs/train_ids.csv"]
    v, m = map(read_frame, paths[:2])
    train = read_frame(paths[-1])
    require(set(train.page_id) <= set(PAGES) and train.split.eq("train").all(), "training only")
    v = v[v.method.isin(["exact", *THRESHOLDS]) & v.valid.eq(1)]
    require(not v.duplicated(["sample_id","method"]).any() and
            len(v.merge(train, on=META[:-1], validate="m:1")) == len(v), "training identity")
    links = {}
    for r in m[m.method.isin(THRESHOLDS) & m.common_eligible.eq(1)].itertuples():
        links.setdefault((r.sample_id,r.method), []).append(r)
    ids = set(v.sample_id)
    legacy = {r.sample_id:(r.array_path, set(json.loads(r.array_keys)))
              for r in read_frame(paths[3]).itertuples() if r.sample_id in ids}
    en = read_frame(paths[4])
    require(en.split.eq("train").all() and set(en.page_id) <= set(PAGES), "EXP08 split")
    energy = en.set_index(["sample_id","branch_id"], verify_integrity=True).sum_bending_energy.to_dict()
    return v, links, load(paths[2]), legacy, energy, paths


def _combine(parts, out):
    tables = dict(events="event_id sample_id main stable delta_rad radius_w radius_q95 b_w asymmetry "
                         "position_gap tangent_angle curvature_gap threshold width_factor",
                  suppressed="sample_id reason peak_index threshold width_factor",
                   scale_matches="event_id sample_id scale matched common peak_lost reason distance_w",
                  samples="", paired_changes="")
    frames, arrays, n = {key:[] for key in tables}, [], 0
    for part in parts:
        for name in tables:
            try:
                frame = read_frame(part/(name+".csv"))
            except pd.errors.EmptyDataError:
                continue
            if name == "events":
                frame[["start","stop"]] += n
            frames[name].append(frame)
        data = np.load(part/"windows.npy", allow_pickle=False)
        n += len(data)
        arrays.append(data)
    result = {}
    for name, chunks in frames.items():
        df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=tables[name].split())
        df.to_csv(out/"tables"/(name+".csv"), index=False)
        result[name] = df
    values = np.vstack(arrays)
    np.savez_compressed(out/"arrays/windows.npz", values=values,
                        columns=np.array(["s_local_px","x","y_up","kappa","s_from_peak"]))
    return result, values


def _measurement(t, samples, changes):
    results = [[], [], []]
    for key, rows in changes.groupby("feature"):
        exact = samples[META+[key]].rename(columns={key:"value"})
        records = q_tables(exact.to_dict("records"), rows.to_dict("records"))
        for dest, source in zip(results, records):
            dest.extend(dict(feature=key, **item) for item in source)
    for rows, name in zip(results, ["measurement", "cross_pairs", "paired_support"]):
        pd.DataFrame(rows or [], columns=list(rows[0]) if rows else ["method","feature","distance",
                                                                      "weight"]).to_csv(t/(name+".csv"), index=False)
    primary = samples[META+["delta_abs"]].rename(columns={"delta_abs":"value"})
    primary["scale"] = 1.5
    primary.to_csv(t/"primary.csv", index=False)
    stable = samples[samples.matched > 0]
    cells = stable.groupby(["label","page_id"])[METRICS].median()
    cells.to_csv(t/"label_pages.csv")
    page = cells.groupby("page_id").median()
    page.to_csv(t/"pages.csv")
    pd.DataFrame(dict(page_equal=page.mean(), sample_equal=stable[METRICS].mean())).to_csv(
        t/"summary.csv", index_label="feature")


def _continuity(t, events, noise):
    sim = _simulation_table(noise)
    sim.to_csv(t/"simulation_bias.csv", index=False)
    bands = sim.groupby(["simulation","radius_px","scale"], dropna=False)[
        ["angle_error","radius_error",*GAPS]].quantile([.025,.975])
    bands.to_csv(t/"simulation_bands.csv", index_label=["simulation","radius_px","scale","quantile"])
    require(not sim.loc[sim.simulation=="line","events"].any(), "raster line false positive")
    smooth = sim[(sim.scale=="1.5") & sim.simulation.isin(["line", "arc"])]
    limits = smooth[GAPS].quantile(.975)
    continuity = events[["event_id","sample_id","main","stable",*GAPS]].copy()
    for level, key in enumerate(GAPS):
        cols = GAPS[:level+1]
        ok = continuity[cols].le(limits[cols]).all(axis=1)
        continuity[f"G{level}_compatible"] = ok.where(continuity[cols].notna().all(axis=1))
    continuity.to_csv(t/"continuity.csv", index=False)
    return limits.to_dict()


def _recompute(main, source, variants, noise, checks, cfg=None):
    rows = []
    by_id = variants[variants.method=="exact"].set_index("sample_id", drop=False)
    candidates = by_id[META].drop_duplicates("sample_id").sample(frac=1, random_state=rng(18))
    order = pd.concat([candidates.drop_duplicates(["page_id"]), candidates.drop_duplicates(
        ["character_type","size_bin"]), candidates]).drop_duplicates("sample_id").head(16)
    if cfg is not None:
        settings = [(degree, factor) for degree in cfg["degrees"] for factor in cfg["widths"]]
    else:
        settings = list(main[["threshold", "width_factor"]].drop_duplicates().itertuples(index=False, name=None))
    for sid in order.sample_id:
        data, _ = _load(source, by_id.loc[sid], ["1.5"])
        ref = main[main.sample_id==sid]
        errors = []
        for bid, branch in data["1.5"].items():
            for run in branch["runs"]:
                if not run["eligible"]:
                    continue
                ix = run["indices"]
                widths = branch["width"][ix][branch["width_valid"][ix]]
                if not len(widths):
                    continue
                width = np.median(widths)
                k, step = branch["kappa"][ix], branch["step"]
                for degree, factor in settings:
                    peaks, _ = detect(k, step, width, noise["1.5"]["deadband"], degree, factor,
                                      run["closed"])
                    selected = ref[(ref.segment_id==run["segment_id"]) &
                                   (ref.threshold==degree) & (ref.width_factor==factor)].sort_values("peak")
                    require([p["peak"] for p in peaks] == selected.peak.tolist(), sid)
                    for r in selected.itertuples():
                        u = _window(r.peak, max(3., factor*width)/step, len(k), run["closed"])
                        v = np.interp(u, np.arange(len(k)), k, period=len(k))
                        w = np.diff(u)*step/2
                        turn = (v[1:]+v[:-1])@w
                        absolute = (abs(v[1:])+abs(v[:-1]))@w
                        grid = np.arange(len(k))
                        xy = np.column_stack([np.interp(u, grid, branch["points"][ix, j], period=len(k))
                                              for j in (0, 1)])
                        recomputed = transition(v, xy, step, width, deadband=noise["1.5"]["deadband"],
                                                s=(u-u[0])*step)
                        actual = dict(recomputed, delta_rad=turn, absolute_rad=absolute)
                        for key in ("delta_rad", "absolute_rad", "s10", "s50", "s90", "b", "b_w",
                                    "asymmetry", "delta_b", "radius", "radius_w", "radius_q95",
                                    "radius_q95_px", *GAPS):
                            expected = getattr(r, key)
                            value = actual[key]
                            absolute_error = 0. if np.isnan(value) and np.isnan(expected) else abs(value-expected)
                            relative_error = absolute_error/max(abs(expected), 1e-300)
                            errors.append((absolute_error, relative_error,
                                           np.isclose(value, expected, rtol=1e-9, atol=1e-9, equal_nan=True)))
        close = [ok for _, _, ok in errors]
        rows.append(dict(sample_id=sid, max_abs_error=max((e for e, _, _ in errors), default=0.),
                         max_relative_error=max((e for _, e, _ in errors), default=0.),
                         events=len(ref), passed=all(close)))
    checks.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows, columns=["sample_id","max_abs_error","max_relative_error","events","passed"]).to_csv(
        checks/"recompute.csv", index=False)
    require(all(r["passed"] for r in rows), "event recomputation")
    return max((r["max_abs_error"] for r in rows), default=0.)


def _strong_failures(matches):
    """Select the strongest observed failure per event without calling common-support loss swallowing."""
    strong = matches[(matches.matched==0) &
                     matches.scale.astype(str).isin(["2.5", "relative_width"])].copy()
    if not len(strong):
        return strong.assign(peak_lost=pd.Series(dtype=int))
    strong["peak_lost"] = strong.get("peak_lost", pd.Series(0, index=strong.index)).fillna(0).astype(int)
    strong["_sigma"] = pd.to_numeric(strong.get("sigma", np.nan), errors="coerce").fillna(-np.inf)
    strong = (strong.sort_values(["event_id", "peak_lost", "_sigma", "scale"],
                                 ascending=[True, False, False, True])
              .drop_duplicates("event_id").drop(columns="_sigma"))
    return strong


def _scale_label(scale, sigma):
    value = pd.to_numeric(sigma, errors="coerce")
    return f"{scale} σ={value:g}" if np.isfinite(value) and value > 0 else str(scale)


def _figures(out, source, variants, main, matches, values):
    t = out/"tables"
    members = variants[variants.method=="exact"].set_index("sample_id")
    fig, ax = plt.subplots(figsize=(7,4))
    for stable, group in main.groupby("stable"):
        ax.scatter(np.degrees(group.delta_rad), group.radius_w, s=9, alpha=.65,
                   label="confirmed" if stable else "single scale")
    if len(main):
        ax.legend()
    ax.set(xlabel="Signed turn (degrees)", ylabel="Effective radius / w")
    figure(out, fig, "radius_by_angle", [t/"events.csv"], "main=1", "equal events")
    strong = _strong_failures(matches)
    failures = strong.set_index("event_id")
    for name, pool in [("turn_overlay",main),
                       ("scale_failures", main[main.event_id.isin(strong.event_id)])]:
        fig, axes = plt.subplots(3,4,figsize=(10,8))
        for ax in axes.flat:
            ax.axis("off")
        ids = []
        if len(pool):
            if name == "scale_failures":
                ordered = pool.assign(_lost=pool.event_id.map(failures.peak_lost)).sort_values(
                    ["_lost", "delta_rad"], ascending=[False, True])
                group = ordered.drop(columns="_lost").drop_duplicates("sample_id")
                selection = "strong failures, distinct samples, peak loss first"
            else:
                group = pool.sort_values("delta_rad").drop_duplicates("sample_id")
                selection = "signed turn quantiles, distinct samples"
            chosen = group.iloc[np.linspace(0,len(group)-1,min(12,len(group)),dtype=int)]
            for ax, r in zip(axes.flat, chosen.itertuples()):
                ids.append(r.event_id)
                with np.load(source/members.loc[r.sample_id].array_path, allow_pickle=False) as z:
                    mask = z["mask"]
                    ax.imshow(mask, cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
                    if name=="scale_failures":
                        scale = str(failures.loc[r.event_id, "scale"])
                        b = load_branches(z, scale)[r.branch_id]
                        for run in b["runs"]:
                            pts = b["points"][run["indices"]]
                            ax.plot(pts[:,0], -pts[:,1], color="#36c", lw=1.7)
                data = values[r.start:r.stop]
                ax.plot(data[:,1], -data[:,2], color="#f68c15", lw=2)
                p = data[np.argmin(abs(data[:,4]))]
                ax.scatter(p[1], -p[2], s=23, color="red")
                ax.plot([1,11], [mask.shape[0]+2]*2, color="black", lw=2)
                reason = ""
                if name=="scale_failures":
                    failure = failures.loc[r.event_id]
                    sigma = failure.get("sigma", np.nan)
                    scale = _scale_label(failure.scale, sigma)
                    reason = textwrap.fill(str(failure.reason).replace("_", " "), 25)
                    if int(failure.get("peak_lost", 0)):
                        reason += "\npeak lost"
                lines = [textwrap.fill(f"{r.sample_id}  b{r.branch_id}", 30),
                         f"{np.degrees(r.delta_rad):+.1f}°  {scale if name == 'scale_failures' else ''}"]
                if reason:
                    lines.append(reason)
                ax.set_title("\n".join(lines), fontsize=7.5)
        fig.suptitle(("Main turns" if name=="turn_overlay" else "Strong-scale failures (blue; peak loss marked)")+
                     "   |   orange: window, red: peak, bar: 10 px" if ids else "No eligible events")
        fig.tight_layout()
        figure(out, fig, name, [t/"events.csv", t/"scale_matches.csv", out/"arrays/windows.npz"],
               selection, "equal examples", events=ids,
               coordinates="image y down", mask_sha256={sid:members.loc[sid].sha256 for sid in
               pool.loc[pool.event_id.isin(ids),"sample_id"]},
               failure_scales={str(r.event_id):str(r.scale) for r in strong.itertuples()
                               if r.event_id in ids},
               counterexamples=[str(r.event_id) for r in strong.itertuples()
                                if r.event_id in ids and int(getattr(r, "peak_lost", 0))])


def run(root, base, pilot=False):
    root, base = Path(root), Path(base)
    out = root/("tmp/exp18_turns/pilot" if pilot else "exp18_turns")
    source = root/("tmp/a_reliability/pilot" if pilot else "a_reliability")
    require(not (out/"done.json").exists(), "sealed")
    for name in ["tables","arrays","figures"]:
        (out/name).mkdir(parents=True, exist_ok=True)
    checks = out/"checks" if pilot else root/"checks/exp18_turns"
    v, links, noise, legacy, energy, paths = _inputs(root, source, base)
    cfg = load(root/"config.json")["turns"]
    require(cfg == dict(degrees=[30,20,40], widths=[1.5,1,2], coherence=.8), "turn settings")
    parts = []
    for pid, page in v.groupby("page_id"):
        def worker(dest):
            _page(dest, source, base, page, links, noise, legacy, energy, cfg)
        parts.append(partition(root, "exp18", pid, __file__, worker, pilot,
                               [*paths, Path(__file__).with_name("matching.py"),
                                Path(__file__).with_name("reliability.py")]))
    frames, values = _combine(parts, out)
    t = out/"tables"
    samples, events = frames["samples"], frames["events"]
    main = events[events.main==1]
    coverage = samples.groupby(["page_id","label","size_bin"]).agg(
        samples=("sample_id","size"), raw_branches=("raw","sum"), eligible_segments=("eligible","sum"),
        events=("events","sum"), matched=("matched","sum"), failed=("failed","sum"))
    coverage.to_csv(t/"coverage.csv")
    problems = []
    for r in samples.itertuples():
        if not r.matched:
            reason = "no_valid_segment" if not r.eligible else "no_event" if not r.events else "unstable"
            problems.append(["exp18", r.sample_id, "not_applicable", reason, "cross_page"])
    for r in main.itertuples():
        if not np.isfinite(r.radius_w):
            problems.append(["exp18", r.event_id, "low_quality", "noise_floor", "radius"])
        if not np.isfinite(r.position_gap):
            problems.append(["exp18", r.event_id, "low_quality", "short_seam", "continuity"])
    columns = ["stage","object_key","issue","reason","impact"]
    pd.DataFrame(problems, columns=columns).to_csv(t/"exceptions.csv", index=False)
    pd.DataFrame(columns=columns).to_csv(t/"failed.csv", index=False)
    _measurement(t, samples, frames["paired_changes"])
    limits = _continuity(t, events, noise)
    err = _recompute(events, source, v, noise, checks, cfg)
    _figures(out, source, v, main, frames["scale_matches"], values)
    stable = int(main.stable.sum())
    save(out/"settings.json", dict(experiment="exp18", seed=59, pilot=pilot, **cfg,
         scales=SCALES, match_widths=1, seam_px=8, compatible_p975=limits,
         inputs={str(path):digest(path) for path in paths}, code=digest(__file__),
         units="px, rad, px^-1", primary="delta_abs", weighting="transition length b",
         relative_floor="nearest calibrated sigma", windows="start inclusive, stop exclusive"))
    result = dict(pilot=pilot, samples=len(samples), events=len(main), stable=stable,
                  all_settings=len(events), recompute_max_error=err, visual_review="pending")
    save(out/"checks.json", result)
    (out/"report.md").write_text(
        f"# EXP18 转折角与连续性\n\n{len(samples)} 个训练例，主设置 {len(main)} 个事件，"
        f"{stable} 个通过跨尺度同向匹配。全设置 {len(events)} 个事件，另列未通过及重叠候选。"
        f"全设置事件复算最大绝对误差 {err:.3g}（保留各量原单位）。\n\n"
        "窗口采用段内有效宽度中位数。主尺度以外至少一个不同 σ 在原路径共同有效区间内同向且峰距 ≤ w，"
        "才进入跨页描述。按过渡弧长加权到字内，再取标签页中位数、页内标签中位数和等权页均值。"
        "主量为绝对转角，measurement.csv 按量给出配对 Q，缺失不作零处理。"
        "阈值扰动仅比较 A 已匹配分支中仍能同向定位的事件，不能代表消失事件。\n\n"
        "simulation_bias.csv 保留每个栅格方向与半径的漏检和事件误差，main_detected 与 peak_swallowed "
        "明确标出主尺度可见而更强平滑漏检的反例；path_angle_error 另列整段路径误差。"
        "scale_failures 同时检查 σ=2.5 和相对笔宽尺度，共同区间不足不记作吞峰。"
        "G⁰、G¹、G² 相容性依次要求各阶差异"
        "均不超过主尺度模拟直线和圆弧的第 97.5 百分位。平滑可消除尖角，不能据此认定原笔迹连续或推断笔顺。"
        "训练页描述，未作留出验证。\n", encoding="utf8")
    return result


def record_visual_review(root, decisions, summary, pilot=False):
    """Attach native inspection to every EXP18 figure; stage sealing writes done.json."""
    root = Path(root)
    out = root/"tmp/exp18_turns/pilot" if pilot else root/"exp18_turns"
    require({p.stem for p in (out/"figures").glob("*.png")} <=
            {Path(d["figure"]).stem for d in decisions}, "review all figures")
    table = root/"checks/exp18_turns"/("pilot_visual_review.csv" if pilot else "visual_review.csv")
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decisions, columns=["figure", "key", "sample_id", "issue", "disposition"]).to_csv(table, index=False)
    checks = load(out/"checks.json")
    checks.update(visual_review=summary, visual_review_rows=len(decisions))
    for decision in decisions:
        path = out/"figures"/(Path(decision["figure"]).stem+".json")
        if path.is_file():
            data = load(path)
            data.update(native_visual_review=summary, visual_issue=decision.get("issue", ""))
            save(path, data)
    save(out/"checks.json", checks)
    with (out/"report.md").open("a", encoding="utf8") as f:
        f.write(f"\n## 原生视觉复核\n\n{summary}。逐项记录见 `{table.relative_to(root).as_posix()}`。\n")
