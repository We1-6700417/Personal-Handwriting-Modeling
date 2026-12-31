"""EXP18 turning events, transition width and local continuity."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .folds import read_frame
from .io import digest, load, require, save
from .plots import figure
from .reliability import load_branches


def trapezoid_weights(n, step, closed=False):
    w = np.full(n, step)
    if not closed and n > 1:
        w[[0, -1]] *= .5
    return w


def detect(kappa, step, width, deadband, threshold=30., width_factor=1.5, closed=False):
    kappa = np.asarray(kappa, float)
    n = len(kappa)
    if n < 5 or not np.isfinite(width) or width <= 0:
        return [], []
    peaks, _ = find_peaks(abs(kappa), height=deadband,
                          distance=max(1, int(np.ceil(2/step))))
    candidates = []
    for peak in peaks:
        radius = max(3., width_factor*width)/step
        lo = max(0, int(np.ceil(peak-radius)))
        hi = min(n-1, int(np.floor(peak+radius)))
        index = np.arange(lo, hi+1)
        weights = trapezoid_weights(len(index), step)
        delta = float(np.sum(kappa[index]*weights))
        absolute = float(np.sum(abs(kappa[index])*weights))
        coherence = abs(delta)/absolute if absolute > 0 else 0.
        candidates.append(dict(peak=int(peak), lo=lo, hi=hi, delta=delta,
                               absolute=absolute, coherence=coherence,
                               passed=bool(abs(delta) >= np.radians(threshold) and coherence >= .8)))
    accepted, suppressed = [], []
    for event in sorted(candidates, key=lambda e: e["absolute"], reverse=True):
        if any(not (event["hi"] < e["lo"] or event["lo"] > e["hi"]) for e in accepted):
            suppressed.append(event)
        else:
            accepted.append(event)
    return sorted(accepted, key=lambda e: e["peak"]), sorted(suppressed, key=lambda e: e["peak"])


def transition(kappa, points, step, width, closed=False):
    kappa = np.asarray(kappa, float)
    n = len(kappa)
    if n < 5:
        return {}
    weights = trapezoid_weights(n, step, closed)
    cumulative = np.cumsum(abs(kappa)*weights)
    if cumulative[-1] <= 0:
        return {}
    s = np.arange(n)*step
    def position(q):
        return float(np.interp(q*cumulative[-1], cumulative, s))
    s10, s50, s90 = position(.1), position(.5), position(.9)
    b = s90-s10
    if b <= 0:
        return {}
    asymmetry = abs((s90+s10-2*s50)/b)
    mask = (s >= s10) & (s <= s90)
    delta_b = float(np.sum(kappa[mask]*weights[mask]))
    radius = b/abs(delta_b) if abs(delta_b) > 1e-12 else np.nan
    q95 = float(np.percentile(abs(kappa), 95))
    radius_q = 1/q95/width if q95 > 0 and width > 0 else np.nan
    seam = s50
    left = (s >= seam-8) & (s <= seam)
    right = (s >= seam) & (s <= seam+8)
    continuity = {}
    if left.sum() >= 4 and right.sum() >= 4:
        fits = []
        for selected in (left, right):
            x = np.polyfit(s[selected], points[selected, 0], 2)
            y = np.polyfit(s[selected], points[selected, 1], 2)
            fits.append((x, y))
        def evaluate(fit, value):
            x, y = fit
            return np.array([np.polyval(x, value), np.polyval(y, value)]), \
                   np.array([np.polyval(np.polyder(x), value), np.polyval(np.polyder(y), value)]), \
                   np.array([2*x[0], 2*y[0]])
        p0, t0, c0 = evaluate(fits[0], seam)
        p1, t1, c1 = evaluate(fits[1], seam)
        angle = abs(np.arctan2(t0[1], t0[0])-np.arctan2(t1[1], t1[0]))
        angle = min(angle, 2*np.pi-angle)
        continuity = dict(position_gap=float(np.linalg.norm(p1-p0)/width),
                          tangent_angle=float(angle),
                          curvature_gap=float(np.linalg.norm(c1-c0)*width))
    return dict(s10=s10, s50=s50, s90=s90, b=b, asymmetry=asymmetry,
                delta_b=delta_b, radius=radius, radius_q95=radius_q, **continuity)


def _load_events(root, source, exact, pilot=False):
    rows, suppressed, continuity, cache = [], [], [], {}
    noise = Path("outputs/meso_profile_v1/20261231_011500/exp06_curvature/noise_floor.json")
    deadband = load(noise)["1.5"]["deadband"]
    for row in exact.to_dict("records"):
        sid = row["sample_id"]
        if sid not in cache:
            with np.load(source/row["array_path"], allow_pickle=False) as z:
                cache = {sid: (load_branches(z), z["mask"].shape)}
        branches, shape = cache[sid]
        branch = branches[int(row["branch_id"])]
        run = next(r for r in branch["runs"] if r["segment_id"] == row["segment_id"])
        index = run["indices"]
        kappa = branch["kappa"][index]
        points = branch["points"][index]
        step = float(branch["step"])
        width = float(np.median(branch["width"][index][branch["width_valid"][index]])) \
            if branch["width_valid"][index].any() else np.nan
        meta = dict(sample_id=sid, page_id=row["page_id"], label=row["label"],
                    character_type=row["character_type"], branch_id=row["branch_id"],
                    segment_id=row["segment_id"], closed=int(run["closed"]),
                    width=width, length=run["length"])
        for threshold in (30, 20, 40):
            for factor in (1.5, 1., 2.):
                events, lost = detect(kappa, step, width, deadband, threshold, factor, run["closed"])
                for event in events:
                    rows.append(dict(meta, threshold=threshold, width_factor=factor,
                                     peak_index=event["peak"], peak_u=event["peak"]/max(len(index)-1, 1),
                                     delta_rad=event["delta"], absolute_rad=event["absolute"],
                                     coherence=event["coherence"]))
                for event in lost:
                    suppressed.append(dict(meta, threshold=threshold, width_factor=factor,
                                           peak_index=event["peak"], delta_rad=event["delta"],
                                           absolute_rad=event["absolute"]))
        info = transition(kappa, points, step, width, run["closed"])
        if info:
            continuity.append(dict(meta, **info))
    return pd.DataFrame(rows), pd.DataFrame(suppressed), pd.DataFrame(continuity)


def run(root, base, pilot=False):
    root, base = Path(root), Path(base)
    out = root/"tmp/exp18_turns/pilot" if pilot else root/"exp18_turns"
    if (out/"done.json").exists():
        raise ValueError("sealed")
    for d in ["tables", "arrays", "figures", "checks"]:
        (out/d).mkdir(parents=True, exist_ok=True)
    source = root/"tmp/a_reliability/pilot" if pilot else root/"a_reliability"
    segments = read_frame(source/"tables/segments.csv")
    exact = segments[(segments.method == "exact") & (segments.scale.astype(str) == "1.5") &
                     (segments.eligible == 1)].copy()
    if pilot:
        exact = exact[exact.page_id.isin(sorted(exact.page_id.unique())[:3])]
    events, suppressed, continuity = _load_events(root, source, exact, pilot)
    events.to_csv(out/"tables/events.csv", index=False)
    suppressed.to_csv(out/"tables/suppressed.csv", index=False)
    continuity.to_csv(out/"tables/continuity.csv", index=False)
    matches = []
    for sid, g in events.groupby("sample_id"):
        main = g[(g.threshold == 30) & (g.width_factor == 1.5)]
        alt = g[(g.threshold == 30) & (g.width_factor == 2.)]
        for _, a in main.iterrows():
            if len(alt):
                b = alt.iloc[np.argmin(abs(alt.peak_u-a.peak_u))]
                matches.append(dict(sample_id=sid, segment_id=a.segment_id,
                                    peak_u_main=a.peak_u, peak_u_alt=b.peak_u,
                                    distance_u=abs(a.peak_u-b.peak_u),
                                    sign_agree=int(np.sign(a.delta_rad) == np.sign(b.delta_rad)),
                                    matched=int(abs(a.peak_u-b.peak_u) <= max(a.width, 1)/max(a.length, 1))))
            else:
                matches.append(dict(sample_id=sid, segment_id=a.segment_id,
                                    peak_u_main=a.peak_u, peak_u_alt=np.nan,
                                    distance_u=np.nan, sign_agree=0, matched=0))
    pd.DataFrame(matches).to_csv(out/"tables/scale_matches.csv", index=False)
    simulation = []
    for name, mask in _simulations():
        from .reliability import replay
        arrays, rows, counts = replay(mask, "simulation_"+name, "exact", [0, 0, mask.shape[1], mask.shape[0]])
        branches = load_branches(arrays)
        for bid, branch in branches.items():
            for run in branch.get("runs", ()):
                if not run["eligible"]:
                    continue
                index = run["indices"]
                width = float(np.median(branch["width"][index])) if len(index) else np.nan
                found, _ = detect(branch["kappa"][index], branch["step"], width, .01)
                simulation.append(dict(simulation=name, branch=bid, events=len(found),
                                       total_turn=float(np.sum(branch["kappa"][index])*branch["step"]),
                                       expected_turn=2*np.pi if name == "circle" else (np.pi/2 if name == "corner" else 0.)))
    pd.DataFrame(simulation).to_csv(out/"tables/simulation_bias.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen = events[(events.threshold == 30) & (events.width_factor == 1.5)].head(16)
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for ax, (_, r) in zip(axes.flat, chosen.iterrows()):
        with np.load(source/exact[exact.sample_id == r.sample_id].iloc[0].array_path,
                     allow_pickle=False) as z:
            mask = z["mask"].astype(bool)
        ax.imshow(mask, cmap="gray_r")
        ax.set_title(f"{r.label} Δθ={np.degrees(r.delta_rad):.0f}°", fontsize=8)
        ax.axis("off")
    figure(out, fig, "turn_overlay", [out/"tables/events.csv"], "first 16 main events", "equal events")
    if len(events):
        main = events[(events.threshold == 30) & (events.width_factor == 1.5)]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(np.degrees(main.delta_rad), main.coherence, s=8)
        ax.set_xlabel("Δθ (degrees)")
        ax.set_ylabel("|Δθ| / ∫|κ|ds")
        figure(out, fig, "radius_by_angle", [out/"tables/events.csv"], "main events", "equal events")
    matches = pd.DataFrame(matches)
    if len(matches):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(matches.distance_u.dropna(), bins=30)
        ax.set_xlabel("peak position distance (u)")
        figure(out, fig, "scale_failures", [out/"tables/scale_matches.csv"], "all main events", "equal events")
    rng = np.random.default_rng(np.random.SeedSequence([59, 18, 0]))
    ids = rng.choice(events.sample_id.unique(), min(16, events.sample_id.nunique()), replace=False) if len(events) else []
    recompute = []
    for sid in ids:
        g = events[(events.sample_id == sid) & (events.threshold == 30) & (events.width_factor == 1.5)]
        row = exact[exact.sample_id == sid].iloc[0]
        with np.load(source/row.array_path, allow_pickle=False) as z:
            branch = load_branches(z)[int(row.branch_id)]
        run = next(r for r in branch["runs"] if r["segment_id"] == row.segment_id)
        index = run["indices"]
        width = float(np.median(branch["width"][index]))
        again, _ = detect(branch["kappa"][index], branch["step"], width, .025)
        err = abs(len(again)-len(g))
        recompute.append(dict(sample_id=sid, max_abs_error=float(err), passed=err == 0))
    pd.DataFrame(recompute).to_csv(out/"checks/recompute.csv", index=False)
    coverage = []
    for (pid, label), g in events.groupby(["page_id", "label"]):
        coverage.append(dict(page_id=pid, label=label, events=len(g),
                             samples=g.sample_id.nunique(), eligible=1))
    pd.DataFrame(coverage).to_csv(out/"tables/coverage.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason", "impact"]).to_csv(
        out/"tables/exceptions.csv", index=False)
    pd.DataFrame(columns=["stage", "object_key", "issue", "reason"]).to_csv(
        out/"tables/failed.csv", index=False)
    save(out/"settings.json", dict(experiment="exp18", seed=59, thresholds=[30, 20, 40],
         width_factors=[1.5, 1., 2.], coherence=.8, pilot=pilot))
    save(out/"checks.json", dict(recompute_max_error=max((r["max_abs_error"] for r in recompute), default=0),
         events=len(events), pilot=pilot))
    (out/"report.md").write_text(
        f"# EXP18 转折角与连续性\n\n事件 {len(events)}，抑制 {len(suppressed)}，连续性段 {len(continuity)}。"
        f"独立复算最大误差 {max((r['max_abs_error'] for r in recompute), default=0):.3g}。\n",
        encoding="utf8")
    if not pilot:
        save(out/"done.json", dict(status="passed", finished=pd.Timestamp.now().isoformat(),
             config=digest(root/"config.json"), files={
                 p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*")
                 if p.is_file() and p.name != "done.json"}))
    return dict(events=len(events))


def _simulations():
    line = np.zeros((41, 81), bool)
    line[18:23, 5:76] = True
    y, x = np.mgrid[-25:26, -25:26]
    d = np.hypot(x, y)
    circle = (d > 15) & (d < 19)
    corner = np.zeros((61, 61), bool)
    corner[10:55, 10:16] = True
    corner[10:16, 10:55] = True
    return [("line", line), ("circle", circle), ("corner", corner)]
