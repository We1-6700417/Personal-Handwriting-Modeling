"""Page-local extraction and disturbance pairs for EXP15. All input keys come from A."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from . import functional_math as fm

SCALES = ("1.5", "1.0", "2.5", "relative_width")
GRIDS = (128, 64, 256)
RAW = ("s", "raw_s", "points", "speed", "tangent", "normal", "width", "width_valid", "kappa", "valid")


def measure(branch, index):
    periodic = bool(branch["closed"] and len(index) == len(branch["valid"]))
    step = branch["step"]
    length = step*(len(index) if periodic else len(index)-1)
    if len(index) < 16 or length < 15.:
        return None
    if len(index) < 2 or not branch["valid"][index].all():
        return None
    kappa = branch["kappa"][index]
    return (length, length * (abs(kappa) @ fm.weights(len(kappa), periodic)), periodic)


def segment_features(row, bid, b, run, floor, storage, offset, row_index):
    """Preserve source traversal in arrays. Alignment is explicitly per fold."""
    i = run["indices"]
    length, absolute, closed = measure(b, i)
    if not np.isclose(length, run["length"], atol=1e-9, rtol=1e-9) or closed != run["closed"]:
        raise ValueError("A segment arc mismatch")
    p = b["points"][i]
    k = b["kappa"][i]
    step = b["step"]
    arc = np.arange(len(i))*step
    flip = None if closed else fm.orientation(p, length)
    peaks, changes = fm.events(k, step, closed, floor)
    for field in RAW:
        storage["native_"+field].append(b[field][i])
    storage["native_index"].append(i)
    storage["native_arc"].append(arc)
    z = p[:, 0] + 1j*p[:, 1]
    t = b["tangent"][i]
    t = t[:, 0] + 1j*t[:, 1]
    if closed:
        arc_geom, z, t = np.r_[arc, length], np.r_[z, z[0]], np.r_[t, t[0]]
    else:
        arc_geom = arc
    us = np.linspace(0, 1, 128, endpoint=not closed)
    storage["xy"].append(np.interp(us, arc_geom/length, z))
    storage["tangent"].append(np.interp(us, arc_geom/length, t))
    controls = {}
    for n in GRIDS:
        f = fm.dimensionless(arc, k, closed, n)
        storage[f"K{n}"].append(f)
        controls[f"abs_integral_{n}"] = abs(f) @ fm.weights(n, closed)
    # Intrinsic integral from the native knots; half difference signed by traversal.
    s = np.r_[arc, length] if closed else arc
    y = np.r_[abs(k), abs(k[0])] if closed else abs(k)
    h = np.r_[s[s < length/2], length/2]
    delta = 2*np.trapezoid(np.interp(h, s, y), x=h)-absolute
    total = length * (k @ fm.weights(len(k), closed))
    return dict(sample_id=row["sample_id"], page_id=row["page_id"], label=row["label"],
                character_type=row["character_type"], size_bin=row["size_bin"],
                method="exact", scale="1.5", branch_id=bid, segment_id=run["segment_id"],
                closed=int(closed), length=length, step=step, native_start=offset,
                native_stop=offset+len(i), row_index=row_index, array_path=f"arrays/{row['page_id']}.npz",
                chord_ratio=abs(z[-1]-z[0])/length, reverse_chord=-1 if flip is None else int(flip),
                abs_integral=absolute, turn_native=total, first_minus_second_native=delta,
                peaks=len(peaks), peak_u=json.dumps(peaks), inflections=len(changes),
                inflection_u=json.dumps(changes), **controls)


def pair_segments(sid, method, first, second, mapping):
    """Compare intrinsic integrals and undirected functional discrepancy on common arcs."""
    from .matching import common_ranges
    for bid, vid, reverse, phase in mapping:
        a, b = first.get(bid), second.get(vid)
        if not a or not b or "valid" not in a or "valid" not in b:
            continue
        for i, j in common_ranges(a, b, reverse, phase):
            m, v = measure(a, i), measure(b, j)
            if m is None or v is None or m[2] != v[2]:
                continue
            def key(branch, index):
                return next(r["segment_id"] for r in branch["runs"]
                            if np.isin(index, r["indices"]).all())
            left = fm.dimensionless(np.arange(len(i))*a["step"], a["kappa"][i], m[2])
            right = fm.dimensionless(np.arange(len(j))*b["step"],
                                     (-1 if reverse else 1)*b["kappa"][j], v[2])
            dist, flip, shift, ties = fm.align(left, [right], m[2])
            yield dict(sample_id=sid, method=method, scale="1.5", segment_id=key(a, i),
                       variant_segment_id=key(b, j), start=i[0], last=i[-1],
                       variant_start=j[0], variant_last=j[-1], length=m[0], variant_length=v[0],
                       original=m[1], variant=v[1], undirected_L2=dist[0],
                       best_reverse=int(flip[0]), best_shift=shift[0], n_tied=ties[0])


def page_data(a, rows, matches, floor, selected, target, expected):
    """Export one page and an independent audit against M4 curvature knots."""
    from .reliability import load_branches
    storage = defaultdict(list)
    functions, paired, recompute, exceptions = [], [], [], []
    offset = 0
    for row in rows:
        sid = row["sample_id"]
        with np.load(a / row["array_path"], allow_pickle=False) as z:
            original = load_branches(z, "1.5")
            for scale in SCALES[1:]:
                alt = load_branches(z, scale)
                paired.extend(pair_segments(sid, "scale_"+scale, original, alt,
                                            [(b, b, 0, 0.) for b in original]))
        for method, (path, pairs) in matches.get(sid, {}).items():
            with np.load(a / path, allow_pickle=False) as z:
                paired.extend(pair_segments(sid, method, original, load_branches(z, "1.5"), pairs))
        start = len(functions)
        for bid, b in original.items():
            for run in b.get("runs", ()):
                if not run["eligible"]:
                    continue
                f = segment_features(row, bid, b, run, floor, storage, offset, len(functions))
                if f["segment_id"] not in expected:
                    raise ValueError("A segment key mismatch")
                functions.append(f)
                offset = f["native_stop"]
                if not f["closed"] and f["reverse_chord"] < 0:
                    exceptions.append(dict(stage="exp15", object_key=f["segment_id"],
                                           issue="indeterminate orientation", reason="chord/L < 0.1",
                                           impact="invariant measurements only"))
        if start == len(functions):
            exceptions.append(dict(stage="exp15", object_key=sid, issue="ineligible",
                                   reason="no eligible A segment", impact="no K function"))
        elif sid in selected:
            with np.load(selected[sid], allow_pickle=False) as old:
                errs = []
                for f in functions[start:]:
                    name = f"branch{f['branch_id']}_"
                    idx = storage["native_index"][f["row_index"]]
                    if not old[name+"valid"][idx].all():
                        raise ValueError("EXP06 invalid points")
                    k = old[name+"kappa"][idx]
                    ds = float(old[name+"step"])
                    if f["closed"]:
                        k = np.r_[k, k[0]]
                    length = ds*(len(k)-1)
                    total = ds*np.sum((abs(k[:-1])+abs(k[1:]))*.5)
                    u = np.linspace(0, 1, 128, endpoint=not f["closed"])
                    ref = length*np.interp(u, np.linspace(0, 1, len(k)), k)
                    obs = storage["K128"][f["row_index"]]
                    errs += [abs(total-f["abs_integral"]), float(abs(ref-obs).max())]
                if max(errs) > 1e-9:
                    raise ArithmeticError(f"EXP06 recomputation drift for {sid}: {max(errs)}")
                recompute.append(dict(sample_id=sid, method="EXP06 knots & independent trapezoids",
                                      segments=len(functions)-start, max_error=max(errs), status="pass"))
    arrays = {k: np.concatenate(v) if k.startswith("native_") else np.stack(v)
              for k, v in storage.items()}
    arrays["segment_id"] = np.asarray([f["segment_id"] for f in functions], dtype=str)
    np.savez(target / "functions.npz", **arrays)
    if functions:
        pd.DataFrame(functions).to_csv(target / "functions.csv", index=False)
    if paired:
        pd.DataFrame(paired).to_csv(target / "pairs.csv", index=False)
    if exceptions:
        pd.DataFrame(exceptions).to_csv(target / "exceptions.csv", index=False)
    if recompute:
        pd.DataFrame(recompute).to_csv(target / "recompute.csv", index=False)


def aggregate(functions, pairs):
    """Use the same reference arc-length weights for both sides of each pair."""
    primary = []
    for sid, g in functions.groupby("sample_id"):
        primary.append(dict(sample_id=sid, scale="1.5",
                            value=np.average(g.abs_integral, weights=g.length), n=len(g)))
    changes = []
    for (sid, method), g in pairs.groupby(["sample_id", "method"]):
        x, y, d = np.average(g[["original", "variant", "undirected_L2"]], weights=g.length, axis=0)
        changes.append(dict(sample_id=sid, method=method, original=x, variant=y,
                            undirected_L2=d, n=len(g)))
        if method.startswith("scale_"):
            primary.append(dict(sample_id=sid, scale=method[6:], value=y, n=len(g)))
    return pd.DataFrame(primary), pd.DataFrame(changes)
