"""EXP17 horizontal-window paired changes on accepted common arcs."""
from collections import defaultdict

import numpy as np
import pandas as pd

from . import axial
from .matching import common_ranges, q_tables
from .reliability import load_branches


def horizontal_vector(branch, indices, window=20):
    """Return (horizontal mass, axial vector) for one common arc."""
    indices = np.asarray(indices, int)
    if len(indices) < 2:
        return None
    theta = np.arctan2(branch["tangent"][indices, 1], branch["tangent"][indices, 0]) % np.pi
    weight = np.full(len(indices), float(branch["step"]))
    if not (branch["closed"] and len(indices) == len(branch["s"])):
        weight[[0, -1]] *= 0.5
    offset = axial.wrap(theta)
    ok = np.abs(offset) <= np.radians(window) + 1e-12
    if not ok.any() or weight[ok].sum() <= 0:
        return None
    z = np.exp(2j * offset[ok])
    return float(weight[ok].sum()), complex(np.sum(weight[ok] * z))


def missing_reason(branch):
    """Describe empty packed curves without treating them as zero-length valid arcs."""
    missing = [key for key in ("valid", "tangent", "step", "s", "closed") if key not in branch]
    return "missing:" + ",".join(missing) if missing else ""


def measure(source, out, samples):
    """Write horizontal-window Q tables from A's accepted matches."""
    source, out = source, out
    variants = pd.read_csv(source / "tables/variants.csv", keep_default_na=False, na_values=[""])
    variants = variants[variants.valid == 1].copy()
    paths = {(r.sample_id, r.method): r.array_path for r in variants.itertuples()}
    exact = variants[variants.method == "exact"].set_index("sample_id")
    matches = pd.read_csv(source / "tables/matches.csv", keep_default_na=False, na_values=[""])
    accepted = matches[(matches.reason.isna()) & matches.branch_id.notna() &
                       matches.variant_branch_id.notna()]
    if "at_15" in accepted:
        accepted = accepted[accepted.at_15 == 1]
    if "common_eligible" in accepted:
        accepted = accepted[accepted.common_eligible == 1]
    exact_cache, variant_cache = {}, {}
    vectors = defaultdict(lambda: [0., 0j, 0., 0j])
    meta = {}
    unavailable = []
    for row in accepted.itertuples():
        sid, method = row.sample_id, row.method
        if (sid, method) not in paths or (sid, "exact") not in paths:
            continue
        if sid not in exact_cache:
            exact_cache[sid] = load_branches(source / paths[sid, "exact"])
        key = (sid, method)
        if key not in variant_cache:
            variant_cache[key] = load_branches(source / paths[key])
        left = exact_cache[sid][int(row.branch_id)]
        right = variant_cache[key][int(row.variant_branch_id)]
        reason = missing_reason(left) or missing_reason(right)
        if reason:
            e = exact.loc[sid]
            unavailable.append(dict(sample_id=sid, page_id=e.page_id, label=e.label,
                                    method=method, branch_id=int(row.branch_id),
                                    variant_branch_id=int(row.variant_branch_id), reason=reason))
            continue
        for i, j in common_ranges(left, right, int(row.reverse), float(row.phase)):
            a = horizontal_vector(left, i)
            b = horizontal_vector(right, j)
            if a is None or b is None:
                continue
            acc = vectors[sid, method]
            acc[0] += a[0]
            acc[1] += a[1]
            acc[2] += b[0]
            acc[3] += b[1]
            if sid not in meta:
                e = exact.loc[sid]
                meta[sid] = dict(sample_id=sid, page_id=e.page_id, label=e.label,
                                 character_type=e.character_type, size_bin=e.size_bin)
    # Fixed-scale variants live in the same NPZ under different curve keys.
    # They are identity paired, so no branch assignment is needed.
    scale_rows = pd.read_csv(source / "tables/segments.csv", keep_default_na=False, na_values=[""])
    scale_rows = scale_rows[(scale_rows.method == "exact") & (scale_rows.eligible == 1) &
                            (scale_rows.direction_eligible == 1)]
    for sid, group in scale_rows.groupby("sample_id"):
        if (sid, "exact") not in paths:
            continue
        if sid not in exact_cache:
            exact_cache[sid] = load_branches(source / paths[sid, "exact"])
        primary = exact_cache[sid]
        for scale in ("1.0", "2.5", "relative_width"):
            method = "scale_" + scale
            with np.load(source / paths[sid, "exact"], allow_pickle=False) as z:
                variant = load_branches(z, scale)
            for segment in group.itertuples():
                if int(segment.branch_id) not in primary or int(segment.branch_id) not in variant:
                    continue
                left = primary[int(segment.branch_id)]
                right = variant[int(segment.branch_id)]
                reason = missing_reason(left) or missing_reason(right)
                if reason:
                    e = exact.loc[sid]
                    unavailable.append(dict(sample_id=sid, page_id=e.page_id, label=e.label,
                                            method=method, branch_id=int(segment.branch_id),
                                            variant_branch_id=int(segment.branch_id), reason=reason))
                    continue
                for i, j in common_ranges(left, right, 0, 0.):
                    a = horizontal_vector(left, i)
                    b = horizontal_vector(right, j)
                    if a is None or b is None:
                        continue
                    acc = vectors[sid, method]
                    acc[0] += a[0]
                    acc[1] += a[1]
                    acc[2] += b[0]
                    acc[3] += b[1]
                    if sid not in meta:
                        e = exact.loc[sid]
                        meta[sid] = dict(sample_id=sid, page_id=e.page_id, label=e.label,
                                         character_type=e.character_type, size_bin=e.size_bin)
    records = []
    for (sid, method), (mass_a, vec_a, mass_b, vec_b) in vectors.items():
        if min(mass_a, mass_b) <= 0:
            continue
        mean_a, mean_b = vec_a / mass_a, vec_b / mass_b
        if min(abs(mean_a), abs(mean_b)) < 0.1:
            continue
        records.append(dict(meta[sid], method=method, feature="horizontal",
                            original=np.angle(mean_a) / 2,
                            variant=np.angle(mean_b) / 2))
    paired = pd.DataFrame(records, columns=["sample_id", "page_id", "label", "character_type",
                                            "size_bin", "method", "feature", "original", "variant"])
    paired.to_csv(out / "tables/paired_changes.csv", index=False)
    pd.DataFrame(unavailable, columns=["sample_id", "page_id", "label", "method", "branch_id",
                                       "variant_branch_id", "reason"]).to_csv(
        out / "tables/paired_unavailable.csv", index=False)
    primary = samples[["sample_id", "page_id", "label", "size_bin", "horizontal"]].rename(
        columns={"horizontal": "value"})
    primary["scale"] = "1.5"
    excluded = paired[~paired.sample_id.isin(primary.sample_id)]
    if len(excluded):
        excluded.to_csv(out / "tables/paired_outside_primary.csv", index=False)
    paired = paired[paired.sample_id.isin(primary.sample_id)].copy()
    stats, cross, support = q_tables(primary.to_dict("records"), paired.to_dict("records"), axial=True)
    for name, rows in (("measurement", stats), ("cross_pairs", cross), ("paired_support", support)):
        pd.DataFrame(rows or [], columns=list(rows[0]) if rows else ["method"]).to_csv(
            out / "tables" / f"{name}.csv", index=False)
    primary.to_csv(out / "tables/primary.csv", index=False)
    return paired
