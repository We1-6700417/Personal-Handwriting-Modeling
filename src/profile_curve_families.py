"""EXP10: reproducible local curve families without inferring writing order."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .profile_common import (prepare_experiment, finish_experiment, table, read_table,
                             read, write_json, digest, save_figure)

POINT_COUNT = 64
IDENTITY = ("sample_id", "page_id", "character_label", "character_type", "split")


def _bool(value):
    return str(value).lower() in ("1", "true", "yes")


def _write_table(path, rows, fields=None):
    path = Path(path)
    if path.exists():
        path.unlink()
    table(path, rows, fields)


def _identity(row):
    return {key: row.get(key, "") for key in IDENTITY}


def _length_and_chord(points, closed=False):
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0, None
    closed_points = np.vstack([points, points[0]]) if closed else points
    length = float(np.linalg.norm(np.diff(closed_points, axis=0), axis=1).sum())
    chord = None if closed else float(np.linalg.norm(points[-1] - points[0]))
    return length, chord


def resample_arc(points, closed=False, count=POINT_COUNT):
    """Equal-arclength resampling; open endpoints are retained, closure is not repeated."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("curve needs at least two finite points")
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]
    points = points[keep]
    if closed and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 2:
        raise ValueError("degenerate curve")
    extended = np.vstack([points, points[0]]) if closed else points
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(extended, axis=0), axis=1))]
    if arc[-1] <= 0:
        raise ValueError("zero-length curve")
    denominator = count if closed else count - 1
    targets = np.arange(count) * arc[-1] / denominator
    return np.column_stack([np.interp(targets, arc, extended[:, axis])
                            for axis in range(2)])


def normalize_curve(points, closed=False):
    """Translate and uniformly scale, retaining direction and aspect ratio."""
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1))))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("zero-scale curve")
    return (points - center) / scale, center, scale


def procrustes_rotation(source, target):
    """Return a proper rotation (determinant +1) mapping centered source to target."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    source = source - source.mean(axis=0)
    target = target - target.mean(axis=0)
    cross = np.sum(target[:, 0] * source[:, 0] + target[:, 1] * source[:, 1])
    skew = np.sum(target[:, 1] * source[:, 0] - target[:, 0] * source[:, 1])
    angle = math.atan2(skew, cross)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-12):
        raise AssertionError("reflection generated")
    return rotation, angle


def align_curve(points, reference, closed=False, rotate=False):
    """Try forward/reverse (and cyclic shifts for rings), never reflecting.

    The selected traversal is only an alignment convention, not recovered writing
    order. Forward and reverse errors are both retained.
    """
    points = np.asarray(points, dtype=float) if closed and len(points) == POINT_COUNT else resample_arc(points, closed)
    reference = (np.asarray(reference, dtype=float) if closed and len(reference) == POINT_COUNT
                 else resample_arc(reference, closed))
    normalized, center, scale = normalize_curve(points)
    reference_normalized, _, _ = normalize_curve(reference)
    candidates = []
    orientations = (False,) if closed else (False, True)
    for reversed_ in orientations:
        oriented = normalized[::-1] if reversed_ else normalized
        shifts = np.arange(0, len(points), .25) if closed else (0,)
        for shift in shifts:
            shifted = _cyclic_shift(oriented, shift) if closed else oriented
            rotation = np.eye(2)
            angle = 0.0
            if rotate:
                rotation, angle = procrustes_rotation(shifted, reference_normalized)
            transformed = shifted @ rotation.T
            error = float(np.sqrt(np.mean(np.sum((transformed - reference_normalized) ** 2, axis=1))))
            candidates.append((error, reversed_, shift, angle, transformed, rotation))
    if closed:
        def evaluate(shift):
            oriented = normalized
            shifted = _cyclic_shift(oriented, shift)
            rotation, angle = procrustes_rotation(shifted, reference_normalized) if rotate else (np.eye(2), 0.0)
            transformed = shifted @ rotation.T
            error = float(np.sqrt(np.mean(np.sum((transformed - reference_normalized) ** 2, axis=1))))
            return error, False, float(shift), angle, transformed, rotation
        starts = []
        for candidate in sorted(candidates, key=lambda item: item[0]):
            if all(abs(candidate[2] - start) > 2 for start in starts):
                starts.append(candidate[2])
            if len(starts) >= 8:
                break
        refined_candidates = []
        for start in starts:
            refined = minimize_scalar(lambda shift: evaluate(shift)[0],
                                      bounds=(max(0.0, start - 1), min(float(len(points)), start + 1)),
                                      method="bounded", options={"xatol": 1e-10})
            refined_candidates.append(evaluate(float(refined.x)))
        candidates.extend(refined_candidates)
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    error, reversed_, shift, angle, transformed, rotation = candidates[0]
    forward_errors = [item[0] for item in candidates if not item[1]]
    reverse_errors = [item[0] for item in candidates if item[1]]
    record = dict(reversed=bool(reversed_), cyclic_shift=float(shift),
                  rotation_rad=float(angle), rotation_deg=float(np.degrees(angle)),
                  scale=scale, translation_x=float(center[0]), translation_y=float(center[1]),
                  rmse=error, forward_error=float(min(forward_errors)),
                  reverse_error=float(min(reverse_errors)) if reverse_errors else None,
                  determinant=float(np.linalg.det(rotation)))
    return transformed, record


def _basis(t):
    return np.column_stack([3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2])


def fit_bezier(points):
    """Fit one or two cubic Bézier segments with fixed endpoints."""
    points = np.asarray(points, dtype=float)
    if len(points) < 4:
        raise ValueError("Bézier fit needs at least four points")
    t = np.linspace(0, 1, len(points))
    basis = _basis(t)
    endpoint = ((1 - t) ** 3)[:, None] * points[0] + (t ** 3)[:, None] * points[-1]
    target = points - endpoint
    controls = np.linalg.lstsq(basis, target, rcond=None)[0]
    control = np.array([points[0], controls[0], controls[1], points[-1]])
    fitted = ((1 - t) ** 3)[:, None] * control[0] + basis[:, :1] * control[1] + \
             basis[:, 1:] * control[2] + (t ** 3)[:, None] * control[3]
    errors = np.linalg.norm(points - fitted, axis=1)
    scale = float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1))))
    return dict(control=control, rmse=float(np.sqrt(np.mean(errors ** 2)) / scale),
                max_error=float(errors.max() / scale), errors=errors,
                raw_errors=errors, scale=scale, segments=1)


def fit_curve_bezier(points):
    """Allow a split at the largest error only when the one-segment fit is poor."""
    points = np.asarray(points, dtype=float)
    single = fit_bezier(points)
    if single["rmse"] <= .08 or len(points) < 12:
        return single, [dict(segment=0, start_index=0, end_index=len(points) - 1,
                             **single)]
    split = int(np.argmax(single["errors"]))
    split = min(max(split, 4), len(points) - 5)
    first, second = fit_bezier(points[:split + 1]), fit_bezier(points[split:])
    errors = np.r_[first["raw_errors"], second["raw_errors"][1:]]
    combined = dict(single)
    combined.update(rmse=float(np.sqrt(np.mean(errors ** 2)) / single["scale"]),
                    max_error=float(errors.max() / single["scale"]),
                    errors=errors, raw_errors=errors, segments=2, split_index=split)
    rows = [dict(segment=0, start_index=0, end_index=split, **first),
            dict(segment=1, start_index=split, end_index=len(points) - 1, **second)]
    return combined, rows


def _cyclic_shift(points, shift):
    """Cyclic shift at sub-sample resolution using periodic cubic interpolation."""
    points = np.asarray(points, dtype=float)
    positions = np.arange(len(points)) + float(shift)
    return np.column_stack([
        map_coordinates(points[:, axis], [positions],
                        order=3, mode="grid-wrap") for axis in range(2)])


def curvature_sequence(points, closed=False):
    points = np.asarray(points, dtype=float)
    if closed:
        first = (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)) / 2
        second = (np.roll(first, -1, axis=0) - np.roll(first, 1, axis=0)) / 2
    else:
        first = np.gradient(points, axis=0, edge_order=2)
        second = np.gradient(first, axis=0, edge_order=2)
    speed = np.linalg.norm(first, axis=1)
    if np.any(speed <= 1e-12):
        raise ValueError("zero-speed curve")
    return (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / speed ** 3


def dtw_curvature(first, second, bandwidth=.1):
    """Signed-curvature DTW with reverse-and-negate alternative and path output."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1 or len(first) < 3:
        raise ValueError("DTW inputs must be equal-length 1-D sequences")
    band = max(1, int(math.ceil(bandwidth * len(first))))

    def dynamic(a, b):
        cost = np.full((len(a), len(b)), np.inf)
        cost[0, 0] = (a[0] - b[0]) ** 2
        for i in range(len(a)):
            lower, upper = max(0, i - band), min(len(b), i + band + 1)
            for j in range(lower, upper):
                if i == 0 and j == 0:
                    continue
                value = (a[i] - b[j]) ** 2
                previous = [cost[i - 1, j] if i else np.inf,
                            cost[i, j - 1] if j else np.inf,
                            cost[i - 1, j - 1] if i and j else np.inf]
                cost[i, j] = value + min(previous)
        path = []
        i, j = len(a) - 1, len(b) - 1
        if not math.isfinite(cost[i, j]):
            raise ValueError("unreachable DTW endpoint")
        while True:
            path.append((i, j))
            if i == 0 and j == 0:
                break
            choices = []
            if i and j:
                choices.append((cost[i - 1, j - 1], i - 1, j - 1))
            if i:
                choices.append((cost[i - 1, j], i - 1, j))
            if j:
                choices.append((cost[i, j - 1], i, j - 1))
            _, i, j = min(choices, key=lambda item: item[0])
        path.reverse()
        return float(cost[-1, -1] / (len(a) + len(b) - 1)), np.asarray(path, dtype=np.int32)

    forward = dynamic(first, second)
    reverse = dynamic(first, -second[::-1])
    reversed_selected = reverse[0] < forward[0]
    distance, path = reverse if reversed_selected else forward
    return dict(distance=math.sqrt(distance), path=path,
                reversed=bool(reversed_selected),
                forward_distance=math.sqrt(forward[0]),
                reverse_distance=math.sqrt(reverse[0]))


def stratified_selection(rows, limit, seed=59):
    """Deterministic page-balanced allocation across page/label/length strata.

    Pages take turns before another branch is taken from the same page. Within
    each page, strata take turns in a seeded random order, preventing a large
    number of strata on lexicographically early pages from consuming the quota.
    """
    rows = [dict(row) for row in rows]
    if len(rows) <= limit:
        for index, row in enumerate(rows):
            row["selection_rank"] = index
        return rows
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["stratum"]].append(row)
    for key in groups:
        groups[key].sort(key=lambda row: (row["sample_id"], int(row["branch_id"])))
        rng.shuffle(groups[key])
    keys = sorted(groups)
    page_to_strata = defaultdict(list)
    for key in keys:
        page_to_strata[groups[key][0]["page_id"]].append(key)
    pages = sorted(page_to_strata)
    for page in pages:
        rng.shuffle(page_to_strata[page])
    cursors = {page: 0 for page in pages}
    chosen = []
    while len(chosen) < limit and any(groups[key] for key in keys):
        for page in pages:
            if len(chosen) >= limit:
                break
            strata = page_to_strata[page]
            for _ in range(len(strata)):
                key = strata[cursors[page] % len(strata)]
                cursors[page] += 1
                if groups[key]:
                    chosen.append(groups[key].pop(0))
                    break
    chosen.sort(key=lambda row: (row["page_id"], row["character_label"], row["sample_id"],
                                 int(row["branch_id"])))
    for index, row in enumerate(chosen[:limit]):
        row["selection_rank"] = index
    return chosen[:limit]


def _page_balanced_subset(rows, limit, seed=59):
    if len(rows) <= limit:
        return [dict(row, dtw_rank=index) for index, row in enumerate(rows)]
    rng = np.random.default_rng(seed)
    by_page = defaultdict(list)
    for row in rows:
        by_page[row["page_id"]].append(row)
    for page in by_page:
        by_page[page].sort(key=lambda row: (row["sample_id"], int(row["branch_id"])))
        rng.shuffle(by_page[page])
    result = []
    pages = sorted(by_page)
    while len(result) < limit and any(by_page.values()):
        for page in pages:
            if by_page[page] and len(result) < limit:
                result.append(by_page[page].pop(0))
    result.sort(key=lambda row: (row["page_id"], row["sample_id"], int(row["branch_id"])))
    return [dict(row, dtw_rank=index) for index, row in enumerate(result)]


def _fit_kmeans(features, k, seed, init=20):
    if len(features) < max(2, k):
        return None
    model = KMeans(n_clusters=k, n_init=init, random_state=seed).fit(features)
    return model


def _cluster_summary(features, labels, pages, curve_ids):
    unique, counts = np.unique(labels, return_counts=True)
    result = []
    for cluster, count in zip(unique, counts):
        members = np.flatnonzero(labels == cluster)
        center = features[members].mean(axis=0)
        distances = np.linalg.norm(features[members] - center, axis=1)
        medoid = members[int(np.argmin(distances))]
        result.append(dict(cluster=int(cluster), size=int(count), page_coverage=int(len(
            {pages[index] for index in members})),
            within_mean_distance=float(distances.mean()), medoid_index=int(medoid),
            medoid_curve_id=curve_ids[medoid]))
    return result


def bootstrap_stability(features, pages, full_labels, ks, seed=59, repetitions=20):
    """Page-block bootstrap with all fitting repeated on the resampled branches."""
    pages = np.asarray(pages)
    unique_pages = sorted(set(pages))
    rng = np.random.default_rng(seed)
    output = []
    for k in ks:
        if len(features) < max(2, k):
            continue
        aris, sizes, coverages, silhouettes = [], [], [], []
        degenerate = 0
        for _ in range(repetitions):
            draw = rng.choice(unique_pages, len(unique_pages), replace=True)
            indices = np.sort(np.concatenate([np.flatnonzero(pages == page) for page in draw]))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model = _fit_kmeans(features[indices], k, seed, init=5)
            if model is None:
                continue
            if len(np.unique(model.labels_)) < k or caught:
                degenerate += 1
            common = np.unique(indices)
            aris.append(float(adjusted_rand_score(full_labels[common], model.labels_[
                np.searchsorted(indices, common)])))
            summary = _cluster_summary(features[indices], model.labels_,
                                       pages[indices], np.arange(len(indices)))
            sizes.append(min(row["size"] for row in summary))
            coverages.append(min(row["page_coverage"] for row in summary))
            if len(np.unique(model.labels_)) > 1:
                silhouettes.append(float(silhouette_score(features[indices], model.labels_)))
        valid = np.isfinite(aris)
        values = np.asarray(aris)[valid]
        output.append(dict(
            k=k, valid_runs=int(valid.sum()), requested_runs=repetitions,
            degenerate_runs=degenerate,
            ari_mean=float(values.mean()) if len(values) else None,
            ari_median=float(np.median(values)) if len(values) else None,
            ari_q25=float(np.quantile(values, .25)) if len(values) else None,
            ari_q05=float(np.quantile(values, .05)) if len(values) else None,
            ari_min=float(values.min()) if len(values) else None,
            silhouette_boot_median=float(np.median(silhouettes)) if silhouettes else None,
            minimum_cluster_size_median=float(np.median(sizes)) if sizes else None,
            minimum_page_coverage_median=float(np.median(coverages)) if coverages else None,
            stable=bool(len(values) and np.median(values) >= .75 and
                        np.quantile(values, .25) >= .60 and degenerate == 0 and
                        coverages and np.median(coverages) >= 2)))
    return output


def _bezier_row(curve_id, segment, fit, closed, scheme):
    control = fit["control"]
    return {"curve_id": curve_id, "segment": segment, "closed": closed, "scheme": scheme,
            "start_index": fit["start_index"], "end_index": fit["end_index"],
            "normalized_rmse": fit["rmse"], "normalized_max_error": fit["max_error"],
            **{f"control{index}_{axis}": float(control[index, axis_index])
               for index in range(4) for axis_index, axis in enumerate(("x", "y"))}}


def _load_branches(run):
    """Read only successful EXP05/06/08 rows and retain all exclusion reasons."""
    run = Path(run)
    metadata = {row["sample_id"]: row for row in read_table(run / "inputs/train_ids.csv")}
    energy_rows = read_table(run / "exp08_bending/tables/branch_energy.csv")
    energy = {(row["sample_id"], row["branch_id"]): row for row in energy_rows}
    branch_rows = read_table(run / "exp05_topology/tables/branches.csv")
    grouped = defaultdict(list)
    for row in branch_rows:
        grouped[row["sample_id"]].append(row)
    records, failures, exceptions = [], [], []
    for sid in sorted(set(metadata) - set(grouped)):
        exceptions.append({"sample_id": sid, "kind": "no_exp05_branch",
                           "description": "training sample has no EXP05 branch row",
                           "action": "exclude from curve families; retain upstream status"})
    junction_distance = {}
    for sid, branches in sorted(grouped.items()):
        path = run / f"exp06_curvature/arrays/{sid}.npz"
        if not path.is_file():
            failures.append({"sample_id": sid, "stage": "load_curvature",
                             "reason": "missing EXP06 array", "affects_downstream": "curve_families"})
            continue
        topology_path = run / f"exp05_topology/arrays/{sid}.npz"
        if topology_path.is_file():
            with np.load(topology_path) as topology:
                if "junction_mask" in topology:
                    junction = np.asarray(topology["junction_mask"], dtype=bool)
                    if junction.any():
                        junction_distance[sid] = distance_transform_edt(~junction)
                else:
                    exceptions.append({"sample_id": sid, "kind": "missing_junction_mask",
                                       "description": "junction proximity unavailable",
                                       "action": "record missing; do not infer"})
        else:
            exceptions.append({"sample_id": sid, "kind": "missing_topology_array",
                               "description": "EXP05 topology array is unavailable",
                               "action": "record junction proximity as missing; do not infer"})
        with np.load(path) as data:
            for branch in branches:
                bid = branch["branch_id"]
                closed = _bool(branch["closed"])
                prefix = f"branch{bid}_"
                required = [prefix + name for name in
                            ("points", "valid", "closed", "step", "raw_length")]
                if any(key not in data for key in required):
                    failures.append({"sample_id": sid, "stage": f"branch_{bid}",
                                     "reason": "missing prepared-branch keys",
                                     "affects_downstream": "curve_families"})
                    continue
                valid = np.asarray(data[prefix + "valid"], dtype=bool)
                points = np.asarray(data[prefix + "points"], dtype=float)
                usable = points[valid]
                if len(usable) < 12:
                    exceptions.append({"sample_id": sid, "kind": "too_few_valid_points",
                                       "description": f"branch {bid}: {len(usable)} valid points",
                                       "action": "exclude from curve alignment"})
                    continue
                key = sid, bid
                if key not in energy:
                    exceptions.append({"sample_id": sid, "kind": "missing_bending_row",
                                       "description": f"branch {bid}", "action": "exclude"})
                    continue
                if prefix + "source_points" in data:
                    source = np.asarray(data[prefix + "source_points"], dtype=float)
                else:
                    source = points.copy()
                    source[:, 1] *= -1
                meta = metadata[sid]
                x_min, y_min, _, _ = json.loads(meta["bounding_box"])
                source_page = source + np.array([x_min, y_min])
                length, chord = _length_and_chord(usable, closed)
                ratio = float(length / chord) if chord and chord > 1e-12 else None
                distance_map = junction_distance.get(sid)
                near = None
                if distance_map is not None:
                    endpoint_checks = []
                    for x, y in ((float(branch["start_x"]), float(branch["start_y"])),
                                 (float(branch["end_x"]), float(branch["end_y"]))):
                        xi, yi = int(round(x)), int(round(y))
                        if 0 <= yi < distance_map.shape[0] and 0 <= xi < distance_map.shape[1]:
                            endpoint_checks.append(bool(distance_map[yi, xi] <= 2.5))
                    near = any(endpoint_checks) if endpoint_checks else None
                record = {**_identity(branches[0]), "sample_id": sid,
                          "page_id": meta["page_id"], "character_label": meta["label"],
                          "character_type": meta["character_type"], "split": "train",
                          "branch_id": bid, "closed": closed, "valid_points": len(usable),
                          "raw_length_px": float(data[prefix + "raw_length"]),
                          "chord_ratio": ratio,
                          "total_absolute_curvature": float(energy[key]["total_absolute_curvature"])
                          if energy[key].get("total_absolute_curvature") not in ("", None) else None,
                          "points": usable, "source_page_points": source_page,
                          "start_x": float(source_page[0, 0]), "start_y": float(source_page[0, 1]),
                          "end_x": float(source_page[-1, 0]), "end_y": float(source_page[-1, 1]),
                          "near_junction": near}
                records.append(record)
    return records, failures, exceptions


def _prepare_strata(records):
    for closed in (False, True):
        subset = [row for row in records if row["closed"] == closed]
        for field, output in (("raw_length_px", "length_stratum"),
                              ("chord_ratio", "chord_stratum"),
                              ("total_absolute_curvature", "curvature_stratum")):
            values = np.array([float(row[field]) for row in subset
                               if row[field] is not None and np.isfinite(float(row[field]))])
            if not len(values):
                values = np.array([0.0])
            edges = np.quantile(values, [1 / 3, 2 / 3])
            for row in subset:
                value = row[field]
                row[output] = int(np.searchsorted(edges, value, side="right")) \
                    if value is not None and np.isfinite(float(value)) else -1
    for row in records:
        row["stratum"] = "|".join(map(str, (row["page_id"], row["character_label"],
                row["closed"], row["near_junction"], row["length_stratum"],
                row["chord_stratum"], row["curvature_stratum"])))
    return records


def _reference_pool(records, scheme):
    """Reference is the first ID within the same label, otherwise the global first."""
    ordered = sorted(records, key=lambda row: (row["sample_id"], int(row["branch_id"])))
    references = {}
    for row in ordered:
        references.setdefault((row["closed"], row["character_label"]), row)
    fallback = {}
    for closed in (False, True):
        pool = [row for row in ordered if row["closed"] == closed]
        if pool:
            fallback[closed] = pool[0]
    result = {}
    for index, row in enumerate(ordered):
        key = row["closed"], row["character_label"]
        reference = references.get(key, fallback[row["closed"]])
        aligned, transform = align_curve(row["points"], reference["points"],
                                         row["closed"], scheme == "procrustes")
        transform.update(curve_id=f"{row['sample_id']}_{row['branch_id']}",
                         sample_id=row["sample_id"], branch_id=row["branch_id"],
                         page_id=row["page_id"], label=row["character_label"],
                         reference_curve_id=f"{reference['sample_id']}_{reference['branch_id']}",
                         scheme=scheme, closed=row["closed"])
        result[index] = aligned, transform, reference
    return ordered, result


def _non_euclidean_dtw(subset, aligned, seed=59):
    """Hierarchical and medoid analyses use a true DTW distance matrix."""
    if len(subset) < 4:
        return [], [], []
    curves = [np.asarray(aligned[row["curve_id"]]) for row in subset]
    curvature = [curvature_sequence(points) for points in curves]
    count = len(subset)
    distances = np.zeros((count, count))
    pairs, paths, orientations = [], [], []
    for i in range(count):
        for j in range(i + 1, count):
            result = dtw_curvature(curvature[i], curvature[j])
            distances[i, j] = distances[j, i] = result["distance"]
            pairs.append({"first_curve_id": subset[i]["curve_id"],
                          "second_curve_id": subset[j]["curve_id"],
                          "pair_index": len(paths), "dtw_distance": result["distance"],
                          "forward_distance": result["forward_distance"],
                          "reverse_distance": result["reverse_distance"],
                          "reverse_negate_selected": result["reversed"]})
            paths.append(result["path"])
            orientations.append(result["reversed"])
    condensed = squareform(distances, checks=False)
    linkage_matrix = linkage(condensed, method="average")
    assignments, summaries = [], []
    for k in range(2, min(6, count - 1) + 1):
        labels = fcluster(linkage_matrix, k, criterion="maxclust")
        if len(np.unique(labels)) < 2:
            continue
        silhouette = float(silhouette_score(distances, labels, metric="precomputed"))
        summaries.append(dict(method="average_linkage_dtw", k=k, silhouette=silhouette,
                              minimum_size=int(min(Counter(labels).values()))))
        for index, label in enumerate(labels):
            assignments.append(dict(method="average_linkage_dtw", k=k,
                                    curve_id=subset[index]["curve_id"], cluster=int(label)))
        seeds = np.argsort(distances.sum(axis=1))[:k]
        medoid_labels = np.argmin(distances[:, seeds], axis=1)
        for _ in range(20):
            for label in range(k):
                members = np.flatnonzero(medoid_labels == label)
                if len(members):
                    seeds[label] = members[int(np.argmin(distances[np.ix_(members, members)].sum(axis=1)))]
            updated = np.argmin(distances[:, seeds], axis=1)
            if np.array_equal(updated, medoid_labels):
                break
            medoid_labels = updated
        summaries.append(dict(method="dtw_medoid", k=k,
                              silhouette=float(silhouette_score(distances, medoid_labels, metric="precomputed")),
                              minimum_size=int(min(Counter(medoid_labels).values()))))
        for index, label in enumerate(medoid_labels):
            assignments.append(dict(method="dtw_medoid", k=k,
                                    curve_id=subset[index]["curve_id"], cluster=int(label)))
    return pairs, paths, summaries, assignments


def _control_statistics(features, labels, control_points, k):
    arrays = {}
    feature_width = features.shape[1] if features.ndim == 2 and features.shape[1] else 0
    control_width = int(np.prod(control_points.shape[1:]))
    for cluster in range(k):
        members = np.flatnonzero(labels == cluster)
        values = features[members]
        if len(members):
            mean = values.mean(axis=0)
            covariance = (np.cov(values, rowvar=False, ddof=0) if len(members) > 1
                          else np.zeros((values.shape[1], values.shape[1])))
            control_mean = control_points[members].mean(axis=0)
            flattened = control_points[members].reshape(len(members), -1)
            control_covariance = (
                np.cov(flattened, rowvar=False, ddof=0) if len(members) > 1
                else np.zeros((flattened.shape[1], flattened.shape[1])))
        else:
            mean = np.full(feature_width, np.nan)
            covariance = np.full((feature_width, feature_width), np.nan)
            control_mean = np.full(control_points.shape[1:], np.nan)
            control_covariance = np.full((control_width, control_width), np.nan)
        arrays[f"cluster{cluster}_mean"] = mean
        arrays[f"cluster{cluster}_covariance"] = covariance
        arrays[f"cluster{cluster}_control_mean"] = control_mean
        arrays[f"cluster{cluster}_control_covariance"] = control_covariance
    arrays["cluster_ids"] = np.arange(k)
    return arrays


def _normal_bands(mean, members):
    """Normal-direction 16/84% bands around a statistical mean curve."""
    tangent = np.gradient(mean, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    projections = np.sum((members - mean[None, :, :]) * normal[None, :, :], axis=2)
    lower, upper = np.quantile(projections, [.16, .84], axis=0)
    return mean + normal * lower[:, None], mean + normal * upper[:, None], normal


def _choose_representatives(features, labels, rows, k):
    representatives = []
    for cluster in range(k):
        members = np.flatnonzero(labels == cluster)
        if not len(members):
            continue
        center = features[members].mean(axis=0)
        distances = np.linalg.norm(features[members] - center, axis=1)
        order = np.argsort(distances)
        medoid = members[order[0]]
        extreme = members[order[-1]]
        for role, member_index, distance in (
                ("medoid", medoid, float(distances[order[0]])),
                ("largest_distance", extreme, float(distances[order[-1]]))):
            row = rows[member_index]
            representatives.append({"role": role, "cluster": cluster,
                                    "curve_id": row["curve_id"], "sample_id": row["sample_id"],
                                    "branch_id": row["branch_id"], "page_id": row["page_id"],
                                    "label": row["character_label"],
                                    "distance_to_center": distance,
                                    "start_x": row["start_x"], "start_y": row["start_y"],
                                    "end_x": row["end_x"], "end_y": row["end_y"]})
    return representatives


def run(run):
    run = Path(run)
    for dependency in ("exp05_topology", "exp06_curvature", "exp08_bending"):
        if not (run / dependency / "done.json").is_file():
            raise ValueError(f"{dependency} must pass first")
    config = read(run / "config.json")
    destination = prepare_experiment(run, "exp10_curves")
    records, failures, exceptions = _load_branches(run)
    records = _prepare_strata(records)
    limit = int(config.get("statistics", {}).get("curve_stratified_limit", 500))
    selected = stratified_selection(records, limit, config["seed"])
    for index, row in enumerate(selected):
        row["curve_id"] = f"{row['sample_id']}_{row['branch_id']}"
        row["selected_order"] = index
    selection_rows = [{key: value for key, value in row.items()
                       if key not in ("points", "source_page_points")} for row in selected]
    if len(selected) < 4:
        raise ValueError("too few quality-passed branches for curve families")
    transform_rows, bezier_rows, aligned_by_scheme = [], [], {}
    for scheme in ("fixed", "procrustes"):
        ordered, aligned = _reference_pool(selected, scheme)
        aligned_by_scheme[scheme] = {}
        for index, row in enumerate(ordered):
            points, transform, reference = aligned[index]
            row["curve_id"] = transform["curve_id"]
            aligned_by_scheme[scheme][row["curve_id"]] = points
            transform_rows.append(transform)
            fit, segments = fit_curve_bezier(points)
            bezier_rows.append({"curve_id": row["curve_id"], "segment_count": fit["segments"],
                                "fit_rmse": fit["rmse"], "fit_max_error": fit["max_error"],
                                "scheme": scheme, "closed": row["closed"]})
            for segment in segments:
                bezier_rows.append(_bezier_row(row["curve_id"], segment["segment"], segment,
                                               row["closed"], scheme))
    # Main clustering uses rotation-free alignment; Procrustes is a sensitivity analysis.
    main_rows = selected
    main_aligned = aligned_by_scheme["fixed"]
    curve_ids = [row["curve_id"] for row in main_rows]
    open_indices = [index for index, row in enumerate(main_rows) if not row["closed"]]
    closed_indices = [index for index, row in enumerate(main_rows) if row["closed"]]
    if len(open_indices) < 4:
        raise ValueError("too few open branches")
    features = np.array([main_aligned[curve_ids[index]].ravel() for index in open_indices])
    pages = np.array([main_rows[index]["page_id"] for index in open_indices])
    open_ids = [curve_ids[index] for index in open_indices]
    ks = [k for k in range(2, 7) if len(features) >= k]
    cluster_rows, cluster_summaries = [], []
    stability = []
    full_models = {}
    for k in ks:
        model = _fit_kmeans(features, k, config["seed"])
        if model is None:
            continue
        full_models[k] = model
        summaries = _cluster_summary(features, model.labels_, pages, open_ids)
        stability.extend(bootstrap_stability(features, pages, model.labels_, [k],
                                             config["seed"], 20))
        for item in summaries:
            item.update(k=k, silhouette=float(silhouette_score(features, model.labels_)),
                        exploratory=True)
            cluster_summaries.append(item)
        for index, label in enumerate(model.labels_):
            row = main_rows[open_indices[index]]
            center = model.cluster_centers_[label]
            distance = float(np.linalg.norm(features[index] - center))
            medoid = summaries[label]["medoid_index"] == index
            cluster_rows.append({"k": k, "cluster": int(label), "curve_id": open_ids[index],
                                 "sample_id": row["sample_id"], "branch_id": row["branch_id"],
                                 "page_id": row["page_id"], "label": row["character_label"],
                                 "distance_to_center": distance, "is_medoid": medoid})
    stable = [row for row in stability if row["stable"] and row["k"] in full_models]
    if stable:
        selected_k = max(stable, key=lambda row: (row["ari_median"], row["silhouette_boot_median"] or -1))["k"]
    else:
        selected_k = 1
    if selected_k == 1:
        labels = np.zeros(len(features), dtype=int)
    else:
        labels = full_models[selected_k].labels_
    representatives = _choose_representatives(features, labels, [main_rows[index] for index in open_indices], selected_k)
    # Split curves have two sets of controls and are not commensurate with the
    # common four-control representation. Keep them in clusters but explicitly
    # exclude only their fixed-dimensional covariance contribution.
    control_fits = {curve_id: fit_curve_bezier(main_aligned[curve_id])[0]
                    for curve_id in open_ids}
    control_indices, control_values, control_membership = [], [], []
    for index, curve_id in enumerate(open_ids):
        fit = control_fits[curve_id]
        eligible = fit["segments"] == 1
        source = main_rows[open_indices[index]]
        control_membership.append({
            "curve_id": curve_id, "sample_id": source["sample_id"],
            "branch_id": source["branch_id"], "segment_count": fit["segments"],
            "included": eligible,
            "reason": "single cubic" if eligible else
            "split curve excluded from four-control covariance"})
        if eligible:
            control_indices.append(index)
            control_values.append(fit["control"])
        else:
            exceptions.append({
                "sample_id": source["sample_id"],
                "kind": "multisegment_control_covariance_excluded",
                "description": f"curve {curve_id} uses two cubic segments",
                "action": "retain for alignment and clustering; exclude only from four-control covariance"})
    control_points = np.asarray(control_values, dtype=float).reshape(-1, 4, 2)
    control_arrays = _control_statistics(features[control_indices], labels[control_indices],
                                         control_points, selected_k)
    # Closed rings are described separately and never forced into open-stroke clusters.
    closed_descriptions = []
    for index in closed_indices:
        row = main_rows[index]
        closed_descriptions.append({"curve_id": curve_ids[index], "sample_id": row["sample_id"],
                                    "branch_id": row["branch_id"], "page_id": row["page_id"],
                                    "label": row["character_label"], "group": "closed_ring",
                                    "note": "separate descriptive group; no open-stroke label assigned"})
    _write_table(destination / "tables/closed_groups.csv", closed_descriptions)
    # Non-Euclidean DTW on a page-balanced subset, not ordinary K-means on DTW.
    dtw_pool = _page_balanced_subset([main_rows[index] for index in open_indices], 48, config["seed"])
    dtw_pool = [dict(row, curve_id=f"{row['sample_id']}_{row['branch_id']}") for row in dtw_pool]
    pairs, paths, non_euclidean, non_euclidean_assignments = _non_euclidean_dtw(
        dtw_pool, main_aligned, config["seed"])
    _write_table(destination / "tables/dtw_pairs.csv", pairs)
    _write_table(destination / "tables/non_euclidean.csv", non_euclidean)
    _write_table(destination / "tables/non_euclidean_assignments.csv", non_euclidean_assignments)
    _write_table(destination / "tables/selection.csv", selection_rows)
    _write_table(destination / "tables/transforms.csv", transform_rows)
    _write_table(destination / "tables/bezier.csv", bezier_rows)
    _write_table(destination / "tables/clusters.csv", cluster_rows)
    _write_table(destination / "tables/cluster_summary.csv", cluster_summaries)
    _write_table(destination / "tables/stability.csv", stability)
    _write_table(destination / "tables/representatives.csv", representatives)
    _write_table(destination / "tables/control_covariance_membership.csv", control_membership)
    _write_table(destination / "tables/failed.csv", failures,
                 ["sample_id", "stage", "reason", "affects_downstream"])
    _write_table(destination / "tables/exceptions.csv", exceptions,
                 ["sample_id", "kind", "description", "action"])
    np.savez_compressed(destination / "arrays/aligned.npz",
                        sample_ids=np.array([row["sample_id"] for row in selected]),
                        branch_ids=np.array([int(row["branch_id"]) for row in selected]),
                        curve_ids=np.array(curve_ids),
                        fixed_points=np.array([aligned_by_scheme["fixed"][curve_id] for curve_id in curve_ids]),
                        procrustes_points=np.array([aligned_by_scheme["procrustes"][curve_id] for curve_id in curve_ids]),
                        closed=np.array([row["closed"] for row in selected]),
                        source_page_offsets=np.array([0, *np.cumsum([len(row["source_page_points"])
                                                                     for row in selected])], dtype=int),
                        source_page_points=np.concatenate([row["source_page_points"] for row in selected]),
                        coordinate_note=np.array("aligned math coordinates; source page coordinates use original upper-left"))
    np.savez_compressed(destination / "arrays/dtw_paths.npz",
                        **{f"path{index}": path for index, path in enumerate(paths)})
    np.savez_compressed(destination / "arrays/control_covariance.npz", **control_arrays)
    # Figures and their provenance.
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, selected_k, figsize=(4 * selected_k, 4), squeeze=False)
    displayed_by_cluster = {}
    for cluster, axis in enumerate(axes[0]):
        members = np.flatnonzero(labels == cluster)
        rng = np.random.default_rng(config["seed"] + cluster)
        show = rng.choice(members, size=min(10, len(members)), replace=False)
        displayed_by_cluster[str(cluster)] = [open_ids[index] for index in show]
        for index in show:
            points = features[index].reshape(-1, 2)
            axis.plot(points[:, 0], points[:, 1], alpha=.22, lw=.7, color="#4c78a8")
        mean = features[members].mean(axis=0).reshape(-1, 2)
        axis.plot(mean[:, 0], mean[:, 1], color="#d62728", lw=2, label="statistical mean")
        page_coverage = len({pages[index] for index in members})
        axis.set_title(f"group {cluster}, n={len(members)}, pages={page_coverage}\nmean curve; not writing order")
        axis.set_aspect("equal", adjustable="datalim")
        axis.legend(fontsize=7)
    fig.suptitle("Exploratory curve families" if selected_k > 1 else
                 "No stable discrete family; continuous variation shown")
    fig.tight_layout()
    save_figure(fig, destination / "figures/families.png", {
        "selected_k": selected_k, "cluster_curve_ids": displayed_by_cluster,
        "source": "exp10_curves/arrays/aligned.npz",
        "members_per_panel": "up to 10, seed 59 + cluster", "stable": bool(stable),
        "note": "mean curves are statistical representations, never writing trajectories"})
    fig, axes = plt.subplots(1, selected_k, figsize=(4 * selected_k, 4), squeeze=False)
    band_members = {}
    for cluster, axis in enumerate(axes[0]):
        members = features[labels == cluster].reshape(-1, POINT_COUNT, 2)
        band_members[str(cluster)] = [open_ids[index] for index in np.flatnonzero(labels == cluster)]
        mean = members.mean(axis=0)
        lower, upper, normal = _normal_bands(mean, members)
        axis.fill_between(mean[:, 0], lower[:, 1], upper[:, 1], alpha=.2, color="#4c78a8")
        axis.plot(mean[:, 0], mean[:, 1], color="#d62728", label="mean")
        axis.plot(lower[:, 0], lower[:, 1], "--", lw=.8, color="#4c78a8", label="16/84% normal band")
        axis.plot(upper[:, 0], upper[:, 1], "--", lw=.8, color="#4c78a8")
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_title(f"group {cluster}")
        axis.legend(fontsize=7)
    fig.suptitle("Aligned mean curves and normal quantile bands")
    fig.tight_layout()
    save_figure(fig, destination / "figures/bands.png", {
        "selected_k": selected_k, "quantiles": [.16, .84], "cluster_curve_ids": band_members,
        "source": "exp10_curves/arrays/aligned.npz",
        "note": "normal projections, not confidence intervals"})
    # Counterexamples are highest-distance members and high-Bézier-error cases.
    distance_rank = sorted(range(len(features)), key=lambda index: -
                           np.linalg.norm(features[index] - features[labels == labels[index]].mean(axis=0)))[:6]
    fit_by_id = {row["curve_id"]: row for row in bezier_rows if row.get("scheme") == "fixed"
                 and "fit_rmse" in row}
    error_rank = sorted(range(len(open_ids)), key=lambda index: -
                        float(fit_by_id.get(open_ids[index], {}).get("fit_rmse", 0)))[:6]
    counter_roles = {}
    for role, indices in (("largest_within_group_distance", distance_rank),
                          ("high_bezier_error", error_rank)):
        for index in indices:
            counter_roles.setdefault(open_ids[index], []).append(role)
    counter_ids = list(dict.fromkeys([open_ids[index] for index in distance_rank + error_rank]))[:12]
    source_by_id = {row["curve_id"]: row for row in selected}
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    for axis, curve_id in zip(axes.ravel(), counter_ids):
        row = source_by_id[curve_id]
        points = row["source_page_points"]
        axis.plot(points[:, 0], points[:, 1], color=("#d62728" if curve_id in
                 [open_ids[index] for index in error_rank] else "#4c78a8"), lw=1.5)
        axis.invert_yaxis()
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_title(f"{curve_id}\noriginal page coordinates", fontsize=7)
        axis.set_axis_off()
    for axis in axes.ravel()[len(counter_ids):]:
        axis.set_axis_off()
    fig.suptitle("Extreme and high-fit-error branches; original page orientation")
    fig.legend(handles=[
        Line2D([0], [0], color="#d62728", lw=1.5, label="high Bézier error"),
        Line2D([0], [0], color="#4c78a8", lw=1.5, label="largest within-group distance"),
    ], loc="upper center", bbox_to_anchor=(.5, .95), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .91))
    save_figure(fig, destination / "figures/counterexamples.png", {
        "curve_ids": counter_ids, "coordinate_transform": "original image coordinates; y down",
        "selection": "largest within-group distances and Bézier errors",
        "selection_roles": {curve_id: counter_roles[curve_id] for curve_id in counter_ids}})
    report = f"""# EXP10 可重复的局部曲线族

按页、标签、长度、弧弦比、总曲率及交叉邻近分层选取 {len(selected)} 条分支，其中开放 {len(open_indices)} 条、闭环 {len(closed_indices)} 条。闭环单独描述。
所有对齐均为统计表示，正逆序由对齐误差选择，不能据此推断真实笔顺。

## 对齐与拟合

固定方向与旋转 Procrustes 两套结果均保存，旋转矩阵行列式为 +1，未使用镜像。
开放分支同时比较正序和逆序，闭环比较循环移位。Bézier 单段误差较大时允许在最大误差处分成两段，未强行命名传统笔画。

## 聚类与稳定性

20 次按页块重采样后，满足预设 ARI 与页覆盖标准的 k 为 {[row['k'] for row in stable]}。
最终展示 k={selected_k}。若 k=1，表示没有足够稳定的离散类别，不能据此宣称存在或不存在个人笔画族。

非欧氏分析在 {len(dtw_pool)} 条页平衡开放分支上使用带宽 10% 的曲率 DTW，反向时曲率反号。采用层次聚类和 medoid，未对 DTW 距离使用普通 K-means。

## 限制

对齐参考取同标签首个确定性 ID，可能影响局部对应。平均曲线和法向 16/84% 带不是书写轨迹或置信区间。
代表例与反例均保留原页坐标，IDs、变换和拟合误差可追溯。

控制点协方差只纳入单段三次 Bézier 曲线，共 {len(control_indices)} 条；两段曲线 {len(open_indices) - len(control_indices)} 条仍保留在对齐和聚类中，通过 `control_covariance_membership.csv` 与异常表明确排除协方差计算。无 EXP05 分支的样本也登记在异常表中。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "selected_branches": len(selected),
              "open_branches": len(open_indices), "closed_branches": len(closed_indices),
              "dtw_subset": len(dtw_pool), "dtw_pairs": len(pairs),
              "selected_k": selected_k, "stable_k": [row["k"] for row in stable],
              "degenerate_bootstrap_runs": sum(row["degenerate_runs"] for row in stability),
              "failed_rows": len(failures), "exception_rows": len(exceptions),
              "bezier_rows": len(bezier_rows), "alignment_rows": len(transform_rows)}
    finish_experiment(run, destination, checks,
                      [run / "exp05_topology/tables/branches.csv",
                       run / "exp06_curvature/tables/array_index.csv",
                       run / "exp08_bending/tables/branch_energy.csv",
                       run / "inputs/train_ids.csv",
                       *[run / dependency / "done.json" for dependency in
                         ("exp05_topology", "exp06_curvature", "exp08_bending")]])
