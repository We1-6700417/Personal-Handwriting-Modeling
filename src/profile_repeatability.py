"""EXP12: page-safe repeatability, uncertainty and feature fusion.

All estimates are computed from the training-page whitelist. In particular,
normalisation, eligibility and PCA are refitted inside every left-page-out
fold. Fixed-effect sums of squares are reported as partial R2, not as ICC.
"""
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import median
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.sparse.csgraph import connected_components
from scipy.stats import f as f_distribution

from .profile_common import (HOLDOUT, digest, finish_experiment, prepare_experiment,
                             read, read_table, save_figure, table, write_json)

META = {"sample_id", "page_id", "label", "character_label", "character_type",
        "split", "bounding_box", "bbox", "bbox_xyxy", "ledger_sha256", "reviewer"}
COUNT_HINTS = ("hole", "euler", "component", "endpoint", "junction", "branch_count",
               "node_count", "edge_count", "cycle_rank", "degree", "sign_changes",
               "order_at",
               "usable", "pruned_edge_count")
CIRCULAR_HINTS = ("angle", "axis_rad", "direction_rad", "dominant_direction",
                  "theta", "phase", "slant")
SIZE_HINTS = ("area", "width", "height", "perimeter", "length", "_px", "radius",
              "scale", "vertex", "count", "_n", "diagonal", "cx", "cy")
LOCAL_HINTS = ("curv", "kappa", "bend", "width", "orientation", "tangent",
               "normal_", "stroke", "arc_chord", "bezier", "dtw", "frenet")
PREFERRED_BOOTSTRAP = (
    "aspect", "complexity", "occupancy", "hull_fill", "axis_reliability",
    "vertical_slant_deg", "fourier_relative_rmse_n512_k4", "fourier_relative_rmse_n512_k32",
    "spectrum_spectral_entropy", "curvature_abs_kappa_median", "legacy_median_abs_k",
    "legacy_width_px", "stroke_width_median", "bending_sum_bending_energy_median",
    "orientation_resultant_2",
    "center_cell_emptiness", "hole_area_fraction",
)

EXPERIMENT_FOLDERS = {
    1: "exp01_qc", 2: "exp02_geometry", 3: "exp03_fourier",
    4: "exp04_spectrum", 5: "exp05_topology", 6: "exp06_curvature",
    7: "exp07_orientation", 8: "exp08_bending", 9: "exp09_width",
    10: "exp10_curves", 11: "exp11_layout",
}
SOURCE_METADATA = {
    "sample_id", "page_id", "split", "label", "character_label", "character_type",
    "bounding_box", "bbox", "bbox_xyxy", "ledger_sha256", "reviewer",
}
QUALITY_FIELDS = (
    "eligible_geometry", "eligible_fourier", "eligible_topology", "eligible_curvature",
    "processing_failed", "baseline_failed", "touches_page_edge", "tiny_area",
    "isolated_pixel", "point_contour", "no_curvature", "has_holes",
    "crossing_candidate", "thin_stroke", "small_attachment", "neighbor_min_distance_px",
    "isolation_candidate", "raw_rethreshold_eligible", "raw_exclusion_reason",
    "review_required", "extreme_value",
)
# Only measurements with the same definition on the same verified mask may use
# EXP01 perturbation pairs. In particular EXP09 distance width is not silently
# substituted for the older skeleton width_px measurement.
SENSITIVITY_COUNTERPART = {
    **{name: name for name in (
        "area", "aspect", "complexity", "holes", "euler", "components", "endpoints",
        "junction_pixels", "isolated", "branches", "width_px")},
    **{"legacy_" + name: name for name in (
        "area", "aspect", "complexity", "holes", "euler", "components", "endpoints",
        "junction_pixels", "isolated", "branches", "width_px")},
    "topology_foreground_components": "components",
    "topology_holes": "holes", "topology_euler": "euler",
    "topology_junction_pixels": "junction_pixels",
}


def _number(value):
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", "None", "nan", "NaN", "NA"):
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _phase_factor(feature):
    return np.pi / 90 if feature == "vertical_slant_deg" else 2.0


def _delta(x, y, factor):
    return np.angle(np.exp(1j * factor * (x-y))) / factor


def _feature_kind(feature):
    name = feature.lower()
    if name.endswith("conditional_direction") or any(h in name for h in CIRCULAR_HINTS):
        return "circular"
    if name in ("hole_area", "hole_area_fraction") or "length" in name or "distance" in name:
        return "continuous"
    if (any(h in name for h in COUNT_HINTS) or name.startswith("topology_")
            or name.endswith(("isolated", "branches")) or "segment_count" in name):
        return "discrete"
    return "continuous"


def infer_features(rows):
    excluded = META | {"character_label", "character_type", "label", "split"}
    features = []
    for key in rows[0]:
        if key in excluded or key.endswith("_id") or key.endswith("_path"):
            continue
        if any(_number(row.get(key)) is not None for row in rows):
            features.append(key)
    return features


def normalise_rows(rows, features=None):
    if not rows:
        raise ValueError("no sample rows")
    normalised = []
    for original in rows:
        row = dict(original)
        if "label" not in row:
            row["label"] = row.get("character_label")
        if "character_type" not in row:
            row["character_type"] = "unknown"
        for key in list(row):
            if key not in META and key not in ("label", "character_type"):
                row[key] = _number(row[key])
        normalised.append(row)
    features = features or infer_features(normalised)
    unknown = set(features) - set(normalised[0])
    if unknown:
        raise ValueError(f"unknown features: {sorted(unknown)}")
    return normalised, features


def validate_training_rows(rows, whitelist):
    expected = {row["sample_id"]: row for row in whitelist}
    if len(expected) != len(whitelist) or len(rows) != len(expected):
        raise ValueError("sample count or duplicate whitelist IDs")
    seen = set()
    for row in rows:
        sid = row["sample_id"]
        if sid in seen or sid not in expected:
            raise ValueError(f"unexpected or duplicate sample {sid}")
        target = expected[sid]
        if (row["split"] != "train" or row["page_id"] != target["page_id"] or
                row["label"] != target["label"] or
                row.get("character_type") != target["character_type"]):
            raise ValueError(f"metadata or split mismatch {sid}")
        if row["page_id"] in HOLDOUT:
            raise ValueError(f"holdout leakage {sid}")
        seen.add(sid)
    if seen != set(expected):
        raise ValueError("training rows are not closed")


def _page_values(rows, feature):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        value = row.get(feature)
        if value is not None:
            groups[row["label"]][row["page_id"]].append(value)
    return groups


def _centre_from_pages(pages, circular=False, factor=1.0):
    if not pages:
        return None
    medians = {p: (_circular_mean(v, factor) if circular else float(median(v)))
               for p,v in sorted(pages.items())}
    values = list(medians.values())
    if circular:
        center = _circular_mean(values, factor)
        scale = _circular_mad(values, center, factor)
        source = "axial_page_MAD"
    else:
        center = float(median(values))
        scale = 1.4826 * median([abs(v-center) for v in values])
        source = "page_median_MAD"
        if scale == 0:
            a,b = np.quantile(values,[.25,.75])
            scale = float(b-a)/1.349
            source = "page_IQR_fallback"
    return dict(center=center, scale=float(scale), scale_source=source,
                scale_zero=bool(scale==0), pages=len(pages),
                samples=sum(map(len,pages.values())), page_medians=medians)


def fit_centers(rows, features, min_pages=5, min_samples=10):
    """Fit page-equal-weighted label and character-type centres on given rows only."""
    label_groups = {feature: _page_values(rows, feature) for feature in features}
    type_rows = [dict(row, label=row.get("character_type", "unknown")) for row in rows]
    type_groups = {feature: _page_values(type_rows, feature) for feature in features}
    labels, types = {}, {}
    for feature in features:
        labels[feature], types[feature] = {}, {}
        for target, groups in ((labels[feature], label_groups[feature]),
                               (types[feature], type_groups[feature])):
            for label, pages in groups.items():
                if (len(pages) >= min_pages and
                        sum(map(len, pages.values())) >= min_samples):
                    centre = _centre_from_pages(
                        pages, _feature_kind(feature) == "circular", _phase_factor(feature))
                    if centre is not None:
                        target[label] = centre
    return {"labels": labels, "types": types, "min_pages": min_pages,
            "min_samples": min_samples}


def _eligible_labels(centers, features, label):
    return all(label in centers["labels"][feature] for feature in features)


def predict_by_centres(rows, features, centers, held_page):
    predictions = []
    for row in rows:
        for feature in features:
            actual = row.get(feature)
            if actual is None:
                continue
            label_centre = centers["labels"][feature].get(row["label"])
            type_centre = centers["types"][feature].get(row.get("character_type", "unknown"))
            label_scale = label_centre["scale"] if label_centre else None
            type_scale = type_centre["scale"] if type_centre else None
            circular = _feature_kind(feature) == "circular"
            if circular:
                error = (float(_delta(actual, label_centre["center"], _phase_factor(feature)))
                         if label_centre else None)
                type_error = (float(_delta(actual, type_centre["center"], _phase_factor(feature)))
                              if type_centre else None)
            else:
                error = actual - label_centre["center"] if label_centre else None
                type_error = actual - type_centre["center"] if type_centre else None
            predictions.append({
                "sample_id": row["sample_id"], "page_id": row["page_id"],
                "label": row["label"], "character_type": row.get("character_type", "unknown"),
                "held_page": held_page, "feature": feature,
                "actual": actual, "label_center": label_centre["center"] if label_centre else None,
                "type_center": type_centre["center"] if type_centre else None,
                "abs_error": abs(error) if error is not None else None,
                "type_abs_error": abs(type_error) if type_error is not None else None,
                "label_scale": label_scale, "type_scale": type_scale,
                "scaled_abs_error": (abs(error) / label_scale
                                     if error is not None and label_scale > 0 else None),
                "type_scaled_abs_error": (abs(type_error) / label_scale
                                          if type_error is not None and label_scale and label_scale > 0 else None),
                "covered": int(label_centre is not None),
                "type_covered": int(type_centre is not None),
                "beyond_two_scale": (int(abs(error) > 2 * label_scale)
                                     if error is not None and label_scale > 0 else None),
                "unseen_label": int(row["label"] not in centers["labels"][feature]),
            })
    return predictions


def leave_page_out(rows, features, min_pages=5, min_samples=10):
    pages = sorted({row["page_id"] for row in rows})
    folds, predictions = [], []
    for held in pages:
        train = [row for row in rows if row["page_id"] != held]
        test = [row for row in rows if row["page_id"] == held]
        centers = fit_centers(train, features, min_pages, min_samples)
        fold_predictions = predict_by_centres(test, features, centers, held)
        predictions.extend(fold_predictions)
        folds.append({
            "held_page": held, "train_pages": len(pages) - 1,
            "train_samples": len(train), "test_samples": len(test),
            "prediction_rows": len(fold_predictions),
            "covered_rows": sum(row["covered"] for row in fold_predictions),
            "unseen_label_rows": sum(row["unseen_label"] for row in fold_predictions),
            "centers_sha256": _dictionary_hash(centers),
        })
    return folds, predictions


def leave_label_out(rows, features):
    """Common-trend check using a type mean calculated without the target label.

    Circular variables use sin/cos means. Discrete variables are summarised by
    mode agreement instead and are deliberately not assigned Gaussian errors.
    """
    predictions = []
    for feature in features:
        kind = _feature_kind(feature)
        if kind == "discrete":
            continue
        by_type = defaultdict(list)
        for row in rows:
            if row.get(feature) is not None:
                by_type[row.get("character_type", "unknown")].append(row)
        for character_type, items in by_type.items():
            values = np.array([row[feature] for row in items], dtype=float)
            labels = np.array([row["label"] for row in items])
            if kind == "circular":
                factor = _phase_factor(feature)
                values *= factor
                sin_sum, cos_sum = np.sin(values).sum(), np.cos(values).sum()
            else:
                total, count = values.sum(), len(values)
            for label in sorted(set(labels)):
                selected = labels == label
                remaining = len(values) - int(selected.sum())
                if not remaining:
                    continue
                if kind == "circular":
                    mean_angle = np.arctan2(sin_sum - np.sin(values[selected]).sum(),
                                           cos_sum - np.cos(values[selected]).sum())
                    error = np.angle(np.exp(1j * (values[selected] - mean_angle))) / factor
                    mean_angle /= factor
                else:
                    mean = (total - values[selected].sum()) / remaining
                    error = values[selected] - mean
                for row, absolute in zip((items[index] for index in np.flatnonzero(selected)),
                                         np.abs(error)):
                    predictions.append({
                        "held_page": "leave_label_out", "held_label": label,
                        "sample_id": row["sample_id"], "page_id": row["page_id"],
                        "label": row["label"], "character_type": character_type,
                        "feature": feature, "actual": row[feature],
                        "type_center": float(mean_angle if kind == "circular" else mean),
                        "abs_error": float(absolute),
                        "type_abs_error": float(absolute), "label_center": None,
                        "label_scale": None, "type_scale": None,
                        "scaled_abs_error": None, "type_scaled_abs_error": None,
                        "covered": 0, "type_covered": 1,
                        "beyond_two_scale": None, "unseen_label": 1,
                    })
    return predictions


def circular_summary(values, factor=1.0):
    values = np.asarray([v for v in values if v is not None])
    if not len(values):
        return dict(n=0,circular_mean=None,resultant_length=None)
    z = np.mean(np.exp(1j*factor*values))
    return dict(n=len(values),circular_mean=float(np.angle(z)/factor),resultant_length=float(abs(z)))


def _circular_mean(values, factor=1.0):
    return circular_summary(values, factor)["circular_mean"]


def _circular_mad(values, center, factor=1.0):
    return float(np.median(np.abs(_delta(np.asarray(values), center, factor))))


def discrete_summary(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0, "mode": None, "mode_agreement": None}
    counts = Counter(values)
    winner = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))[0]
    return {"n": len(values), "mode": winner[0], "mode_agreement": winner[1] / len(values)}


def _quantiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"median": None, "q25": None, "q75": None, "mad": None,
                "mean": None, "variance": None}
    if len(values)==1:
        v = float(values[0])
        return dict(median=v,q25=v,q75=v,mad=0.,mean=v,variance=None)
    q25, median, q75 = np.quantile(values, [.25, .5, .75])
    return {"median": median, "q25": float(q25), "q75": float(q75),
            "mad": float(np.median(np.abs(values - median))),
            "mean": float(values.mean()),
            "variance": float(values.var(ddof=1)) if len(values) > 1 else None}


def summarize_labels(rows, features, min_pages=5, min_samples=10):
    centers = fit_centers(rows, features, min_pages, min_samples)
    totals = Counter((r["label"],r["page_id"]) for r in rows)
    output, summary = [], []
    for feature in features:
        kind = _feature_kind(feature)
        groups = _page_values(rows, feature)
        factor = _phase_factor(feature)
        all_centres = []
        for label in sorted(groups):
            page_rows = []
            for page, values in sorted(groups[label].items()):
                stats = (_quantiles(values) if kind == "continuous" else
                         circular_summary(values, factor) if kind == "circular" else discrete_summary(values))
                row = {"feature": feature, "label": label, "page_id": page,
                       "kind": kind, "n": len(values),
                       "missing_n": totals[label,page]-len(values)}
                row.update(stats)
                output.append(row)
                page_rows.append(row)
            centre = centers["labels"][feature].get(label)
            if centre is None:
                continue
            all_centres.append(centre["center"])
            page_medians = list(centre["page_medians"].values())
            sample_values = [x for group in groups[label].values() for x in group]
            page_means = [np.mean(values) for values in groups[label].values()]
            if kind == "circular":
                page_equal_mean = _circular_mean(page_medians, factor)
                page_equal_resultant = abs(np.mean(np.exp(1j * factor * np.asarray(page_medians))))
                page_equal_variance = None
                sample_weighted_mean = _circular_mean(sample_values, factor)
                page_weighted_sample_mean = page_equal_mean
                centre_mad = _circular_mad(page_medians, centre["center"], factor)
            elif kind == "continuous":
                page_equal_mean = float(np.mean(page_medians))
                page_equal_resultant = None
                page_equal_variance = (float(np.var(page_medians, ddof=1))
                                       if len(page_medians) > 1 else None)
                sample_weighted_mean = float(np.mean(sample_values))
                page_weighted_sample_mean = float(np.mean(page_means))
                centre_mad = float(np.median(np.abs(np.asarray(page_medians) - centre["center"])))
            else:
                page_equal_mean = page_equal_resultant = page_equal_variance = None
                sample_weighted_mean = page_weighted_sample_mean = centre_mad = None
            output.append({
                "feature": feature, "label": label, "page_id": "__label_summary__",
                "kind": kind, "n": len(sample_values), "missing_n": 0,
                **(circular_summary(sample_values, factor) if kind == "circular" else
                   _quantiles(sample_values) if kind == "continuous" else discrete_summary(sample_values)),
                "pages": centre["pages"], "center": centre["center"],
                "scale": centre["scale"], "scale_source": centre["scale_source"],
                "page_median": centre["center"], "page_mad": centre_mad,
                "page_equal_mean": page_equal_mean,
                "page_equal_resultant_length": page_equal_resultant,
                "page_equal_variance": page_equal_variance,
                "sample_weighted_mean": sample_weighted_mean,
                "page_weighted_sample_mean": page_weighted_sample_mean,
            })
        valid = [row[feature] for row in rows if row.get(feature) is not None]
        pages = {row["page_id"] for row in rows if row.get(feature) is not None}
        labels = {row["label"] for row in rows if row.get(feature) is not None}
        layer = ("high_coverage" if len(pages) >= 10 and len(valid) >= min_samples else
                 "primary" if len(pages) >= min_pages and len(valid) >= min_samples else
                 "exploratory")
        summary.append({
            "feature": feature, "kind": kind, "layer": layer, "samples": len(valid),
            "pages": len(pages), "labels": len(labels),
            "missing_n": sum(row.get(feature) is None for row in rows),
            "eligible_label_centers": len(all_centres),
            "centre_of_label_centres": (_circular_mean(all_centres, factor) if kind == "circular" else
                                        float(np.median(all_centres))) if all_centres else None,
            "mad_of_label_centres": (_circular_mad(all_centres, _circular_mean(all_centres, factor), factor)
                                     if kind == "circular" else
                                     float(np.median(np.abs(
                                         np.asarray(all_centres) - np.median(all_centres)))))
                                    if all_centres else None,
        })
    return output, summary, centers


def _dictionary_hash(value):
    return hashlib_json(value)


def hashlib_json(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def covariance_tables(rows, features):
    """Sample-weighted and page-equal covariance by character type."""
    continuous = [feature for feature in features if _feature_kind(feature) == "continuous"]
    sample_rows, page_rows = [], []
    for character_type in sorted({row.get("character_type", "unknown") for row in rows}):
        subset = [row for row in rows if row.get("character_type", "unknown") == character_type]
        usable = [feature for feature in continuous if any(row.get(feature) is not None for row in subset)]
        x = np.asarray([[r.get(k) for k in usable] for r in subset],float)
        if not usable:
            continue
        x -= np.nanmean(x,axis=0)
        page_ids = np.asarray([r["page_id"] for r in subset])
        def products(a):
            m = np.isfinite(a).astype(float)
            z = np.nan_to_num(a)
            return m.T@m, z.T@m, z.T@z
        n, sums, cross = products(x)
        pn, ps, pc = [np.zeros_like(n) for _ in range(3)]
        for page in sorted(set(page_ids)):
            count, total, _ = products(x[page_ids==page])
            mean = total/np.maximum(1,count)
            pn += count>0
            ps += mean
            pc += mean*mean.T
        for target, weighting, count, total, xy in (
                (sample_rows,"sample",n,sums,cross),(page_rows,"page_equal",pn,ps,pc)):
            cov = (xy-total*total.T/np.maximum(1,count))/np.maximum(1,count-1)
            for i,j in combinations_with_replacement(range(len(usable)),2):
                if count[i,j]>=2:
                    target.append(dict(character_type=character_type,feature_x=usable[i],
                                       feature_y=usable[j],weighting=weighting,
                                       n=int(count[i,j]),covariance=float(cov[i,j])))
    # The loops above construct both weightings for every pair; keep all rows.
    return sample_rows + page_rows


def distance_summary(rows, features, centers, seed=59, max_pairs=2000):
    """Compare page-median differences without treating pixels as independent."""
    rng = np.random.default_rng(seed)
    output = []
    for feature in features:
        groups = _page_values(rows, feature)
        kind = _feature_kind(feature)
        factor = _phase_factor(feature)
        centers_f = centers["labels"][feature]
        by_page = defaultdict(list)
        for label,item in centers_f.items():
            for page, value in item["page_medians"].items():
                by_page[page].append((label,value))
        def difference(a,b):
            return abs(_delta(a,b,factor)) if kind=="circular" else abs(a-b)
        for comparison in ("same_label_cross_page", "different_label_same_page"):
            pairs = []
            if comparison == "same_label_cross_page":
                for label,item in sorted(centers_f.items()):
                    pm = item["page_medians"]
                    for a,b in combinations_with_replacement(sorted(pm),2):
                        if a!=b:
                            pairs.append((difference(pm[a],pm[b]),label,a,b))
            else:
                for page, items in sorted(by_page.items()):
                    if len(items)<2:
                        continue
                    for i,j in rng.integers(len(items), size=(max_pairs//len(by_page),2)):
                        if i==j:
                            continue
                        a,x = items[i]
                        b,y = items[j]
                        pairs.append((difference(x,y),a+" / "+b,page,page))
            if not pairs:
                continue
            values = np.array([pair[0] for pair in pairs])
            # Deterministic subsampling only for the cross-label family; all
            if comparison == "same_label_cross_page":
                # Equal label weight, uniform pairs of distinct pages within label.
                grouped = defaultdict(list)
                for pair in pairs:
                    grouped[pair[1]].append(pair)
                quota = max(1, max_pairs//len(grouped))
                pairs = [g[i] for g in grouped.values() for i in rng.choice(
                    len(g), quota, replace=len(g)<quota)]
                values = np.asarray([pair[0] for pair in pairs])
            if len(values) > max_pairs:
                selected = np.sort(rng.choice(len(values), max_pairs, replace=False))
                values = values[selected]
                pairs = [pairs[index] for index in selected]
            scale_values = [centre["scale"] for centre in centers["labels"][feature].values()
                            if centre["scale"] > 0]
            typical_scale = float(np.median(scale_values)) if scale_values else None
            output.append({
                "feature": feature, "kind": kind, "comparison": comparison,
                "pairs": len(values), "median_abs": float(np.median(values)),
                "q25_abs": float(np.quantile(values, .25)),
                "q75_abs": float(np.quantile(values, .75)),
                "median_typical_label_scale": typical_scale,
                "median_abs_over_scale": (float(np.median(values) / typical_scale)
                                          if typical_scale else None),
                "pair_manifest": "seeded equal-label page pairs" if comparison == "same_label_cross_page"
                else "seeded page-balanced label pairs; seed 59",
                "counterexample_ids": json.dumps([
                    {"label": label, "page_a": first, "page_b": second,
                     "abs_difference": float(value)}
                    for value, label, first, second in
                    sorted(pairs, key=lambda pair: pair[0], reverse=True)[:3]]),
            })
    return output


def perturbation_summary(run, features):
    path = Path(run) / "exp01_qc/tables/sensitivity.csv"
    if not path.is_file():
        return [], [{"feature": feature, "method": "unavailable", "pairs": 0,
                     "median_abs_change": None, "reason": "EXP01 sensitivity table missing"}
                    for feature in features]
    rows = read_table(path)
    if not rows:
        return [], []
    method_key = "method" if "method" in rows[0] else "operation" if "operation" in rows[0] else None
    if method_key is None or "sample_id" not in rows[0]:
        raise ValueError("unrecognised sensitivity schema")
    rows = [r for r in rows if str(r.get("valid","true")).lower() in ("true","1")]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["sample_id"], row[method_key])].append(row)
    output, failures = [], []
    exact = {(row["sample_id"], row[method_key]): row for row in rows
             if row[method_key].lower() in ("exact", "155", "threshold_155", "baseline")}
    for feature in features:
        source_feature = SENSITIVITY_COUNTERPART.get(feature)
        if source_feature is None:
            continue
        for (sid, method), items in grouped.items():
            if method.lower() in ("exact", "155", "threshold_155", "baseline"):
                continue
            base = (exact.get((sid, "exact")) or exact.get((sid, "155")) or
                    exact.get((sid, "threshold_155")) or exact.get((sid, "baseline")))
            if base is None:
                continue
            for item in items:
                before = _number(base.get(source_feature))
                after = _number(item.get(source_feature))
                if before is None or after is None:
                    continue
                change = (abs(_delta(after,before,_phase_factor(feature)))
                          if _feature_kind(feature) == "circular" else abs(after - before))
                output.append({"sample_id": sid, "method": method, "feature": feature,
                               "source_feature": source_feature, "abs_change": change})
    summaries = []
    for feature in features:
        for method in sorted({row["method"] for row in output if row["feature"] == feature}):
            values = [row["abs_change"] for row in output
                      if row["feature"] == feature and row["method"] == method]
            summaries.append({"feature": feature, "method": method, "pairs": len(values),
                              "source_feature": SENSITIVITY_COUNTERPART.get(feature),
                              "median_abs_change": float(np.median(values)),
                              "q75_abs_change": float(np.quantile(values, .75)),
                              "change_rate": float(np.mean(np.asarray(values) > 0))})
    table(Path(run) / "exp12_fusion/tables/perturbation_pairs.csv", output,
          ["sample_id", "method", "feature", "source_feature", "abs_change"])
    paired = {row["feature"] for row in output}
    failures.extend({"feature": feature, "method": "unpaired", "pairs": 0,
                     "median_abs_change": None,
                     "reason": ("no same-mask EXP01 measurement; use the experiment's own scale diagnostics"
                                if feature not in SENSITIVITY_COUNTERPART else
                                "no exact/method rows recognised for this feature")}
                    for feature in features if feature not in paired)
    return summaries, failures


def _design(rows, label_index, page_index):
    n = len(rows)
    labels = [label_index[row["label"]] for row in rows]
    pages = [page_index[row["page_id"]] for row in rows]
    ones = sparse.csr_matrix(np.ones((n, 1)))
    label_matrix = sparse.csr_matrix((np.ones(n), (np.arange(n), labels)),
                                     shape=(n, len(label_index)))
    page_matrix = sparse.csr_matrix((np.ones(n), (np.arange(n), pages)),
                                    shape=(n, len(page_index)))
    return ones, label_matrix, page_matrix


def variance_component(rows, feature):
    """Nested fixed-effect SS and partial R2 with explicit rank diagnostics."""
    usable = [row for row in rows if row.get(feature) is not None]
    if len(usable) < 6:
        return None
    values = np.array([row[feature] for row in usable])
    if np.var(values) <= 0:
        return {"feature": feature, "n": len(values), "status": "zero_variance"}
    labels = sorted({row["label"] for row in usable})
    pages = sorted({row["page_id"] for row in usable})
    if len(labels) < 2 or len(pages) < 2:
        return {"feature": feature, "n": len(values), "status": "insufficient_levels"}
    label_index = {label: index for index, label in enumerate(labels)}
    page_index = {page: index for index, page in enumerate(pages)}
    ones, label_matrix, page_matrix = _design(usable, label_index, page_index)
    edge_rows = np.array([label_index[row["label"]] for row in usable])
    edge_cols = np.array([page_index[row["page_id"]] for row in usable])
    unique_pairs = np.unique(np.column_stack([edge_rows, edge_cols]), axis=0)
    graph = sparse.coo_matrix(
        (np.ones(len(unique_pairs)), (unique_pairs[:, 0], len(labels) + unique_pairs[:, 1])),
        shape=(len(labels) + len(pages), len(labels) + len(pages))).tocsr()
    components, _ = connected_components(graph, directed=False)
    rank_label = len(labels)
    rank_page = len(pages)
    rank_full = len(labels) + len(pages) - components
    df_label = rank_full - rank_page
    df_page = rank_full - rank_label
    df_residual = len(values) - rank_full
    if df_residual <= 0 or df_label <= 0 or df_page <= 0:
        return {"feature": feature, "n": len(values), "status": "not_identifiable",
                "labels": len(labels), "pages": len(pages), "components": int(components),
                "rank_full": rank_full, "df_label": int(df_label),
                "df_page": int(df_page), "df_residual": int(df_residual)}

    def fit(matrices):
        design = sparse.hstack(matrices, format="csr")
        solution = lsqr(design, values, atol=1e-10, btol=1e-10, iter_lim=2000)[0]
        residual = values - design @ solution
        return float(residual @ residual)

    rss_intercept = fit([ones])
    rss_label = fit([ones, label_matrix[:, 1:]])
    rss_page = fit([ones, page_matrix[:, 1:]])
    rss_full = fit([ones, label_matrix[:, 1:], page_matrix[:, 1:]])
    tolerance = max(1e-12, rss_intercept * 1e-10)
    if rss_full > rss_label + tolerance or rss_full > rss_page + tolerance:
        raise ValueError(f"nested RSS inconsistency {feature}")
    ss_label = max(0.0, rss_page - rss_full)
    ss_page = max(0.0, rss_label - rss_full)
    denominator = rss_full / df_residual
    f_label = (ss_label / df_label) / denominator if denominator > 0 else None
    f_page = (ss_page / df_page) / denominator if denominator > 0 else None
    return {
        "feature": feature, "kind": _feature_kind(feature), "n": len(values),
        "status": "ok", "labels": len(labels), "pages": len(pages),
        "components": int(components), "rank_full": int(rank_full),
        "df_label": int(df_label), "df_page": int(df_page),
        "df_residual": int(df_residual), "rss_intercept": rss_intercept,
        "rss_label_only": rss_label, "rss_page_only": rss_page, "rss_full": rss_full,
        "ss_label_partial": ss_label, "ss_page_partial": ss_page,
        "partial_r2_label": ss_label / rss_page if rss_page > 0 else None,
        "partial_r2_page": ss_page / rss_label if rss_label > 0 else None,
        "ss_fraction_label": ss_label / rss_intercept if rss_intercept > 0 else None,
        "ss_fraction_page": ss_page / rss_intercept if rss_intercept > 0 else None,
        "residual_variance": denominator,
        "f_label": f_label, "f_page": f_page,
        "p_label": float(f_distribution.sf(f_label, df_label, df_residual)) if f_label is not None else None,
        "p_page": float(f_distribution.sf(f_page, df_page, df_residual)) if f_page is not None else None,
        "estimand": "fixed-effect partial SS/R2; not an ICC",
    }


def benjamini_hochberg(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    result = np.full(len(pvalues), np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    if not len(valid):
        return result
    order = valid[np.argsort(pvalues[valid])]
    adjusted = pvalues[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[order] = np.minimum(adjusted, 1.0)
    return result


def variance_tables(rows, features, leave_pages=True):
    rows_out, diagnostics, leave_out, tests = [], [], [], []
    for feature in features:
        if _feature_kind(feature) != "continuous":
            diagnostics.append({"feature": feature, "status": "not_gaussian",
                                "reason": "circular or discrete variable excluded from F test"})
            continue
        result = variance_component(rows, feature)
        if result is None:
            continue
        rows_out.append(result)
        diagnostics.append(result)
        if result.get("status") == "ok":
            for family in ("label", "page"):
                tests.append({"feature": feature, "family": family,
                              "effect": result[f"partial_r2_{family}"],
                              "df_effect": result[f"df_{family}"],
                              "df_residual": result["df_residual"],
                              "f": result[f"f_{family}"], "p": result[f"p_{family}"]})
        if leave_pages and result.get("status") == "ok":
            for page in sorted({row["page_id"] for row in rows}):
                reduced = variance_component(
                    [row for row in rows if row["page_id"] != page], feature)
                leave_out.append({
                    "feature": feature, "held_page": page,
                    "status": reduced.get("status") if reduced else "unavailable",
                    "partial_r2_label": reduced.get("partial_r2_label") if reduced else None,
                    "partial_r2_page": reduced.get("partial_r2_page") if reduced else None,
                    "n": reduced.get("n") if reduced else 0,
                })
    for family in ("label", "page"):
        family_rows = [row for row in tests if row["family"] == family]
        adjusted = benjamini_hochberg([row["p"] for row in family_rows])
        for row, value in zip(family_rows, adjusted):
            row["p_fdr"] = float(value) if np.isfinite(value) else None
    return rows_out, diagnostics, leave_out, tests


def _bootstrap_features(features):
    preferred = [feature for feature in PREFERRED_BOOTSTRAP if feature in features]
    remaining = [feature for feature in features if feature not in preferred and
                 _feature_kind(feature) != "discrete"]
    # The formal interval family is fixed before looking at outcomes. Additional
    # features receive debug intervals only and are labelled accordingly.
    # Bound the debug family independently of outcomes so a wide feature table
    # cannot become an unreported large parameter search.
    # Medians for counts describe dispersion only. Keep these outside formal tests.
    diagnostic = [f for f in features if f in SENSITIVITY_COUNTERPART and
                  _feature_kind(f)=="discrete" and f not in preferred]
    return preferred, preferred + remaining[:max(0, 40 - len(preferred))] + diagnostic


def _bootstrap_intervals_serial(rows, features, seed=59, debug_runs=200,
                                formal_runs=1000, feature_index_offset=0):
    """Page-block bootstrap of label centres and same-label page dispersion.

    Eligibility and robust scales are recomputed in every draw. Formal 1000-run
    intervals are preassigned to named core features; all other continuous or
    circular features receive 200-run debug intervals and are marked as such.
    """
    pages = sorted({row["page_id"] for row in rows})
    page_indices = {page: np.flatnonzero([row["page_id"] == page for row in rows])
                    for page in pages}
    formal, selected = _bootstrap_features(features)
    intervals, estimates = [], {}
    for relative_index, feature in enumerate(selected):
        feature_index = feature_index_offset + relative_index
        kind = _feature_kind(feature)
        requested = formal_runs if feature in formal else debug_runs
        rng = np.random.default_rng(np.random.SeedSequence([seed, feature_index, 1207]))
        records = []
        multiplicities = []
        groups = _page_values(rows,feature)
        groups = [g for g in groups.values() if len(g)>=5]
        factor = _phase_factor(feature)
        angular = kind=="circular"
        counts = np.array([[len(g.get(p,())) for p in pages] for g in groups],int).reshape(-1,len(pages))
        cells = np.array([[(_circular_mean(g[p],factor) if angular else median(g[p]))
                          if p in g else np.nan for p in pages] for g in groups]).reshape(-1,len(pages))
        raw = np.array([np.nan if r.get(feature) is None else r[feature] for r in rows])
        for _ in range(requested):
            draw = rng.choice(len(pages),len(pages),replace=True)
            weights = np.bincount(draw,minlength=len(pages))
            multiplicities.append(weights)
            eligible = ((counts @ weights >= 10) &
                        ((counts[:,weights>0]>0).sum(axis=1)>=5))
            if eligible.sum()<2:
                records.append((np.nan,)*4)
                continue
            x = cells[eligible][:,draw]
            indices = np.concatenate([np.repeat(page_indices[p],w)
                                      for p,w in zip(pages,weights) if w])
            if angular:
                centers = np.angle(np.nanmean(np.exp(1j*factor*x),axis=1))/factor
                overall = _circular_mean(centers,factor)
                dispersion = _circular_mad(centers,overall,factor)
                residual = _delta(x,centers[:,None],factor)
                raw_center = np.angle(np.nanmean(np.exp(1j*factor*raw[indices])))/factor
            else:
                centers = np.nanmedian(x,axis=1)
                overall = np.median(centers)
                dispersion = np.median(np.abs(centers-overall))
                residual = x-centers[:,None]
                raw_center = np.nanmedian(raw[indices])
            records.append((overall, dispersion,
                            np.median(np.nanmedian(abs(residual),axis=1)),raw_center))
        estimates[feature] = {
            "records": np.asarray(records).reshape(-1, 4),
            "multiplicities": np.asarray(multiplicities, dtype=int).reshape(-1, len(pages)),
            "pages": pages, "requested": requested,
        }
        if not records:
            for metric in ("label_center", "mad_of_label_centres", "same_label_page_mad", "sample_median"):
                intervals.append({"feature": feature, "metric": metric,
                                  "requested_runs": requested, "valid_runs": 0,
                                  "point": None, "ci_low": None, "ci_high": None,
                                  "interval_tier": "formal" if feature in formal else "debug",
                                  "status": "no_valid_draw"})
            continue
        for metric_index, metric in enumerate(
                ("label_center", "mad_of_label_centres", "same_label_page_mad", "sample_median")):
            values = estimates[feature]["records"][:, metric_index]
            finite = values[np.isfinite(values)]
            if not len(finite):
                low = high = None
            else:
                low, high = np.quantile(finite, [.025, .975])
            intervals.append({
                "feature": feature, "metric": metric, "requested_runs": requested,
                "valid_runs": len(finite), "point": None,
                "ci_low": float(low) if low is not None else None,
                "ci_high": float(high) if high is not None else None,
                "interval_tier": "formal" if feature in formal else "debug",
                "status": "ok" if len(finite) else "no_finite_draw",
            })
    return intervals, estimates


def _bootstrap_parallel(arguments):
    """Compute one feature in a worker without changing its serial RNG stream."""
    rows, features, seed, debug_runs, formal_runs, feature_index = arguments
    return _bootstrap_intervals_serial(
        rows, features, seed=seed, debug_runs=debug_runs, formal_runs=formal_runs,
        feature_index_offset=feature_index)


def bootstrap_intervals(rows, features, seed=59, debug_runs=200, formal_runs=1000,
                        workers=1):
    """Run independent feature bootstraps optionally in separate processes.

    The feature list, original feature indices, page draws and output order are
    identical for every worker count.  This changes only execution concurrency,
    never the formal/debug sample counts or the per-feature random streams.
    """
    workers = int(workers)
    if workers <= 1:
        return _bootstrap_intervals_serial(rows, features, seed, debug_runs, formal_runs)
    if not features:
        return [], {}
    if workers > len(features):
        workers = len(features)
    formal, selected = _bootstrap_features(features)
    # A single-feature call preserves membership in the formal family.  Passing
    # the original list position preserves SeedSequence([seed, index, 1207]).
    arguments = [(rows, [feature], seed, debug_runs, formal_runs, index)
                 for index, feature in enumerate(selected)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as executor:
        parts = list(executor.map(_bootstrap_parallel, arguments))
    intervals = [row for part, _ in parts for row in part]
    estimates = {feature: value for _, part in parts for feature, value in part.items()}
    return intervals, estimates


def model_feature_groups(features):
    continuous = [feature for feature in features if _feature_kind(feature) == "continuous"]
    local = [feature for feature in continuous if any(hint in feature.lower() for hint in LOCAL_HINTS)]
    global_shape = [feature for feature in continuous if feature not in local]
    reduced = [feature for feature in continuous if not any(hint in feature.lower() for hint in SIZE_HINTS)]
    return {
        "global_shape": global_shape,
        "local": [feature for feature in local if not any(hint in feature.lower() for hint in SIZE_HINTS)] or local,
        "combined": continuous,
        "reduced": reduced,
    }


def _values_matrix(rows, features):
    return np.asarray([[row[feature] for feature in features] for row in rows], dtype=float)


def fit_pca(rows, features, standardization="label", clip=5.0, min_pages=5, min_samples=10):
    """Fit robust PCA using only the supplied rows and their label centres."""
    if not features:
        raise ValueError("empty feature group")
    if standardization == "label":
        centers = fit_centers(rows, features, min_pages, min_samples)
        eligible = [row for row in rows if _eligible_labels(centers, features, row["label"])]
    else:
        centers = fit_centers(rows, features, min_pages, min_samples)
        eligible = list(rows)
    kept = [row for row in eligible if all(row.get(feature) is not None for feature in features)]
    if len(kept) < max(3, len(features) + 1):
        raise ValueError(f"insufficient complete rows: {len(kept)} for {len(features)} features")
    raw = _values_matrix(kept, features)
    zero_scale = []
    if standardization == "label":
        for row_index, row in enumerate(kept):
            for column, feature in enumerate(features):
                centre = centers["labels"][feature][row["label"]]
                if centre["scale_zero"]:
                    raw[row_index, column] = 0.0
                    zero_scale.append((row["sample_id"], feature))
                else:
                    raw[row_index, column] = (raw[row_index, column] - centre["center"]) / centre["scale"]
    else:
        median = np.median(raw, axis=0)
        scale = 1.4826 * np.median(np.abs(raw - median), axis=0)
        for column in range(raw.shape[1]):
            if scale[column] == 0:
                q25, q75 = np.quantile(raw[:, column], [.25, .75])
                scale[column] = (q75 - q25) / 1.349
            if scale[column] == 0:
                raw[:, column] = 0.0
                zero_scale.extend((row["sample_id"], features[column]) for row in kept)
            else:
                raw[:, column] = (raw[:, column] - median[column]) / scale[column]
        centers["global"] = {"median": median, "scale": scale}
    clipped = np.clip(raw, -clip, clip)
    mean = clipped.mean(axis=0)
    u, singular, vt = np.linalg.svd(clipped - mean, full_matrices=False)
    eigenvalues = singular ** 2 / max(1, len(kept) - 1)
    if eigenvalues.sum() <= 0 or not np.isfinite(eigenvalues).all():
        raise ValueError("zero or non-finite PCA variance")
    scores = (clipped - mean) @ vt.T
    return {
        "features": features, "standardization": standardization,
        "centers": centers, "kept": kept, "raw_z": raw, "clipped_z": clipped,
        "zero_scale": zero_scale, "clip": clip, "mean": mean,
        "components": vt, "eigenvalues": eigenvalues,
        "ratio": eigenvalues / eigenvalues.sum(), "scores": scores,
        "train_pages": len({row["page_id"] for row in kept}),
        "dropped": len(rows) - len(kept),
    }


def transform_pca(model, rows):
    if model["standardization"] == "label":
        eligible = [row for row in rows if _eligible_labels(model["centers"], model["features"], row["label"])]
    else:
        eligible = list(rows)
    kept = [row for row in eligible if all(row.get(feature) is not None for feature in model["features"])]
    if not kept:
        return kept, np.empty((0, len(model["features"]))), np.empty((0, len(model["features"])))
    raw = _values_matrix(kept, model["features"])
    for row_index, row in enumerate(kept):
        for column, feature in enumerate(model["features"]):
            if model["standardization"] == "label":
                centre = model["centers"]["labels"][feature][row["label"]]
                if centre["scale_zero"]:
                    raw[row_index, column] = 0.0
                else:
                    raw[row_index, column] = (raw[row_index, column] - centre["center"]) / centre["scale"]
            else:
                scale = model["centers"]["global"]["scale"][column]
                raw[row_index, column] = (0 if scale == 0 else
                                          (raw[row_index, column] - model["centers"]["global"]["median"][column]) / scale)
    clipped = np.clip(raw, -model["clip"], model["clip"])
    scores = (clipped - model["mean"]) @ model["components"].T
    return kept, raw, scores


def fit_group_model(rows, group, features, standardization="label", clip=5.0):
    """Fit direct or variance-balanced two-block PCA."""
    if group in ("global_shape", "local"):
        selected = model_feature_groups(features)[group]
        model = fit_pca(rows, selected, standardization, clip)
        model.update(group=group, blocks=[], effective_components=model["components"].copy(),
                     held=None, held_scores=None)
        return model
    selected_groups = model_feature_groups(features)
    selected = selected_groups[group]
    # Obtain a common complete-case set before fitting either block.
    common = fit_pca(rows, selected, standardization, clip)
    common_rows = common["kept"]

    def fit_blocks(cases):
        fitted = []
        for block_name in ("global_shape", "local"):
            block_features = [
                feature for feature in selected_groups[block_name] if feature in selected]
            if not block_features:
                continue
            block = fit_pca(cases, block_features, standardization, clip)
            block["balance_scale"] = float(np.sqrt(block["eigenvalues"].sum()))
            fitted.append(block)
        return fitted

    # A block re-estimates label eligibility on the common complete cases.  The
    # intersection with the other blocks can remove pages that supported a label
    # in the initial all-row centre fit.  Re-fit until every block uses exactly
    # the same ordered sample IDs; otherwise raw_z, scores and clipping would be
    # silently misaligned even though each individual block is numerically valid.
    blocks = fit_blocks(common_rows)
    for _ in range(len(common_rows) + 1):
        expected_ids = [row["sample_id"] for row in common_rows]
        if all([row["sample_id"] for row in block["kept"]] == expected_ids
               for block in blocks):
            break
        common_ids = set(expected_ids)
        for block in blocks:
            common_ids.intersection_update(row["sample_id"] for row in block["kept"])
        common_rows = [row for row in common_rows if row["sample_id"] in common_ids]
        if not common_rows:
            raise ValueError("no common rows remain after block eligibility alignment")
        blocks = fit_blocks(common_rows)
    else:
        raise ValueError("block complete-case alignment did not converge")
    expected_ids = [row["sample_id"] for row in common_rows]
    if any([row["sample_id"] for row in block["kept"]] != expected_ids
           for block in blocks):
        raise ValueError("block sample IDs differ after complete-case alignment")
    if not blocks:
        raise ValueError("no nonempty PCA block")
    balanced = np.column_stack([
        block["scores"] / block["balance_scale"] for block in blocks if len(block["scores"])
    ])
    mean = balanced.mean(axis=0)
    _, singular, vt = np.linalg.svd(balanced - mean, full_matrices=0)
    eigenvalues = singular ** 2 / max(1, len(common_rows) - 1)
    scores = (balanced - mean) @ vt.T
    feature_list = [feature for block in blocks for feature in block["features"]]
    raw_z = np.column_stack([block["raw_z"] for block in blocks])
    clipped_z = np.column_stack([block["clipped_z"] for block in blocks])
    effective = np.zeros((len(vt), len(feature_list)))
    component_offset = 0
    feature_offset = 0
    for block in blocks:
        block_scores_count = block["components"].shape[0]
        loading = block["components"].T @ (
            vt[:, component_offset:component_offset + block_scores_count].T / block["balance_scale"])
        effective[:, feature_offset:feature_offset + len(block["features"])] = loading.T
        component_offset += block_scores_count
        feature_offset += len(block["features"])
    model = {
        "features": feature_list, "standardization": standardization,
        "centers": {"blocks": [block["centers"] for block in blocks]},
        "kept": common_rows, "blocks": blocks, "clip": clip,
        "raw_z": raw_z, "clipped_z": clipped_z,
        "zero_scale": [item for block in blocks for item in block["zero_scale"]],
        "dropped": len(rows) - len(common_rows), "train_pages": len({row["page_id"] for row in common_rows}),
        "components": vt, "effective_components": effective, "eigenvalues": eigenvalues,
        "ratio": eigenvalues / eigenvalues.sum(), "scores": scores, "mean": mean,
        "group": group, "held": None, "held_scores": None,
        "balance": [{"block": block["group"] if "group" in block else index,
                     "scale": block["balance_scale"],
                     "rule": "unit total score variance per block"}
                    for index, block in enumerate(blocks)],
    }
    return model


def transform_group_model(model, rows):
    if not model["blocks"]:
        kept, raw, scores = transform_pca(model, rows)
        model["held_raw_z"] = raw
        return kept, scores
    eligible = []
    for row in rows:
        eligible_labels = all(
            row["label"] in block["centers"]["labels"][feature]
            for block in model["blocks"] for feature in block["features"])
        if eligible_labels and all(row.get(feature) is not None for feature in model["features"]):
            eligible.append(row)
    if not eligible:
        return [], np.empty((0, model["components"].shape[0]))
    transformed, raw_matrices = [], []
    for block in model["blocks"]:
        kept, raw, scores = transform_pca(block, eligible)
        if [row["sample_id"] for row in kept] != [row["sample_id"] for row in eligible]:
            raise ValueError("block eligibility differs on common rows")
        transformed.append(scores / block["balance_scale"])
        raw_matrices.append(raw)
    balanced = np.column_stack(transformed)
    model["held_raw_z"] = np.column_stack(raw_matrices)
    return eligible, (balanced - model["mean"]) @ model["components"].T


def _model_summary(model):
    return {
        "features": model["features"], "standardization": model["standardization"],
        "group": model["group"], "clip": model["clip"], "train_samples": len(model["kept"]),
        "train_pages": sorted({row["page_id"] for row in model["kept"]}),
        "train_labels": len({row["label"] for row in model["kept"]}),
        "dropped_before_model": model["dropped"],
        "zero_scale_entries": len(model["zero_scale"]),
        "explained_ratio": model["ratio"].tolist(),
        "balance": model.get("balance", []),
        "coordinate_note": "scores are statistical residuals, not writing trajectories",
    }


def _save_pca_model(destination, model, reference=None):
    destination.mkdir(parents=True, exist_ok=False)
    if reference is not None and model["components"].shape == reference["components"].shape:
        dots = np.diag(model["components"] @ reference["components"].T)
        signs = np.where(dots < 0, -1.0, 1.0)
        model["components"] = model["components"] * signs[:, None]
        model["scores"] = model["scores"] * signs
        model["effective_components"] = model["effective_components"] * signs[:, None]
        if model.get("held_scores") is not None and len(model["held_scores"]):
            model["held_scores"] = model["held_scores"] * signs
        alignment = {"dots_before_sign_flip": dots.tolist(),
                     "abs_cosine": np.abs(dots).tolist()}
        count = min(2, len(model["components"]), len(reference["components"]))
        if count:
            angles = np.rad2deg(np.linalg.svd(
                model["components"][:count] @ reference["components"][:count].T,
                compute_uv=False))
            alignment["subspace_principal_angles_deg"] = angles.tolist()
    else:
        alignment = {"status": "reference unavailable or shape mismatch"}
    write_json(destination / "parameters.json", {**_model_summary(model), "alignment": alignment})
    covariance = model["clipped_z"].T @ model["clipped_z"] / max(1, len(model["kept"]) - 1) if not model["blocks"] else np.zeros((len(model["features"]), len(model["features"])))
    np.savez_compressed(
        destination / "covariance.npz", covariance=covariance,
        eigenvalues=model["eigenvalues"], mean=model["mean"],
        components=model["effective_components"],
        feature_names=np.asarray(model["features"], dtype=str),
        train_sample_ids=np.asarray([row["sample_id"] for row in model["kept"]], dtype=str))
    _write(destination / "loadings.csv", [
        {"feature": feature, "component": int(component + 1),
         "loading": float(model["effective_components"][component, index]),
         "abs_cosine_to_full": float(alignment.get("abs_cosine", [None] * len(model["components"]))[component])
         if "abs_cosine" in alignment else None}
        for component in range(len(model["components"]))
        for index, feature in enumerate(model["features"])])
    score_rows = []
    for split, rows, scores in (("train_fold", model["kept"], model["scores"]),
                                ("held_page", model["held"] or [], model["held_scores"])):
        if scores is None:
            continue
        for row, score in zip(rows, scores):
            score_rows.append({"sample_id": row["sample_id"], "page_id": row["page_id"],
                               "label": row["label"], "split": split,
                               **{f"pc{index+1}": float(value) for index, value in enumerate(score)}})
    _write(destination / "scores.csv", score_rows)
    page_rows = []
    for split in ("train_fold", "held_page"):
        subset = [row for row in score_rows if row["split"] == split]
        for page in sorted({row["page_id"] for row in subset}):
            values = [row for row in subset if row["page_id"] == page]
            page_rows.append({"page_id": page, "split": split, "samples": len(values),
                              **{key: float(np.mean([row[key] for row in values]))
                                 for key in values[0] if key.startswith("pc")}})
    _write(destination / "page_scores.csv", page_rows)
    _write(destination / "explained_variance.csv", [
        {"component": index + 1, "eigenvalue": float(value),
         "ratio": float(model["ratio"][index]),
         "cumulative_ratio": float(model["ratio"][:index+1].sum())}
        for index, value in enumerate(model["eigenvalues"])])
    clipping = []
    for split, rows, matrix in (("train_fold", model["kept"], model["raw_z"]),
                                ("held_page", model["held"], model.get("held_raw_z"))):
        if matrix is None:
            continue
        if matrix.shape != (len(rows), len(model["features"])):
            raise ValueError(
                f"PCA clipping matrix shape {matrix.shape} does not match "
                f"{len(rows)} rows and {len(model['features'])} features")
        for row_index, row in enumerate(rows):
            for column, feature in enumerate(model["features"]):
                if abs(matrix[row_index, column]) > model["clip"]:
                    clipping.append({"fold": destination.name, "group": model["group"],
                                     "sample_id": row["sample_id"], "feature": feature,
                                     "raw_z": float(matrix[row_index, column]),
                                     "clipped_z": float(np.clip(matrix[row_index, column],
                                                                -model["clip"], model["clip"]))})
    return clipping


def _aggregate_numeric(rows, drop=()):
    """Aggregate repeated ring/branch rows to sample medians and 90th percentiles.

    A source column already named ``*_median`` denotes a within-branch median;
    its sample summary keeps that name instead of creating ``*_median_median``.
    No value is imputed and q90 is left missing when there is only one row.
    """
    by_sample = defaultdict(list)
    for row in rows:
        by_sample[row["sample_id"]].append(row)
    output = []
    for sid, items in by_sample.items():
        first = items[0]
        merged = {"sample_id": sid, "page_id": first.get("page_id"),
                  "character_label": first.get("character_label", first.get("label")),
                  "character_type": first.get("character_type"), "split": first.get("split", "train")}
        keys = sorted({key for row in items for key in row})
        for key in keys:
            if (key in SOURCE_METADATA or key in drop or key in ("feature", "value") or
                    key.endswith("_id") or key.endswith("_path") or
                    key in ("ring", "depth", "parent", "kind", "sigma", "N", "n")):
                continue
            values = [_number(row.get(key)) for row in items]
            values = [value for value in values if value is not None]
            if not values:
                continue
            base = key if key.endswith("_median") else key + "_median"
            merged[base] = float(np.median(values))
            if len(items) > 1:
                merged[key + "_q90"] = float(np.quantile(values, .9))
        output.append(merged)
    return output


def _validate_source_rows(rows, whitelist, relative):
    """Reject foreign IDs and metadata before any source value is analysed."""
    for row in rows:
        sid = row.get("sample_id")
        if sid not in whitelist:
            raise ValueError(f"{relative}: sample ID outside the training whitelist: {sid}")
        target = whitelist[sid]
        if row.get("page_id", target["page_id"]) != target["page_id"]:
            raise ValueError(f"{relative}: page mismatch for {sid}")
        if row.get("split", "train") != "train" or target["page_id"] in HOLDOUT:
            raise ValueError(f"{relative}: holdout leakage for {sid}")
        label = row.get("label", row.get("character_label", target["label"]))
        if label != target["label"]:
            raise ValueError(f"{relative}: label mismatch for {sid}")
        if row.get("character_type", target["character_type"]) != target["character_type"]:
            raise ValueError(f"{relative}: character type mismatch for {sid}")


def _assign_feature(target, name, value, relative, sources, duplicates):
    if name in target:
        previous = target[name]
        if not np.isclose(previous, value, rtol=1e-12, atol=1e-12):
            raise ValueError(f"conflicting definitions for feature {name}: {previous} != {value}")
        duplicates.append({"feature": name, "kept_source": sources[name],
                           "identical_source": relative})
        return
    target[name] = float(value)
    sources[name] = relative


def _merge_rows(rows, prefix, relative, whitelist, merged, sources, duplicates,
                drop=(), rename=None, unique=False):
    _validate_source_rows(rows, whitelist, relative)
    rename = rename or {}
    seen = set()
    for row in rows:
        sid = row["sample_id"]
        if unique:
            if sid in seen:
                raise ValueError(f"{relative}: duplicate sample-level row for {sid}")
            seen.add(sid)
        target = merged.setdefault(sid, {})
        for key, raw_value in row.items():
            if key in SOURCE_METADATA or key in drop:
                continue
            value = _number(raw_value)
            if value is None:
                continue
            output_key = rename.get(key, key)
            if output_key in drop:
                continue
            name = prefix + output_key
            _assign_feature(target, name, value, relative, sources, duplicates)


def _filtered(rows, **selection):
    return [row for row in rows if all(row.get(key) == value for key, value in selection.items())]


def _merge_fourier_errors(raw, run, whitelist, merged, sources, duplicates):
    """Pivot N=512 outer-ring errors by order; never mix rings, kinds or N."""
    relative = "exp03_fourier/tables/reconstruction_errors.csv"
    _validate_source_rows(raw, whitelist, relative)
    orders = read(run / "config.json").get("fourier", {}).get(
        "orders", [1, 2, 4, 8, 16, 32, 64, 128])
    selected = [row for row in raw if row.get("n") == "512" and row.get("kind") == "outer"]
    groups = defaultdict(list)
    for row in selected:
        groups[row["sample_id"], int(row["order"])].append(row)
    for (sid, order), items in groups.items():
        if order not in orders:
            continue
        for source_key, name in (
                ("relative_rmse", f"fourier_relative_rmse_n512_k{order}"),
                ("pixel_rmse", f"fourier_pixel_rmse_n512_k{order}")):
            values = [_number(row.get(source_key)) for row in items]
            values = [value for value in values if value is not None]
            if not values:
                continue
            _assign_feature(merged.setdefault(sid, {}), name, np.median(values),
                            relative, sources, duplicates)
            if len(values) > 1:
                _assign_feature(merged[sid], name + "_q90", np.quantile(values, .9),
                                relative, sources, duplicates)


def _array_path(run, value, sid, relative):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{relative}: unsafe array path for {sid}: {value}")
    target = run / path
    if not target.is_file():
        raise FileNotFoundError(f"{relative}: array missing for {sid}: {value}")
    return target


def _validate_array_interfaces(run, whitelist_rows):
    """Check documented array paths and IDs without opening any source image."""
    run = Path(run)
    ids = [row["sample_id"] for row in whitelist_rows]
    id_set = set(ids)
    checks = []

    def checked(experiment, count):
        checks.append({"experiment": experiment, "status": "passed",
                       "index_rows": count, "missing_arrays": 0})

    for experiment, relative in (
            ("exp03_fourier", "exp03_fourier/tables/array_index.csv"),
            ("exp05_topology", "exp05_topology/tables/topology.csv"),
            ("exp06_curvature", "exp06_curvature/tables/array_index.csv")):
        rows = read_table(run / relative)
        seen = set()
        for row in rows:
            sid = row["sample_id"]
            if sid not in id_set or sid in seen:
                raise ValueError(f"{relative}: foreign or duplicate sample ID {sid}")
            seen.add(sid)
            _array_path(run, row["array_path"], sid, relative)
            if experiment == "exp06_curvature":
                branch_ids = json.loads(row["branch_ids"])
                if not isinstance(branch_ids, list) or len(branch_ids) != len(set(branch_ids)):
                    raise ValueError(f"{relative}: invalid branch index for {sid}")
        checked(experiment, len(rows))

    for sid in {row["sample_id"] for row in read_table(
            run / "exp06_curvature/tables/array_index.csv")}:
        _array_path(run, f"exp07_orientation/arrays/{sid}.npz", sid,
                    "exp07_orientation/tables/sample_orientation.csv")
    orientation_rows = read_table(run / "exp07_orientation/tables/sample_orientation.csv")
    if any(row["sample_id"] not in id_set for row in orientation_rows):
        raise ValueError("EXP07 sample orientation contains foreign IDs")
    checked("exp07_orientation", len(orientation_rows))

    width_rows = read_table(run / "exp09_width/tables/width.csv")
    for sid in {row["sample_id"] for row in width_rows}:
        _array_path(run, f"exp09_width/arrays/{sid}.npz", sid,
                    "exp09_width/tables/width.csv")
    checked("exp09_width", len({row["sample_id"] for row in width_rows}))

    for name in ("aligned.npz", "dtw_paths.npz", "control_covariance.npz"):
        path = run / "exp10_curves/arrays" / name
        if not path.is_file():
            raise FileNotFoundError(f"EXP10 array missing: {path}")
    with np.load(run / "exp10_curves/arrays/aligned.npz") as data:
        aligned_ids = np.asarray(data["sample_ids"]).astype(str).tolist()
        branch_ids = np.asarray(data["branch_ids"]).astype(int).tolist()
    if len(aligned_ids) != len(branch_ids) or not set(aligned_ids).issubset(id_set):
        raise ValueError("EXP10 aligned array IDs are invalid")
    if len(set(zip(aligned_ids, branch_ids))) != len(aligned_ids):
        raise ValueError("EXP10 aligned array has duplicate sample/branch keys")
    checked("exp10_curves", len(aligned_ids))

    sample_arrays = {}
    for name in ("projections", "density"):
        path = run / "exp11_layout/arrays" / f"{name}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"EXP11 array missing: {path}")
        with np.load(path) as data:
            sample_arrays[name] = np.asarray(data["sample_ids"]).astype(str).tolist()
    if any(values != ids for values in sample_arrays.values()):
        raise ValueError("EXP11 NPZ sample order does not close against the training whitelist")
    checked("exp11_layout", len(ids))
    table(run / "exp12_fusion/tables/array_checks.csv", checks)
    return checks


def prepare_sample_features(run):
    """Merge the actual EXP01–11 output schemas, or verify an existing merge."""
    run = Path(run)
    destination = run / "exp12_fusion/tables/sample_features.csv"
    source_record = run / "exp12_fusion/sample_feature_sources.json"
    for number, folder in EXPERIMENT_FOLDERS.items():
        marker = run / folder / "done.json"
        if not marker.is_file() or read(marker).get("status") != "passed":
            raise ValueError(f"required experiment EXP{number:02d} has no passed completion marker")
    whitelist_rows = read_table(run / "inputs/train_ids.csv")
    whitelist = {row["sample_id"]: row for row in whitelist_rows}
    if len(whitelist) != len(whitelist_rows):
        raise ValueError("duplicate training whitelist IDs")
    if destination.is_file():
        if not source_record.is_file():
            raise ValueError("existing merged table has no source/hash record")
        record = read(source_record)
        if digest(destination) != record.get("sample_features_sha256"):
            raise ValueError("existing merged feature table hash mismatch")
        for source in record.get("sources", []):
            if digest(run / source["path"]) != source["sha256"]:
                raise ValueError(f"upstream source changed: {source['path']}")
        return read_table(destination)

    config = read(run / "config.json")
    primary_sigma = config.get("curvature", {}).get("legacy_sigma", 1.5)
    merged, sources, duplicates, provenance = {}, {}, [], []
    specs = [
        dict(path="baseline/features.csv", mode="rows", prefix="legacy_",
             drop={"ring", "usable"}),
        dict(path="exp02_geometry/tables/geometry.csv", mode="rows", prefix="",
             drop={"vertical_weight"}),
        dict(path="exp03_fourier/tables/reconstruction_errors.csv", mode="fourier",
             prefix="fourier_"),
        dict(path="exp04_spectrum/tables/sample_spectra.csv", mode="rows", prefix="spectrum_",
             filters={"method": "largest_outer"},
             drop={"ring_count", "energy_total", "low_1_4", "mid_5_12", "high_above_12"}),
        dict(path="exp05_topology/tables/topology.csv", mode="rows", prefix="topology_",
             drop={"contour_tree_source", "contour_tree_matches", "array_path", "pruned",
                   "prune_factor", "euler_consistent"}),
        dict(path="exp06_curvature/tables/branch_metrics.csv", mode="aggregate",
             prefix="curvature_", filters={"status": "ok", "sigma": str(primary_sigma)},
             drop={"deadband", "min_peak_separation", "tangent_norm_max_error",
                   "normal_perpendicular_max_error"}),
        dict(path="exp07_orientation/tables/sample_orientation.csv", mode="rows",
             prefix="orientation_", rename={"coverage": "valid_length_px"}),
        dict(path="exp08_bending/tables/branch_energy.csv", mode="aggregate",
             prefix="bending_"),
        dict(path="exp09_width/tables/width.csv", mode="aggregate", prefix="stroke_",
             filters={"junction_end_radius": "0.5"},
             drop={"raw_length", "junction_end_radius", "width_sample_count"}),
        dict(path="exp11_layout/tables/layout.csv", mode="rows", prefix="",
             drop={"width", "height", "topology_euler_checked", "projection_sum_error",
                   "grid_sum_error"}),
    ]
    for spec in specs:
        relative = spec["path"]
        path = run / relative
        if not path.is_file():
            raise FileNotFoundError(f"required input table missing: {relative}")
        raw = read_table(path)
        _validate_source_rows(raw, whitelist, relative)
        selected = _filtered(raw, **spec["filters"]) if "filters" in spec else raw
        entry = {"path": relative, "sha256": digest(path), "rows": len(raw),
                 "selected_rows": len(selected), "filters": spec.get("filters", {}),
                 "aggregation": ("per outer ring at N=512; median/q90 across outer rings"
                                 if spec["mode"] == "fourier" else
                                 "median/q90 across selected branches; no imputation"
                                 if spec["mode"] == "aggregate" else "one row per sample")}
        before = set(sources)
        if selected:
            if spec["mode"] == "fourier":
                _merge_fourier_errors(selected, run, whitelist, merged, sources, duplicates)
            else:
                rows = (_aggregate_numeric(selected, spec.get("drop", ()))
                        if spec["mode"] == "aggregate" else selected)
                # Aggregation has already removed its source-only columns. Prefixes
                # are applied here so every output name has one provenance path.
                _merge_rows(rows, spec["prefix"], relative, whitelist, merged, sources,
                            duplicates, drop=() if spec["mode"] == "aggregate" else spec.get("drop", ()),
                            rename=spec.get("rename"), unique=spec["mode"] == "rows")
        entry["features"] = sorted(set(sources) - before)
        provenance.append(entry)

    # EXP01 supplies eligibility and failure flags, not duplicate shape features.
    qc_path = run / "exp01_qc/tables/samples.csv"
    qc_rows = read_table(qc_path)
    _validate_source_rows(qc_rows, whitelist, "exp01_qc/tables/samples.csv")
    qc_by_id = {row["sample_id"]: row for row in qc_rows}
    quality_rows = []
    for meta in whitelist_rows:
        original = qc_by_id.get(meta["sample_id"], {})
        quality_rows.append({
            "sample_id": meta["sample_id"], "page_id": meta["page_id"],
            "label": meta["label"], "character_type": meta["character_type"],
            "split": meta["split"],
            **{key: original.get(key, "") for key in QUALITY_FIELDS}})
    table(run / "exp12_fusion/tables/quality_flags.csv", quality_rows)
    provenance.append({"path": "exp01_qc/tables/samples.csv", "sha256": digest(qc_path),
                       "rows": len(qc_rows), "selected_rows": len(qc_rows),
                       "features": list(QUALITY_FIELDS),
                       "aggregation": "quality flags retained separately; no imputation"})
    array_checks = _validate_array_interfaces(run, whitelist_rows)
    feature_names = sorted(sources)
    output = []
    for meta in whitelist_rows:
        values = merged.get(meta["sample_id"], {})
        output.append({"sample_id": meta["sample_id"], "page_id": meta["page_id"],
                       "label": meta["label"], "character_type": meta["character_type"],
                       "split": meta["split"],
                       **{name: values.get(name) for name in feature_names}})
    table(destination, output)
    write_json(source_record, {
        "sources": provenance, "feature_sources": sources,
        "aggregation": "explicit primary scales; branch/ring median and q90; no missing imputation",
        "baseline_note": "legacy baseline columns are prefixed legacy_; ring index and usable flag excluded",
        "fourier_note": "only N=512 outer rings; holes and other sampling densities remain in EXP03",
        "spectrum_note": "largest_outer method only; other methods remain in EXP04; band energies omitted with RMSE",
        "orientation_note": "per-sample arc-length aggregation, not branch medians",
        "width_note": "junction/end radius 0.5; EXP09 width.csv is the actual runner output",
        "duplicate_identical_features": duplicates,
        "array_checks": array_checks, "sample_count": len(output),
        "sample_features_sha256": digest(destination)})
    return output


def _pca_bootstrap_group(arguments):
    """Run one group's fixed page draws and return only reproducible summaries."""
    rows, features, group, draws, pages, reference_components, clip = arguments
    output, multiplicities = [], {}
    for draw_index, multiplicity in enumerate(draws):
        sample = []
        for page in pages:
            sample.extend([row for row in rows if row["page_id"] == page] * multiplicity[page])
        try:
            model = fit_group_model(sample, group, features, "label", clip)
        except (ValueError, np.linalg.LinAlgError):
            output.append({"group": group, "draw": draw_index, "valid": 0})
            continue
        dots = np.diag(model["components"][:2] @ reference_components[:2].T)
        angles = np.rad2deg(np.linalg.svd(
            model["components"][:2] @ reference_components[:2].T, compute_uv=False))
        output.append({
            "group": group, "draw": draw_index, "valid": 1,
            "pc1_abs_cos": float(abs(dots[0])),
            "pc2_abs_cos": float(abs(dots[1])) if len(dots) > 1 else None,
            "subspace_max_angle_deg": float(angles.max())})
        multiplicities[f"{group}_{draw_index}"] = [multiplicity[page] for page in pages]
    return group, output, multiplicities


def pca_bootstrap(rows, features, pages, full, seed, runs, clip, workers=1):
    """Repeat page-block PCA with identical RNG order for every worker count."""
    workers = int(workers)
    rng = np.random.default_rng(seed)
    jobs = []
    # Consume the original group/draw RNG sequence in the parent.  Worker count
    # therefore cannot change page draws, order, reference signs or valid flags.
    for group, reference in full.items():
        draws = []
        for _ in range(runs):
            draw = rng.choice(pages, len(pages), replace=True)
            draws.append({page: int((draw == page).sum()) for page in pages})
        jobs.append((rows, features, group, draws, pages,
                     reference["components"], clip))
    if workers <= 1:
        parts = [_pca_bootstrap_group(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            parts = list(executor.map(_pca_bootstrap_group, jobs))
    bootstrap_rows, multiplicities = [], {}
    for _, records, weights in parts:
        bootstrap_rows.extend(records)
        multiplicities.update(weights)
    return bootstrap_rows, multiplicities


def run_pca_models(rows, features, destination, config):
    pages = sorted({row["page_id"] for row in rows})
    groups = model_feature_groups(features)
    models_root = destination / "models"
    full, ablation, missing, failures, clipping = {}, [], [], [], []
    seed = config.get("seed", 59)
    statistics = config.get("statistics", {})
    clip = float(statistics.get("clip", 5.0))
    for group in ("global_shape", "local", "combined", "reduced"):
        try:
            model = fit_group_model(rows, group, features, "label", clip)
            full[group] = model
            clipping.extend(_save_pca_model(models_root / group / "full_train", model))
            missing.append({"group": group, "fold": "full_train",
                            "reason": "ineligible labels or missing complete cases",
                            "samples": model["dropped"], "held_dropped": 0})
            ablation.append({"group": group, "fold": "full_train", "standardization": "label",
                             "samples": len(model["kept"]), "features": len(model["features"]),
                             "pc1": float(model["ratio"][0]),
                             "pc2": float(model["ratio"][1]) if len(model["ratio"]) > 1 else None,
                             "clipped_entries": sum(int((np.abs(model["raw_z"]) > clip).ravel()).sum()
                                                    if not model["blocks"] else
                                                    (np.abs(block["raw_z"]) > clip).sum() for block in model["blocks"]),
                             "zero_scale_entries": len(model["zero_scale"])})
        except (ValueError, np.linalg.LinAlgError) as error:
            failures.append({"sample_id": f"__{group}__", "stage": "full_train",
                             "reason": str(error), "affects_downstream": group})
            missing.append({"group": group, "fold": "full_train", "reason": str(error), "samples": 0})
    for group, model in full.items():
        try:
            global_model = fit_group_model(rows, group, features, "global", clip)
            clipping.extend(_save_pca_model(models_root / group / "full_train_global", global_model))
            ablation.append({"group": group, "fold": "full_train", "standardization": "global",
                             "samples": len(global_model["kept"]), "features": len(global_model["features"]),
                             "pc1": float(global_model["ratio"][0]),
                             "pc2": float(global_model["ratio"][1]) if len(global_model["ratio"]) > 1 else None,
                             "clipped_entries": sum(int((np.abs(global_model["raw_z"]) > clip).sum())
                                                    if not global_model["blocks"] else
                                                    (np.abs(block["raw_z"]) > clip).sum() for block in global_model["blocks"]),
                             "zero_scale_entries": len(global_model["zero_scale"])})
        except (ValueError, np.linalg.LinAlgError) as error:
            failures.append({"sample_id": f"__{group}_global__", "stage": "global_standardization",
                             "reason": str(error), "affects_downstream": "ablation only"})
    for held in pages:
        train = [row for row in rows if row["page_id"] != held]
        test = [row for row in rows if row["page_id"] == held]
        for group in ("global_shape", "local", "combined", "reduced"):
            try:
                model = fit_group_model(train, group, features, "label", clip)
                kept, scores = transform_group_model(model, test)
                model["held"], model["held_scores"] = kept, scores
                clipping.extend(_save_pca_model(models_root / group / held, model, full.get(group)))
                ablation.append({"group": group, "fold": held, "standardization": "label",
                                 "samples": len(model["kept"]), "held_samples": len(kept),
                                 "features": len(model["features"]), "pc1": float(model["ratio"][0]),
                                 "pc2": float(model["ratio"][1]) if len(model["ratio"]) > 1 else None,
                                 "zero_scale_entries": len(model["zero_scale"])})
                missing.append({"group": group, "fold": held,
                                "reason": "ineligible labels or missing complete cases",
                                "samples": model["dropped"], "held_dropped": len(test) - len(kept)})
            except (ValueError, np.linalg.LinAlgError) as error:
                failures.append({"sample_id": f"__{group}_{held}__", "stage": held,
                                 "reason": str(error), "affects_downstream": group})
    # Page-block PCA stability. Every draw repeats eligibility, centres, scales,
    # clipping and the block-balanced PCA.
    bootstrap_rows, multiplicities = pca_bootstrap(
        rows, features, pages, full, seed,
        int(statistics.get("pca_bootstrap_runs", 200)), clip,
        workers=int(os.environ.get("HANDWRITING_PCA_BOOTSTRAP_WORKERS", "1")))
    if multiplicities:
        np.savez_compressed(destination / "arrays/pca_bootstrap.npz",
                            page_names=np.asarray(pages, dtype=str), **multiplicities)
    _write(destination / "tables/pca_bootstrap.csv", bootstrap_rows,
           ["group", "draw", "valid", "pc1_abs_cos", "pc2_abs_cos", "subspace_max_angle_deg"])
    _write(destination / "tables/ablation.csv", ablation)
    _write(destination / "tables/clipping.csv", clipping,
           ["fold", "group", "sample_id", "feature", "raw_z", "clipped_z"])
    _write(destination / "tables/model_missingness.csv", missing)
    _write(destination / "tables/failed.csv", failures,
           ["sample_id", "stage", "reason", "affects_downstream"])
    # Exploratory page clustering on full-training scores; no state labels.
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    clusters, composition, page_variance = [], [], []
    for group, model in full.items():
        score_rows = model["scores"]
        page_scores = []
        for page in pages:
            selected = [index for index, row in enumerate(model["kept"]) if row["page_id"] == page]
            if selected:
                page_scores.append((page, score_rows[selected].mean(axis=0), selected))
        matrix = np.asarray([item[1] for item in page_scores])
        for pc in range(min(5, matrix.shape[1])):
            values = matrix[:, pc]
            within = sum(float(((score_rows[item[2], pc] - values[index]) ** 2).sum())
                         for index, item in enumerate(page_scores))
            total = float(((score_rows[:, pc] - score_rows[:, pc].mean()) ** 2).sum())
            page_variance.append({"group": group, "component": pc + 1,
                                  "page_explained_fraction": 1 - within / total if total > 0 else 0.0})
        for count in (2, 3, 4):
            if len(matrix) <= count:
                continue
            labels = KMeans(n_clusters=count, n_init=20, random_state=seed).fit_predict(matrix)
            silhouette = float(silhouette_score(matrix, labels))
            for index, (page, _, _) in enumerate(page_scores):
                clusters.append({"group": group, "page_id": page, "k": count,
                                 "cluster": int(labels[index]), "silhouette": silhouette})
                selected = [row for row in model["kept"] if row["page_id"] == page]
                for label, number in Counter(row["label"] for row in selected).items():
                    composition.append({"group": group, "k": count, "cluster": int(labels[index]),
                                        "page_id": page, "label": label, "samples": number})
    _write(destination / "tables/page_clusters.csv", clusters)
    _write(destination / "tables/page_cluster_composition.csv", composition)
    _write(destination / "tables/page_explained_variance.csv", page_variance)
    return full, ablation, failures, bootstrap_rows


def _rank(values, ascending=True):
    values = np.asarray(values, dtype=float)
    result = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid):
        from scipy.stats import rankdata
        result[valid] = rankdata(values[valid] if ascending else -values[valid], method="min")
    return result


def build_feature_evidence(summary, distances, variance, predictions, leave_label,
                           perturbation, intervals):
    distance_map = {(row["feature"], row["comparison"]): row for row in distances}
    variance_map = {row["feature"]: row for row in variance}
    perturb_map = defaultdict(list)
    for row in perturbation:
        if row.get("median_abs_change") is not None:
            perturb_map[row["feature"]].append(row)
    interval_map = {(row["feature"], row["metric"]): row for row in intervals}
    prediction_map = defaultdict(list)
    prediction_all = defaultdict(list)
    for row in predictions:
        prediction_all[row["feature"]].append(row)
        if row["covered"] and row["scaled_abs_error"] is not None:
            prediction_map[row["feature"]].append(row)
    leave_map = defaultdict(list)
    for row in leave_label:
        leave_map[row["feature"]].append(row)
    evidence = []
    for summary_row in summary:
        feature = summary_row["feature"]
        same = distance_map.get((feature, "same_label_cross_page"), {})
        different = distance_map.get((feature, "different_label_same_page"), {})
        var = variance_map.get(feature, {})
        changes = perturb_map[feature]
        typical_scale = same.get("median_typical_label_scale")
        perturb_scaled = ([row["median_abs_change"] / typical_scale
                           for row in changes if typical_scale] or [np.nan])
        pred = prediction_map[feature]
        counterexamples = sorted(pred, key=lambda row: row["scaled_abs_error"], reverse=True)[:3]
        left = leave_map[feature]
        left_values = [row["abs_error"] for row in left]
        left_scaled = ([row["abs_error"] / typical_scale for row in left]
                       if typical_scale else [])
        interval = interval_map.get((feature, "mad_of_label_centres"), {})
        evidence.append({
            **summary_row,
            "unit": ("degree" if feature=="vertical_slant_deg" else "pixel" if any(hint in feature.lower() for hint in ("_px", "perimeter", "width", "height"))
                     else "radian" if summary_row["kind"] == "circular" else
                     "count" if summary_row["kind"] == "discrete" else "dimensionless_or_source_unit"),
            "same_label_cross_page_median_abs": same.get("median_abs"),
            "same_label_cross_page_median_scaled": same.get("median_abs_over_scale"),
            "different_label_same_page_median_abs": different.get("median_abs"),
            "different_label_same_page_median_scaled": different.get("median_abs_over_scale"),
            "same_sample_perturbation_methods": ";".join(row["method"] for row in changes),
            "same_sample_perturbation_median_scaled": float(np.median(perturb_scaled)),
            "leave_label_abs_error_median": float(np.median(left_values)) if left_values else None,
            "leave_label_scaled_error_median": float(np.median(left_scaled)) if left_scaled else None,
            "label_prediction_coverage": (sum(row["covered"] for row in prediction_all[feature]) /
                                           len(prediction_all[feature])) if prediction_all[feature] else 0.0,
            "label_prediction_median_scaled_error": (float(np.median(
                [row["scaled_abs_error"] for row in pred])) if pred else None),
            "type_prediction_median_scaled_error": (float(np.median(
                [row["type_scaled_abs_error"] for row in pred
                 if row["type_scaled_abs_error"] is not None])) if any(
                     row["type_scaled_abs_error"] is not None for row in pred) else None),
            "label_partial_r2": var.get("partial_r2_label"),
            "page_partial_r2": var.get("partial_r2_page"),
            "variance_status": var.get("status", "not_fitted"),
            "mad_of_label_centres_ci_low": interval.get("ci_low"),
            "mad_of_label_centres_ci_high": interval.get("ci_high"),
            "bootstrap_valid_runs": interval.get("valid_runs", 0),
            "bootstrap_tier": interval.get("interval_tier", "not_run"),
            "parameter_sensitivity": ("EXP01 perturbation and EXP03/06 scale diagnostics; "
                                      "values are measurement sensitivity, not personal traits"),
            "counterexample_ids": json.dumps([
                {"sample_id": row["sample_id"], "page_id": row["page_id"],
                 "scaled_abs_error": row["scaled_abs_error"]}
                for row in counterexamples], ensure_ascii=False),
        })
    reliability = [row["same_sample_perturbation_median_scaled"] for row in evidence]
    repeatability = [row["same_label_cross_page_median_scaled"] for row in evidence]
    cross_category = [row["leave_label_scaled_error_median"] for row in evidence]
    reliability_rank = _rank(reliability)
    repeatability_rank = _rank(repeatability)
    category_rank = _rank(cross_category)
    for index, row in enumerate(evidence):
        row["measurement_reliability_rank"] = reliability_rank[index]
        row["same_label_repeatability_rank"] = repeatability_rank[index]
        row["cross_category_consistency_rank"] = category_rank[index]
        row["rank_note"] = "separate ranks; lower scaled error/change is better; no total score"
    return evidence


def _figure_provenance(destination, name, rows, **parameters):
    return {"source": ("models/combined/full_train/loadings.csv" if name=="loadings.csv"
                       else "tables/"+name),
            "members": "tables/sample_features.csv", "displayed_features": sorted(
                {r["feature"] for r in rows if "feature" in r}), "rows": len(rows),
            "selection": "all eligible rows unless a stated top-k display filter is used",
            "parameters": parameters, "holdout_features": 0}


def make_figures(destination, summary, evidence, ablation, bootstrap, full):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ordered = sorted(summary, key=lambda row: (row["layer"] != "high_coverage",
                                               row["layer"] != "primary", row["samples"]),
                     reverse=True)
    display = sorted(summary, key=lambda v:v["missing_n"], reverse=True)[:30]
    fig, axis = plt.subplots(figsize=(10, max(6, len(display) * .28)))
    positions = np.arange(len(display))
    axis.barh(positions - .2, [row["samples"] for row in display], height=.4, label="samples")
    axis.barh(positions + .2, [row["missing_n"] for row in display], height=.4, label="missing")
    axis.set_yticks(positions, [row["feature"] for row in display], fontsize=8)
    axis.invert_yaxis()
    axis.set(xlabel="count", title="Training-page feature coverage (30 highest missing counts)")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/coverage.png",
                _figure_provenance(destination, "feature_evidence.csv", display,
                                   display_filter="30 highest missing counts"))
    candidates = [row for row in evidence if row["kind"]=="continuous" and row["label_prediction_median_scaled_error"] is not None]
    candidates = sorted(candidates, key=lambda row: row["label_prediction_median_scaled_error"])[:20]
    fig, axis = plt.subplots(figsize=(10, max(6, len(candidates) * .3)))
    positions = np.arange(len(candidates))
    axis.barh(positions - .2, [row["label_prediction_median_scaled_error"] for row in candidates],
              height=.4, label="same-label centre")
    axis.barh(positions + .2, [row["type_prediction_median_scaled_error"] if row["type_prediction_median_scaled_error"] is not None else np.nan
                               for row in candidates], height=.4, label="character-type baseline")
    axis.set_yticks(positions, [row["feature"] for row in candidates], fontsize=8)
    axis.invert_yaxis()
    axis.set(xlabel="median absolute error / label scale", title="Leave-one-training-page-out prediction")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/prediction_errors.png",
                _figure_provenance(destination, "predictions.csv", candidates,
                                   display_filter="20 lowest same-label scaled errors; all folds retained"))
    intervals = [row for row in evidence if row["mad_of_label_centres_ci_low"] is not None]
    intervals = sorted(intervals, key=lambda row: row["bootstrap_tier"] != "formal")[:20]
    fig, axis = plt.subplots(figsize=(12, max(6, len(intervals) * .3)))
    for index, row in enumerate(intervals):
        low, high = row["mad_of_label_centres_ci_low"], row["mad_of_label_centres_ci_high"]
        axis.plot([low, high], [index, index], color="#2878b5")
        axis.scatter([row["mad_of_label_centres"]], [index], color="#d62728", s=20)
    axis.set_yticks(range(len(intervals)), [row["bootstrap_tier"]+" "+row["feature"] for row in intervals], fontsize=8)
    axis.invert_yaxis()
    axis.set_xscale("symlog", linthresh=.001)
    axis.set(xlabel="MAD of eligible label centres (source units, symlog)", title="Page-block bootstrap 95% intervals")
    fig.tight_layout()
    save_figure(fig, destination / "figures/intervals.png",
                _figure_provenance(destination, "bootstrap_intervals.csv", intervals,
                                   display_filter="formal first, up to 20 intervals; points are full-sample estimates"))
    fig, axis = plt.subplots(figsize=(11, 5))
    for group in sorted({row["group"] for row in ablation if row["fold"] != "full_train"}):
        rows = [row for row in ablation if row["group"] == group and row["fold"] != "full_train"]
        axis.plot([row["fold"] for row in rows], [row["pc1"] for row in rows], marker="o", label=group)
    axis.tick_params(axis="x", rotation=70, labelsize=7)
    axis.set(ylabel="PC1 explained ratio", title="Feature-group ablation across left-page-out folds")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/ablation.png",
                _figure_provenance(destination, "ablation.csv", ablation))
    model = full.get("combined") or next(iter(full.values()))
    if model is not None:
        loadings = []
        for pc in range(min(2, len(model["effective_components"]))):
            for index, feature in enumerate(model["features"]):
                loadings.append({"feature": feature, "pc": pc + 1,
                                 "abs_loading": abs(model["effective_components"][pc, index]),
                                 "loading": model["effective_components"][pc, index]})
        selected = []
        for pc in (1, 2):
            selected.extend(sorted((row for row in loadings if row["pc"] == pc),
                                   key=lambda row: row["abs_loading"], reverse=True)[:12])
        fig, axis = plt.subplots(figsize=(11, 7))
        for pc, color in ((1, "#2878b5"), (2, "#f2b134")):
            rows = [row for row in selected if row["pc"] == pc]
            axis.barh([f"PC{pc} "+row["feature"] for row in rows], [row["loading"] for row in rows],
                      label=f"PC{pc}", color=color, alpha=.75)
        axis.set_xlabel("effective loading after block variance balancing")
        axis.set_title(f"{model['group']} full-training PCA loadings (up to 12 per PC)")
        axis.legend()
        fig.tight_layout()
        save_figure(fig, destination / "figures/loadings.png",
                    _figure_provenance(destination, "loadings.csv", selected,
                                       display_filter="up to 12 largest absolute effective loadings per component"))
    else:
        _write(destination / "figures/loadings.csv", [])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for pc_index, axis in enumerate(axes):
        data, labels = [], []
        for group in sorted({row["group"] for row in bootstrap}):
            values = [row[f"pc{pc_index+1}_abs_cos"] for row in bootstrap
                      if row["group"] == group and row.get(f"pc{pc_index+1}_abs_cos") is not None]
            if values:
                data.append(values)
                labels.append(group)
        if data:
            axis.boxplot(data, tick_labels=labels)
        axis.set(ylabel=f"|cos| PC{pc_index+1}", title=f"Page-bootstrap PC{pc_index+1} stability")
        axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    save_figure(fig, destination / "figures/stability.png",
                _figure_provenance(destination, "pca_bootstrap.csv", bootstrap,
                                   note="fold sign alignment and bootstrap multiplicity are saved separately"))


def _other_errors(predictions, omitted):
    grouped = defaultdict(list)
    for row in predictions:
        if row["character_type"] != omitted:
            grouped[row["feature"]].append(row["abs_error"])
    return grouped


def run(run):
    """Execute EXP12 and write the complete training-page evidence pack."""
    run = Path(run)
    destination = prepare_experiment(run, "exp12_fusion")
    config = read(run / "config.json")
    raw = prepare_sample_features(run)
    rows, features = normalise_rows(raw)
    whitelist = read_table(run / "inputs/train_ids.csv")
    validate_training_rows(rows, whitelist)
    if not features:
        raise ValueError("no numeric features found")
    statistics = config.get("statistics", {})
    min_pages = int(statistics.get("min_pages_primary", 5))
    min_samples = int(statistics.get("min_samples_primary", 10))
    label_page, summary, centers = summarize_labels(rows, features, min_pages, min_samples)
    _write(destination / "tables/label_page.csv", label_page)
    _write(destination / "tables/eligibility.csv", summary)
    relaxed = fit_centers(rows, features, 3, 6)
    _write(destination / "tables/relaxed_coverage.csv", [
        dict(feature=f, primary=len(centers["labels"][f]),
             min3pages6samples=len(relaxed["labels"][f])) for f in features])
    del relaxed
    folds, predictions = leave_page_out(rows, features, min_pages, min_samples)
    _write(destination / "tables/folds.csv", folds)
    _write(destination / "tables/predictions.csv", predictions)
    leave_label = leave_label_out(rows, features)
    _write(destination / "tables/leave_label_out.csv", leave_label)
    _write(destination / "tables/leave_type_out.csv", [
        dict(excluded_type=t,feature=f,other_type_median_abs_error=median(errors),n=len(errors))
        for t in sorted({r["character_type"] for r in rows})
        for f,errors in _other_errors(leave_label,t).items()])
    distances = distance_summary(rows, features, centers, seed=config.get("seed", 59))
    _write(destination / "tables/distances.csv", distances)
    perturbation, perturbation_failures = perturbation_summary(run, features)
    _write(destination / "tables/perturbation_summary.csv", perturbation)
    variance, diagnostics, leave_page, tests = variance_tables(
        rows, [feature for feature in features if summary[features.index(feature)]["layer"] != "exploratory"],
        leave_pages=True)
    _write(destination / "tables/variance_components.csv", variance)
    _write(destination / "tables/fit_diagnostics.csv", diagnostics)
    _write(destination / "tables/leave_page_out.csv", leave_page)
    _write(destination / "tables/fdr.csv", tests,
           ["feature", "family", "effect", "df_effect", "df_residual", "f", "p", "p_fdr"])
    intervals, bootstrap = bootstrap_intervals(
        rows, features, seed=config.get("seed", 59),
        debug_runs=int(statistics.get("bootstrap_debug", 200)),
        formal_runs=int(statistics.get("bootstrap_formal", 1000)),
        workers=int(os.environ.get("HANDWRITING_BOOTSTRAP_WORKERS", "1")))
    _write(destination / "tables/bootstrap_intervals.csv", intervals)
    np.savez_compressed(
        destination / "arrays/bootstrap.npz",
        feature_names=np.asarray(list(bootstrap), dtype=str),
        **{f"feature_{index}_{name}": value["records"] if name == "records" else value["multiplicities"]
           for index, (feature, value) in enumerate(bootstrap.items())
           for name in ("records", "multiplicities")})
    from .fusion_pca import run_pca_models as fit_models
    pca_source = Path(__file__).with_name("fusion_pca.py")
    (destination / "fusion_pca.py").write_bytes(pca_source.read_bytes())
    full, ablation, model_failures, pca_bootstrap = fit_models(
        rows, features, destination, config)
    if not full:
        raise ValueError("no full-training PCA group could be fitted; evidence pack is incomplete")
    covariances = covariance_tables(rows, features)
    _write(destination / "tables/covariance_sample_weighted.csv",
           [row for row in covariances if row["weighting"] == "sample"])
    _write(destination / "tables/covariance_page_equal.csv",
           [row for row in covariances if row["weighting"] == "page_equal"])
    evidence = build_feature_evidence(summary, distances, variance, predictions,
                                      leave_label, perturbation, intervals)
    _write(destination / "tables/feature_evidence.csv", evidence)
    missing_rows = [{"group": "feature", "feature": row["feature"], "reason": "missing upstream value",
                     "samples": row["missing_n"]}
                    for row in summary if row["missing_n"]]
    missing_rows.extend(read_table(destination / "tables/model_missingness.csv"))
    _write(destination / "tables/perturbation_failures.csv", perturbation_failures)
    missing_rows.extend({"group": "perturbation", "feature": row["feature"],
                         "reason": row["reason"], "samples": 0}
                        for row in perturbation_failures)
    _write(destination / "tables/missingness.csv", missing_rows)
    failures = model_failures
    _write(destination / "tables/failed.csv", failures,
           ["sample_id", "stage", "reason", "affects_downstream"])
    exceptions = []
    for feature, labels in centers["labels"].items():
        for label, centre in labels.items():
            if centre["scale_zero"]:
                exceptions.append({"sample_id": f"__{label}__", "kind": "zero_scale",
                                   "description": f"{feature}: robust scale is zero",
                                   "action": "residual z=0 in PCA; raw predictions retained"})
    _write(destination / "tables/exceptions.csv", exceptions,
           ["sample_id", "kind", "description", "action"])
    make_figures(destination, summary, evidence, ablation, pca_bootstrap, full)
    # Independent fixed-fold recomputation checks that the saved centre hash is
    # reproducible and that the held page was absent from normalisation.
    first_page = folds[0]["held_page"]
    repeat = fit_centers([row for row in rows if row["page_id"] != first_page],
                         features, min_pages, min_samples)
    if _dictionary_hash(repeat) != folds[0]["centers_sha256"]:
        raise ValueError("fixed-fold centre recomputation mismatch")
    prediction_pages = {row["held_page"] for row in predictions}
    if prediction_pages != {row["page_id"] for row in rows}:
        raise ValueError("prediction folds do not cover every training page")
    stable_candidates = [row for row in evidence if (
        row["layer"] in ("primary", "high_coverage") and
        _finite(row["same_sample_perturbation_median_scaled"]) and
        _finite(row["same_label_cross_page_median_scaled"]) and
        row["same_sample_perturbation_median_scaled"] <= 1 and
        row["same_label_cross_page_median_scaled"] <= 1)]
    stable_candidates.sort(key=lambda row: (row["measurement_reliability_rank"],
                                            row["same_label_repeatability_rank"]))
    top_lines = []
    for row in stable_candidates[:12]:
        top_lines.append(
            f"- `{row['feature']}`：扰动 {row['same_sample_perturbation_median_scaled']:.3g}，"
            f"同字跨页 {row['same_label_cross_page_median_scaled']:.3g}，"
            f"页 {row['pages']}，标签 {row['labels']}，有效样本 {row['samples']}。")
    report = f"""# EXP12 稳定性与特征融合（训练页探索版）

## 数据范围与检查

仅使用 17 个训练页、{len(rows)} 个确认样本，特征 {len(features)} 项。输入 ID 与白名单逐项闭合，
未读取留出页特征。17 折留一训练页预测已全部生成，首折中心参数独立复算一致。
主层门槛为至少 {min_pages} 页且 {min_samples} 个样本，高覆盖层为至少 10 页。

## 实际结果

- 跨页同字比较、同页异字比较和同样本扰动分别保存，未合并成“辨识力”。
- 固定效应只报告嵌套模型 partial R² 和 SS，不冒称 ICC。轴向角按半周比较。离散量另报众数一致率，距离用页中位数。仅纳入 EXP01 valid 的配对，阈值和形态学扰动逐法另列。
- 页块 bootstrap 的正式与调试区间逐项标记；PCA 重采样重复拟合资格、中心、尺度、截尾和分块平衡。
- 完整模型组为 {sorted(full)}。逐折模型、有效 N、载荷、截尾、页得分和协方差均已保存。
- 以下列出覆盖、扰动与同字跨页距离通过预设筛选的字段。同义列合并解读，离散量中位差为零仍可能有大量失配。阈值只是预先设定的筛选工具，不是个人独有性证明：

{chr(10).join(top_lines) if top_lines else "- 当前没有同时满足覆盖与稳定性筛选的特征，保留“证据不足”。"}

## 反例与解释边界

每项特征的最大预测误差样本见 `tables/feature_evidence.csv` 的 `counterexample_ids`。
缺失和零尺度见 `tables/missingness.csv`、`tables/exceptions.csv`，未用 0 替代原始缺失。
PCA 的零尺度残差按旧版口径置零，并单独记录；这不表示测量值为零。
页面差异可能混入章节、笔具、扫描和抽样效应，不能解释为心理或生理状态。
留出页、跨课程对照和生成模型均未执行。EXP13 与独立验证不在本报告范围。

## 复现与文件

`python -m src.profile_experiments exp12 <run>`。
核心证据为 `tables/feature_evidence.csv`，模型总表为 `tables/ablation.csv`，
图表来源见各 PNG 同名 JSON。运行目录与断点由 `done.json` 和 `progress.json` 管理。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {
        "status": "passed", "train_samples": len(rows), "features": len(features),
        "train_pages": len({row["page_id"] for row in rows}),
        "holdout_features_analyzed": 0, "prediction_rows": len(predictions),
        "prediction_pages": len(prediction_pages), "fixed_fold_recompute": "passed",
        "full_model_groups": sorted(full), "model_failures": len(model_failures),
        "pca_source_sha256": digest(destination / "fusion_pca.py"),
        "bootstrap_features": len(bootstrap), "evidence_rows": len(evidence),
        "stable_candidates_by_preset_filter": len(stable_candidates),
        "sample_features_sha256": digest(destination / "tables/sample_features.csv"),
        "evidence_sha256": digest(destination / "tables/feature_evidence.csv"),
    }
    inputs = [run / "exp12_fusion/tables/sample_features.csv",
              run / "inputs/train_ids.csv", run / "config.json"]
    for number in range(1, 12):
        for path in (run / f"exp{number:02d}").glob("done.json") if (run / f"exp{number:02d}").exists() else []:
            inputs.append(path)
        for path in run.glob(f"exp{number:02d}_*/done.json"):
            if path not in inputs:
                inputs.append(path)
    finish_experiment(run, destination, checks, inputs)


def _finite(value):
    return value is not None and np.isfinite(value)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    arguments = parser.parse_args()
    run(arguments.run)
