"""EXP14: training-page mathematical profile and a locked, unexecuted validation plan.

The module never opens a source page. It consumes completed training-page tables,
preserves missing values and failed cases, and makes no claim about population
uniqueness, writing order, pressure, or generation readiness.
"""
from collections import Counter, defaultdict
from datetime import datetime
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .profile_common import (
    HOLDOUT, digest, finish_experiment, git_state, prepare_experiment, read,
    read_table, save_figure, table, write_json,
)
from .profile_repeatability import (
    _feature_kind, _phase_factor, fit_centers, normalise_rows,
    validate_training_rows,
)
from . import fusion_pca
from .fusion_pca import model_feature_groups


TITLE = "Personal Handwriting Mathematical Profile v1.0（训练页探索版）"
GROUPS = ("global_shape", "local", "combined", "reduced")
META_FIELDS = ("sample_id", "page_id", "label", "character_type", "split")


def _number(value):
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", "None", "nan", "NaN", "NA"):
        return None
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _clean_text(value):
    return "" if value is None else str(value)


def _is_stable(row):
    if row.get("layer") not in ("primary", "high_coverage"):
        return False
    perturb = _number(row.get("same_sample_perturbation_median_scaled"))
    repeat = _number(row.get("same_label_cross_page_median_scaled"))
    return (perturb is not None and repeat is not None and
            perturb <= 1 and repeat <= 1)


def stable_candidates(evidence):
    rows = [dict(row) for row in evidence if _is_stable(row)]
    rows.sort(key=lambda row: (
        _number(row.get("measurement_reliability_rank")) or float("inf"),
        _number(row.get("same_label_repeatability_rank")) or float("inf"),
        row["feature"]))
    return rows


def feature_definition(feature):
    """Return a source-linked mathematical description without inventing geometry."""
    name = feature
    source = "EXP12 sample_features"
    for prefix, experiment in (
            ("topology_", "EXP05"), ("legacy_", "baseline"), ("qc_", "EXP01"), ("curvature_", "EXP06"),
            ("orientation_", "EXP07"), ("bending_", "EXP08"),
            ("branch_width_", "EXP09"), ("width_", "EXP09"), ("fourier_", "EXP03/04")):
        if name.startswith(prefix):
            source = experiment
            name = name[len(prefix):]
            break
    exact = {
        "aspect": ("宽高比 W/H，W、H 为紧外接框宽高；无量纲。", "整体几何"),
        "occupancy": ("占墨率 A/(WH)，A 为前景像素数；无量纲。", "整体几何"),
        "hull_fill": ("凸包填充率 A/A_convex；栅格面积与凸包采用同一坐标口径。", "整体几何"),
        "complexity": ("轮廓复杂度 P²/(4πA)，P 为规定口径的周长；无量纲。", "整体几何"),
        "axis_reliability": ("主轴可靠度 (λ₁−λ₂)/(λ₁+λ₂)，λ 为二阶中心矩特征值。", "整体几何"),
        "rmse4": ("保留 |n|≤4 的 Fourier 重构相对 RMSE；按环均方根半径归一化。", "整体轮廓"),
        "rmse32": ("保留 |n|≤32 的 Fourier 重构相对 RMSE；按环均方根半径归一化。", "整体轮廓"),
        "median_abs_k": ("可用骨架分支上 |κ| 的弧长加权中位数，κ=(x′y″−y′x″)/v³；单位为原图像素的倒数。", "局部曲率"),
        "bending_energy": ("B=L∫κ²ds，在连续有效弧段积分；无量纲。", "局部弯曲"),
        "orientation_m2": ("M₂=ΣΔs·exp(2iθ)/ΣΔs 的模，θ 为无向切线角；无量纲。", "局部方向"),
        "center_cell_emptiness": ("1−中心格墨迹面积/A，表示落在九宫格中心以外的墨迹比例。", "内部结构"),
        "hole_area_fraction": ("内部孔洞总面积/A，A 为前景像素数。此比值可大于 1。", "内部结构"),
        "area": ("A=ΣI，为前景像素数，单位 px²。", "整体几何"),
        "width_px": ("全骨架到最近背景像素中心的距离乘二，取中位数，单位 px。", "局部宽度"),
        "foreground_components": ("前景八邻域连通分量数。", "拓扑"),
        "components": ("前景连通分量数。", "拓扑"),
        "holes": ("内部孔洞总数。", "拓扑"),
        "euler": ("前景连通分量数减内部孔洞数。", "拓扑"),
        "branches": ("原始骨架图分支数。", "拓扑"),
        "endpoints": ("骨架像素图中度为 1 的顶点数。", "拓扑"),
        "junction_pixels": ("骨架像素图中度大于 2 的顶点数。", "拓扑"),
        "isolated": ("骨架像素图中度为 0 的顶点数。", "拓扑"),
    }
    if name in exact:
        text, family = exact[name]
        return {"definition": text, "family": family, "source": source,
                "base_feature": name, "definition_status": "explicit"}
    rules = (
        (r"(^|_)area(_|$)", "A=ΣI 的前景面积或由其派生的面积比；以像素计数为基础。", "整体几何"),
        (r"(^|_)(width|height)(_|$)", "紧外接框或局部宽度的像素尺度量；保留原始像素单位。", "整体几何"),
        (r"(^|_)perimeter(_|$)", "规定轮廓口径下的弧长和；单位为原图像素。", "整体轮廓"),
        (r"(^|_)centroid(_|$)", "以像素坐标中心化并按框尺寸归一化的重心坐标。", "整体几何"),
        (r"(^|_)hu[1-7]", "由归一化中心矩构成的 Hu 不变量；原值、符号对数或零标志按列名区分。", "整体几何"),
        (r"(low_1_4|mid_5_12|high_above_12|spectral_entropy|order_at_)",
         "由配对 Fourier 能量 eₙ=(|cₙ|²+|c₋ₙ|²)/Σₖ≠₀|cₖ|² 计算的频谱量。", "整体轮廓"),
        (r"(hole|euler|component|endpoint|junction|branch_count|cycle_rank)",
         "由前景 8 邻域、背景 4 邻域及轮廓树得到的离散拓扑计数或环流指标。", "拓扑"),
        (r"(curv|kappa|bend|arc_chord|frenet|sign_changes)",
         "在平滑、弧长重采样且有效的无歧义骨架分支上计算的曲率或连续弧段量。", "局部曲率"),
        (r"(angle|axis_rad|direction_rad|theta|phase|slant)",
         "切向量或主轴角，模 π 统计，度数列按 180° 周期处理。", "方向"),
        (r"(width|stroke)",
         "以精确掩膜距离变换或其沿弧长汇总得到的宽度近似，w≈2D；单位为原图像素。", "局部宽度"),
        (r"(grid_|projection_|center_|left_|right_|top_|bottom_)",
         "由归一化行列投影或九宫格质量分配得到的空间分布量；九格质量之和为 1。", "内部结构"),
    )
    for pattern, text, family in rules:
        if re.search(pattern, name):
            return {"definition": text, "family": family, "source": source,
                    "base_feature": name, "definition_status": "pattern_linked"}
    return {
        "definition": (
            f"x 为上游列 `{feature}` 的样本级测量值。本画像的统计估计量定义为 "
            "z=(x−c_label)/s_label；该列的几何名称未在已知规则中唯一解析，"
            "因此不额外作物理解释，定义来源保留供复核。"),
        "family": "其他上游量", "source": source, "base_feature": name,
        "definition_status": "generic_statistical_only",
    }


def _load_predictions_for_features(path, features):
    selected = set(features)
    grouped = defaultdict(list)
    if not selected or not Path(path).is_file():
        return grouped
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("feature") in selected:
                grouped[row["feature"]].append(row)
    return grouped


def _representative_errors(rows, required_metric=None):
    scaled_rows = [row for row in rows if row.get("covered") == "1" and
                   _number(row.get("scaled_abs_error")) is not None]
    metric = required_metric or ("scaled_abs_error" if scaled_rows else "abs_error")
    usable = [row for row in rows if row.get("covered") == "1" and
              _number(row.get(metric)) is not None]
    usable.sort(key=lambda row: (
        _number(row.get(metric)), row["sample_id"]))
    if not usable:
        return [], []
    examples = []
    for probability in (.25, .5, .75):
        index = int(round((len(usable) - 1) * probability))
        row = usable[index]
        scaled = _number(row.get("scaled_abs_error"))
        examples.append({
            "sample_id": row["sample_id"], "page_id": row["page_id"],
            "label": row["label"], "held_page": row["held_page"],
            "error_metric": metric,
            "scaled_abs_error": scaled,
            "abs_error": _number(row.get("abs_error")),
            "actual": _number(row.get("actual")),
            "label_center": _number(row.get("label_center")),
            "label_scale": _number(row.get("label_scale")),
            "selection": f"nearest {probability:.2f} quantile of covered fold {metric}",
        })
    fold_medians = []
    for page in sorted({row["held_page"] for row in usable}):
        values = [_number(row.get(metric)) for row in usable
                  if row["held_page"] == page]
        if values:
            fold_medians.append({
                "held_page": page, "samples": len(values),
                "error_metric": metric,
                "median_error": float(np.median(values)),
            })
    return examples, fold_medians


def _source_examples_and_counterexamples(rows, feature):
    """Fallback for candidates without a covered fold prediction.

These rows are explicitly source-value examples/counterexamples, not held-page
errors. They prevent an empty evidence section from being presented as success.
"""
    valid = [row for row in rows if row.get(feature) is not None]
    if not valid:
        return [], []
    ordered = sorted(valid, key=lambda row: (
        row[feature], row["page_id"], row["sample_id"]))
    examples = []
    for probability in (.25, .5, .75):
        row = ordered[int(round((len(ordered) - 1) * probability))]
        examples.append({
            "sample_id": row["sample_id"], "page_id": row["page_id"],
            "label": row["label"], "value": row[feature],
            "selection": f"source-value quantile {probability:.2f}; no fold-error implication",
        })
    counterexamples = []
    for label in sorted({row["label"] for row in valid}):
        subset = [row for row in valid if row["label"] == label]
        centre = float(np.median([row[feature] for row in subset]))
        for row in sorted(subset, key=lambda row: (
                -abs(row[feature] - centre), row["sample_id"]))[:1]:
            counterexamples.append({
                "sample_id": row["sample_id"], "page_id": row["page_id"],
                "label": label, "value": row[feature],
                "full_train_label_median": centre,
                "absolute_deviation": abs(row[feature] - centre),
                "selection": "largest full-training deviation from label median; not fold error",
            })
    return examples, sorted(counterexamples, key=lambda row: (
        -row["absolute_deviation"], row["sample_id"]))[:3]


def _counterexamples(row):
    value = row.get("counterexample_ids", "[]")
    if isinstance(value, list):
        return value
    try:
        result = json.loads(value or "[]")
        return result if isinstance(result, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def _global_parameters(rows, features):
    """Replicate EXP12's complete-case global robust standardisation."""
    kept = [row for row in rows if all(row.get(feature) is not None for feature in features)]
    if len(kept) < max(3, len(features) + 1):
        raise ValueError(f"insufficient complete rows: {len(kept)} for {len(features)} features")
    raw = np.asarray([[row[feature] for feature in features] for row in kept], dtype=float)
    median = np.median(raw, axis=0)
    scale = 1.4826 * np.median(np.abs(raw - median), axis=0)
    for column in range(raw.shape[1]):
        if scale[column] == 0:
            q25, q75 = np.quantile(raw[:, column], [.25, .75])
            scale[column] = (q75 - q25) / 1.349
    return kept, raw, median, scale


def build_normalization(destination, rows, features, pages, config):
    """Write sparse centre tables and full/fold masks without imputing missing values."""
    statistics = config.get("statistics", {})
    min_pages = int(statistics.get("min_pages_primary", 5))
    min_samples = int(statistics.get("min_samples_primary", 10))
    clip = float(statistics.get("clip", 5.0))
    centre_rows, global_rows = [], []
    full_centres = fold_centres = None
    fold_ineligible = np.zeros((len(pages), len(rows), len(features)), dtype=bool)
    fold_zero_scale = np.zeros_like(fold_ineligible, dtype=bool)
    for fold_index, fold in enumerate(["full_train"] + pages):
        train = rows if fold == "full_train" else [
            row for row in rows if row["page_id"] != fold]
        centres = fit_centers(train, features, min_pages, min_samples)
        if fold == "full_train":
            full_centres = centres
        else:
            fold_centres = centres
        for feature in features:
            kind = _feature_kind(feature)
            for level, key_name, values in (
                    ("label", "labels", centres["labels"][feature]),
                    ("type", "types", centres["types"][feature])):
                for key, centre in sorted(values.items()):
                    centre_rows.append({
                        "fold": fold, "feature": feature, "centre_level": level,
                        "key": key, "kind": kind,
                        "center": float(centre["center"]), "scale": float(centre["scale"]),
                        "pages": centre["pages"], "samples": centre["samples"],
                        "scale_zero": int(centre["scale_zero"]),
                        "scale_source": centre["scale_source"],
                        "page_medians_json": json.dumps(centre["page_medians"], ensure_ascii=False),
                    })
        if fold != "full_train":
            for row_index, row in enumerate(rows):
                for column, feature in enumerate(features):
                    centre = fold_centres["labels"][feature].get(row["label"])
                    fold_ineligible[fold_index - 1, row_index, column] = centre is None
                    fold_zero_scale[fold_index - 1, row_index, column] = bool(
                        centre is not None and centre["scale_zero"])
    if full_centres is None:
        raise ValueError("full training centres missing")
    full_ineligible = np.zeros((len(rows), len(features)), dtype=bool)
    full_zero_scale = np.zeros_like(full_ineligible)
    for row_index, row in enumerate(rows):
        for column, feature in enumerate(features):
            centre = full_centres["labels"][feature].get(row["label"])
            full_ineligible[row_index, column] = centre is None
            full_zero_scale[row_index, column] = bool(
                centre is not None and centre["scale_zero"])
    groups = model_feature_groups(features)
    global_parameters = {}
    global_failures = []
    for group in GROUPS:
        selected = groups[group]
        model_path = destination.parent / "exp12_fusion/models" / group / "full_train_global/parameters.json"
        if model_path.is_file():
            selected = read(model_path)["features"]
        try:
            kept, _, median, scale = _global_parameters(rows, selected)
        except ValueError as error:
            global_failures.append({
                "sample_id": f"__global_{group}__", "stage": "global_normalization",
                "reason": str(error), "affects_downstream": "global ablation only"})
            continue
        global_parameters[group] = {
            "kept": kept, "median": median, "scale": scale, "features": selected}
        for index, feature in enumerate(selected):
            global_rows.append({
                "group": group, "feature": feature, "complete_case_samples": len(kept),
                "median": float(median[index]), "scale": float(scale[index]),
                "scale_zero": int(scale[index] == 0),
                "clip": clip,
            })
    table(destination / "tables/normalization_centres.csv", centre_rows,
          ["fold", "feature", "centre_level", "key", "kind", "center", "scale",
           "pages", "samples", "scale_zero", "scale_source", "page_medians_json"])
    table(destination / "tables/global_normalization.csv", global_rows,
          ["group", "feature", "complete_case_samples", "median", "scale",
           "scale_zero", "clip"])
    normalization = {
        "version": "1.0", "status": "training_parameters_only",
        "feature_order": features, "sample_order": "tables/sample_index.csv",
        "label_and_type_centres": "tables/normalization_centres.csv",
        "label_and_type_centres_sha256": digest(destination / "tables/normalization_centres.csv"),
        "global_centres": "tables/global_normalization.csv",
        "global_centres_sha256": digest(destination / "tables/global_normalization.csv"),
        "rules": {
            "continuous_or_discrete": "z=(x−c)/s; discrete values never enter Gaussian PCA",
            "circular": "error=arg(exp(i f (x−c)))/f in original units",
            "phase_factor": {f: _phase_factor(f) for f in features if _feature_kind(f) == "circular"},
            "label_centre": "median of per-page medians; equal page weight; training fold only",
            "scale": "1.4826×median absolute deviation, with EXP12 fallback and zero-scale flag",
            "global_scale": "complete-case robust scale on the rows retained for that model group",
            "clip": clip, "zero_scale_policy": "model residual z=0 only when scale_zero=1; raw value unchanged",
            "missing_policy": "NaN and missing mask; never replaced by zero",
            "ineligible_policy": "NaN in transformed vector and ineligible mask; no fold leakage",
        },
        "fold_axis": "arrays/missing_mask.npz:fold_names, then sample axis, then feature_order",
        "folds": [{
            "fold": page, "held_page": page,
            "train_pages": [item for item in pages if item != page],
            "train_sample_count": sum(row["page_id"] != page for row in rows),
            "centre_scope": "refit using train_pages only",
        } for page in pages],
        "full_train": {"pages": pages, "sample_count": len(rows)},
        "pca_balance": "read exp12_fusion/models/<group>/full_train/parameters.json",
        "global_failures": global_failures,
    }
    write_json(destination / "normalization.json", normalization)
    masks = {
        "full_ineligible": full_ineligible, "full_zero_scale": full_zero_scale,
        "fold_ineligible": fold_ineligible, "fold_zero_scale": fold_zero_scale,
        "global_parameters": global_parameters,
    }
    return masks, centre_rows, global_failures


def build_indices(run, destination, whitelist, failures):
    """Index ragged contour and branch arrays by explicit foreign keys."""
    exceptions = []
    metadata = {row["sample_id"]: row for row in whitelist}
    array_path = run / "exp03_fourier/tables/array_index.csv"
    rings_path = run / "exp03_fourier/tables/rings.csv"
    branches_path = run / "exp05_topology/tables/branches.csv"
    for path in (array_path, rings_path, branches_path):
        if not path.is_file():
            raise FileNotFoundError(f"required variable-length input missing: {path}")
    arrays = {row["sample_id"]: row for row in read_table(array_path)}
    rings = read_table(rings_path)
    ring_rows = []
    for row in rings:
        sid = row["sample_id"]
        meta = metadata.get(sid)
        if meta is None or sid in HOLDOUT or row.get("split") != "train":
            raise ValueError(f"ring whitelist mismatch: {sid}")
        if (row.get("page_id") != meta["page_id"] or
                row.get("character_label") != meta["label"] or
                row.get("character_type") != meta["character_type"]):
            raise ValueError(f"ring metadata mismatch: {sid}")
        source = arrays.get(sid)
        ring_number = int(row["ring"])
        keys = json.loads(source["array_keys"]) if source else []
        expected = [f"ring{ring_number}_{suffix}" for suffix in
                    ("points", "legacy_coefficients", "n256_coefficients", "n512_coefficients")]
        usable = row.get("status") == "ok" and (_number(row.get("scale")) or 0) > 0
        if source is None or any(key not in keys for key in expected):
            failures.append({"sample_id": sid, "stage": "ring_index",
                             "reason": "array path or documented ring key missing",
                             "affects_downstream": "contour vector only"})
            usable = False
        if not usable:
            exceptions.append({"sample_id": sid, "kind": "unusable_ring",
                               "description": f"ring {ring_number}: {row.get('status')}",
                               "action": "retain index row; exclude from model vector"})
        ring_rows.append({
            **{key: meta[key] for key in META_FIELDS},
            "ring": ring_number, "ring_id": ring_number,
            "ring_global_id": f"{sid}:ring:{ring_number}",
            "depth": _number(row.get("depth")), "parent": _number(row.get("parent")),
            "kind": row.get("kind"), "source_status": row.get("status"),
            "profile_usable": int(usable),
            "center_x": _number(row.get("center_x")), "center_y": _number(row.get("center_y")),
            "scale": _number(row.get("scale")), "perimeter": _number(row.get("perimeter")),
            "array_path": source["array_path"] if source else "",
            "points_key": f"ring{ring_number}_points",
            "legacy_coefficients_key": f"ring{ring_number}_legacy_coefficients",
            "n256_coefficients_key": f"ring{ring_number}_n256_coefficients",
            "n512_coefficients_key": f"ring{ring_number}_n512_coefficients",
        })
    degenerate_path = run / "exp03_fourier/tables/exceptions.csv"
    if degenerate_path.is_file():
        known = {(row["sample_id"], row["ring"]) for row in ring_rows}
        for row in read_table(degenerate_path):
            if row.get("kind") != "point_or_degenerate_ring":
                continue
            match = re.search(r"rings\s*\[([0-9,\s]+)\]", row.get("description", ""))
            if not match:
                continue
            sid = row["sample_id"]
            meta = metadata.get(sid)
            if meta is None:
                raise ValueError(f"degenerate ring whitelist mismatch: {sid}")
            source = arrays.get(sid, {})
            for value in match.group(1).split(","):
                if not value.strip():
                    continue
                ring_number = int(value.strip())
                if (sid, ring_number) in known:
                    continue
                known.add((sid, ring_number))
                ring_rows.append({
                    **{key: meta[key] for key in META_FIELDS},
                    "ring": ring_number, "ring_id": ring_number,
                    "ring_global_id": f"{sid}:ring:{ring_number}",
                    "depth": "", "parent": "", "kind": "degenerate",
                    "source_status": "point_or_degenerate_ring", "profile_usable": 0,
                    "center_x": None, "center_y": None, "scale": None, "perimeter": None,
                    "array_path": source.get("array_path", ""),
                    "points_key": f"ring{ring_number}_points",
                    "legacy_coefficients_key": f"ring{ring_number}_legacy_coefficients",
                    "n256_coefficients_key": f"ring{ring_number}_n256_coefficients",
                    "n512_coefficients_key": f"ring{ring_number}_n512_coefficients",
                })
                exceptions.append({"sample_id": sid, "kind": "degenerate_ring_placeholder",
                                   "description": f"ring {ring_number}: indexed from EXP03 exceptions",
                                   "action": "retain empty ring key; exclude from model vector"})
    branches = read_table(branches_path)
    curvature_path = run / "exp06_curvature/tables/array_index.csv"
    curvature_arrays = {}
    curvature_status = {}
    pruned = {}
    sigma = float(read(run / "config.json").get("curvature", {}).get("legacy_sigma", 1.5))
    if curvature_path.is_file():
        curvature_arrays = {row["sample_id"]: row for row in read_table(curvature_path)}
        curvature_source = run / "exp06_curvature/tables/branch_metrics.csv"
        if curvature_source.is_file():
            with curvature_source.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("scale_kind", "fixed") != "fixed" or float(row.get("sigma", sigma)) != sigma:
                        continue
                    key = row["sample_id"], row["branch_id"]
                    if key in curvature_status:
                        raise ValueError(f"duplicate primary branch {key}")
                    curvature_status[key] = row.get("status")
                    pruned[key] = row.get("pruned")
    width_path = run / "exp09_width/tables/width.csv"
    width_available = set()
    if width_path.is_file():
        for row in read_table(width_path):
            if (_number(row.get("junction_end_radius")) == .5 and
                    (_number(row.get("width_sample_count")) or 0) > 0):
                width_available.add((row["sample_id"], str(row["branch_id"])))
    branch_rows = []
    keys_by_sample = {}
    for row in branches:
        sid = row["sample_id"]
        meta = metadata.get(sid)
        if meta is None or sid in HOLDOUT or row.get("split") != "train":
            raise ValueError(f"branch whitelist mismatch: {sid}")
        if row.get("page_id") != meta["page_id"]:
            raise ValueError(f"branch page mismatch: {sid}")
        bid = int(row["branch_id"])
        if not row.get("array_path") or not row.get("points_key"):
            failures.append({"sample_id": sid, "stage": "branch_index",
                             "reason": "missing topology array or path key",
                             "affects_downstream": "branch vector only"})
        status = curvature_status.get((sid, str(bid)), "unavailable")
        if status != "ok":
            exceptions.append({"sample_id": sid, "kind": "unusable_branch_curvature",
                               "description": f"branch {bid}: {status}",
                               "action": "retain branch index; no curvature imputation"})
        has_width = ((sid, str(bid)) in width_available and
                     (run / f"exp09_width/arrays/{sid}.npz").is_file())
        curvature_source = curvature_arrays.get(sid, {})
        if sid not in keys_by_sample:
            keys_by_sample[sid] = set(json.loads(curvature_source.get("array_keys", "[]")))
        curvature_keys = keys_by_sample[sid]
        if status == "ok" and (not curvature_source.get("array_path") or
                               not {f"branch{bid}_s", f"branch{bid}_kappa"} <= curvature_keys):
            status = "missing_curvature_array"
            failures.append({"sample_id": sid, "stage": "branch_curvature_index",
                             "reason": "curvature status is ok but prepared array is missing",
                             "affects_downstream": "branch vector only"})
            exceptions.append({"sample_id": sid, "kind": "missing_curvature_array",
                               "description": f"branch {bid}",
                               "action": "retain branch index; profile_usable=0"})
        branch_rows.append({
            **{key: meta[key] for key in META_FIELDS},
            "branch_id": bid, "branch_global_id": f"{sid}:branch:{bid}",
            "closed": row.get("closed"), "pruned": pruned.get((sid, str(bid))) or row.get("pruned"),
            "length_px": _number(row.get("length_px")),
            "array_path": row.get("array_path"), "points_key": row.get("points_key"),
            "curvature_array_path": curvature_arrays.get(sid, {}).get("array_path", ""),
            "curvature_status": status,
            "curvature_s_key": f"branch{bid}_s" if status == "ok" else "",
            "curvature_kappa_key": f"branch{bid}_kappa" if status == "ok" else "",
            "width_array_path": f"exp09_width/arrays/{sid}.npz" if has_width else "",
            "width_key": f"branch{bid}_width" if has_width else "",
            "width_valid_key": f"branch{bid}_width_valid" if has_width else "",
            "width_coordinates_key": f"branch{bid}_width_coordinates" if has_width else "",
            "width_available": int(has_width),
            "profile_usable": int(status == "ok" and bool(row.get("array_path")) and
                                  bool(row.get("points_key"))),
        })
    if len({row["ring_global_id"] for row in ring_rows}) != len(ring_rows):
        raise ValueError("duplicate ring foreign key")
    if len({row["branch_global_id"] for row in branch_rows}) != len(branch_rows):
        raise ValueError("duplicate branch foreign key")
    ring_by_sample = Counter(row["sample_id"] for row in ring_rows)
    branch_by_sample = Counter(row["sample_id"] for row in branch_rows)
    sample_rows = [{
        **meta, "row_index": index,
        "ring_count": ring_by_sample[meta["sample_id"]],
        "ring_array_path": arrays.get(meta["sample_id"], {}).get("array_path", ""),
        "branch_count": branch_by_sample[meta["sample_id"]],
        "curvature_array_path": curvature_arrays.get(meta["sample_id"], {}).get("array_path", ""),
    } for index, meta in enumerate(whitelist)]
    table(destination / "tables/sample_index.csv", sample_rows)
    table(destination / "tables/ring_index.csv", ring_rows)
    table(destination / "tables/branch_index.csv", branch_rows)
    return sample_rows, ring_rows, branch_rows, exceptions


def _model_pack(run):
    root = run / "exp12_fusion"
    models, failures = {}, []
    for group in GROUPS:
        folder = root / "models" / group / "full_train"
        try:
            parameters = read(folder / "parameters.json")
            with np.load(folder / "covariance.npz", allow_pickle=False) as data:
                feature_names = data["feature_names"].tolist()
                train_ids = data["train_sample_ids"].tolist()
                covariance_shape = list(data["covariance"].shape)
            if feature_names != parameters["features"]:
                raise ValueError("covariance and parameter feature order differ")
            models[group] = {
                "parameters": parameters, "folder": folder,
                "feature_names": feature_names, "train_sample_ids": train_ids,
                "covariance_shape": covariance_shape,
                "scores": read_table(folder / "scores.csv"),
            }
        except (OSError, ValueError, KeyError) as error:
            failures.append({"sample_id": f"__full_{group}__", "stage": "model_interface",
                             "reason": str(error), "affects_downstream": f"{group} profile only"})
    return models, failures


def write_feature_vectors(destination, rows, features, masks, whitelist):
    if [row["sample_id"] for row in rows] != [row["sample_id"] for row in whitelist]:
        raise ValueError("feature rows differ from sample index order")
    # normalise_rows has already converted source strings to floats or None.
    raw = np.asarray([[np.nan if row.get(feature) is None else float(row[feature])
                       for feature in features] for row in rows], dtype=float)
    missing = ~np.isfinite(raw)
    full_z = np.full(raw.shape, np.nan)
    full_zero = masks["full_zero_scale"]
    full_ineligible = masks["full_ineligible"]
    # Reconstruct full label centres from the compact normalization table.
    centres = defaultdict(dict)
    with (destination / "tables/normalization_centres.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        for centre in csv.DictReader(stream):
            if centre["fold"] == "full_train" and centre["centre_level"] == "label":
                centres[centre["feature"]][centre["key"]] = (
                    float(centre["center"]), float(centre["scale"]),
                    centre["scale_zero"] == "1", centre["kind"] == "circular")
    clip = float(read(destination / "normalization.json")["rules"]["clip"])
    for row_index, row in enumerate(rows):
        for column, feature in enumerate(features):
            value = raw[row_index, column]
            centre = centres[feature].get(row["label"])
            if not np.isfinite(value) or centre is None:
                continue
            center, scale, zero, circular = centre
            if zero:
                full_z[row_index, column] = 0.0
            elif circular:
                factor = _phase_factor(feature)
                error = np.angle(np.exp(1j * factor * (value - center))) / factor
                full_z[row_index, column] = error / scale if scale > 0 else np.nan
            else:
                full_z[row_index, column] = (value - center) / scale if scale > 0 else np.nan
    vectors = {
        "values": raw, "sample_ids": np.asarray([row["sample_id"] for row in rows]),
        "page_ids": np.asarray([row["page_id"] for row in rows]),
        "feature_names": np.asarray(features, dtype=str),
        "split": np.asarray([row["split"] for row in rows], dtype=str),
        "full_train_label_z": full_z,
        "full_train_label_z_clipped": np.clip(full_z, -clip, clip),
    }
    for group, parameters in masks["global_parameters"].items():
        kept = parameters["kept"]
        kept_ids = {row["sample_id"] for row in kept}
        selected = parameters["features"]
        indices = [features.index(feature) for feature in selected]
        matrix = np.full((len(rows), len(selected)), np.nan)
        for row_index, row in enumerate(rows):
            if row["sample_id"] not in kept_ids:
                continue
            for column, feature in enumerate(selected):
                value = raw[row_index, indices[column]]
                scale = parameters["scale"][column]
                matrix[row_index, column] = (
                    0.0 if scale == 0 else (value - parameters["median"][column]) / scale)
        safe_group = re.sub(r"\W+", "_", group)
        vectors[f"full_train_global_z_{safe_group}"] = matrix
        vectors[f"full_train_global_z_{safe_group}_clipped"] = np.clip(matrix, -clip, clip)
        vectors[f"full_train_global_feature_indices_{safe_group}"] = np.asarray(indices, dtype=int)
        vectors[f"full_train_global_row_indices_{safe_group}"] = np.asarray([
            index for index, row in enumerate(rows) if row["sample_id"] in kept_ids], dtype=int)
    np.savez_compressed(destination / "arrays/vectors.npz", **vectors)
    np.savez_compressed(
        destination / "arrays/missing_mask.npz", missing=missing,
        sample_ids=np.asarray([row["sample_id"] for row in rows]),
        feature_names=np.asarray(features, dtype=str),
        full_train_ineligible=full_ineligible,
        full_train_zero_scale=full_zero,
        full_train_clipped=np.abs(full_z) > clip,
        fold_names=np.asarray([fold["fold"] for fold in
                               read(destination / "normalization.json")["folds"]], dtype=str),
        fold_ineligible=masks["fold_ineligible"],
        fold_zero_scale=masks["fold_zero_scale"])
    if vectors["values"].shape != (len(whitelist), len(features)):
        raise ValueError("feature vector shape")
    return vectors, missing


def write_schema(destination, features, models, masks, ring_rows, branch_rows, sample_rows):
    schema = {
        "title": TITLE, "version": "1.0", "status": "training_page_exploratory",
        "coordinate_system": {
            "source": "original page upper-left; x right, y down",
            "signed_curve": "(x,−y) for EXP06–09; inverse is (x,−y)",
            "not_inferred": ["stroke order", "speed", "pressure", "population uniqueness"],
        },
        "fixed_vector": {
            "path": "arrays/vectors.npz", "layout": "sample axis × feature axis",
            "sample_order": "tables/sample_index.csv:row_index",
            "feature_order": features, "raw_array": "values",
            "missing": "NaN in values and True in arrays/missing_mask.npz:missing",
            "raw_zero_is_not_missing": True,
            "label_transformed_arrays": ["full_train_label_z", "full_train_label_z_clipped"],
            "transformed_nan_meaning": "missing, ineligible label, or undefined scale; consult masks",
            "global_arrays": "full_train_global_z_<group>; row and feature index arrays supplied",
        },
        "missing_mask": {
            "path": "arrays/missing_mask.npz",
            "arrays": ["missing", "full_train_ineligible", "full_train_zero_scale",
                       "full_train_clipped", "fold_ineligible", "fold_zero_scale"],
            "fold_shape": [len(read(destination / "normalization.json")["folds"]),
                           len(sample_rows), len(features)],
            "fold_order": "fold_names; each fold excludes its named held training page",
            "zero_scale_note": "z=0 is a modelling convention only where zero_scale=True",
        },
        "normalization": {
            "path": "normalization.json", "centre_table": "tables/normalization_centres.csv",
            "global_table": "tables/global_normalization.csv",
            "apply_rule": "Use full_train univariate centres for single-feature predictions only. For PCA use group full_train/parameters.json, no refit.",
            "discrete_rule": "counts and discrete topology do not enter Gaussian PCA",
        },
        "ragged_contours": {
            "index": "tables/ring_index.csv", "rows": len(ring_rows),
            "keys": ["sample_id", "ring_id", "array_path", "points_key",
                     "legacy_coefficients_key", "n256_coefficients_key",
                     "n512_coefficients_key"],
            "point_shape": "(N,2), x right and y down; N=128/256/512 as named",
            "coefficients": "complex Fourier coefficients; centres and scales remain in index",
            "alignment": "phase is not aligned; compare paired energy unless separately aligned",
        },
        "ragged_branches": {
            "index": "tables/branch_index.csv", "rows": len(branch_rows),
            "keys": ["sample_id", "branch_id", "array_path", "points_key",
                     "curvature_array_path", "curvature_s_key", "curvature_kappa_key",
                     "width_array_path", "width_key", "width_valid_key"],
            "availability": "empty keys and profile_usable=0 denote unavailable; do not impute",
            "branch_order": "not writing order; intersections remain explicit graph nodes",
        },
        "models": {},
        "evidence": {
            "feature_evidence": "../exp12_fusion/tables/feature_evidence.csv",
            "claims": "claims.json", "validation_plan": "../validation/validation_plan.json",
            "no_total_quality_score": True,
        },
    }
    for group, model in models.items():
        parameters = model["parameters"]
        schema["models"][group] = {
            "parameters": model["folder"].relative_to(destination.parent).as_posix() + "/parameters.json",
            "covariance": model["folder"].relative_to(destination.parent).as_posix() + "/covariance.npz",
            "feature_order": model["feature_names"],
            "train_sample_ids": "covariance.npz:train_sample_ids",
            "standardization": parameters["standardization"],
            "clip": parameters["clip"], "balance": parameters.get("balance", []),
            "explained_ratio": parameters["explained_ratio"],
            "covariance_shape": model["covariance_shape"],
            "score_warning": "statistical residual scores, not handwriting trajectories",
        }
    write_json(destination / "schema.json", schema)
    return schema


def build_claims(rows, features, evidence, candidates, prediction_rows, models,
                 bootstrap, clipping, upstream_exceptions):
    claims = []
    pages = sorted({row["page_id"] for row in rows})
    labels = sorted({row["label"] for row in rows})
    examples = []
    for character_type in sorted({row["character_type"] for row in rows}):
        selected = sorted((row for row in rows if row["character_type"] == character_type),
                          key=lambda row: row["sample_id"])
        examples.append({key: selected[0][key] for key in META_FIELDS})
    claims.append({
        "id": "C001", "status": "descriptive_scope", "statement": (
            f"本画像仅描述 {len(pages)} 个训练页、{len(rows)} 个确认样本、{len(labels)} 个标签；"
            "所有估计均来自训练白名单。"),
        "mathematical_definition": "样本集合 W={(sample_id,page_id,label,x)}；仅 split=train 且 ID 属于白名单。",
        "estimate_and_interval": {
            "pages": len(pages), "samples": len(rows), "labels": len(labels),
            "features": len(features), "interval": "not applicable to a finite census of this run"},
        "support": {"pages": pages, "samples": len(rows), "labels": len(labels)},
        "representative_examples": examples,
        "counterexamples": upstream_exceptions[:20],
        "parameter_sensitivity": "输入、代码与配置哈希另存；本条不作跨扫描外推。",
        "interpretation_boundary": "没有其他书写者对照，不能声称个人独有；页面效应不解释为心理或生理状态。",
    })
    for index, row in enumerate(candidates, 2):
        feature = row["feature"]
        definition = feature_definition(feature)
        examples, fold_medians = _representative_errors(prediction_rows.get(feature, []))
        fold_examples = bool(examples)
        counterexamples = _counterexamples(row)
        if not examples:
            examples, fallback_counterexamples = _source_examples_and_counterexamples(
                rows, feature)
            counterexamples = counterexamples or fallback_counterexamples
        claims.append({
            "id": f"C{index:03d}", "status": "training_stable_candidate",
            "feature": feature, **definition,
            "statement": (
                f"`{feature}` 在预设训练页筛选下同时满足覆盖、同样本扰动和同字跨页条件；"
                "这是个人样本内的重复性候选，不是独有特征。"),
            "mathematical_definition": definition["definition"],
            "estimand_definition": (
                "同字跨页取页中位数差绝对值的中位数。扰动取各有效方法的配对绝对差中位数再取中位数。两者均除以合格标签正尺度的中位数。"
                "连续量 scaled error=|x−c_label|/s_label，圆量先取模 π（度数列模 180°）最短角差。"),
            "estimate_and_interval": {
                "same_sample_perturbation_median_scaled": _number(row.get("same_sample_perturbation_median_scaled")),
                "same_label_cross_page_median_scaled": _number(row.get("same_label_cross_page_median_scaled")),
                "different_label_same_page_median_scaled": _number(row.get("different_label_same_page_median_scaled")),
                "label_prediction_median_scaled_error": _number(row.get("label_prediction_median_scaled_error")),
                "type_prediction_median_scaled_error": _number(row.get("type_prediction_median_scaled_error")),
                "mad_of_label_centres": row.get("mad_of_label_centres"),
                "mad_of_label_centres_ci95": [
                    _number(row.get("mad_of_label_centres_ci_low")),
                    _number(row.get("mad_of_label_centres_ci_high"))],
                "bootstrap_valid_runs": _number(row.get("bootstrap_valid_runs")),
                "bootstrap_tier": row.get("bootstrap_tier"),
                "interval_note": "区间属于标签中心离散度，不是跨页距离或个人辨识力的区间",
            },
            "support": {"pages": _number(row.get("pages")), "samples": _number(row.get("samples")),
                        "labels": _number(row.get("labels")), "layer": row.get("layer")},
            "representative_examples": examples, "training_fold_medians": fold_medians,
            "counterexamples": counterexamples,
            "counterexample_scope": (
                "maximum leave-one-training-page-out errors" if fold_examples else
                "largest full-training label-median deviations; not fold errors"),
            "parameter_sensitivity": {
                "methods": row.get("same_sample_perturbation_methods"),
                "note": row.get("parameter_sensitivity"),
                "scale_diagnostics": "see EXP03 N=256/512, EXP06 sigma and EXP08/09 scale tables where applicable",
            },
            "interpretation_boundary": (
                "字符类别、页面内容、扫描、阈值和骨架处理均可能造成变化；"
                "不能推断书写速度、压力、笔顺、心理状态或人群独特性。"),
        })
    for offset, (group, model) in enumerate(sorted(models.items()), len(claims) + 1):
        parameters = model["parameters"]
        draws = [item for item in bootstrap if item.get("group") == group and
                 item.get("valid") in ("1", 1)]
        stability = {}
        for component in ("pc1", "pc2"):
            values = [_number(row.get(f"{component}_abs_cos")) for row in draws]
            values = [value for value in values if value is not None]
            stability[component] = {
                "valid_draws": len(values),
                "median_abs_cosine": float(np.median(values)) if values else None,
                "ci95": [float(v) for v in np.quantile(values, [.025, .975])] if values else None,
            }
        scores = [row for row in model["scores"] if row.get("split") == "train_fold"]
        score_examples = []
        for probability in (0, .5, 1):
            if scores:
                ordered = sorted(scores, key=lambda row: (
                    _number(row.get("pc1")) or 0, row["sample_id"]))
                chosen = ordered[int(round((len(ordered) - 1) * probability))]
                score_examples.append({key: chosen.get(key) for key in
                                       ("sample_id", "page_id", "label", "pc1", "pc2")})
        clips = [row for row in clipping if row.get("group") == group and row.get("fold") == "full_train"]
        claims.append({
            "id": f"C{offset:03d}", "status": "training_exploratory_model",
            "group": group,
            "statement": f"{group} 的训练页残差 PCA 仅描述当前样本的变异结构。",
            "mathematical_definition": (
                "在训练折内按标签中心及稳健尺度标准化，±5 截尾后对协方差作 SVD；"
                "combined/reduced 先按块总方差归一化再融合。得分是统计残差。"),
            "estimate_and_interval": {
                "train_samples": parameters["train_samples"],
                "train_pages": len(parameters["train_pages"]),
                "train_labels": parameters["train_labels"],
                "explained_ratio": parameters["explained_ratio"],
                "page_bootstrap_stability": stability,
                "balance": parameters.get("balance", []),
            },
            "support": {"pages": parameters["train_pages"],
                        "samples": parameters["train_samples"],
                        "labels": parameters["train_labels"],
                        "features": len(model["feature_names"])},
            "representative_examples": score_examples,
            "counterexamples": sorted(clips, key=lambda row: abs(
                _number(row.get("raw_z")) or 0), reverse=True)[:10],
            "parameter_sensitivity": "页块重采样重复资格、标准化、截尾和 PCA；见 pca_bootstrap.csv。",
            "interpretation_boundary": (
                "连续得分不得硬分成书写状态；标签方差高只说明字符类别可区分，不说明个人独特。"),
        })
    unstable = [row for row in evidence if not _is_stable(row)]
    counterexamples = []
    for row in evidence:
        counterexamples.extend(_counterexamples(row))
    counterexamples = sorted(counterexamples, key=lambda row: (
        -(_number(row.get("scaled_abs_error")) or -1), row.get("sample_id", "")))[:20]
    claims.append({
        "id": f"C{len(claims) + 1:03d}", "status": "evidence_insufficient",
        "statement": (
            f"{len(unstable)} 项特征未同时满足预设稳定性筛选；允许得出证据不足的结论。"),
        "mathematical_definition": (
            "筛选要求 layer∈{primary,high_coverage}，同样本扰动与同字跨页中位缩放量均有限且≤1；"
            "未入选不等同于证明该特征不稳定。"),
        "estimate_and_interval": {"excluded_or_insufficient_features": len(unstable),
                                  "stable_candidates": len(candidates)},
        "support": {"features": len(unstable), "pages": len(pages), "samples": len(rows)},
        "representative_examples": [],
        "counterexamples": counterexamples,
        "parameter_sensitivity": "覆盖、缺失、零尺度和模型失败见 EXP12 台账。",
        "interpretation_boundary": "未入选原因逐项保存在 non_claims，不作否定性或独有性结论。",
    })
    non_claims = [{
        "feature": row["feature"], "layer": row.get("layer"),
        "reason": ("exploratory coverage" if row.get("layer") not in ("primary", "high_coverage")
                   else "missing or non-finite stability component" if not all(
                       _number(row.get(key)) is not None for key in
                       ("same_sample_perturbation_median_scaled", "same_label_cross_page_median_scaled"))
                   else "preset scaled change exceeds 1"),
        "same_sample_perturbation_median_scaled": _number(row.get("same_sample_perturbation_median_scaled")),
        "same_label_cross_page_median_scaled": _number(row.get("same_label_cross_page_median_scaled")),
        "counterexamples": _counterexamples(row),
    } for row in unstable]
    return claims, non_claims


def build_validation_plan(run, destination, rows, candidates, prediction_rows, evidence):
    pages = sorted({row["page_id"] for row in rows})
    model_files = []
    for group in GROUPS:
        for name in ("parameters.json", "covariance.npz"):
            path = run / "exp12_fusion/models" / group / "full_train" / name
            if path.is_file():
                model_files.append({
                    "group": group, "path": path.relative_to(run).as_posix(),
                    "sha256": digest(path), "bytes": path.stat().st_size})
    plan_rows = []
    for rank, row in enumerate(candidates):
        feature = row["feature"]
        kind = row.get("kind")
        metric = "abs_error" if kind == "discrete" else "scaled_abs_error"
        _, fold_medians = _representative_errors(prediction_rows.get(feature, []), metric)
        values = [item["median_error"] for item in fold_medians]
        threshold = (float(np.quantile(values, .95))
                     if len(values) >= 3 and sum(i["samples"] for i in fold_medians) >= 10 else None)
        confirmatory = rank < 12 and threshold is not None and kind != "discrete"
        plan_rows.append({
            "feature": feature, "definition": feature_definition(feature),
            "kind": kind, "training_layer": row.get("layer"),
            "selection": "confirmatory" if confirmatory else "exploratory",
            "direction_hypothesis": (
                "非方向性复现：留出页同标签中心误差不超过训练折导出的上限；"
                "若误差更大、方向相反或覆盖不足，均须原样报告。"),
            "error_definition": (
                f"axial: |arg(exp(i f (x−c_label)))|/(f s_label), f={_phase_factor(feature)}" if kind == "circular" else
                "discrete: raw |x−c_label|; no Gaussian scaled test" if kind == "discrete" else
                "continuous: |x−c_label|/s_label"),
            "training_support": {"pages": _number(row.get("pages")),
                                 "samples": _number(row.get("samples")),
                                 "labels": _number(row.get("labels"))},
            "training_estimates": {
                "same_sample_perturbation_median_scaled": _number(row.get("same_sample_perturbation_median_scaled")),
                "same_label_cross_page_median_scaled": _number(row.get("same_label_cross_page_median_scaled")),
                "label_prediction_median_scaled_error": _number(row.get("label_prediction_median_scaled_error")),
                "type_prediction_median_scaled_error": _number(row.get("type_prediction_median_scaled_error")),
            },
            "training_fold_medians": fold_medians,
            "threshold": {
                "metric": ("median of held-page medians of raw absolute error; exploratory only"
                           if kind == "discrete" else
                           "median of held-page medians of scaled absolute error (page-equal)"),
                "q95_of_training_fold_medians": threshold,
                "basis": "95th percentile of leave-one-training-page-out fold medians; no held-out information",
                "status": "defined" if threshold is not None else "insufficient_training_support",
            },
            "coverage_rule": {
                "minimum_scored_samples": 10, "minimum_scored_pages": 3,
                "held_pages_available": 5,
                "below_rule": "report undercovered; do not claim replication or failure",
                "unseen_labels": "report separately; never borrow a label centre from another label",
                "zero_scale": "exclude from scaled comparisons and report separately; no raw error fallback",
            },
            "secondary_comparison": (
                "report same-label versus character-type median error and their ratio with "
                "5-held-page block bootstrap 95% interval, seed 59, 1000 draws; no post-hoc feature selection"),
        })
    plan = {
        "title": "Personal Handwriting Mathematical Profile validation plan v1.0",
        "status": "locked_not_executed", "training_run": run.name,
        "created_utc": datetime.now().astimezone().isoformat(),
        "source_checkpoint": read(run / "run.json").get("checkpoint"),
        "configuration_sha256": digest(run / "config.json"),
        "code_commit": git_state().get("head"),
        "code_hashes": [{"path": path.name, "sha256": digest(path)}
                        for path in sorted([*Path(__file__).parent.glob("profile_*.py"), Path(fusion_pca.__file__)])],
        "training_model_files": model_files,
        "normalization_interface": "exp14_profile/normalization.json",
        "training_scope": {"pages": pages, "samples": len(rows),
                           "features_in_evidence": len(evidence)},
        "holdout_pages_metadata_only": sorted(HOLDOUT),
        "holdout_features_analyzed": 0, "validation_executed": False,
        "authorization": "requires explicit user instruction after this lock",
        "future_output_root": "outputs/meso_validation_v1/<run_id>",
        "source_link": "source.json must contain training_run, plan_sha256 and lock_sha256",
        "transform_rule": ("For univariate prediction use normalization_centres.csv full_train rows. "
                           "For PCA use group-specific full_train/parameters.json on complete cases. "
                           "Never refit or apply the univariate z matrix as PCA input."),
        "candidates": plan_rows,
        "confirmatory_family_size": sum(row["selection"] == "confirmatory" for row in plan_rows),
        "multiplicity": (
            "Primary conclusions are estimation-based with effect sizes and intervals. "
            "Any optional p-values use Benjamini–Hochberg within the locked confirmatory family at q=0.05."),
        "bootstrap": {"unit": "held page", "draws": 1000, "seed": 59,
                      "preserve_page_multiplicities": True, "interval": "percentile 95%"},
        "page_equal_estimation": (
            "Compute each held page's median first, then the median across pages with at least "
            "one covered sample. Pages, not pixels or glyphs, are the resampling units."),
        "failure_reporting": ["undercovered", "not replicated", "reverse direction",
                              "unseen label", "hash mismatch", "model failure"],
        "abort_conditions": [
            "plan, code, configuration, training model or transitive upstream hash differs",
            "any holdout feature was used for selection or tuning",
            "full_train centre or scale is missing for a scored label",
            "a method is changed after viewing holdout results; the set then becomes development data",
        ],
        "not_planned": ["source-page reannotation", "other courses", "generation training",
                        "identity verification", "pressure or stroke-order recovery"],
    }
    write_json(run / "validation/validation_plan.json", plan)
    return plan


def lock_release(run, destination):
    """Hash the plan, training models and transitive upstream manifests."""
    run, destination = Path(run), Path(destination)
    paths = {
        run / "validation/validation_plan.json": "validation_plan",
        run / "config.json": "configuration", run / "run.json": "run_metadata",
        run / "inputs/train_ids.csv": "training_whitelist",
    }
    for number in range(1, 13):
        for marker in run.glob(f"exp{number:02d}_*/done.json"):
            paths[marker] = "upstream_completion_and_transitive_hashes"
    review_mutable = {
        destination / "checks.json", destination / "report.md",
        destination / "figures/profile.json",
    }
    for path in destination.rglob("*"):
        if path.is_file() and path.name != "done.json" and path not in review_mutable:
            paths[path] = "profile_interface_or_report"
    fusion = run / "exp12_fusion"
    for name in (
            "tables/feature_evidence.csv", "tables/sample_features.csv",
            "tables/predictions.csv", "tables/ablation.csv",
            "tables/pca_bootstrap.csv", "tables/eligibility.csv",
            "tables/clipping.csv", "tables/model_missingness.csv",
            "tables/missingness.csv", "tables/failed.csv", "tables/exceptions.csv",
            "tables/normalization_centres.csv"):
        path = fusion / name
        if path.is_file():
            paths[path] = "fusion_evidence"
    for path in (fusion / "models").rglob("*"):
        if path.is_file():
            paths[path] = "locked_training_model"
    rows = []
    for path, role in sorted(paths.items(), key=lambda item: item[0].relative_to(run).as_posix()):
        rows.append({"path": path.relative_to(run).as_posix(), "role": role,
                     "source": "training run only",
                     "bytes": path.stat().st_size, "sha256": digest(path)})
    table(run / "validation/locked_files.csv", rows)
    code = [{"path": path.name, "sha256": digest(path)}
            for path in sorted([*Path(__file__).parent.glob("profile_*.py"), Path(fusion_pca.__file__)])]
    lock = {
        "status": "locked", "locked_utc": datetime.now().astimezone().isoformat(),
        "training_run": run.name, "validation_executed": False,
        "holdout_features_analyzed": 0,
        "plan_sha256": digest(run / "validation/validation_plan.json"),
        "locked_files_sha256": digest(run / "validation/locked_files.csv"),
        "locked_file_count": len(rows), "code": code, "git": git_state(),
        "transitive_note": (
            "Upstream done.json files hash their extraction arrays and tables. "
            "Mutable progress, root index, logs, native-review annotations and this lock "
            "file are not recursively hashed. Numerical claims, vectors, schema, indices, "
            "plan and training models remain locked."),
    }
    write_json(run / "validation/lock.json", lock)
    verify_lock(run)
    return lock


def verify_lock(run):
    run = Path(run)
    lock = read(run / "validation/lock.json")
    if lock["status"] != "locked" or lock["validation_executed"]:
        raise ValueError("validation lock is not closed")
    if lock["plan_sha256"] != digest(run / "validation/validation_plan.json"):
        raise ValueError("validation plan changed")
    if lock["locked_files_sha256"] != digest(run / "validation/locked_files.csv"):
        raise ValueError("locked file list changed")
    for record in lock.get("code", []):
        path = Path(__file__).parent / record["path"]
        if not path.is_file() or digest(path) != record["sha256"]:
            raise ValueError(f"locked code changed: {record['path']}")
    with (run / "validation/locked_files.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = run / row["path"]
            if not path.is_file() or path.stat().st_size != int(row["bytes"]):
                raise ValueError(f"locked file missing or resized: {row['path']}")
            if digest(path) != row["sha256"]:
                raise ValueError(f"locked file changed: {row['path']}")
    return lock


def make_profile_figure(destination, evidence, candidates, models, claims):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {"high_coverage": "#2878b5", "primary": "#f2b134", "exploratory": "#999999"}
    layers = sorted({row["layer"] for row in evidence})
    counts = [[int(row["samples"]) for row in evidence if row["layer"] == layer]
              for layer in layers]
    axes[0, 0].hist(counts, bins=16, stacked=True, label=layers,
                    color=[colors.get(layer, "#999999") for layer in layers])
    axes[0, 0].set(xlabel="valid samples per feature", ylabel="number of features",
                   title=f"A  Coverage of {len(evidence)} measured features")
    axes[0, 0].legend(fontsize=8)
    display = candidates[:10]
    if display:
        y = np.arange(len(display))
        axes[0, 1].barh(y - .18, [
            _number(row.get("same_sample_perturbation_median_scaled")) for row in display],
            height=.36, label="perturbation")
        axes[0, 1].barh(y + .18, [
            _number(row.get("same_label_cross_page_median_scaled")) for row in display],
            height=.36, label="same-label cross-page")
        axes[0, 1].set_yticks(y, [row["feature"] for row in display], fontsize=8)
        axes[0, 1].axvline(1, color="#d62728", linestyle="--", linewidth=1)
        axes[0, 1].legend(fontsize=8, loc="lower center", bbox_to_anchor=(.5, -0.25), ncol=2)
    else:
        both = sum(all(_number(row.get(field)) is not None for field in
                       ("same_sample_perturbation_median_scaled", "same_label_cross_page_median_scaled"))
                   for row in evidence)
        bars = axes[0, 1].barh(["missing comparison", "both measured", "passed"],
                               [len(evidence)-both, both, 0], color=["#999999","#2878b5","#138766"])
        axes[0, 1].bar_label(bars, padding=3)
        axes[0, 1].margins(x=.15)
    axes[0, 1].set(title="B  Preset stability screen",
                   xlabel="median scaled change" if display else "number of features (none passed)")
    if models:
        x = np.arange(len(models))
        pc1 = [model["parameters"]["explained_ratio"][0] for model in models.values()]
        pc2 = [model["parameters"]["explained_ratio"][1]
               if len(model["parameters"]["explained_ratio"]) > 1 else np.nan
               for model in models.values()]
        axes[1, 0].bar(x - .18, pc1, width=.36, label="PC1")
        axes[1, 0].bar(x + .18, pc2, width=.36, label="PC2")
        axes[1, 0].set_xticks(x, list(models), rotation=15, fontsize=8)
        axes[1, 0].set(ylabel="explained variance ratio", title="C  Full-training residual PCA")
        axes[1, 0].legend(fontsize=8)
    else:
        axes[1, 0].text(.5, .5, "No full-training model available", ha="center",
                        va="center", transform=axes[1, 0].transAxes)
    paired = [row for row in candidates or evidence if all(
        _number(row.get(field)) is not None for field in
        ("same_label_cross_page_median_scaled", "different_label_same_page_median_scaled"))]
    comparison = sorted(paired, key=lambda row: (
        _number(row.get("same_label_cross_page_median_scaled"))))[:8]
    if comparison:
        y = np.arange(len(comparison))
        axes[1, 1].barh(y - .18, [
            _number(row.get("same_label_cross_page_median_scaled")) for row in comparison],
            height=.36, label="same-label cross-page")
        axes[1, 1].barh(y + .18, [
            float(row.get("different_label_same_page_median_scaled") or "nan") for row in comparison],
            height=.36, label="different-label same-page")
        axes[1, 1].set_yticks(y, [row["feature"] for row in comparison], fontsize=8)
        axes[1, 1].legend(fontsize=8, loc="lower center", bbox_to_anchor=(.5, -0.25), ncol=2)
    else:
        axes[1, 1].text(.5, .5, "Evidence insufficient", ha="center", va="center",
                        transform=axes[1, 1].transAxes)
    axes[1, 1].set(title=("D  Two separate distance comparisons" if candidates else
                          "D  Descriptive distances only (no stable candidates)"),
                   xlabel="median absolute change / label scale")
    for axis in axes.ravel():
        axis.grid(axis="x", alpha=.15)
    fig.suptitle("Personal handwriting mathematical profile — training pages only", fontsize=13)
    fig.tight_layout()
    provenance = {
        "title": TITLE, "holdout_features_analyzed": 0,
        "sources": ["exp12_fusion/tables/feature_evidence.csv",
                    "exp12_fusion/tables/ablation.csv"],
        "claim_ids": [claim["id"] for claim in claims],
        "panels": {
            "A": "all evidence rows, 16 bins", "B": [row["feature"] for row in display] or "screen counts",
            "C": list(models), "D": [row["feature"] for row in comparison],
        },
        "selection": "B first 10 candidates in preset order. D first 8 paired comparisons ordered by cross-page change among candidates or, if none, all measured features.",
        "threshold": "1 is a preset filter, not a population benchmark",
        "counterexamples": "linked through claims.json; no failing row removed",
    }
    save_figure(fig, destination / "figures/profile.png", provenance)


def run(run):
    """Build EXP14 and seal the future validation plan without executing it."""
    run = Path(run)
    destination = prepare_experiment(run, "exp14_profile")
    fusion = run / "exp12_fusion"
    if not (fusion / "done.json").is_file():
        raise ValueError("EXP12 must pass first")
    config = read(run / "config.json")
    whitelist = read_table(run / "inputs/train_ids.csv")
    raw = read_table(fusion / "tables/sample_features.csv")
    rows, features = normalise_rows(raw)
    validate_training_rows(rows, whitelist)
    if any(row["page_id"] in HOLDOUT for row in rows):
        raise ValueError("holdout leakage")
    evidence = read_table(fusion / "tables/feature_evidence.csv")
    evidence_features = [row["feature"] for row in evidence]
    if len(set(evidence_features)) != len(evidence_features) or set(evidence_features) != set(features):
        raise ValueError("EXP12 evidence and sample feature order do not close")
    candidates = stable_candidates(evidence)
    prediction_rows = _load_predictions_for_features(
        fusion / "tables/predictions.csv", [row["feature"] for row in candidates])
    models, failures = _model_pack(run)
    masks, centre_records, global_failures = build_normalization(
        destination, rows, features, sorted({row["page_id"] for row in rows}), config)
    del centre_records
    failures.extend(global_failures)
    sample_rows, ring_rows, branch_rows, exceptions = build_indices(
        run, destination, whitelist, failures)
    for experiment in ("exp03_fourier", "exp05_topology", "exp06_curvature", "exp09_width"):
        exception_path = run / experiment / "tables/exceptions.csv"
        if exception_path.is_file():
            exceptions.extend({"source_experiment": experiment, **row}
                              for row in read_table(exception_path))
        failed_path = run / experiment / "tables/failed.csv"
        if failed_path.is_file():
            failures.extend({
                "sample_id": row.get("sample_id", ""),
                "stage": f"{experiment}:{row.get('stage', '')}",
                "reason": row.get("reason", ""),
                "affects_downstream": row.get("affects_downstream", ""),
            } for row in read_table(failed_path))
    upstream_exceptions_path = fusion / "tables/exceptions.csv"
    upstream_exceptions = read_table(upstream_exceptions_path) if upstream_exceptions_path.is_file() else []
    exceptions.extend({"source_experiment": "EXP12", **row} for row in upstream_exceptions)
    vectors, missing = write_feature_vectors(destination, rows, features, masks, whitelist)
    schema = write_schema(destination, features, models, masks, ring_rows, branch_rows, sample_rows)
    bootstrap = read_table(fusion / "tables/pca_bootstrap.csv") if (
        fusion / "tables/pca_bootstrap.csv").is_file() else []
    clipping = read_table(fusion / "tables/clipping.csv") if (
        fusion / "tables/clipping.csv").is_file() else []
    claims, non_claims = build_claims(
        rows, features, evidence, candidates, prediction_rows, models,
        bootstrap, clipping, upstream_exceptions)
    write_json(destination / "claims.json", {
        "title": TITLE, "status": "training_page_exploratory",
        "claims": claims, "non_claims": non_claims,
        "not_tested": ["five held-out pages", "other courses", "other writers",
                       "generation", "stroke order", "speed", "pressure"],
    })
    plan = build_validation_plan(run, destination, rows, candidates, prediction_rows, evidence)
    make_profile_figure(destination, evidence, candidates, models, claims)
    table(destination / "tables/failed.csv", failures,
          ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", exceptions,
          ["sample_id", "kind", "description", "action", "source_experiment"])
    stable_global = sum(feature_definition(row["feature"])["family"] not in
                        ("局部曲率", "局部弯曲", "局部方向", "局部宽度") for row in candidates)
    candidate_lines = []
    for claim in claims:
        if claim["status"] != "training_stable_candidate":
            continue
        estimates = claim["estimate_and_interval"]
        candidate_lines.append(
            f"- **{claim['id']} `{claim['feature']}`**（{claim['family']}）："
            f"{claim['mathematical_definition']} 支持为 {claim['support']['pages']} 页、"
            f"{claim['support']['labels']} 标签、{claim['support']['samples']} 样本。"
            f"扰动 {estimates['same_sample_perturbation_median_scaled']:.3g}，"
            f"同字跨页 {estimates['same_label_cross_page_median_scaled']:.3g}；"
            f"标签中心 MAD 的 95% 区间为 {estimates['mad_of_label_centres_ci95']}"
            f"（{estimates['bootstrap_tier']}，{estimates['bootstrap_valid_runs']} 次有效）。"
            f"代表例 {[item['sample_id'] for item in claim['representative_examples']]}；"
            f"反例 {[item['sample_id'] for item in claim['counterexamples'][:3]]}。")
    model_lines = []
    for group, model in sorted(models.items()):
        parameters = model["parameters"]
        model_lines.append(
            f"- `{group}`：{parameters['train_samples']} 例、{len(parameters['train_pages'])} 页、"
            f"{parameters['train_labels']} 标签、{len(model['feature_names'])} 特征；"
            f"PC1/PC2 解释比例 {parameters['explained_ratio'][0]:.4f}/"
            f"{parameters['explained_ratio'][1] if len(parameters['explained_ratio']) > 1 else float('nan'):.4f}。")
    report = f"""# {TITLE}

## 首屏：范围、结果与未验证项

- 数据范围为 `{run.name}` 的 **{len(rows)} 个训练样本、{len({row['page_id'] for row in rows})} 页、{len({row['label'] for row in rows})} 个标签、{len(features)} 项数值特征**。留出页仅登记元数据，未计算特征、未选择示例、未拟合参数。
- 预设筛选得到 **{len(candidates)} 列训练页稳定候选**，其中整体几何或结构 {stable_global} 个、局部笔画 {len(candidates) - stable_global} 个。完整 PCA 组为 {sorted(models) or '无'}。
- 稳定只表示当前本人样本中的测量与重复性，**没有人群独有性对照**。{len(non_claims)} 项特征未入选不等于被证明不稳定，逐项原因见 `claims.json`。
- 留出页、跨课程、其他书写者、生成能力、笔顺、速度和压力均未验证。平均曲线和 PCA 得分是统计表示，不是真实书写轨迹。

## 估计量与证据

对连续量，同标签中心预测误差为 `|x−c_label|/s_label`；圆量使用模 π（度数列模 180°）最短角差，离散拓扑另报众数一致率，验证计划使用原始绝对误差。中心为页中位数的中位数，页等权。扰动、同字跨页和异字同页是三种不同比较，不合成为总分。两项筛选距离均除以合格标签中非零稳健尺度的中位数，阈值均为 1。扰动先按方法取有效样本绝对差的中位数，再对方法取中位数。详见 [分方法配对](../exp12_fusion/tables/perturbation_summary.csv)。

同一拓扑量可来自多个算法列。连通分量、孔洞和分叉像素按各自定义合并解读。计数的中位差为零允许大量个例发生变化。零尺度组不参加标准化误差比较。调试区间仅用于描述。各 PCA 组采用不同完整案例，不能把解释比例差异全部归因于特征选择。

{chr(10).join(candidate_lines) if candidate_lines else '当前没有特征同时满足覆盖与稳定性筛选，结论为“证据不足”。'}

每条结论的数学定义、估计量、区间、页数、标签数、样本数、代表例、反例和敏感性见 `claims.json`。标签中心 MAD 的区间不能解释为辨识力区间。

## 整体与局部模型

{chr(10).join(model_lines) if model_lines else '没有可用的全训练 PCA 组，失败见 `tables/failed.csv`。'}

模型逐折重采样稳定性、截尾样本和载荷保存在 `../exp12_fusion/`。连续页面变化不硬解释为书写状态；标签方差高也不表示个人独特。

## 反例与解释边界

- 每个稳定候选的最大训练折误差样本均列在 `claims.json`，未因图形美观删除离群点。
- 缺失掩码为 True 时原始向量保持 NaN。零尺度残差置零仅是 PCA 口径，原始测量值不变。
- 页面效应可能混入章节、笔具、纸张、扫描、阈值和抽样差异，不作心理或生理解释。
- 退化环、不可用曲率和上游模型失败保留在 `tables/exceptions.csv` 与 `tables/failed.csv`。

## 特征接口与封版

- `schema.json` 给定字段顺序、缺失含义、变长环和分支外键；`arrays/vectors.npz` 保存原始值、训练标签标准化值及逐组全局对照。
- `normalization.json`、`tables/normalization_centres.csv` 和 `tables/global_normalization.csv` 保存全训练与每折中心、尺度、零尺度和页中位数。以后留出验证只应用 `full_train` 参数。
- `tables/sample_index.csv`、`tables/ring_index.csv`、`tables/branch_index.csv` 共索引 {len(sample_rows)} 例、{len(ring_rows)} 环、{len(branch_rows)} 分支。
- `../validation/validation_plan.json` 已锁定 {len(plan['candidates'])} 个候选，其中 {plan['confirmatory_family_size']} 个进入确认性家族；**验证未执行**。
- `../validation/locked_files.csv` 与 `../validation/lock.json` 锁定计划、训练模型、配置和上游完成标记的传递哈希。`verify_lock(run)` 可复核。

## 图表与复现

![训练页数学画像总览](figures/profile.png)

总览图来源见 `figures/profile.json`。已有证据图按相对链接引用：
[覆盖图](../exp12_fusion/figures/coverage.png)、
[预测误差图](../exp12_fusion/figures/prediction_errors.png)、
[区间图](../exp12_fusion/figures/intervals.png)、
[消融图](../exp12_fusion/figures/ablation.png)、
[载荷图](../exp12_fusion/figures/loadings.png) 和
[稳定性图](../exp12_fusion/figures/stability.png)。

`python -m src.profile_experiments exp14 <run>`，或 `python -m src.profile_profile <run>`。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {
        "status": "passed", "title": TITLE, "train_samples": len(rows),
        "train_pages": len({row["page_id"] for row in rows}),
        "train_labels": len({row["label"] for row in rows}), "features": len(features),
        "stable_candidates": len(candidates), "claims": len(claims),
        "non_claims": len(non_claims), "model_groups": sorted(models),
        "normalization_folds": len(read(destination / "normalization.json")["folds"]),
        "ring_index_rows": len(ring_rows), "branch_index_rows": len(branch_rows),
        "raw_missing_entries": int(missing.sum()), "failed_rows": len(failures),
        "exception_rows": len(exceptions), "validation_executed": False,
        "holdout_features_analyzed": 0, "vector_shape": list(vectors["values"].shape),
        "evidence_sha256": digest(fusion / "tables/feature_evidence.csv"),
        "claims_sha256": digest(destination / "claims.json"),
    }
    write_json(destination / "checks.json", checks)
    lock = lock_release(run, destination)
    # The same checks object is rewritten verbatim by finish_experiment; all locked
    # profile files therefore remain byte-identical. done.json is outside the lock.
    finish_experiment(run, destination, checks, [
        fusion / "done.json", fusion / "tables/feature_evidence.csv",
        fusion / "tables/sample_features.csv", run / "inputs/train_ids.csv",
        run / "config.json", run / "validation/validation_plan.json",
        run / "validation/lock.json",
    ])
    verify_lock(run)
    print(json.dumps({"exp14": str(destination), "stable_candidates": len(candidates),
                      "locked_files": lock["locked_file_count"],
                      "validation_executed": False}, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    arguments = parser.parse_args()
    run(arguments.run)
