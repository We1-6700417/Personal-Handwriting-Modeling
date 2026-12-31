"""EXP06–09 runners for local branch geometry on the training pages."""
from collections import defaultdict
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .profile_common import (iter_training, prepare_experiment, finish_experiment, table,
                             read_table, read, write_json, digest, save_figure)
from .profile_curves import (prepare_branch, curvature_metrics, orientation_metrics,
                             bending_metrics, distance_width, attach_width, width_metrics,
                             estimate_noise_floor, estimate_width_bias, integration_weights)

SIGMAS = (1.0, 1.5, 2.5)
PRIMARY = 1.5
RELATIVE = "relative_width"
IDENTITY = ("sample_id", "page_id", "character_label", "character_type", "split")


def identity(row):
    return {key: row[key] for key in IDENTITY}


def scalar_fields(mapping):
    return {key: value for key, value in mapping.items()
            if value is None or isinstance(value, (str, int, float, bool, np.number))}


def array_key(branch_id, sigma):
    return f"branch{branch_id}" if sigma == PRIMARY else f"branch{branch_id}_sigma{sigma}"


def store_prepared(arrays, prepared, branch_id, sigma):
    prefix = array_key(branch_id, sigma)
    for name in ("s", "points", "source_points", "tangent", "normal", "kappa",
                 "speed", "valid", "closed", "step", "raw_length", "trim_open",
                 "width", "width_valid", "width_sample_coordinates"):
        if name in prepared:
            arrays[f"{prefix}_{name}"] = prepared[name]
    arrays[f"{prefix}_sigma_samples"] = np.asarray(prepared["sigma_samples"])
    arrays[f"{prefix}_coordinate_transform"] = np.asarray(prepared["coordinate_transform"])


def load_prepared(data, branch_id):
    prefix = f"branch{branch_id}"
    return {name: data[f"{prefix}_{name}"] for name in
            ("s", "points", "source_points", "tangent", "normal", "kappa",
             "speed", "valid", "closed", "step", "raw_length", "trim_open")}


def select_examples(rows, limit=12, seed=59):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["character_type"]].append(row)
    quota = max(1, limit // max(1, len(groups)))
    chosen = []
    for kind in sorted(groups):
        groups[kind].sort(key=lambda row: (row["page_id"], row["raw_length"], row["sample_id"]))
        index = rng.choice(len(groups[kind]), size=min(quota, len(groups[kind])), replace=False)
        chosen.extend(groups[kind][int(item)] for item in index)
    return chosen[:limit]


def compare_scale_curves(scales):
    """Interpolate all scales to the primary valid arc, excluding any gap."""
    primary = scales[PRIMARY]
    queries = primary["s"][primary["valid"]]
    if not len(queries):
        return None, {}
    common = np.ones(len(queries), dtype=bool)
    interpolated = {}
    for sigma, prepared in scales.items():
        inside = ((queries >= prepared["s"].min()) &
                  (queries <= prepared["s"].max()))
        valid = np.interp(queries, prepared["s"], prepared["valid"].astype(float),
                          left=0.0, right=0.0) > .5
        kappa = np.interp(queries, prepared["s"], prepared["kappa"],
                          left=np.nan, right=np.nan)
        common &= inside & valid & np.isfinite(kappa)
        interpolated[sigma] = kappa
    if not common.any():
        return None, {}
    intervals = np.diff(queries)
    common_length = (float(intervals[common[:-1] & common[1:]].sum())
                     if len(intervals) else 0.0)
    return common, {"queries": queries[common], "common_length": common_length,
                    **{f"kappa_{sigma}": interpolated[sigma][common]
                       for sigma in scales}}


def plot_frenet(destination, examples, masks, source_arrays):
    """Render the six prespecified examples without recomputing their curves."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, row in zip(axes.ravel(), examples[:6]):
        prepared = load_prepared(source_arrays[row["sample_id"]], row["branch_id"])
        valid = prepared["valid"]
        stride = max(1, len(valid) // 12)
        indices = np.flatnonzero(valid)[::stride]
        points = prepared["points"][indices]
        mask = masks[row["sample_id"]]
        axis.imshow(mask, cmap="gray_r", origin="lower",
                    extent=(-.5, mask.shape[1] - .5, -mask.shape[0] + .5, .5))
        axis.quiver(points[:, 0], points[:, 1], prepared["tangent"][indices, 0],
                    prepared["tangent"][indices, 1], angles="xy", scale_units="xy",
                    scale=1/12, width=.004, color="#1f77b4", label="T")
        axis.quiver(points[:, 0], points[:, 1], prepared["normal"][indices, 0],
                    prepared["normal"][indices, 1], angles="xy", scale_units="xy",
                    scale=1/12, width=.004, color="#d62728", label="N")
        axis.set_title(f"{row['sample_id']} / {row['branch_id']}", fontsize=7)
        axis.set_axis_off()
    fig.suptitle("Frenet tangent (blue) and normal (red); arrow length 12 px", y=.995)
    fig.legend(handles=[
        Line2D([0], [0], color="#1f77b4", lw=1.5, label="T tangent"),
        Line2D([0], [0], color="#d62728", lw=1.5, label="N normal"),
    ], loc="upper center", bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    save_figure(fig, destination / "figures/frenet.png", {
        "samples": [{"sample_id": row["sample_id"], "branch_id": row["branch_id"]} for row in examples[:6]],
        "arrows": "at most 12 valid samples per branch; 12 px arrow length; display direction is not writing order"})


def run06(run):
    run = Path(run)
    destination = prepare_experiment(run, "exp06_curvature")
    if not (run / "exp05_topology/done.json").is_file():
        raise ValueError("EXP05 must pass first")
    branches = read_table(run / "exp05_topology/tables/branches.csv")
    pruning = {(row["sample_id"], row["edge_id"]): row["pruned"]
               for row in read_table(run / "exp05_topology/tables/edges.csv")}
    grouped = defaultdict(list)
    for row in branches:
        grouped[row["sample_id"]].append(row)
    metrics, comparisons, index_rows, failures, exceptions = [], [], [], [], []
    noise = {str(sigma): estimate_noise_floor(sigma=sigma) for sigma in SIGMAS}
    relative_noise = {}
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        if sid not in grouped:
            continue
        with np.load(run / grouped[sid][0]["array_path"]) as source:
            arrays = {}
            prepared_branches = {}
            junction = source["junction_mask"]
            width_model = distance_width(mask, junction_mask=junction)
            for branch in grouped[sid]:
                bid = int(branch["branch_id"])
                path = source[branch["points_key"]]
                prepared_branches[bid] = {}
                for sigma in SIGMAS:
                    try:
                        prepared = prepare_branch(path, step=1.0, sigma=sigma,
                                                  min_length=12.0, trim_open=3)
                        if prepared is not None:
                            prepared = attach_width(prepared, mask, width_model=width_model)
                    except ValueError as error:
                        failures.append({"sample_id": sid, "stage": "curvature_preparation",
                                         "reason": f"branch {bid}, sigma {sigma}: {error}",
                                         "affects_downstream": "this branch/scale only"})
                        continue
                    if prepared is None:
                        metrics.append({**identity(branch), "branch_id": bid,
                                        "sigma": sigma, "scale_kind": "fixed", "status": "short_or_invalid",
                                        "raw_length": float(branch["length_px"]),
                                        "pruned": pruning[sid, str(bid)]})
                        exceptions.append({"sample_id": sid, "kind": "short_or_invalid_branch",
                                           "description": f"branch {bid}, sigma {sigma}",
                                           "action": "exclude this branch/scale only"})
                        continue
                    store_prepared(arrays, prepared, bid, sigma)
                    values = curvature_metrics(prepared, deadband=noise[str(sigma)]["deadband"],
                                               min_peak_separation=2.0)
                    arrays[f"{array_key(bid, sigma)}_sign_change_positions"] = values.pop("sign_change_positions")
                    valid = prepared["valid"]
                    usable = values["valid_length"] > 0
                    if not usable:
                        exceptions.append({"sample_id": sid, "kind": "no_valid_curvature_arc",
                                           "description": f"branch {bid}, sigma {sigma}",
                                           "action": "exclude this branch/scale from downstream"})
                    tangent_error = float(np.max(np.abs(np.linalg.norm(prepared["tangent"][valid], axis=1) - 1))) if valid.any() else None
                    normal_norm_error = float(np.max(np.abs(np.linalg.norm(prepared["normal"][valid], axis=1) - 1))) if valid.any() else None
                    perpendicular = float(np.max(np.abs(np.sum(prepared["tangent"][valid] * prepared["normal"][valid], axis=1)))) if valid.any() else None
                    row = {**identity(branch), "branch_id": bid, "sigma": sigma,
                           "scale_kind": "fixed", "status": "ok" if usable else "no_valid_arc",
                           "closed": bool(prepared["closed"]),
                           "raw_length": prepared["raw_length"], "pruned": pruning[sid, str(bid)],
                           **scalar_fields(values), "tangent_norm_max_error": tangent_error,
                           "normal_norm_max_error": normal_norm_error,
                           "normal_perpendicular_max_error": perpendicular}
                    metrics.append(row)
                    if usable:
                        prepared_branches[bid][sigma] = prepared
                if PRIMARY in prepared_branches[bid]:
                    primary = prepared_branches[bid][PRIMARY]
                    selected_width = primary["width"][primary["width_valid"]]
                    median_width = float(np.nanmedian(selected_width)) if len(selected_width) else None
                    if median_width is not None and np.isfinite(median_width) and median_width > 0:
                        actual_sigma = PRIMARY * median_width
                        quantized_sigma = max(.25, round(actual_sigma * 2) / 2)
                        noise_key = f"relative_{quantized_sigma:g}"
                        if noise_key not in noise:
                            noise[noise_key] = estimate_noise_floor(sigma=quantized_sigma)
                        relative_noise[str(actual_sigma)] = {
                            "branch_median_width_px": median_width,
                            "noise_sigma_px_sample": quantized_sigma,
                            **noise[noise_key]}
                        try:
                            prepared = prepare_branch(path, step=1.0, sigma=actual_sigma,
                                                      min_length=12.0, trim_open=3)
                            if prepared is not None:
                                prepared = attach_width(prepared, mask, width_model=width_model)
                        except ValueError as error:
                            failures.append({"sample_id": sid, "stage": "relative_curvature",
                                             "reason": f"branch {bid}: {error}",
                                             "affects_downstream": "relative scale only"})
                            prepared = None
                        if prepared is None:
                            exceptions.append({"sample_id": sid, "kind": "short_or_invalid_relative_branch",
                                               "description": f"branch {bid}, sigma {actual_sigma}",
                                               "action": "exclude relative scale only"})
                        else:
                            store_prepared(arrays, prepared, bid, RELATIVE)
                            values = curvature_metrics(
                                prepared, deadband=noise[noise_key]["deadband"],
                                min_peak_separation=2.0)
                            arrays[f"{array_key(bid, RELATIVE)}_sign_change_positions"] = values.pop("sign_change_positions")
                            usable = values["valid_length"] > 0
                            if not usable:
                                exceptions.append({"sample_id": sid, "kind": "no_valid_relative_arc",
                                                   "description": f"branch {bid}, sigma {actual_sigma}",
                                                   "action": "exclude relative scale only"})
                            metrics.append({**identity(branch), "branch_id": bid,
                                            "sigma": actual_sigma, "scale_kind": RELATIVE,
                                            "status": "ok" if usable else "no_valid_arc",
                                            "closed": bool(prepared["closed"]),
                                            "raw_length": prepared["raw_length"],
                                            "pruned": pruning[sid, str(bid)],
                                            "reference_median_width_px": median_width,
                                            "noise_sigma_px_sample": quantized_sigma,
                                            **scalar_fields(values)})
            for bid, scales in prepared_branches.items():
                if len(scales) != len(SIGMAS):
                    continue
                common, compared = compare_scale_curves(scales)
                if common is None:
                    comparisons.append({"sample_id": sid, "branch_id": bid,
                                        "status": "no_common_valid_samples"})
                    continue
                branch_meta = grouped[sid][0]
                row = {"sample_id": sid, "page_id": meta["page_id"],
                       "character_label": meta["character_label"],
                       "character_type": meta["character_type"], "branch_id": bid,
                       "status": "ok", "common_samples": int(compared["queries"].size),
                       "common_length": compared["common_length"]}
                for sigma in SIGMAS:
                    kappa = compared[f"kappa_{sigma}"]
                    row[f"common_kappa_rms_sigma{sigma}"] = float(np.sqrt(np.mean(kappa ** 2)))
                    row[f"common_abs_kappa_median_sigma{sigma}"] = float(np.median(np.abs(kappa)))
                comparisons.append(row)
            array_path = destination / "arrays" / f"{sid}.npz"
            np.savez_compressed(array_path, **arrays)
            index_rows.append({"sample_id": sid, "array_path": array_path.relative_to(run).as_posix(),
                               "branch_ids": json.dumps(sorted(
                                   bid for bid, scales in prepared_branches.items() if PRIMARY in scales)),
                               "array_keys": json.dumps(list(arrays))})
    table(destination / "tables/branch_metrics.csv", metrics)
    table(destination / "tables/smoothing.csv", [
        {key: value for key, value in row.items() if key != "status" or row["status"] == "ok"
        or row["status"] == "no_common_valid_samples"} for row in comparisons])
    table(destination / "tables/scale_comparison.csv", comparisons)
    table(destination / "tables/array_index.csv", index_rows)
    table(destination / "tables/failed.csv", failures, ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", exceptions, ["sample_id", "kind", "description", "action"])
    write_json(destination / "noise_floor.json", noise)
    write_json(destination / "relative_noise.json", relative_noise)
    primary = [row for row in metrics if row["sigma"] == PRIMARY
               and row["scale_kind"] == "fixed" and row["status"] == "ok"]
    examples = select_examples(primary, 12)
    wanted = {row["sample_id"] for row in examples}
    masks, source_arrays = {}, {}
    for meta, mask in iter_training(run):
        if meta["sample_id"] in wanted:
            masks[meta["sample_id"]] = mask
    for sid in wanted:
        with np.load(destination / "arrays" / f"{sid}.npz") as data:
            source_arrays[sid] = {key: data[key].copy() for key in data.files}
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for axis, row in zip(axes.ravel(), examples):
        sid, bid = row["sample_id"], row["branch_id"]
        prepared = load_prepared(source_arrays[sid], bid)
        axis.imshow(masks[sid], cmap="gray_r", origin="lower",
                    extent=(-.5, masks[sid].shape[1] - .5,
                            -masks[sid].shape[0] + .5, .5))
        valid = prepared["valid"]
        points = prepared["points"][valid]
        color = np.abs(prepared["kappa"][valid])
        scatter = axis.scatter(points[:, 0], points[:, 1], c=color, s=8, cmap="viridis")
        axis.set_axis_off()
        axis.set_title(f"{sid}\nbranch {bid}", fontsize=7)
        fig.colorbar(scatter, ax=axis, fraction=.04, label="|kappa| (px^-1)")
    fig.suptitle("Branch curvature in image coordinates; no writing direction inferred")
    fig.tight_layout()
    for axis in axes.ravel()[len(examples):]:
        axis.axis("off")
    save_figure(fig, destination / "figures/curvature_map.png", {
        "samples": [{"sample_id": row["sample_id"], "branch_id": row["branch_id"]} for row in examples],
        "selection": "seed 59 within character type; valid primary-scale branches",
        "coordinate_transform": "math=(x,-y); display inverse=(x,-y)"})
    plot_frenet(destination, examples, masks, source_arrays)
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for axis, row in zip(axes.ravel(), examples):
        sid, bid = row["sample_id"], row["branch_id"]
        for sigma in SIGMAS:
            prefix = array_key(bid, sigma)
            data = source_arrays[sid]
            valid = data[f"{prefix}_valid"]
            arc = data[f"{prefix}_s"]
            kappa = data[f"{prefix}_kappa"].copy()
            kappa[~valid] = np.nan
            axis.plot(arc / max(data[f"{prefix}_raw_length"], 1e-12), kappa, label=f"sigma={sigma}")
        axis.set(xlabel="s / raw length", ylabel="kappa (px^-1)", title=f"{sid} / {bid}")
        axis.legend(fontsize=7)
    fig.tight_layout()
    for axis in axes.ravel()[len(examples):]:
        axis.axis("off")
    save_figure(fig, destination / "figures/curvature_scales.png", {
        "samples": [{"sample_id": row["sample_id"], "branch_id": row["branch_id"]} for row in examples],
        "sigmas": SIGMAS, "invalid_samples": "NaN gaps; no interpolation"})
    medians = {str(sigma): float(np.median([row["kappa_rms"] for row in metrics
                                             if row["sigma"] == sigma and row["scale_kind"] == "fixed"
                                             and row["status"] == "ok"
                                             and row["kappa_rms"] is not None]))
               for sigma in SIGMAS}
    relative = [row for row in metrics if row.get("scale_kind") == RELATIVE and row["status"] == "ok"]
    relative_median_sigma = (float(np.median([row["sigma"] for row in relative]))
                             if relative else None)
    report = f"""# EXP06 曲率与 Frenet 标架

分支×尺度记录 {len(metrics)} 行，主尺度可用 {len(primary)} 条，短或无效 {len(exceptions)} 条。
当前噪声底线 {noise[str(PRIMARY)]}。曲率符号只对当前遍历和数学坐标有效，不代表笔顺。
各尺度原始 RMS 中位数 {medians}；共同有效样本上的比较另存 `scale_comparison.csv`，不能直接比较不同有效区间的原始量。
相对笔宽尺度按 σ=1.5×主分支中位宽度计算，可用 {len(relative)} 条，σ 中位数 {relative_median_sigma}；逐分支参数在 `branch_metrics.csv`，噪声模拟汇总在 `relative_noise.json`。

交点由图分支分割保留，未把整字骨架强视为单条曲线。开放端各去 3 个样本，闭环采用周期边界。
图表样本按类型和种子 59 选取，全部 ID 在同名 JSON。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "input_branches": len(branches),
              "metric_rows": len(metrics), "primary_usable": len(primary),
              "short_or_invalid": len(exceptions), "processing_failures": len(failures),
              "noise_floor_primary": noise[str(PRIMARY)],
              "relative_usable": len(relative), "relative_median_sigma": relative_median_sigma,
              "metrics_sha256": digest(destination / "tables/branch_metrics.csv")}
    finish_experiment(run, destination, checks, [run / "exp05_topology/tables/branches.csv"])


def direction_window_metrics(angles, weights):
    """预设横竖 ±20° 条件方向及其覆盖率，不用于校正主方向。"""
    total = float(weights.sum())
    if total <= 0:
        return {name: None for name in (
            "horizontal_coverage", "vertical_coverage", "outside_window_coverage",
            "horizontal_conditional_resultant_2", "vertical_conditional_resultant_2",
            "horizontal_conditional_direction", "vertical_conditional_direction")}
    horizontal = np.abs((angles + np.pi / 2) % np.pi - np.pi / 2) <= np.deg2rad(20)
    vertical = np.abs((angles - np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2) <= np.deg2rad(20)
    result = {"horizontal_coverage": float(weights[horizontal].sum() / total),
              "vertical_coverage": float(weights[vertical].sum() / total),
              "outside_window_coverage": float(weights[~(horizontal | vertical)].sum() / total)}
    for name, selected in (("horizontal", horizontal), ("vertical", vertical)):
        mass = float(weights[selected].sum())
        moment = (np.sum(weights[selected] * np.exp(2j * angles[selected])) / mass
                  if mass > 0 else None)
        result[name + "_conditional_resultant_2"] = float(abs(moment)) if moment is not None else None
        result[name + "_conditional_direction"] = (
            float(.5 * np.angle(moment) % np.pi)
            if moment is not None and abs(moment) >= .1 else None)
    return result


def aggregate_orientation(prepared_list, bins=18, bin_offset=0.0):
    angles, weights = [], []
    for prepared in prepared_list:
        weight = integration_weights(prepared["valid"], prepared["step"], prepared["closed"])
        selected = weight > 0
        angles.append(np.arctan2(prepared["tangent"][selected, 1],
                                 prepared["tangent"][selected, 0]) % np.pi)
        weights.append(weight[selected])
    angles, weights = np.concatenate(angles), np.concatenate(weights)
    total = float(weights.sum())
    if total <= 0:
        return {"coverage": 0.0, "valid_arc_length": 0.0,
                "resultant_2": None, "dominant_direction": None,
                "direction_entropy": None,
                **direction_window_metrics(angles, weights)}
    moments = {order: np.sum(weights * np.exp(2j * order * angles)) / total
               for order in (1, 2, 3)}
    histogram, _ = np.histogram((angles / np.pi + bin_offset) % 1,
                                bins=bins, range=(0, 1), weights=weights)
    histogram = histogram / total
    positive = histogram[histogram > 0]
    entropy = float(-(positive * np.log(positive)).sum())
    dominant = (0.5 * np.angle(moments[1]) % np.pi
                if abs(moments[1]) >= 0.1 else None)
    return {"coverage": total, "valid_arc_length": total,
            "resultant_2": float(abs(moments[1])),
            "resultant_4": float(abs(moments[2])), "resultant_6": float(abs(moments[3])),
            "dominant_direction": dominant, "direction_entropy": entropy,
            "normalized_direction_entropy": entropy / np.log(bins),
            **direction_window_metrics(angles, weights)}


def circular_difference(first, second):
    if first in ("", None) or second in ("", None):
        return None
    return float(abs((float(first) - float(second) + np.pi / 2) % np.pi - np.pi / 2))


def run07(run):
    run = Path(run)
    destination = prepare_experiment(run, "exp07_orientation")
    if not (run / "exp06_curvature/done.json").is_file():
        raise ValueError("EXP06 must pass first")
    index_rows = read_table(run / "exp06_curvature/tables/array_index.csv")
    branch_rows = read_table(run / "exp06_curvature/tables/branch_metrics.csv")
    branch_rows = [row for row in branch_rows if row["scale_kind"] == "fixed"
                   and float(row["sigma"]) == PRIMARY]
    metadata = {(row["sample_id"], row["branch_id"]): row for row in branch_rows}
    orientation, histograms, sensitivity, samples, failures = [], [], [], [], []
    orientation_exceptions = []
    orientation_by_sid = defaultdict(list)
    for item in index_rows:
        sid = item["sample_id"]
        with np.load(run / item["array_path"]) as data:
            arrays = {}
            prepared_list = []
            for bid in json.loads(item["branch_ids"]):
                prepared = load_prepared(data, bid)
                arc_weight = integration_weights(prepared["valid"], prepared["step"], prepared["closed"]).sum()
                if arc_weight <= 0:
                    failures.append({"sample_id": sid, "stage": "orientation",
                                     "reason": f"branch {bid}: no valid tangent arc",
                                     "affects_downstream": "this branch only"})
                    continue
                prepared_list.append(prepared)
                primary_by_branch = {}
                for bins, offset in ((18, 0.0), (36, 0.0), (18, 0.5)):
                    values = orientation_metrics(prepared, bins=bins, bin_offset=offset)
                    histogram = values.pop("histogram")
                    edges = values.pop("bin_edges")
                    weights = integration_weights(prepared["valid"], prepared["step"], prepared["closed"])
                    selected = weights > 0
                    angles = np.arctan2(prepared["tangent"][selected, 1],
                                        prepared["tangent"][selected, 0]) % np.pi
                    values.update(direction_window_metrics(angles, weights[selected]))
                    values["valid_arc_length"] = float(arc_weight)
                    key = f"branch{bid}_hist_b{bins}_o{offset}"
                    arrays[key] = histogram
                    arrays[key + "_edges"] = edges
                    meta = metadata[sid, str(bid)]
                    row = {**identity(meta), "branch_id": bid, "bins": bins,
                           "bin_offset": offset, **scalar_fields(values)}
                    histograms.append(row)
                    if bins == 18 and offset == 0:
                        orientation.append(row)
                        orientation_by_sid[sid].append(row)
                        primary_by_branch[bid] = row
                    elif primary_by_branch.get(bid):
                        primary = primary_by_branch[bid]
                        comparison = row
                        entropy_difference = (comparison["direction_entropy"] - primary["direction_entropy"]
                                              if comparison["direction_entropy"] is not None
                                              and primary["direction_entropy"] is not None else None)
                        resultant_difference = (comparison["resultant_2"] - primary["resultant_2"]
                                                if comparison["resultant_2"] is not None
                                                and primary["resultant_2"] is not None else None)
                        sensitivity.append({"sample_id": sid, "bins": bins, "bin_offset": offset,
                                            "branch_id": bid,
                                            "dominant_circular_difference": circular_difference(
                                                primary["dominant_direction"], comparison["dominant_direction"]),
                                            "entropy_difference": entropy_difference,
                                            "resultant_2_difference": resultant_difference})
            if prepared_list:
                aggregated = aggregate_orientation(prepared_list, bins=18)
                meta = metadata[sid, str(json.loads(item["branch_ids"])[0])]
                branch_orientation = orientation_by_sid[sid]
                representative = (max(branch_orientation, key=lambda row: row["valid_arc_length"])
                                  if branch_orientation else None)
                samples.append({**identity(meta), "representative_branch_id":
                                representative["branch_id"] if representative else None, **aggregated})
            else:
                orientation_exceptions.append({
                    "sample_id": sid, "kind": "no_usable_primary_branch",
                    "description": "EXP06 provides no valid primary branch for this sample",
                    "action": "exclude this sample from orientation; retain upstream status"})
            array_path = destination / "arrays" / f"{sid}.npz"
            np.savez_compressed(array_path, **arrays)
    table(destination / "tables/orientation.csv", orientation)
    table(destination / "tables/histograms.csv", histograms)
    table(destination / "tables/angle_sensitivity.csv", sensitivity)
    table(destination / "tables/sample_orientation.csv", samples)
    grouped = defaultdict(list)
    for row in samples:
        grouped[row["character_label"], row["page_id"]].append(row)
    label_page = []
    for (label, page), values in sorted(grouped.items()):
        row = {"label": label, "page_id": page, "samples": len(values)}
        for metric in ("resultant_2", "resultant_4", "direction_entropy", "normalized_direction_entropy",
                       "horizontal_coverage", "vertical_coverage", "outside_window_coverage"):
            numbers = [item[metric] for item in values if item[metric] is not None]
            row[metric + "_median"] = float(np.median(numbers)) if numbers else None
        label_page.append(row)
    table(destination / "tables/label_page.csv", label_page)
    table(destination / "tables/failed.csv", failures, ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", orientation_exceptions,
          ["sample_id", "kind", "description", "action"])
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    rng = np.random.default_rng(59)
    groups = defaultdict(list)
    for row in samples:
        if row["resultant_2"] is not None:
            groups[row["character_type"]].append(row)
    chosen = []
    for kind in sorted(groups):
        groups[kind].sort(key=lambda row: row["sample_id"])
        chosen.extend(rng.choice(groups[kind], size=min(3, len(groups[kind])), replace=False).tolist())
    chosen = chosen[:12]
    fig, axes = plt.subplots(2, 6, figsize=(15, 6), subplot_kw={"projection": "polar"})
    for axis, row in zip(axes.ravel(), chosen):
        with np.load(destination / "arrays" / f"{row['sample_id']}.npz") as data:
            bid = row["representative_branch_id"]
            histogram = data[f"branch{bid}_hist_b18_o0.0"]
            edges = data[f"branch{bid}_hist_b18_o0.0_edges"]
        axis.bar(edges[:-1], histogram, width=np.diff(edges), align="edge")
        axis.set_yticklabels([])
        axis.set_title(f"{row['sample_id']}\n{row['character_label']}", fontsize=7)
    fig.suptitle("Primary branch tangent histograms; undirected modulo pi")
    fig.tight_layout()
    save_figure(fig, destination / "figures/rose.png", {
        "samples": [{"sample_id": row["sample_id"], "branch_id": row["representative_branch_id"]} for row in chosen],
        "selection": "up to 3 samples per type, seed 59; branch with greatest valid arc per sample",
        "aggregation": "branch arc length", "angle": "tangent modulo pi",
        "radial_scale": "automatic per subplot; radial tick labels suppressed"})
    pages = sorted({row["page_id"] for row in samples})
    candidates = ["流", "0", "2", "的", "中"]
    matrix = np.full((len(candidates), len(pages)), np.nan)
    for i, label in enumerate(candidates):
        for j, page in enumerate(pages):
            values = [row["resultant_2_median"] for row in label_page
                      if row["label"] == label and row["page_id"] == page
                      and row["resultant_2_median"] is not None]
            if values:
                matrix[i, j] = values[0]
    fig, axis = plt.subplots(figsize=(12, 5))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(pages)), [page[-2:] for page in pages])
    axis.set_yticks(range(len(candidates)), candidates)
    axis.set(xlabel="training page", title="Direction resultant |M2|")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    save_figure(fig, destination / "figures/direction_heatmap.png", {
        "labels": candidates, "pages": pages, "metric": "sample resultant_2 page median",
        "missing": "blank cells have no value"})
    page_rows = []
    for page in pages:
        values = [row for row in samples if row["page_id"] == page and row["dominant_direction"] is not None]
        angles = np.array([row["dominant_direction"] for row in values])
        weights = np.array([row["resultant_2"] for row in values])
        mean = 0.5 * np.angle(np.sum(weights * np.exp(2j * angles))) % np.pi if len(values) else None
        page_rows.append({"page_id": page, "samples_with_direction": len(values),
                          "resultant_weighted_direction_rad": mean,
                          "median_resultant_2": float(np.median(weights)) if len(values) else None})
    table(destination / "tables/page_offsets.csv", page_rows)
    fig, axis = plt.subplots(figsize=(10, 4))
    valid_pages = [row for row in page_rows if row["resultant_weighted_direction_rad"] is not None]
    axis.scatter([row["page_id"][-2:] for row in valid_pages],
                 np.degrees([row["resultant_weighted_direction_rad"] for row in valid_pages]),
                 c=[row["median_resultant_2"] for row in valid_pages], cmap="viridis")
    figure_colorbar = fig.colorbar(axis.collections[0], ax=axis)
    figure_colorbar.set_label("median |M2|")
    axis.set(xlabel="training page", ylabel="direction / degree (mod pi)",
             title="Page direction summaries; no skew correction applied")
    fig.tight_layout()
    save_figure(fig, destination / "figures/page_offsets.png", {
        "source": "exp07_orientation/tables/page_offsets.csv",
        "interpretation": "page summaries may include content, scanning and sampling differences"})
    report = f"""# EXP07 方向统计

主方向分支 {len(orientation)} 条，样本方向汇总 {len(samples)} 例，无可用主分支 {len(orientation_exceptions)} 例，有效分支内的弧段失败 {len(failures)} 条。18/36 箱和半箱偏移的对照保存在 `angle_sensitivity.csv`。
横竖附近各 ±20° 的条件方向、条件合向量及覆盖率单独保存；它们只作预设探索，未用于校正主方向。
每字先按弧长汇总，页内同标签等样本权、跨页等页权在 EXP12 实施。合向量过弱时不报告主方向，角差按模 π 最短差计算。

页面方向仅作独立描述，不用待测笔画角度校正自身，也不直接解释为页面偏斜或书写状态。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "branch_config_rows": len(histograms),
              "primary_branches": len(orientation), "sample_rows": len(samples),
              "samples_without_orientation": len(orientation_exceptions),
              "orientation_sha256": digest(destination / "tables/orientation.csv")}
    finish_experiment(run, destination, checks, [run / "exp06_curvature/tables/array_index.csv"])


def run08(run):
    run = Path(run)
    destination = prepare_experiment(run, "exp08_bending")
    if not (run / "exp06_curvature/done.json").is_file():
        raise ValueError("EXP06 must pass first")
    index_rows = read_table(run / "exp06_curvature/tables/array_index.csv")
    branch_rows = read_table(run / "exp06_curvature/tables/branch_metrics.csv")
    branch_rows = [row for row in branch_rows if row["scale_kind"] == "fixed"
                   and float(row["sigma"]) == PRIMARY]
    for row in branch_rows:
        row["raw_length"] = float(row["raw_length"])
    metadata = {(row["sample_id"], row["branch_id"]): row for row in branch_rows}
    source_branches = {(row["sample_id"], row["branch_id"]): row
                       for row in read_table(run / "exp05_topology/tables/branches.csv")}
    segments, energy, scale_errors, failures = [], [], [], []
    for item in index_rows:
        sid = item["sample_id"]
        with np.load(run / item["array_path"]) as data:
            for bid in json.loads(item["branch_ids"]):
                meta = metadata[sid, str(bid)]
                if meta["status"] != "ok":
                    continue
                prepared = load_prepared(data, bid)
                result = bending_metrics(prepared)
                if not result["segment_count"]:
                    failures.append({"sample_id": sid, "stage": "bending",
                                     "reason": "no continuous valid arc",
                                     "affects_downstream": "bending,curve_families"})
                    continue
                concentration = [segment["turn_concentration_top_10pct"] for segment in result["segments"]]
                lengths = [segment["length"] for segment in result["segments"]]
                usable = [(value, length) for value, length in zip(concentration, lengths)
                          if value is not None and length > 0]
                concentration_total = (float(np.average([value for value, _ in usable],
                                                       weights=[length for _, length in usable]))
                                       if usable else None)
                row = {**identity(meta), "branch_id": bid, "raw_length": meta["raw_length"],
                       **{key: value for key, value in result.items() if key != "segments"},
                       "arc_chord_ratio": (result["segments"][0]["chord_ratio"]
                                           if result["segment_count"] == 1 else None),
                       "turn_concentration_top_10pct": concentration_total}
                energy.append(row)
                for segment in result["segments"]:
                    segments.append({**identity(meta), "branch_id": bid, **segment})
    table(destination / "tables/segments.csv", segments)
    table(destination / "tables/branch_energy.csv", energy)
    table(destination / "tables/failed.csv", failures, ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", [], ["sample_id", "kind", "description", "action"])
    examples = select_examples(energy, 12)
    for row in examples:
        sid, bid = row["sample_id"], row["branch_id"]
        with np.load(run / "exp05_topology/arrays" / f"{sid}.npz") as data:
            source = source_branches[sid, str(bid)]
            path = data[source["points_key"]]
        baseline = None
        for scale in (1.0, 0.5, 2.0):
            try:
                prepared = prepare_branch(path * scale, step=scale, sigma=PRIMARY * scale,
                                          min_length=12 * scale, trim_open=3)
                result = bending_metrics(prepared)
                if not result["segment_count"]:
                    raise ValueError("no valid scaled arc")
                total = result["total_absolute_curvature"]
                bending = result["sum_bending_energy"]
                jerk = result["max_jerk_energy"]
                if scale == 1.0:
                    baseline = (total, bending, jerk)
                if baseline:
                    scale_errors.append({"sample_id": sid, "branch_id": bid, "scale": scale,
                                         "status": "ok",
                                         "total_absolute_curvature": total,
                                         "sum_bending_energy": bending,
                                         "max_jerk_energy": jerk,
                                         "curvature_relative_error": abs(total - baseline[0]) / max(abs(baseline[0]), 1e-12),
                                         "bending_relative_error": abs(bending - baseline[1]) / max(abs(baseline[1]), 1e-12),
                                         "jerk_relative_error": (abs(jerk - baseline[2]) / max(abs(baseline[2]), 1e-12)
                                                                 if jerk is not None and baseline[2] is not None else None)})
            except ValueError as error:
                scale_errors.append({"sample_id": sid, "branch_id": bid, "scale": scale,
                                     "status": str(error)})
    table(destination / "tables/scale_errors.csv", scale_errors)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for kind in sorted({row["character_type"] for row in energy}):
        subset = [row for row in energy if row["character_type"] == kind]
        axes[0].hist([row["total_absolute_curvature"] for row in subset], bins=30,
                     alpha=.45, label=kind, density=True)
        axes[1].hist([np.log10(np.maximum(row["sum_bending_energy"], 1e-12)) for row in subset],
                     bins=30, alpha=.45, label=kind, density=True)
    axes[0].set(xlabel="K = integral |kappa| ds", title="Total absolute curvature")
    axes[1].set(xlabel="log10 B", title="Bending energy")
    axes[0].legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/energy.png", {
        "source": "exp08_bending/tables/branch_energy.csv",
        "aggregation": "all valid branches, unweighted histogram"})
    fig, axis = plt.subplots(figsize=(7, 5))
    concentration_pairs = [(row["total_absolute_curvature"], row["turn_concentration_top_10pct"])
                           for row in energy if row["turn_concentration_top_10pct"] is not None]
    if concentration_pairs:
        axis.scatter([pair[0] for pair in concentration_pairs],
                     [pair[1] for pair in concentration_pairs], s=5, alpha=.3)
    axis.set(xlabel="K", ylabel="top 10% arc contribution", title="Turn concentration")
    fig.tight_layout()
    save_figure(fig, destination / "figures/turn_concentration.png", {
        "source": "exp08_bending/tables/branch_energy.csv",
        "note": "concentration is descriptive; branch segments remain separate"})
    report = f"""# EXP08 弯曲能量与连续性

有效分支 {len(energy)} 条，连续弧段 {len(segments)} 段，无有效弧段 {len(failures)} 条。
K、B、J 分别在连续有效弧段积分，未跨缺口插值。J 对平滑和噪声敏感，入模前须查看尺度与敏感性记录。
闭合曲线不计算弧弦比。选定分支在 0.5/1/2 倍坐标尺度下同步缩放步长和平滑尺度，误差见 `scale_errors.csv`。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "branches": len(energy), "segments": len(segments),
              "failed_branches": len(failures), "scale_error_rows": len(scale_errors),
              "energy_sha256": digest(destination / "tables/branch_energy.csv")}
    finish_experiment(run, destination, checks, [run / "exp06_curvature/tables/array_index.csv"])


def run09(run):
    run = Path(run)
    destination = prepare_experiment(run, "exp09_width")
    if not (run / "exp06_curvature/done.json").is_file():
        raise ValueError("EXP06 must pass first")
    index_rows = read_table(run / "exp06_curvature/tables/array_index.csv")
    index_by_sid = {row["sample_id"]: row for row in index_rows}
    branch_rows = read_table(run / "exp06_curvature/tables/branch_metrics.csv")
    branch_rows = [row for row in branch_rows if row["scale_kind"] == "fixed"
                   and float(row["sigma"]) == PRIMARY]
    for row in branch_rows:
        row["raw_length"] = float(row["raw_length"])
    metadata = {(row["sample_id"], row["branch_id"]): row for row in branch_rows}
    widths, correlations, failures = [], [], []
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        item = index_by_sid.get(sid)
        if item is None:
            continue
        with np.load(run / "exp05_topology/arrays" / f"{sid}.npz") as topology:
            junction = topology["junction_mask"]
        model = distance_width(mask, junction_mask=junction)
        arrays = {}
        with np.load(run / item["array_path"]) as data:
            for bid in json.loads(item["branch_ids"]):
                branch_meta = metadata[sid, str(bid)]
                if branch_meta["status"] != "ok":
                    continue
                prepared = load_prepared(data, bid)
                for radius in (0.0, 0.5, 1.5):
                    attached = attach_width(prepared, mask, junction_radius=radius,
                                            end_radius=radius, width_model=model)
                    values = width_metrics(attached, mask)
                    row = {**identity(branch_meta), "branch_id": bid, "junction_end_radius": radius,
                           "raw_length": branch_meta["raw_length"],
                           **values}
                    widths.append(row)
                    if values.get("width_sample_count", 0) >= 3:
                        correlations.append({**identity(branch_meta), "branch_id": bid,
                                             "junction_end_radius": radius,
                                             "curvature_width_spearman": values["curvature_width_spearman"],
                                             "width_sample_count": values["width_sample_count"]})
                    if radius == 0.5:
                        prefix = f"branch{bid}"
                        arrays[f"{prefix}_width"] = attached["width"]
                        arrays[f"{prefix}_width_valid"] = attached["width_valid"]
                        arrays[f"{prefix}_width_coordinates"] = attached["width_sample_coordinates"]
        np.savez_compressed(destination / "arrays" / f"{sid}.npz", **arrays)
    table(destination / "tables/width.csv", widths)
    table(destination / "tables/branch_width.csv", [
        row for row in widths if row["junction_end_radius"] == 0.5])
    table(destination / "tables/width_curvature.csv", correlations)
    table(destination / "tables/failed.csv", failures, ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", [], ["sample_id", "kind", "description", "action"])
    calibration = estimate_width_bias()
    write_json(destination / "width_calibration.json", calibration)
    table(destination / "tables/strip_bias.csv", calibration["rows"])
    primary = [row for row in widths if row["junction_end_radius"] == 0.5 and row["width_median"] is not None]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    examples = select_examples(primary, 12)
    wanted = {row["sample_id"] for row in examples}
    masks = {}
    for meta, mask in iter_training(run):
        if meta["sample_id"] in wanted:
            masks[meta["sample_id"]] = mask
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for axis, row in zip(axes.ravel(), examples):
        sid, bid = row["sample_id"], row["branch_id"]
        with np.load(destination / "arrays" / f"{sid}.npz") as data:
            values = data[f"branch{bid}_width"]
            valid = data[f"branch{bid}_width_valid"]
            coordinates = data[f"branch{bid}_width_coordinates"]
        mask = masks[sid]
        axis.imshow(mask, cmap="gray_r", alpha=.35)
        scatter = axis.scatter(coordinates[valid, 0], coordinates[valid, 1], c=values[valid],
                               s=10, cmap="viridis")
        axis.set_title(f"{sid}\nbranch {bid}", fontsize=7)
        axis.set_axis_off()
        fig.colorbar(scatter, ax=axis, fraction=.04, label="width / px")
    for axis in axes.ravel()[len(examples):]:
        axis.axis("off")
    fig.suptitle("Distance-transform width at primary branch samples")
    fig.tight_layout()
    save_figure(fig, destination / "figures/width_map.png", {
        "samples": [{"sample_id": row["sample_id"], "branch_id": row["branch_id"]} for row in examples],
        "definition": "w=2*Euclidean distance to background; pixel-centre approximation"})
    fig, axis = plt.subplots(figsize=(7, 5))
    primary_rows = [row for row in correlations if row["junction_end_radius"] == 0.5]
    axis.hist([row["curvature_width_spearman"] for row in primary_rows
               if row["curvature_width_spearman"] is not None], bins=30)
    axis.set(xlabel="within-branch Spearman rho", title="Curvature-width association")
    fig.tight_layout()
    save_figure(fig, destination / "figures/width_curvature.png", {
        "source": "exp09_width/tables/width_curvature.csv",
        "constant_branches": "correlation missing; not set to zero"})
    report = f"""# EXP09 笔画宽度

宽度分支×半径 {len(widths)} 行，主半径 0.5 的可用宽度 {len(primary)} 条。
w=2D 是骨架像素中心的距离变换近似，不是真实笔压或精确笔宽。分叉与端部按 0/0.5/1.5 倍局部宽度分别排除。
合成条带校准的中位绝对偏差为 {calibration['median_absolute_bias']}，最大绝对偏差 {calibration['max_absolute_bias']}，只用于说明算法偏差。
曲率与宽度在分支内估计 Spearman 相关，恒定量保留缺失，不填零。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "width_rows": len(widths), "primary_usable": len(primary),
              "correlation_rows": len(correlations), "failed_rows": len(failures),
              "calibration": calibration["median_absolute_bias"],
              "width_sha256": digest(destination / "tables/width.csv")}
    finish_experiment(run, destination, checks, [run / "exp06_curvature/tables/array_index.csv"])
