"""EXP05 skeleton topology and EXP11 internal layout experiments."""
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .profile_common import (
    digest, finish_experiment, iter_training, prepare_experiment, read_table,
    save_figure, table, write_json,
)
from .profile_topology import analyze_layout, build_topology


IDENTITY = ("sample_id", "page_id", "character_label", "character_type", "split")
QUANTILES = ("min", "q25", "median", "q75", "max")


def _identity(meta):
    return {key: meta[key] for key in IDENTITY}


def _replace_table(path, rows, fields=None):
    path = Path(path)
    if path.exists():
        path.unlink()
    table(path, rows, fields)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _quantile_row(prefix, values):
    return {
        f"{prefix}_{name}": None if values is None else values.get(name)
        for name in QUANTILES
    }


def flatten_topology(result):
    """Expand one topology result into CSV rows and aligned NPZ arrays."""
    nodes = result["nodes"]
    edges = result["edges"]
    if [node["node_id"] for node in nodes] != list(range(len(nodes))):
        raise ValueError("node IDs are not contiguous")
    if [edge["edge_id"] for edge in edges] != list(range(len(edges))):
        raise ValueError("edge IDs are not contiguous")
    node_rows = []
    for node in nodes:
        node_rows.append({
            "node_id": node["node_id"], "kind": node["kind"],
            "pixel_count": node["pixel_count"],
            "junction_pixel_count": node["junction_pixel_count"],
            "degree": node["degree"], "virtual": node["virtual"],
            "virtual_reason": node["virtual_reason"],
            "raw_component": node["raw_component"],
            "effective_component": node["effective_component"],
            "effective_degree": node["effective_degree"],
        })
    edge_rows, branch_rows, pruning_rows = [], [], []
    for edge in edges:
        path = np.asarray(edge["path_xy"], dtype=int)
        local_width = 2.0 * float(np.median(result["distance"][tuple(edge["path_yx"].T)]))
        closed = bool(edge["source"] == edge["target"] or np.array_equal(path[0], path[-1]))
        edge_row = {
            "edge_id": edge["edge_id"], "source": edge["source"],
            "target": edge["target"], "length_px": edge["length_px"],
            "prunable": edge["prunable"], "pruned": edge["pruned"],
            "path_point_count": len(path), "closed": closed,
            "local_width_px": local_width,
            "path_array_key": f"branch{edge['edge_id']}_xy",
        }
        edge_rows.append(edge_row)
        branch_rows.append({
            "branch_id": edge["edge_id"], "closed": closed,
            "length_px": edge["length_px"], "point_count": len(path),
            "start_x": int(path[0, 0]), "start_y": int(path[0, 1]),
            "end_x": int(path[-1, 0]), "end_y": int(path[-1, 1]),
            "array_key": f"branch{edge['edge_id']}_xy",
        })
        pruning_rows.append({
            "branch_id": edge["edge_id"], "length_px": edge["length_px"],
            "local_width_px": local_width, "prunable": edge["prunable"],
            "included_raw": True, "included_effective": not edge["pruned"],
            "prune_factor": result["prune_factor"],
            "length_over_width": (
                float(edge["length_px"] / local_width) if local_width > 0 else None
            ),
        })
    node_pixels = np.concatenate([np.asarray(node["pixels_yx"], dtype=int) for node in nodes]) \
        if nodes else np.empty((0, 2), dtype=int)
    node_offsets = np.cumsum([0] + [node["pixel_count"] for node in nodes], dtype=np.int64)
    edge_paths = np.concatenate([np.asarray(edge["path_xy"], dtype=int) for edge in edges]) \
        if edges else np.empty((0, 2), dtype=int)
    edge_offsets = np.cumsum([0] + [edge["path_point_count"] if "path_point_count" in edge
                                   else len(edge["path_xy"]) for edge in edges], dtype=np.int64)
    arrays = {
        "skeleton": np.asarray(result["skeleton"], dtype=bool),
        "distance": np.asarray(result["distance"], dtype=float),
        "junction_mask": np.zeros(result["skeleton"].shape, dtype=bool),
        "nodes": np.asarray([
            [node["node_id"], node["pixel_count"], node["junction_pixel_count"],
             node["degree"], node["virtual"], node["raw_component"],
             node["effective_component"], node["effective_degree"]]
            for node in nodes
        ], dtype=float).reshape(-1, 8),
        "node_array_columns": np.asarray(
            "node_id,pixel_count,junction_pixel_count,degree,virtual,"
            "raw_component,effective_component,effective_degree".split(",")),
        "edges": np.asarray([
            [edge["edge_id"], edge["source"], edge["target"], edge["length_px"],
             edge["prunable"], edge["pruned"]] for edge in edges
        ], dtype=float).reshape(-1, 6),
        "edge_array_columns": np.asarray(
            "edge_id,source,target,length_px,prunable,pruned".split(",")),
        "node_ids": np.asarray([node["node_id"] for node in nodes], dtype=np.int64),
        "node_pixels_yx": node_pixels,
        "node_pixels_xy": node_pixels[:, ::-1],
        "node_pixel_offsets": node_offsets,
        "edge_ids": np.asarray([edge["edge_id"] for edge in edges], dtype=np.int64),
        "edge_paths_yx": edge_paths[:, ::-1],
        "edge_paths_xy": edge_paths,
        "edge_path_offsets": edge_offsets,
        "edge_source": np.asarray([edge["source"] for edge in edges], dtype=np.int64),
        "edge_target": np.asarray([edge["target"] for edge in edges], dtype=np.int64),
        "edge_length_px": np.asarray([edge["length_px"] for edge in edges], dtype=float),
        "edge_pruned": np.asarray([edge["pruned"] for edge in edges], dtype=bool),
    }
    for edge in edges:
        arrays[f"branch{edge['edge_id']}_xy"] = np.asarray(edge["path_xy"], dtype=np.int32)
        arrays[f"branch{edge['edge_id']}_yx"] = np.asarray(edge["path_yx"], dtype=np.int32)
    for node in nodes:
        if node["junction_pixel_count"]:
            pixels = np.asarray(node["pixels_yx"], dtype=int)
            arrays["junction_mask"][tuple(pixels.T)] = True
    raw_total_length = float(sum(edge["length_px"] for edge in edges))
    metrics = {
        "foreground_components": result["foreground_components"],
        "holes": result["holes"], "euler": result["euler"],
        "contour_euler": result["contour_euler"],
        "euler_consistent": result["euler_consistent"],
        "junction_pixels": result["junction_pixels"],
        "junction_nodes": result["junction_nodes"],
        "isolated_nodes": result["isolated_nodes"],
        "cycle_virtual_nodes": result["cycle_virtual_nodes"],
        "raw_edge_count": result["raw_edge_count"],
        "raw_graph_component_count": result["raw_graph_component_count"],
        "raw_cycle_rank": result["raw_cycle_rank"],
        "raw_longest_component_length_px": (
            raw_total_length * result["raw_longest_component_length_share"]
        ),
        "raw_longest_component_length_share": result["raw_longest_component_length_share"],
        "pruned": result["pruned"], "prune_factor": result["prune_factor"],
        "pruned_edge_count": result["pruned_edge_count"],
        "effective_edge_count": result["edge_count"],
        "effective_node_count": result["node_count"],
        "effective_graph_component_count": result["graph_component_count"],
        "effective_cycle_rank": result["cycle_rank"],
        "effective_longest_component_length_px": result["longest_component_length_px"],
        "effective_longest_component_length_share": result["longest_component_length_share"],
        "effective_endpoints": result["effective_endpoints"],
    }
    metrics.update(_quantile_row("raw_branch_length", result["raw_branch_length_quantiles"]))
    metrics.update(_quantile_row("effective_branch_length", result["branch_length_quantiles"]))
    return {
        "metrics": metrics, "nodes": node_rows, "edges": edge_rows,
        "branches": branch_rows, "pruning": pruning_rows, "arrays": arrays,
        "contour_tree": result["contour_tree"],
    }


def validate_flattened(flattened):
    node_ids = {row["node_id"] for row in flattened["nodes"]}
    edge_ids = [row["edge_id"] for row in flattened["edges"]]
    if len(edge_ids) != len(set(edge_ids)):
        raise ValueError("duplicate edge IDs")
    for row in flattened["edges"]:
        if row["source"] not in node_ids or row["target"] not in node_ids:
            raise ValueError("edge references missing node")
        path = flattened["arrays"][row["path_array_key"]]
        if path.shape != (row["path_point_count"], 2):
            raise ValueError("branch path shape")
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if not np.isclose(length, row["length_px"], atol=1e-12):
            raise ValueError("branch length does not match path")
    branch_ids = [row["branch_id"] for row in flattened["branches"]]
    if branch_ids != edge_ids:
        raise ValueError("edge and branch IDs differ")
    metrics = flattened["metrics"]
    raw_rank = metrics["raw_edge_count"] - len(node_ids) + metrics["raw_graph_component_count"]
    effective_rank = (metrics["effective_edge_count"] - metrics["effective_node_count"]
                      + metrics["effective_graph_component_count"])
    if raw_rank != metrics["raw_cycle_rank"] or effective_rank != metrics["effective_cycle_rank"]:
        raise ValueError("cycle rank identity")


def _ring_summaries(run):
    path = Path(run) / "exp03_fourier/tables/rings.csv"
    if not path.is_file():
        return None, "internal_contour_tree"
    groups = defaultdict(list)
    for row in read_table(path):
        if row["split"] != "train":
            raise ValueError("non-training Fourier ring")
        groups[row["sample_id"]].append(row)
    training_ids = {row["sample_id"] for row in read_table(Path(run) / "inputs/train_ids.csv")}
    if not set(groups).issubset(training_ids):
        raise ValueError("Fourier rings contain IDs outside the training whitelist")
    return groups, "exp03_fourier"


def _contour_counts(rings):
    if rings is None:
        return None
    return {
        "outer": sum(row["kind"] == "outer" for row in rings),
        "hole": sum(row["kind"] == "hole" for row in rings),
    }


def _select_examples(rows, limit=24, seed=59, special=None):
    rng = np.random.default_rng(seed)
    special = special or (lambda row: False)
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["character_type"]][row["page_id"]].append(row)
    for kind in groups:
        for page in groups[kind]:
            ordered = sorted(groups[kind][page], key=lambda row: (row["sample_id"],))
            rng.shuffle(ordered)
            groups[kind][page] = ordered
    selected = []
    for kind in sorted(groups):
        pages = sorted(groups[kind])
        candidates = [row for page in pages for row in groups[kind][page]]
        selected.extend(sorted((row for row in candidates if special(row)),
                               key=lambda row: row["sample_id"])[:max(1, limit // (3 * len(groups)))])
    selected_ids = {row["sample_id"] for row in selected}
    index = 0
    kinds = sorted(groups)
    while len(selected) < min(limit, len(rows)) and index < 10000:
        kind = kinds[index % len(kinds)]
        pages = sorted(groups[kind])
        page = pages[(index // len(kinds)) % len(pages)]
        candidates = groups[kind][page]
        if candidates:
            row = candidates.pop(0)
            if row["sample_id"] not in selected_ids:
                selected.append(row)
                selected_ids.add(row["sample_id"])
        index += 1
    return selected[:limit]


def _plot_mask(axis, mask, topology, show_pruning=False):
    axis.imshow(mask, cmap="gray_r", interpolation="nearest")
    skeleton = topology["skeleton"]
    rows, cols = np.nonzero(skeleton)
    axis.scatter(cols, rows, s=3, c="#00a6a6", alpha=.65, linewidths=0)
    for edge in topology["edges"]:
        path = edge["path_xy"]
        if show_pruning and edge["pruned"]:
            axis.plot(path[:, 0], path[:, 1], color="#d62728", lw=2, alpha=.9)
    for node in topology["nodes"]:
        if node["kind"] in ("endpoint", "junction", "isolated", "virtual"):
            pixels = np.asarray(node["pixels_yx"])
            color = "#d62728" if node["kind"] == "junction" else "#174a8b"
            axis.scatter(pixels[:, 1], pixels[:, 0], s=9, c=color, marker="s", linewidths=0)
    axis.set_axis_off()


def run05(run):
    run = Path(run)
    if not (run / "exp01_qc/done.json").is_file():
        raise ValueError("EXP01 must pass before EXP05")
    destination = prepare_experiment(run, "exp05_topology")
    ring_groups, _ = _ring_summaries(run)
    failures, exceptions = [], []
    topology_rows = []
    tables = {"nodes": [], "edges": [], "branches": [], "pruning": []}
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        try:
            topology = build_topology(mask, prune=True, prune_factor=1.0)
            flattened = flatten_topology(topology)
            validate_flattened(flattened)
            expected = _contour_counts(ring_groups.get(sid)) if ring_groups is not None else None
            actual = {"outer": topology["foreground_components"], "hole": topology["holes"]}
            matches = expected == actual if expected is not None else None
            if matches is False:
                raise ValueError(f"contour tree mismatch {expected} != {actual}")
            tree_source = "exp03_fourier" if expected is not None else "internal_contour_tree"
            identity = _identity(meta)
            row = {
                **identity, **flattened["metrics"],
                "contour_tree_source": tree_source,
                "contour_tree_matches": matches,
                "contour_ring_count": (
                    None if expected is None else expected["outer"] + expected["hole"]
                ),
                "array_path": f"exp05_topology/arrays/{sid}.npz",
            }
            flattened["arrays"]["contour_tree_json"] = np.asarray(json.dumps({
                "sample_id": sid, "source": tree_source,
                "internal_contour_tree": flattened["contour_tree"],
                "fourier_ring_count": row["contour_ring_count"],
            }, ensure_ascii=False))
            flattened["arrays"]["contour_tree_source"] = np.asarray(tree_source)
            np.savez_compressed(destination / "arrays" / f"{sid}.npz", **flattened["arrays"])
            topology_rows.append(row)
            for branch in flattened["branches"]:
                branch["array_path"] = f"exp05_topology/arrays/{sid}.npz"
                branch["points_key"] = branch["array_key"]
            for name in ("nodes", "edges", "branches", "pruning"):
                for child in flattened[name]:
                    tables[name].append({**identity, **child})
        except (ValueError, AssertionError, IndexError, KeyError) as error:
            failures.append({"sample_id": sid, "stage": "topology",
                             "reason": str(error), "affects_downstream": "topology,curvature,layout"})
    table(destination / "tables/topology.csv", topology_rows)
    table(destination / "tables/nodes.csv", tables["nodes"])
    table(destination / "tables/edges.csv", tables["edges"])
    table(destination / "tables/branches.csv", tables["branches"])
    table(destination / "tables/pruning.csv", tables["pruning"])
    _replace_table(destination / "tables/failed.csv", failures)
    _replace_table(destination / "tables/exceptions.csv", exceptions)
    successful = topology_rows
    chosen = _select_examples(
        successful, 24, special=lambda row: (
            row["cycle_virtual_nodes"] > 0 or row["pruned_edge_count"] > 0
            or row["isolated_nodes"] > 0 or row["junction_nodes"] > 2
        )
    )
    chosen_ids = {row["sample_id"] for row in chosen}
    prunable = [row for row in successful if row["pruned_edge_count"] > 0]
    pruning_pool = prunable or successful
    pruning_chosen = _select_examples(pruning_pool, 24, seed=59)
    pruning_ids = {row["sample_id"] for row in pruning_chosen}
    figure_ids = chosen_ids | pruning_ids
    rows_by_id = {row["sample_id"]: row for row in successful}
    figure_items = {}
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        if sid in figure_ids:
            topology = build_topology(mask, prune=True, prune_factor=1.0)
            if topology["raw_edge_count"] != rows_by_id[sid]["raw_edge_count"]:
                raise ValueError("figure recomputation differs")
            figure_items[sid] = (rows_by_id[sid], mask, topology)
    chosen_items = [figure_items[row["sample_id"]] for row in chosen]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(3, 8, figsize=(16, 7))
    for axis, (row, mask, topology) in zip(axes.ravel(), chosen_items):
        _plot_mask(axis, mask, topology)
        axis.set_title(
            f"{row['sample_id']}\n{row['character_label']} E{row['raw_edge_count']} "
            f"V{row['effective_node_count']} χ{row['euler']}", fontsize=6
        )
    for axis in axes.ravel()[len(chosen_items):]:
        axis.set_axis_off()
    figure.suptitle("精确掩膜、骨架与节点；分支遍历不代表笔顺")
    figure.tight_layout()
    save_figure(figure, destination / "figures/skeleton_overlay.png", {
        "input": "exp05_topology/tables/topology.csv",
        "samples": [row["sample_id"] for row, mask, topology in chosen_items],
        "selection": "stratified by type/page; topology extremes retained; seed 59",
        "coordinate_system": "image x right, y down",
        "raw_graph_retained": True,
    })
    pruning_items = [figure_items[row["sample_id"]] for row in pruning_chosen]
    figure, axes = plt.subplots(3, 8, figsize=(16, 7))
    for axis, (row, mask, topology) in zip(axes.ravel(), pruning_items):
        _plot_mask(axis, mask, topology, show_pruning=True)
        axis.set_title(f"{row['sample_id']}\npruned {row['pruned_edge_count']}", fontsize=6)
    for axis in axes.ravel()[len(pruning_items):]:
        axis.set_axis_off()
    figure.suptitle("红色为仅从有效图排除的短叶边；原始边和路径仍保留")
    figure.tight_layout()
    save_figure(figure, destination / "figures/pruning.png", {
        "input": "exp05_topology/tables/pruning.csv",
        "samples": [row["sample_id"] for row, mask, topology in pruning_items],
        "pruned_sample_count": len(prunable),
        "fallback": "no pruned samples; representative unpruned examples" if not prunable else None,
        "prune_factor": 1.0,
    })
    counts = Counter()
    for row in successful:
        counts["samples_with_cycles"] += row["raw_cycle_rank"] > 0
        counts["samples_with_pruning"] += row["pruned_edge_count"] > 0
        counts["samples_with_junction"] += row["junction_nodes"] > 0
        counts["samples_with_isolated"] += row["isolated_nodes"] > 0
    report = f"""# EXP05 拓扑与骨架图

训练输入 {len(successful) + len(failures)} 例，成功 {len(successful)} 例，失败 {len(failures)} 例。
原始节点 {len(tables['nodes'])} 个、原始边 {len(tables['edges'])} 条。
轮廓来源计数为 `{dict(Counter(row['contour_tree_source'] for row in successful))}`。
含闭环样本 {counts['samples_with_cycles']} 例，含修剪样本 {counts['samples_with_pruning']} 例，含分叉样本 {counts['samples_with_junction']} 例，含孤点样本 {counts['samples_with_isolated']} 例。

## 检查与解释边界

- 前景 8 邻域、背景 4 邻域与轮廓树逐样本交叉核验 Euler 示性数。
- 节点、边和分支以 `sample_id`、`node_id`、`edge_id/branch_id` 关联，路径坐标与长度逐边复算。
- 图环秩满足 E−V+C。纯闭环保留虚拟节点，原始图不因修剪消失。
- 修剪仅把长度不超过局部整宽的短叶边从有效指标中排除，距离变换和原路径保留。
- 骨架与遍历方向不是真实笔顺，连通组件不解释为偏旁。原生视觉复核需在主任务查看两张图后完成。

## 复现

`python -m src.profile_experiments exp05 <run>`
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    input_count = len(read_table(run / "inputs/train_ids.csv"))
    if not successful:
        raise ValueError("EXP05 has no successful samples")
    if len(successful) + len(failures) != input_count:
        raise ValueError("EXP05 sample closure")
    checks = {
        "status": "passed", "input_samples": input_count,
        "successful_samples": len(successful), "failed_samples": len(failures),
        "node_rows": len(tables["nodes"]), "edge_rows": len(tables["edges"]),
        "contour_tree_sources": dict(Counter(row["contour_tree_source"] for row in successful)),
        "cycle_identity": "passed",
        "foreign_keys": "passed", "topology_sha256": digest(destination / "tables/topology.csv"),
    }
    finish_experiment(run, destination, checks, [run / "exp01_qc/tables/samples.csv"])


def _layout_row(meta, layout):
    return {
        **_identity(meta),
        "bbox_xyxy": _json(layout["bbox_xyxy"]),
        "width": layout["width"], "height": layout["height"], "diagonal": layout["diagonal"],
        "top_ratio": layout["top_ratio"], "center_ratio": layout["center_ratio"],
        "bottom_ratio": layout["bottom_ratio"], "left_ratio": layout["left_ratio"],
        "middle_ratio": layout["middle_ratio"], "right_ratio": layout["right_ratio"],
        "center_cell_emptiness": layout["center_cell_emptiness"],
        "hole_area": layout["hole_area"],
        "hole_area_fraction": layout["hole_area_fraction"],
        "hole_centroid": _json(layout["hole_centroid"]),
        "hole_centroid_relative": _json(layout["hole_centroid_relative"]),
        "component_count": layout["component_count"],
        "major_component_count": layout["major_component_count"],
        "max_major_component_distance": layout["max_major_component_distance"],
        "topology_euler_checked": layout["topology_euler_checked"],
        "projection_sum_error": float(abs(layout["projection_x"].sum() - 1)
                                      + abs(layout["projection_y"].sum() - 1)),
        "grid_sum_error": float(abs(layout["grid_mass"].sum() - 1)),
        "projection_array": "exp11_layout/arrays/projections.npz",
        "density_array": "exp11_layout/arrays/density.npz",
    }


def pack_layout(records):
    """Pack successful and failed records without dropping sample keys."""
    count = len(records)
    sample_ids = np.asarray([record["sample_id"] for record in records], dtype=str)
    valid = np.asarray([record["layout"] is not None for record in records], dtype=bool)
    projection_x = np.full((count, 32), np.nan)
    projection_y = np.full((count, 32), np.nan)
    grid_mass = np.full((count, 3, 3), np.nan)
    bbox = np.full((count, 4), np.nan)
    hole_centroid = np.full((count, 2), np.nan)
    hole_relative = np.full((count, 2), np.nan)
    hole_area = np.zeros(count, dtype=float)
    component_counts = np.zeros(count, dtype=np.int64)
    component_sample_indices, component_ids = [], []
    component_areas, component_fractions, component_centroids = [], [], []
    for index, record in enumerate(records):
        layout = record["layout"]
        if layout is None:
            continue
        projection_x[index] = layout["projection_x"]
        projection_y[index] = layout["projection_y"]
        grid_mass[index] = layout["grid_mass"]
        bbox[index] = layout["bbox_xyxy"]
        hole_area[index] = layout["hole_area"]
        component_counts[index] = layout["component_count"]
        if layout["hole_centroid"] is not None:
            hole_centroid[index] = layout["hole_centroid"]
            hole_relative[index] = layout["hole_centroid_relative"]
        for component in layout["component_centroids"]:
            component_sample_indices.append(index)
            component_ids.append(component["component_id"])
            component_areas.append(component["area"])
            component_fractions.append(component["area_fraction"])
            component_centroids.append([component["cx"], component["cy"]])
    projections = {
        "sample_ids": sample_ids, "valid": valid,
        "projection_x": projection_x, "projection_y": projection_y,
        "bbox_xyxy": bbox,
    }
    density = {
        "sample_ids": sample_ids, "valid": valid, "grid_mass": grid_mass,
        "hole_valid": np.isfinite(hole_centroid[:, 0]),
        "hole_area": hole_area, "hole_centroid": hole_centroid,
        "hole_centroid_relative": hole_relative,
        "component_count": component_counts,
        "component_sample_index": np.asarray(component_sample_indices, dtype=np.int64),
        "component_id": np.asarray(component_ids, dtype=np.int64),
        "component_area": np.asarray(component_areas, dtype=float),
        "component_area_fraction": np.asarray(component_fractions, dtype=float),
        "component_centroid_xy": np.asarray(component_centroids, dtype=float).reshape(-1, 2),
    }
    return projections, density


def _page_equal_mean(records, labels):
    output = {}
    for label in labels:
        pages = defaultdict(list)
        for record in records:
            row = record["row"]
            if row["character_label"] == label and record["layout"] is not None:
                pages[row["page_id"]].append(record["layout"]["grid_mass"])
        page_means = np.asarray([np.mean(pages[page], axis=0) for page in sorted(pages)])
        output[label] = {
            "mean": page_means.mean(axis=0),
            "mad": np.median(np.abs(page_means - np.median(page_means, axis=0)), axis=0),
            "pages": sorted(pages),
        }
    return output


def run11(run):
    run = Path(run)
    for dependency in ("exp01_qc", "exp05_topology"):
        if not (run / dependency / "done.json").is_file():
            raise ValueError(f"{dependency} must pass before EXP11")
    destination = prepare_experiment(run, "exp11_layout")
    topology_rows = {row["sample_id"]: row for row in read_table(run / "exp05_topology/tables/topology.csv")}
    records, failures, exceptions, distance_rows = [], [], [], []
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        try:
            topology_row = topology_rows[sid]
            topology = {"euler": int(topology_row["euler"])}
            layout = analyze_layout(mask, topology=topology)
            if layout["component_count"] != int(topology_row["foreground_components"]):
                raise ValueError("layout/topology component mismatch")
            if layout["topology_euler_checked"] != topology["euler"]:
                raise ValueError("layout Euler mismatch")
            row = _layout_row(meta, layout)
            if row["projection_sum_error"] > 1e-10 or row["grid_sum_error"] > 1e-10:
                raise ValueError("layout mass conservation")
            records.append({"sample_id": sid, "layout": layout, "row": row})
            for pair in layout["major_component_distances"]:
                distance_rows.append({**_identity(meta), **pair})
        except (ValueError, AssertionError, IndexError, KeyError) as error:
            failures.append({"sample_id": sid, "stage": "layout", "reason": str(error),
                             "affects_downstream": "layout,projection,density"})
            records.append({"sample_id": sid, "layout": None, "row": None})
    projections, density = pack_layout(records)
    np.savez_compressed(destination / "arrays/projections.npz", **projections)
    np.savez_compressed(destination / "arrays/density.npz", **density)
    successful = [record for record in records if record["layout"] is not None]
    table(destination / "tables/layout.csv", [record["row"] for record in successful])
    table(destination / "tables/layout_distances.csv", distance_rows)
    _replace_table(destination / "tables/failed.csv", failures)
    _replace_table(destination / "tables/exceptions.csv", exceptions)
    common = defaultdict(set)
    for record in successful:
        common[record["row"]["character_label"]].add(record["row"]["page_id"])
    labels = [label for label in ("流", "0", "2") if len(common.get(label, ())) >= 5]
    if not labels:
        labels = sorted((label for label, pages in common.items() if len(pages) >= 5),
                        key=lambda label: (-len(common[label]), label))[:3]
    summaries = _page_equal_mean(successful, labels) if labels else {}
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(len(labels) or 1, 3, figsize=(12, 3 * len(labels) or 3), squeeze=False)
    displayed_examples = []
    example_records = {}
    for row_index, label in enumerate(labels):
        summary = summaries[label]
        image = axes[row_index, 0].imshow(summary["mean"], vmin=0, vmax=1, cmap="viridis")
        axes[row_index, 0].set_title(f"{label} 页等权平均密度")
        figure.colorbar(image, ax=axes[row_index, 0], fraction=.046)
        deviation = axes[row_index, 1].imshow(summary["mad"], cmap="magma")
        axes[row_index, 1].set_title(f"{label} 页间中位绝对偏差")
        figure.colorbar(deviation, ax=axes[row_index, 1], fraction=.046)
        candidates = [record for record in successful if record["row"]["character_label"] == label]
        candidates.sort(key=lambda record: record["sample_id"])
        example = candidates[len(candidates) // 2] if candidates else None
        if example:
            displayed_examples.append({"label": label, "sample_id": example["sample_id"]})
            example_records[label] = example
            axes[row_index, 2].imshow(example["layout"]["grid_mass"], vmin=0, vmax=1, cmap="viridis")
            axes[row_index, 2].set_title(f"原例 {example['sample_id']}")
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    figure.tight_layout()
    save_figure(figure, destination / "figures/density.png", {
        "labels": labels, "minimum_pages": 5, "aggregation": "page-equal mean and page MAD",
        "sample_ids": [record["sample_id"] for record in successful],
        "displayed_examples": displayed_examples,
        "example_selection": "median sample after lexicographic sample_id sort",
    })
    example_masks = {}
    wanted_examples = {row["sample_id"] for row in displayed_examples}
    for meta, mask in iter_training(run):
        if meta["sample_id"] in wanted_examples:
            example_masks[meta["sample_id"]] = mask
    figure, axes = plt.subplots(len(labels) or 1, 3, figsize=(12, 3 * len(labels) or 3), squeeze=False)
    for row_index, label in enumerate(labels):
        example = example_records[label]
        sid = example["sample_id"]
        layout = example["layout"]
        axes[row_index, 0].imshow(example_masks[sid], cmap="gray_r", interpolation="nearest")
        axes[row_index, 0].set_title(f"原例 {label} / {sid}")
        axes[row_index, 1].imshow(layout["grid_mass"], vmin=0, vmax=1, cmap="viridis")
        axes[row_index, 1].set_title("九宫格墨迹质量")
        figure.colorbar(axes[row_index, 1].images[0], ax=axes[row_index, 1], fraction=.046)
        axes[row_index, 2].plot(np.arange(32), layout["projection_x"], label="列投影 p_x")
        axes[row_index, 2].plot(np.arange(32), layout["projection_y"], label="行投影 p_y")
        axes[row_index, 2].set(xlabel="归一化箱", ylabel="墨迹质量", title="原例行列表投影")
        axes[row_index, 2].legend(fontsize=7)
        for axis in axes[row_index, :2]:
            axis.set_xticks([])
            axis.set_yticks([])
    figure.tight_layout()
    save_figure(figure, destination / "figures/examples.png", {
        "input": "exp11_layout/tables/layout.csv and frozen training masks",
        "displayed_examples": displayed_examples,
        "selection": "same deterministic lexicographic median examples as density.png",
        "projection_bins": 32, "mass_normalization": "unit pixel area divided by total ink area",
    })
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    page_order = sorted({record["row"]["page_id"] for record in successful})
    heat = np.full((len(labels), len(page_order)), np.nan)
    for row_index, label in enumerate(labels):
        for column, page in enumerate(page_order):
            values = [record["row"]["center_cell_emptiness"] for record in successful
                      if record["row"]["character_label"] == label
                      and record["row"]["page_id"] == page]
            if values:
                heat[row_index, column] = np.mean(values)
    if labels:
        image = axes[0].imshow(heat, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axes[0].set_xticks(range(len(page_order)), [page[-2:] for page in page_order], rotation=70)
        axes[0].set_yticks(range(len(labels)), labels)
        axes[0].set_title("中心留白：标签 × 页")
        figure.colorbar(image, ax=axes[0], fraction=.046)
    else:
        axes[0].text(.5, .5, "没有标签覆盖至少 5 个训练页", ha="center", va="center")
        axes[0].set_axis_off()
    projection_label = labels[0] if labels else None
    if projection_label:
        for page in page_order:
            selected = [index for index, record in enumerate(successful)
                        if record["row"]["character_label"] == projection_label
                        and record["row"]["page_id"] == page]
            if selected:
                axes[1].plot(projections["projection_x"][selected].mean(axis=0), label=page[-2:])
        axes[1].set_title(f"{projection_label} 各页平均列投影")
        axes[1].legend(fontsize=6, ncol=2)
    axes[1].set_xlabel("归一化列箱")
    axes[1].set_ylabel("墨迹质量")
    axes[2].scatter(
        [record["row"]["component_count"] for record in successful],
        [record["row"]["max_major_component_distance"] for record in successful],
        s=5, alpha=.25, rasterized=True,
    )
    axes[2].set(xlabel="8 邻域组件数", ylabel="主要组件最大归一化距离",
                title="空间结构；组件不等于偏旁")
    figure.tight_layout()
    save_figure(figure, destination / "figures/dispersion.png", {
        "sample_ids": [record["sample_id"] for record in successful],
        "labels": labels, "pages": page_order,
        "projection_label": projection_label,
        "missing_cells": "left NaN; no page has that label",
        "aggregation": "page means for heatmap; sample scatter for components",
    })
    projection_errors = [record["row"]["projection_sum_error"] for record in successful]
    grid_errors = [record["row"]["grid_sum_error"] for record in successful]
    report = f"""# EXP11 内部空间结构

训练输入 {len(records)} 例，成功 {len(successful)} 例，失败 {len(failures)} 例。
主要组件距离 {len(distance_rows)} 行。行列表投影均为 32 箱，最大投影和误差 {max(projection_errors, default=float('nan')):.3e}，最大九宫格和误差 {max(grid_errors, default=float('nan')):.3e}。
跨页图使用至少覆盖 5 页的标签 {labels}，页等权汇总，单例页不估计页内方差。

## 检查与解释边界

- 每个像素按单位面积分配到投影箱与九宫格，行列投影和九格质量和均为 1。
- 组件数与 EXP05 的前景连通组件数逐样本核对，Euler 仅作交叉核验。
- 孔洞面积、相对重心和组件质心可由 `density.npz` 追溯到样本及组件 ID。
- 行列投影、九宫格和组件间距只描述空间墨迹分布，不把组件解释为偏旁，不据此恢复笔顺。

## 复现

`python -m src.profile_experiments exp11 <run>`
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    input_count = len(read_table(run / "inputs/train_ids.csv"))
    if not successful:
        raise ValueError("EXP11 has no successful samples")
    if len(records) != input_count or len(successful) + len(failures) != input_count:
        raise ValueError("EXP11 sample closure")
    checks = {
        "status": "passed", "input_samples": input_count,
        "successful_samples": len(successful), "failed_samples": len(failures),
        "projection_shape": list(projections["projection_x"].shape),
        "max_projection_sum_error": max(projection_errors, default=None),
        "max_grid_sum_error": max(grid_errors, default=None),
        "component_cross_check": "passed", "layout_sha256": digest(destination / "tables/layout.csv"),
    }
    finish_experiment(run, destination, checks, [
        run / "exp01_qc/tables/samples.csv", run / "exp05_topology/tables/topology.csv",
    ])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("exp05", "exp11"))
    parser.add_argument("run", type=Path)
    arguments = parser.parse_args()
    (run05 if arguments.experiment == "exp05" else run11)(arguments.run)


if __name__ == "__main__":
    main()
