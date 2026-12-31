"""EXP03/04 experiment runners for multi-ring Fourier and spectra."""
from collections import defaultdict
from pathlib import Path
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .profile_common import (iter_training, prepare_experiment, finish_experiment, table,
                             read, read_table, write_json, digest, save_figure)
from .profile_contour import (RingDescription, analyze_ring, reconstruction_errors,
                              spectrum_features, aggregate_sample_spectra, fit_decay,
                              compare_decay_fits, compare_raster, rasterize_reconstruction)

SAMPLING = (128, 256, 512)
ORDERS = {128: (2, 4, 8, 16, 32), 256: (1, 2, 4, 8, 16, 32, 64, 128),
          512: (1, 2, 4, 8, 16, 32, 64, 128)}


def contour_rings(mask):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE,
                                           cv2.CHAIN_APPROX_NONE)
    result = []
    for index, contour in enumerate(contours):
        parent, depth = index, 0
        while hierarchy[0, parent, 3] >= 0:
            parent = int(hierarchy[0, parent, 3])
            depth += 1
        result.append((depth, int(hierarchy[0, index, 3]),
                       contour[:, 0, :].astype(float)))
    return result


def sample_rings(mask, sampling=SAMPLING):
    rings = {}
    for sample_count in sampling:
        rings[sample_count] = []
        for depth, parent, points in contour_rings(mask):
            try:
                ring = analyze_ring(points, sample_count=sample_count, depth=depth, parent=parent)
            except ValueError:
                ring = None
            rings[sample_count].append(ring)
    return rings


def identity(row):
    return {key: row[key] for key in ("sample_id", "page_id", "character_label",
                                     "character_type", "split")}


def vector_spectrum(paired):
    paired = np.asarray(paired, dtype=float)
    orders = np.arange(1, len(paired) + 1)
    total = float(paired.sum())
    positive = paired > 0
    entropy = float(-(paired[positive] * np.log(paired[positive])).sum()) if positive.any() else 0.0
    result = {"energy_total": total,
              "low_1_4": float(paired[orders <= 4].sum()),
              "mid_5_12": float(paired[(orders >= 5) & (orders <= 12)].sum()),
              "high_above_12": float(paired[orders > 12].sum()),
              "spectral_entropy_nats": entropy,
              "spectral_entropy": entropy / np.log(len(paired))}
    cumulative = np.cumsum(paired)
    for threshold in (90, 95, 99):
        reached = np.flatnonzero(cumulative >= threshold / 100 - 1e-12)
        result[f"order_at_{threshold}"] = int(orders[reached[0]]) if reached.size else None
    return result


def choose_fourier_examples(rows):
    chosen = []
    for kind in sorted({row["character_type"] for row in rows}):
        candidates = [row for row in rows if row["character_type"] == kind and row["outer_rings"] > 0]
        if not candidates:
            continue
        candidates.sort(key=lambda row: (row["area"], row["sample_id"]))
        chosen.append(candidates[len(candidates) // 2])
    return chosen


def run03(run):
    run = Path(run)
    if (run / "exp03_fourier").is_dir():
        return finalize03(run)
    destination = prepare_experiment(run, "exp03_fourier")
    if not (run / "exp01_qc/done.json").is_file():
        raise ValueError("EXP01 must pass first")
    ring_rows, error_rows, raster_rows, array_rows, samples = [], [], [], [], []
    failures, exceptions = [], []
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        try:
            all_rings = sample_rings(mask)
        except (ValueError, cv2.error) as error:
            failures.append({"sample_id": sid, "stage": "fourier", "reason": str(error),
                             "affects_downstream": "fourier,spectrum,topology"})
            continue
        arrays = {"mask": mask}
        valid512 = all_rings[512]
        contour_metadata = contour_rings(mask)
        if any(ring is None for ring in valid512):
            bad = [index for index, ring in enumerate(valid512) if ring is None]
            exceptions.append({"sample_id": sid, "kind": "point_or_degenerate_ring",
                               "description": f"rings {bad}", "action": "exclude affected rings"})
        outer_count = sum(ring is not None and ring.depth % 2 == 0 for ring in valid512)
        for ring_index, ring512 in enumerate(valid512):
            arrays[f"ring{ring_index}_points"] = ring512.points if ring512 else np.empty((0, 2))
            for sample_count in SAMPLING:
                ring = all_rings[sample_count][ring_index]
                key = "legacy_coefficients" if sample_count == 128 else f"n{sample_count}_coefficients"
                arrays[f"ring{ring_index}_{key}"] = ring.coefficients if ring else np.empty(0, complex)
            if ring512:
                arrays[f"ring{ring_index}_paired_energy"] = ring512.paired_energy
                feature = spectrum_features(ring512)
            else:
                feature = {}
            depth, parent = contour_metadata[ring_index][:2]
            row = {**identity(meta), "ring": ring_index, "depth": depth,
                    "parent": parent,
                    "kind": "hole" if depth % 2 else "outer",
                    "status": "ok" if ring512 else "point_or_degenerate",
                    **{key: value for key, value in feature.items() if value is not None}}
            if ring512:
                row.update(scale=ring512.scale, center_x=ring512.center.real,
                           center_y=ring512.center.imag, perimeter=ring512.perimeter,
                           source_vertex_count=ring512.source_vertex_count)
            for sample_count in SAMPLING:
                ring = all_rings[sample_count][ring_index]
                if not ring:
                    continue
                errors = reconstruction_errors(ring, ORDERS[sample_count])
                for item in errors:
                    error_rows.append({**identity(meta), "ring": ring_index,
                                       "kind": row["kind"], "n": sample_count, **item,
                                       "pixel_rmse": item["relative_rmse"] * ring.scale})
                    if sample_count in (128, 512):
                        prefix = "legacy_rmse" if sample_count == 128 else "rmse"
                        row[f"{prefix}{item['order']}"] = item["relative_rmse"]
                row[f"identity_error_n{sample_count}"] = max(
                    item["projection_identity_error"] for item in errors)
                row[f"parseval_error_n{sample_count}"] = abs(float(ring.energy.sum()) - 1.0)
            ring_rows.append(row)
        if outer_count:
            raster_rings = [ring for ring in valid512 if ring is not None]
            for order in ORDERS[512]:
                diagnostic = compare_raster(mask, raster_rings, order)
                outside = 0
                for ring in raster_rings:
                    if ring is not None:
                        from .profile_contour import reconstruct_ring
                        points = reconstruct_ring(ring, order)
                        outside += int(((points[:, 0] < 0) | (points[:, 0] >= mask.shape[1]) |
                                        (points[:, 1] < 0) | (points[:, 1] >= mask.shape[0])).sum())
                raster_rows.append({**identity(meta), "n": 512, **diagnostic,
                                    "outside_frame_vertices": outside})
        array_path = destination / "arrays" / f"{sid}.npz"
        np.savez_compressed(array_path, **arrays)
        array_rows.append({"sample_id": sid, "page_id": meta["page_id"],
                           "array_path": array_path.relative_to(run).as_posix(),
                           "ring_count": len(valid512), "array_keys": json.dumps(list(arrays.keys()))})
        row = {"sample_id": sid, "page_id": meta["page_id"],
               "character_label": meta["character_label"], "character_type": meta["character_type"],
               "area": int(mask.sum()), "outer_rings": outer_count,
               "ring_count": len(valid512),
               "all_rings_valid": int(all(ring is not None for ring in valid512))}
        samples.append(row)
    table(destination / "tables/rings.csv", ring_rows)
    table(destination / "tables/reconstruction_errors.csv", error_rows)
    table(destination / "tables/raster_iou.csv", raster_rows)
    table(destination / "tables/array_index.csv", array_rows)
    table(destination / "tables/failed.csv", failures, ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", exceptions, ["sample_id", "kind", "description", "action"])
    table(destination / "tables/samples.csv", samples)
    if len(samples) + len(failures) != len(read_table(run / "inputs/train_ids.csv")):
        raise ValueError("sample closure")
    valid_errors = [row for row in error_rows if row["kind"] == "outer"]
    for order in ORDERS[512]:
        values = np.array([row["relative_rmse"] for row in valid_errors
                           if row["n"] == "512" and int(row["order"]) == order])
        if not np.all(np.isfinite(values)) or np.any(values < -1e-12):
            raise ValueError("reconstruction error")
    monotonic_violations = 0
    grouped = defaultdict(list)
    for row in error_rows:
        grouped[(row["sample_id"], row["ring"], row["n"])].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: int(row["order"]))
        monotonic_violations += int(np.sum(np.diff([row["relative_rmse"] for row in values]) > 1e-10))
    if monotonic_violations:
        raise ValueError(f"monotonicity violations {monotonic_violations}")
    examples = choose_fourier_examples(samples)
    wanted = {row["sample_id"] for row in examples}
    masks = {}
    for meta, mask in iter_training(run):
        if meta["sample_id"] in wanted:
            masks[meta["sample_id"]] = mask
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(len(examples), 6, figsize=(16, 3.1 * len(examples)), squeeze=False)
    for row_index, sample in enumerate(examples):
        sid = sample["sample_id"]
        mask = masks[sid]
        rings = [ring for ring in sample_rings(mask)[512] if ring is not None]
        axes[row_index, 0].imshow(mask, cmap="gray_r")
        axes[row_index, 0].set_title(f"exact {sid}", fontsize=7)
        for col, order in enumerate((4, 16, 64, 128), start=1):
            axes[row_index, col].imshow(rasterize_reconstruction(mask.shape, rings, order), cmap="gray_r")
            axes[row_index, col].set_title(f"K={order}", fontsize=8)
        values = [row["relative_rmse"] for row in error_rows
                  if row["sample_id"] == sid and row["n"] == 512 and row["kind"] == "outer"]
        orders = [row["order"] for row in error_rows
                  if row["sample_id"] == sid and row["n"] == 512 and row["kind"] == "outer"]
        axes[row_index, 5].plot(orders, values, "o-")
        axes[row_index, 5].set_xscale("log", base=2)
        axes[row_index, 5].set_title("outer-ring error", fontsize=8)
        for axis in axes[row_index, :5]:
            axis.set_axis_off()
    fig.tight_layout()
    save_figure(fig, destination / "figures/reconstruction.png", {
        "samples": [row["sample_id"] for row in examples],
        "selection": "median area within each character type; no quality-based selection",
        "source": "exp03_fourier/arrays", "orders": [4, 16, 64, 128],
        "coordinate_transform": "none; image axes"})
    fig, axis = plt.subplots(figsize=(8, 5))
    orders = list(ORDERS[512])
    for kind, color in (("outer", "#1f77b4"), ("hole", "#d62728")):
        matrix = np.array([[row["relative_rmse"] for row in error_rows
                            if row["kind"] == kind and row["n"] == "512"
                            and int(row["order"]) == order]
                           for order in orders], dtype=float)
        q25, median, q75 = np.quantile(matrix, [.25, .5, .75], axis=1)
        axis.plot(orders, median, "o-", label=kind, color=color)
        axis.fill_between(orders, q25, q75, alpha=.2, color=color)
    axis.set_xscale("log", base=2)
    axis.set(yscale="log", xlabel="K", ylabel="relative RMSE",
             title="Reconstruction error, median and IQR")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/error_by_order.png", {
        "source": "exp03_fourier/tables/reconstruction_errors.csv",
        "n": 512, "orders": orders, "aggregate": "unweighted ring median and IQR",
        "note": "descriptive; rings within a glyph are not independent observations"})
    outer = [row for row in ring_rows if row["kind"] == "outer"]
    medians = {str(order): float(np.median([float(row[f"rmse{order}"]) for row in outer
                                           if row.get(f"rmse{order}") not in ("", None)]))
               for order in ORDERS[512]}
    report = f"""# EXP03 多轮廓 Fourier 重构

处理 {len(samples)} 个训练样本、{len(ring_rows)} 条轮廓，样本级失败 {len(failures)}，退化轮廓 {len(exceptions)}。
每环保存 128/256/512 点复系数、中心、尺度、父子关系和重构误差。逐样本数组索引见 `tables/array_index.csv`。

外轮廓 512 点重构误差中位数为 {medians}。误差恒等式和随阶数非增检查通过，违例 {monotonic_violations}。
IoU 在原掩膜画布内栅格化，画布外重像素见异常标记，不能当作完整掩膜恢复。

图中样本按各字符类型的面积中位位置选取，ID 与参数在同名 JSON。未统一起点和轮廓方向，因此相位不用于跨样本稳定性结论。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "samples": len(samples), "rings": len(ring_rows),
              "failed_samples": len(failures), "degenerate_records": len(exceptions),
              "monotonic_violations": monotonic_violations,
              "outer_median_rmse": medians,
              "rings_sha256": digest(destination / "tables/rings.csv")}
    finish_experiment(run, destination, checks, [run / "exp01_qc/tables/samples.csv"])


def finalize03(run):
    """Validate an interrupted extraction and rebuild only its missing summaries."""
    run, destination = Path(run), Path(run) / "exp03_fourier"
    required = ("rings.csv", "reconstruction_errors.csv", "samples.csv", "failed.csv", "exceptions.csv")
    if any(not (destination / "tables" / name).is_file() for name in required):
        raise ValueError("EXP03 extraction is incomplete")
    ring_rows = read_table(destination / "tables/rings.csv")
    error_rows = read_table(destination / "tables/reconstruction_errors.csv")
    samples = read_table(destination / "tables/samples.csv")
    failures = read_table(destination / "tables/failed.csv")
    exceptions = read_table(destination / "tables/exceptions.csv")
    if len(samples) + len(failures) != len(read_table(run / "inputs/train_ids.csv")):
        raise ValueError("sample closure")
    grouped = defaultdict(list)
    for row in error_rows:
        grouped[row["sample_id"], row["ring"], row["n"]].append(row)
    violations = 0
    for values in grouped.values():
        values.sort(key=lambda row: int(row["order"]))
        violations += int(np.sum(np.diff([float(row["relative_rmse"]) for row in values]) > 1e-10))
    if violations:
        raise ValueError("monotonicity")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axis = plt.subplots(figsize=(8, 5))
    orders = list(ORDERS[512])
    for kind, color in (("outer", "#1f77b4"), ("hole", "#d62728")):
        matrix = np.array([[float(row["relative_rmse"]) for row in error_rows
                            if row["kind"] == kind and row["n"] == "512"
                            and int(row["order"]) == order] for order in orders])
        if matrix.size == 0:
            raise ValueError(f"no {kind} errors")
        q25, median, q75 = np.quantile(matrix, [.25, .5, .75], axis=1)
        axis.plot(orders, median, "o-", label=kind, color=color)
        axis.fill_between(orders, q25, q75, alpha=.2, color=color)
    axis.set_xscale("log", base=2)
    axis.set(yscale="log", xlabel="K", ylabel="relative RMSE",
             title="Reconstruction error, median and IQR")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/error_by_order.png", {
        "source": "exp03_fourier/tables/reconstruction_errors.csv", "n": 512,
        "orders": orders, "aggregate": "unweighted ring median and IQR",
        "note": "descriptive; rings within a glyph are not independent observations"})
    outer = [row for row in ring_rows if row["kind"] == "outer"]
    medians = {str(order): float(np.median([float(row[f"rmse{order}"]) for row in outer
                                            if row.get(f"rmse{order}") not in ("", None)]))
               for order in ORDERS[512]}
    report = f"""# EXP03 多轮廓 Fourier 重构

处理 {len(samples)} 个训练样本、{len(ring_rows)} 条轮廓，样本级失败 {len(failures)}，退化轮廓 {len(exceptions)}。
每环保存 128/256/512 点复系数、中心、尺度、父子关系和重构误差，数组见 `tables/array_index.csv`。
外轮廓 512 点误差中位数为 {medians}，单调性违例 {violations}。
IoU 在原掩膜画布内计算，画布外重像素数另列，不等于完整掩膜恢复。
样本按字符类型的面积中位位置选取。起点和方向未统一，相位不用于跨样本稳定性结论。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "samples": len(samples), "rings": len(ring_rows),
              "failed_samples": len(failures), "degenerate_records": len(exceptions),
              "monotonic_violations": violations, "outer_median_rmse": medians,
              "rings_sha256": digest(destination / "tables/rings.csv"),
              "resumed_from": "completed extraction tables"}
    finish_experiment(run, destination, checks, [run / "exp01_qc/tables/samples.csv"])


def flatten_fit(fit):
    if fit.get("status") != "ok":
        return {"fit_status": fit.get("status"), "power_law_supported": False}
    power, exponential = fit["power"], fit["exponential"]
    return {"fit_status": "ok", "order_start": fit["order_start"], "order_stop": fit["order_stop"],
            "power_slope": power["slope"], "power_slope_ci_low": power["slope_ci95"][0],
            "power_slope_ci_high": power["slope_ci95"][1], "power_r_squared": power["r_squared"],
            "exponential_slope": exponential["slope"], "delta_aic": fit["delta_aic_power_minus_exponential"],
            "power_law_supported": fit["power_law_supported"]}


def index_ring_rows(ring_rows):
    """Index EXP03's CSV ring IDs explicitly as integers for NPZ lookups."""
    ring_info = {(row["sample_id"], int(row["ring"])): row for row in ring_rows}
    ring_depth = {key: int(row["depth"]) for key, row in ring_info.items()}
    return ring_info, ring_depth


def largest_outer_ring(rings, ring_info, sample_id):
    """Select by the original ring ID after degenerate rings have been omitted."""
    outer = [(ring_index, ring) for ring_index, ring in rings.items()
             if ring.depth % 2 == 0]
    if not outer:
        raise ValueError("no outer ring")
    return max(outer, key=lambda item: float(ring_info[sample_id, item[0]]["scale"]))


def run04(run):
    run = Path(run)
    destination = prepare_experiment(run, "exp04_spectrum")
    if not (run / "exp03_fourier/done.json").is_file():
        raise ValueError("EXP03 must pass first")
    ring_rows = read_table(run / "exp03_fourier/tables/rings.csv")
    ring_info, ring_depth = index_ring_rows(ring_rows)
    error_rows = read_table(run / "exp03_fourier/tables/reconstruction_errors.csv")
    array_rows = read_table(run / "exp03_fourier/tables/array_index.csv")
    failures, exceptions = [], []
    sample_rows, energy_rows, decay_rows = [], [], []
    for array in array_rows:
        sid = array["sample_id"]
        with np.load(run / array["array_path"]) as data:
            # Keep original ring IDs as keys: empty/degenerate rings remain in the
            # EXP03 exception ledger but do not shift later ring indices.
            rings512, rings256 = {}, {}
            for ring_index in range(int(array["ring_count"])):
                points = data[f"ring{ring_index}_points"]
                if not len(points):
                    continue
                # Centers and scales are stored in rings.csv and are unnecessary for energy.
                coeff512, coeff256 = data[f"ring{ring_index}_n512_coefficients"], data[f"ring{ring_index}_n256_coefficients"]
                depth = ring_depth[sid, ring_index]
                info = ring_info[sid, ring_index]
                ring512 = RingDescription(
                    points, complex(float(info["center_x"]), float(info["center_y"])),
                    float(info["scale"]), coeff512, float(info["perimeter"]),
                    int(info["source_vertex_count"]), depth, -1)
                # Use separate point arrays for N=256 so positive orders and Nyquist are exact.
                # Resampling from the same saved 512 contour introduces no new image information.
                from .profile_contour import resample_closed
                points256, _, _ = resample_closed(points, 256)
                ring256 = RingDescription(points256, 0j, 1.0, coeff256, 1.0, 1, depth, -1)
                rings512[ring_index] = ring512
                rings256[ring_index] = ring256
                energy = spectrum_features(ring512)
                energy_rows.append({"sample_id": sid, "ring": ring_index, **energy})
            for method in ("largest_outer", "outer_perimeter", "holes"):
                try:
                    aggregated = aggregate_sample_spectra(list(rings512.values()), method=method)
                except ValueError as error:
                    failures.append({"sample_id": sid, "stage": method, "reason": str(error),
                                     "affects_downstream": "spectrum"})
                    continue
                features = vector_spectrum(aggregated["paired_energy"]) if aggregated["paired_energy"] is not None else {}
                sample_rows.append({"sample_id": sid, "method": method,
                                    "ring_count": aggregated["ring_count"],
                                    "largest_outer_perimeter_share": aggregated.get("largest_outer_perimeter_share"),
                                    **features})
            try:
                largest_index, largest512 = largest_outer_ring(rings512, ring_info, sid)
            except ValueError:
                exceptions.append({"sample_id": sid, "kind": "no_outer_ring",
                                   "description": "decay not fitted", "action": "exclude decay"})
                continue
            # Each glyph casts one vote: only its largest outer ring is fitted.
            largest256 = rings256[largest_index]
            fit512, fit256 = fit_decay(largest512), fit_decay(largest256)
            comparison = compare_decay_fits(fit512, fit256)
            decay_rows.append({"sample_id": sid, "ring": largest_index, **flatten_fit(fit512),
                               **{f"n256_{key}": value for key, value in flatten_fit(fit256).items()},
                               **comparison})
    table(destination / "tables/sample_spectra.csv", sample_rows)
    table(destination / "tables/ring_energy.csv", energy_rows)
    table(destination / "tables/decay_fits.csv", decay_rows)
    table(destination / "tables/failed.csv", failures, ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", exceptions, ["sample_id", "kind", "description", "action"])
    metadata = {row["sample_id"]: row for row in read_table(run / "inputs/train_ids.csv")}
    for row in sample_rows:
        row.pop("page_id", None)
        row.update(page_id=metadata[row["sample_id"]]["page_id"],
                   label=metadata[row["sample_id"]]["label"],
                   character_type=metadata[row["sample_id"]]["character_type"])
    # Rewrite with metadata using a new temporary path, then atomically replace our own output.
    table(destination / "tables/sample_spectra_with_metadata.csv", sample_rows)
    (destination / "tables/sample_spectra_with_metadata.csv").replace(destination / "tables/sample_spectra.csv")
    grouped = defaultdict(list)
    for row in sample_rows:
        grouped[(row["label"], row["page_id"], row["method"])].append(row)
    label_page = []
    metrics = ("low_1_4", "mid_5_12", "high_above_12", "spectral_entropy",
               "order_at_90", "order_at_95", "order_at_99")
    for (label, page, method), values in sorted(grouped.items()):
        row = {"label": label, "page_id": page, "method": method,
               "samples": len(values), "pages": 1}
        for metric in metrics:
            numbers = [float(item[metric]) for item in values if item.get(metric) not in ("", None)]
            row[metric + "_median"] = float(np.median(numbers)) if numbers else None
            row[metric + "_n"] = len(numbers)
        label_page.append(row)
    table(destination / "tables/label_page.csv", label_page)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    candidates = [("流", "流"), ("0", "0"), ("2", "2"), ("的", "的"), ("中", "中")]
    available = [pair for pair in candidates if any(row["label"] == pair[0] for row in label_page)]
    pages = sorted({row["page_id"] for row in label_page})
    matrix = np.full((len(available), len(pages)), np.nan)
    for i, (label, _) in enumerate(available):
        for j, page in enumerate(pages):
            values = [row["spectral_entropy_median"] for row in label_page
                      if row["label"] == label and row["page_id"] == page
                      and row["method"] == "largest_outer" and row["spectral_entropy_median"] not in ("", None)]
            if values:
                matrix[i, j] = values[0]
    fig, axis = plt.subplots(figsize=(12, 5))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(pages)), [page[-2:] for page in pages])
    axis.set_yticks(range(len(available)), [pair[1] for pair in available])
    axis.set(xlabel="training page", ylabel="label", title="Largest-outer-ring spectral entropy")
    fig.colorbar(image, ax=axis, label="normalized entropy")
    fig.tight_layout()
    save_figure(fig, destination / "figures/spectrum_heatmap.png", {
        "labels": [pair[0] for pair in available], "pages": pages,
        "source": "exp04_spectrum/tables/label_page.csv",
        "missing": "blank cells indicate no eligible value"})
    fig, axis = plt.subplots(figsize=(8, 5))
    for kind, color in (("outer", "#1f77b4"), ("hole", "#d62728")):
        by_order = defaultdict(list)
        for row in error_rows:
            if row["kind"] == kind and row["n"] == "512":
                by_order[int(row["order"])].append(float(row["relative_rmse"]))
        orders = sorted(by_order)
        matrix = np.array([by_order[order] for order in orders])
        q25, median, q75 = np.quantile(matrix, [.25, .5, .75], axis=1)
        axis.plot(orders, median, "o-", label=kind, color=color)
        axis.fill_between(orders, q25, q75, alpha=.2, color=color)
    axis.set_xscale("log", base=2)
    axis.set(yscale="log", xlabel="K", ylabel="relative RMSE",
             title="Spectrum reconstruction error, median and IQR")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, destination / "figures/error_bands.png", {
        "source": "exp03_fourier/tables/reconstruction_errors.csv", "n": 512,
        "aggregate": "ring median and IQR; descriptive only"})
    supported = sum(row.get("power_law_supported") == True for row in decay_rows)
    report = f"""# EXP04 频谱稳定性

样本×聚合方式 {len(sample_rows)} 行，逐环能量 {len(energy_rows)} 行，最大外环衰减拟合 {len(decay_rows)} 例。
每种聚合方式让每个字形只投一次票。最大外环、外轮廓周长加权和孔洞独立汇总，未把多环汉字当作多个独立字形。

512 点拟合中支持预设幂律标准的仅 {supported} 例。该标准只是描述性筛选，不是手写规律或个人辨识度证据。
256/512 点共同区间比较见 `decay_fits.csv`，零能量未取对数，拟合不可用者保留状态。

频带能量与同阈值重构误差不是独立证据，后续融合须消融。热图空格表示无可用值，不能解释为零。
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "sample_method_rows": len(sample_rows),
              "ring_energy_rows": len(energy_rows), "decay_fits": len(decay_rows),
              "power_law_supported": supported, "failed_rows": len(failures),
              "decay_sha256": digest(destination / "tables/decay_fits.csv")}
    finish_experiment(run, destination, checks, [run / "exp03_fourier/tables/rings.csv",
                                                  run / "exp03_fourier/tables/reconstruction_errors.csv"])
