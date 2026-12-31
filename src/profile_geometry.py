"""EXP02: global shape moments and principal-axis measurements."""
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .profile_common import (iter_training, prepare_experiment, finish_experiment,
                             table, read_table, read, write_json, digest, save_figure)

SIGN_LOG = "sign(x) * log10(1 + abs(x))"


def signed_log(values):
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def vertical_slant(contours):
    """Arc-length-weighted angle of near-vertical contour tangents from vertical."""
    angles, weights = [], []
    for contour in contours:
        points = contour[:, 0, :].astype(float)
        if len(points) < 3:
            continue
        tangent = (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)) / 2
        length = np.linalg.norm(tangent, axis=1)
        select = (np.abs(tangent[:, 1]) > np.abs(tangent[:, 0])) & (length > 0)
        if select.any():
            angles.extend(np.arctan2(tangent[select, 0], -tangent[select, 1]).tolist())
            weights.extend(length[select].tolist())
    if not angles:
        return None, 0.0
    angles, weights = np.asarray(angles), np.asarray(weights)
    order = np.argsort(angles)
    cumulative = np.cumsum(weights[order])
    index = min(np.searchsorted(cumulative, cumulative[-1] / 2), len(order) - 1)
    return float(np.degrees(angles[order][index])), float(weights.sum())


def measure_geometry(mask):
    mask = np.asarray(mask, dtype=bool)
    yy, xx = np.nonzero(mask)
    if not xx.size:
        raise ValueError("empty mask")
    x_min, x_max = int(xx.min()), int(xx.max())
    y_min, y_max = int(yy.min()), int(yy.max())
    height, width = y_max - y_min + 1, x_max - x_min + 1
    area = int(xx.size)
    image = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    depths = []
    for index in range(len(contours)):
        parent, depth = index, 0
        while hierarchy[0, parent, 3] >= 0:
            parent = int(hierarchy[0, parent, 3])
            depth += 1
        depths.append(depth)
    outer_perimeter = sum(cv2.arcLength(contour, True)
                          for contour, depth in zip(contours, depths) if depth % 2 == 0)
    total_perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    points = np.column_stack([xx, yy]).astype(np.int32)
    hull = cv2.convexHull(points)
    hull_canvas = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hull_canvas, hull, 1)
    hull_area = int(hull_canvas.sum())
    moments = cv2.moments(image, binaryImage=True)
    covariance = np.array([[moments["mu20"], moments["mu11"]],
                           [moments["mu11"], moments["mu02"]]], dtype=float) / area
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = 0.5 * np.arctan2(2 * covariance[1, 0],
                            covariance[0, 0] - covariance[1, 1])
    reliability = ((eigenvalues[-1] - eigenvalues[0]) /
                   (eigenvalues[-1] + eigenvalues[0])) if eigenvalues.sum() > 0 else None
    hu = np.asarray(cv2.HuMoments(moments), dtype=float).ravel()
    normalized = {}
    for order in ((0, 2), (1, 1), (2, 0), (0, 3), (1, 2), (2, 1), (3, 0)):
        raw = moments[f"mu{order[0]}{order[1]}"]
        normalized[f"eta{order[0]}{order[1]}"] = float(
            raw / area ** (1 + sum(order) / 2)) if area else None
    slant, vertical_weight = vertical_slant(
        [contour for contour, depth in zip(contours, depths) if depth % 2 == 0])
    geometry = dict(area=area, width=width, height=height, aspect=width / height,
                    occupancy=area / (width * height), hull_fill=area / hull_area,
                    outer_perimeter_px=float(outer_perimeter),
                    total_perimeter_px=float(total_perimeter),
                    complexity=float(total_perimeter ** 2 / (4 * np.pi * area)),
                    components=sum(depth % 2 == 0 for depth in depths),
                    holes=sum(depth % 2 == 1 for depth in depths),
                    cx=float(xx.mean()), cy=float(yy.mean()),
                    normalized_cx=float((xx.mean() - x_min + 0.5) / width),
                    normalized_cy=float((yy.mean() - y_min + 0.5) / height),
                    axis_rad=float(axis) if np.isfinite(axis) else None,
                    axis_reliability=float(reliability) if reliability is not None else None,
                    axis_quality=("missing" if reliability is None else
                                  "low" if reliability < 0.1 else "usable"),
                    vertical_slant_deg=slant, vertical_weight=vertical_weight)
    moments_row = dict(sample_id=None, **{f"hu{i+1}": float(value) for i, value in enumerate(hu)},
                       **{f"hu{i+1}_signed_log10": float(value) for i, value in enumerate(signed_log(hu))},
                       **{f"hu{i+1}_zero": int(value == 0) for i, value in enumerate(hu)},
                       **normalized)
    quality = dict(sample_id=None, axis_rad=geometry["axis_rad"],
                   axis_reliability=geometry["axis_reliability"],
                   axis_quality=geometry["axis_quality"],
                   vertical_slant_deg=slant, vertical_weight=vertical_weight,
                   lambda_major=float(eigenvalues[-1]), lambda_minor=float(eigenvalues[0]),
                   eigenvector_major_x=float(eigenvectors[0, -1]),
                   eigenvector_major_y=float(eigenvectors[1, -1]))
    return geometry, moments_row, quality


def choose_examples(rows, limit=24, seed=59):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["character_type"]].append(row)
    chosen = []
    for character_type in sorted(groups):
        by_page = defaultdict(list)
        for row in groups[character_type]:
            by_page[row["page_id"]].append(row)
        for page in by_page:
            by_page[page].sort(key=lambda row: (row["area"], row["sample_id"]))
            rng.shuffle(by_page[page])
        pages = sorted(by_page)
        index = 0
        while len(chosen) < min(limit, len(rows)) and any(by_page.values()):
            page = pages[index % len(pages)]
            if by_page[page]:
                chosen.append(by_page[page].pop(0))
            index += 1
            if index > 10000:
                break
    return chosen[:limit]


def run(run):
    run = Path(run)
    destination = prepare_experiment(run, "exp02_geometry")
    if not (run / "exp01_qc/done.json").is_file():
        raise ValueError("EXP01 must pass first")
    geometry_rows, moment_rows, quality_rows, failures, exceptions = [], [], [], [], []
    for meta, mask in iter_training(run):
        sid = meta["sample_id"]
        try:
            geometry, moments, quality = measure_geometry(mask)
            identity = {key: meta[key] for key in ("sample_id", "page_id", "character_label",
                                                   "character_type", "split")}
            geometry_rows.append({**identity, **geometry})
            moment_rows.append({**identity, **moments})
            quality_rows.append({**identity, **quality})
        except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
            failures.append({"sample_id": sid, "stage": "geometry", "reason": str(error),
                             "affects_downstream": "geometry,moments,axis"})
    table(destination / "tables/geometry.csv", geometry_rows)
    table(destination / "tables/moments.csv", moment_rows)
    table(destination / "tables/axis_quality.csv", quality_rows)
    table(destination / "tables/failed.csv", failures,
          ["sample_id", "stage", "reason", "affects_downstream"])
    table(destination / "tables/exceptions.csv", exceptions,
          ["sample_id", "kind", "description", "action"])
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    types = sorted({row["character_type"] for row in geometry_rows})
    colors = {kind: plt.cm.tab10(index) for index, kind in enumerate(types)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for kind in types:
        subset = [row for row in geometry_rows if row["character_type"] == kind]
        axes[0].scatter([row["normalized_cx"] for row in subset],
                        [1 - row["normalized_cy"] for row in subset], s=4,
                        alpha=.25, color=colors[kind], label=kind, rasterized=True)
    axes[0].set(xlabel="normalized x", ylabel="normalized y (up)", title="Centroid density by type")
    axes[0].legend(markerscale=3)
    examples = choose_examples(geometry_rows, 24)
    masks = {}
    # Masks are rendered from the same verified iterator during a second pass.
    wanted = {row["sample_id"] for row in examples}
    for meta, mask in iter_training(run):
        if meta["sample_id"] in wanted:
            masks[meta["sample_id"]] = mask
    for kind in types:
        subset = [row for row in geometry_rows if row["character_type"] == kind]
        axes[1].hist([row["aspect"] for row in subset], bins=30, alpha=.45,
                     label=kind, color=colors[kind], density=True)
        axes[2].hist([np.log10(row["area"]) for row in subset], bins=30, alpha=.45,
                     label=kind, color=colors[kind], density=True)
    axes[1].set(xlabel="W / H", ylabel="density", title="Aspect distribution")
    axes[2].set(xlabel="log10(area / pixel)", ylabel="density", title="Size distribution")
    common = sorted({row["character_label"] for row in geometry_rows})
    page_counts = {label: len({row["page_id"] for row in geometry_rows
                              if row["character_label"] == label}) for label in common}
    labels = sorted((label for label in ("流", "0", "2") if page_counts.get(label, 0) >= 5))
    fig.tight_layout()
    save_figure(fig, destination / "figures/centroids.png", {
        "source": "exp02_geometry/tables/geometry.csv", "sample_count": len(geometry_rows),
        "coordinate_transform": "plot y=1-normalized_cy", "seed": 59})
    fig, axes = plt.subplots(3, 8, figsize=(16, 7))
    for axis, row in zip(axes.ravel(), examples):
        mask = masks[row["sample_id"]]
        axis.imshow(mask, cmap="gray_r")
        if row["axis_rad"] is not None and row["axis_reliability"] >= .1:
            angle = row["axis_rad"]
            axis.plot([row["cx"] - 8 * np.cos(angle), row["cx"] + 8 *np.cos(angle)],
                      [row["cy"] - 8 * np.sin(angle), row["cy"] + 8 * np.sin(angle)],
                      color="#d62728", lw=1)
        axis.set_axis_off()
        quality = row["axis_quality"]
        axis.set_title(f"{row['sample_id']}\n{row['character_label']} {quality}", fontsize=6)
    fig.suptitle("Principal axis; near-isotropic and missing axes are labelled")
    fig.tight_layout()
    save_figure(fig, destination / "figures/axes.png", {
        "samples": [row["sample_id"] for row in examples],
        "selection": "deterministic page/area strata, seed 59", "seed": 59})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, label in zip(axes, labels):
        subset = [row for row in geometry_rows if row["character_label"] == label]
        pages = sorted({row["page_id"] for row in subset})
        axis.boxplot([[row["aspect"] for row in subset if row["page_id"] == page]
                      for page in pages], tick_labels=pages, showfliers=True)
        axis.tick_params(axis="x", rotation=70, labelsize=7)
        axis.set_title(f"{label}: aspect across pages")
        axis.set_ylabel("W / H")
    if not labels:
        for axis in axes:
            axis.text(.5, .5, "Insufficient multi-page labels", ha="center")
    fig.tight_layout()
    save_figure(fig, destination / "figures/cross_page.png", {
        "labels": labels, "minimum_pages": 5, "metric": "aspect",
        "samples_per_page": "all available; descriptive, not inferential"})
    table(destination / "tables/figure_examples.csv",
          [{"figure": "axes", "sample_id": row["sample_id"]} for row in examples])
    quality_counts = {kind: sum(row["axis_quality"] == kind for row in quality_rows)
                      for kind in ("usable", "low", "missing")}
    report = f"""# EXP02 几何矩与主轴

训练样本 {len(geometry_rows)} 例，失败 {len(failures)} 例。主轴质量 {quality_counts}。
所有量由精确二值掩膜计算，面积采用像素数，周长采用轮廓边界中心。Hu 原值、符号对数和零值标记分别保存。

## 结果与边界

- 宽高比、占墨率、凸包填充率、总周长复杂度、中心矩、归一化中心矩和 Hu 七矩见表。
- 近等轴样本保留原值，但主轴不用于方向统计。竖向切线斜度独立保存。
- 图为例按页与面积分层、种子 59 选取，ID 见 `tables/figure_examples.csv`。跨页箱线图仅作描述。
- 未进行旋转、镜像或各向异性归一化，未读取留出页特征。

## 复现

`python -m src.profile_experiments exp02 <run>`
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {"status": "passed", "input_samples": len(read_table(run / "inputs/train_ids.csv")),
              "geometry_samples": len(geometry_rows), "failed_samples": len(failures),
              "axis_quality": quality_counts,
              "geometry_sha256": digest(destination / "tables/geometry.csv")}
    finish_experiment(run, destination, checks, [run / "exp01_qc/tables/samples.csv"])
