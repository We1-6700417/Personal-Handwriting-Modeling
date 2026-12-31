"""EXP01: training-mask quality, review strata and sensitivity controls."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from .geometry import measure
from .profile_common import (HOLDOUT, digest, finish_experiment, iter_training,
                             prepare_experiment, read, read_table, save_figure,
                             table, write_json)
from .skeleton import trace

MARGIN_PX = 8
REVIEW_PER_TYPE = 40
BASELINE_THRESHOLD = 155
SENSITIVITY_FIELDS = [
    "sample_id", "page_id", "label", "character_type", "method", "method_class",
    "valid", "exclusion_reason", "area", "holes", "euler", "components",
    "endpoints", "junction_pixels", "isolated", "branches", "aspect",
    "complexity", "width_px", "area_delta", "holes_delta", "euler_delta",
    "components_delta", "endpoints_delta", "junction_pixels_delta", "isolated_delta",
    "branches_delta", "aspect_delta", "complexity_delta", "width_px_delta",
    "topology_changed", "mask_iou", "added_pixels", "removed_pixels",
    "boundary_contact",
]


def threshold_mask(gray, threshold):
    """Pillow grayscale convention: dark pixels strictly below the threshold."""
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("source crop must be a 2-D uint8 grayscale image")
    return gray < threshold


def perturb_mask(mask, operation):
    mask = np.asarray(mask, dtype=bool)
    if operation == "erode":
        return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                         iterations=1).astype(bool)
    if operation == "dilate":
        return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                          iterations=1).astype(bool)
    raise ValueError(operation)


def rectangle_distance(first, second):
    """Euclidean distance between two half-open [x_min,y_min,x_max,y_max] boxes."""
    dx = max(second[0] - first[2], first[0] - second[2], 0)
    dy = max(second[1] - first[3], first[1] - second[3], 0)
    return float(np.hypot(dx, dy))


def neighbor_distance(sample_id, bounding_box, page_samples):
    distances = [rectangle_distance(bounding_box, list(row["bounding_box"]))
                 for row in page_samples if row["sample_id"] != sample_id]
    return min(distances) if distances else None


def isolation_candidate(distance, bounding_box, page_width, page_height):
    x_min, y_min, x_max, y_max = bounding_box
    return ((distance is None or distance >= MARGIN_PX) and
            0 <= x_min < x_max <= page_width and 0 <= y_min < y_max <= page_height)


def ensure_training_page(page):
    if page.get("page_id") in HOLDOUT or page.get("split") != "train":
        raise ValueError("holdout page may not be opened for EXP01")
    return page


def measure_variant(mask, exact=None):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return dict(area=0, holes=None, euler=None, components=0, endpoints=0,
                    junction_pixels=0, isolated=0, branches=0, aspect=None,
                    complexity=None, width_px=None)
    features, rings = measure(mask)
    graph, _, skeleton, _ = trace(mask)
    width = float(graph["width_px"]) if skeleton.any() else None
    result = {key: features.get(key) for key in
              ("area", "holes", "euler", "components", "aspect", "complexity")}
    result.update({key: graph.get(key) for key in
                   ("endpoints", "junction_pixels", "isolated", "branches")})
    result["width_px"] = width
    result["contour_rings"] = len(rings)
    result["point_contours"] = sum(len(ring[2]) < 2 for ring in rings)
    result["usable_contours"] = sum(len(ring[2]) >= 2 for ring in rings)
    if exact is not None:
        exact = np.asarray(exact, dtype=bool)
        union = np.logical_or(mask, exact).sum()
        result["mask_iou"] = float(np.logical_and(mask, exact).sum() / union) if union else None
        result["added_pixels"] = int(np.logical_and(mask, ~exact).sum())
        result["removed_pixels"] = int(np.logical_and(~mask, exact).sum())
    return result


def mask_changes(mask, exact):
    mask, exact = np.asarray(mask, bool), np.asarray(exact, bool)
    union = np.logical_or(mask, exact).sum()
    return {
        "mask_iou": float(np.logical_and(mask, exact).sum() / union) if union else None,
        "added_pixels": int(np.logical_and(mask, ~exact).sum()),
        "removed_pixels": int(np.logical_and(~mask, exact).sum()),
    }


def _review_reasons(row):
    reasons = []
    mapping = (
        ("processing_failed", "failed"), ("baseline_failed", "baseline failed"),
        ("tiny_area", "tiny"), ("isolated_pixel", "isolated"),
        ("point_contour", "point contour"), ("no_curvature", "no curvature"),
        ("page_edge", "page edge"), ("thin_stroke", "thin"),
        ("crossing_candidate", "crossing"), ("has_holes", "holes"),
        ("small_attachment", "small attachment"), ("extreme_value", "extreme"),
    )
    for key, reason in mapping:
        if row.get(key):
            reasons.append(reason)
    return reasons


def select_review_ids(rows, limit=REVIEW_PER_TYPE, seed=59):
    """Deterministic page/size strata with reserved places for quality exceptions."""
    rng = np.random.default_rng(seed)
    selected = []
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["character_type"]].append(row)
    for character_type in sorted(by_type):
        items = by_type[character_type]
        special = [row for row in items if _review_reasons(row)]
        priority = {"processing_failed": 0, "baseline_failed": 0, "tiny_area": 1,
                    "isolated_pixel": 1, "point_contour": 1, "no_curvature": 1,
                    "page_edge": 2}
        special.sort(key=lambda row: (min((priority.get(key, 3) for key in priority
                                          if row.get(key)), default=3),
                                      row["sample_id"]))
        chosen, used = [], set()
        for row in special[:min(24, limit)]:
            chosen.append(row)
            used.add(row["sample_id"])
        by_page = defaultdict(list)
        for row in items:
            if row["sample_id"] not in used:
                by_page[row["page_id"]].append(row)
        strata = {}
        for page, page_rows in by_page.items():
            page_rows.sort(key=lambda row: (row["area"], row["sample_id"]))
            parts = np.array_split(np.arange(len(page_rows)), min(3, len(page_rows)))
            strata[page] = []
            for part in parts:
                indices = part.tolist()
                rng.shuffle(indices)
                strata[page].append(iter([page_rows[index] for index in indices]))
        pages = sorted(strata)
        level = 0
        while len(chosen) < min(limit, len(items)) and any(strata.values()):
            for page in pages:
                if len(chosen) >= min(limit, len(items)):
                    break
                queues = strata[page]
                for offset in range(len(queues)):
                    try:
                        row = next(queues[(level + offset) % len(queues)])
                    except StopIteration:
                        continue
                    if row["sample_id"] not in used:
                        chosen.append(row)
                        used.add(row["sample_id"])
                        break
            level += 1
            if level > 10000:
                break
        if len(chosen) < min(limit, len(items)):
            for row in special:
                if len(chosen) >= min(limit, len(items)):
                    break
                if row["sample_id"] not in used:
                    chosen.append(row)
                    used.add(row["sample_id"])
        for row in chosen:
            selected.append({**row, "review_reasons": ";".join(_review_reasons(row))})
    return selected


def sensitivity_summary(rows):
    exact = {row["sample_id"]: row for row in rows if row["method"] == "exact"}
    output = []
    for method in sorted({row["method"] for row in rows if row["method"] != "exact"}):
        subset = [row for row in rows if row["method"] == method and row["valid"]]
        parent = [exact[row["sample_id"]] for row in subset]
        record = dict(method=method, method_class=subset[0]["method_class"] if subset else "",
                      comparable=len(subset),
                      topology_change_rate=float(np.mean([row["topology_changed"] for row in subset]))
                      if subset else None,
                      median_mask_iou=float(np.median([row["mask_iou"] for row in subset]))
                      if subset and all(row["mask_iou"] is not None for row in subset) else None)
        for metric in ("area", "aspect", "complexity", "endpoints"):
            pairs = [(float(base[metric]), float(row[metric])) for base, row in zip(parent, subset)
                     if base[metric] is not None and row[metric] is not None]
            deltas = [abs(new - old) for old, new in pairs]
            record[f"{metric}_median_absolute_change"] = float(np.median(deltas)) if deltas else None
            record[f"{metric}_q95_absolute_change"] = (
                float(np.quantile(deltas, .95)) if deltas else None)
            if len(pairs) >= 3:
                old = np.array([pair[0] for pair in pairs])
                new = np.array([pair[1] for pair in pairs])
                if np.ptp(old) > 0 and np.ptp(new) > 0:
                    record[f"{metric}_spearman"] = float(spearmanr(old, new).statistic)
                else:
                    record[f"{metric}_spearman"] = None
            else:
                record[f"{metric}_spearman"] = None
        output.append(record)
    return output


def _replace_table(path, rows, fields=None):
    if path.exists():
        path.unlink()
    table(path, rows, fields)


def _page_loader(run):
    source = Path(read(run / "run.json")["source"])
    train_pages = {row["page_id"] for row in read_table(run / "inputs/pages.csv")
                   if row["split"] == "train"}
    pages = {}
    for pid in sorted(train_pages):
        page = read(source / f"{pid}.json")
        ensure_training_page(page["page"])
        pages[pid] = page
    images = {}

    def load(pid, grayscale=False):
        if pid not in pages:
            raise ValueError("non-training page requested")
        data = pages[pid]
        if not grayscale:
            return data
        if pid not in images:
            if len(images) >= 2:
                images.pop(next(iter(images)))
            with Image.open(data["page"]["image_path"]) as image:
                images[pid] = np.asarray(image.convert("L"))
        return data, images[pid]

    return load


def _context(page, bounding_box, factor=.3):
    x_min, y_min, x_max, y_max = bounding_box
    width, height = x_max - x_min, y_max - y_min
    pad_x = max(8, int(round(width * factor)))
    pad_y = max(8, int(round(height * factor)))
    left = max(0, x_min - pad_x)
    top = max(0, y_min - pad_y)
    right = min(page["width"], x_max + pad_x)
    bottom = min(page["height"], y_max + pad_y)
    return left, top, right, bottom


def _render_context(gray, page, bounding_box, mask, skeleton):
    left, top, right, bottom = _context(page, bounding_box)
    crop = np.asarray(gray[top:bottom, left:right]).astype(float)
    rgb = np.repeat(crop[..., None], 3, axis=2) / 255
    local = np.zeros(crop.shape, bool)
    x_min, y_min, x_max, y_max = bounding_box
    local[y_min - top:y_max - top, x_min - left:x_max - left] = mask
    contour = local & ~cv2.erode(local.astype(np.uint8), np.ones((3, 3), np.uint8),
                                iterations=1).astype(bool)
    rgb[local] = .65 * rgb[local] + .35 * np.array([1., .15, .15])
    rgb[contour] = np.array([.65, 0., 0.])
    local_sk = np.zeros(crop.shape, bool)
    local_sk[y_min - top:y_max - top, x_min - left:x_max - left] = skeleton
    rgb[local_sk] = np.array([0., .85, 1.])
    return rgb, (left, top, right, bottom)


def _choose_perturbation_examples(rows, per_class=6, seed=59):
    rng = np.random.default_rng(seed)
    chosen = []
    rows = [row for row in rows if not row["processing_failed"]]
    for eligible in (True, False):
        items = [row for row in rows if row["raw_rethreshold_eligible"] == eligible]
        groups = defaultdict(list)
        for row in items:
            groups[(row["character_type"], row["page_id"])].append(row)
        for group in groups.values():
            group.sort(key=lambda row: row["sample_id"])
            rng.shuffle(group)
        keys = sorted(groups)
        index = 0
        while len([row for row in chosen if row["raw_rethreshold_eligible"] == eligible]) < min(per_class, len(items)):
            if index >= len(keys) * 20:
                break
            key = keys[index % len(keys)]
            if groups[key]:
                chosen.append(groups[key].pop(0))
            index += 1
    return chosen


def _make_figures(run, destination, review_rows, sample_by_id, loader):
    """Render original context plus exact mask/skeleton and paired perturbations."""
    perturbation_rows = _choose_perturbation_examples(list(sample_by_id.values()),
                                                       per_class=6, seed=59)
    wanted = {row["sample_id"] for row in review_rows}
    wanted.update(row["sample_id"] for row in perturbation_rows)
    selected = {}
    for meta, mask in iter_training(run):
        if meta["sample_id"] in wanted:
            _, _, skeleton, _ = trace(mask)
            selected[meta["sample_id"]] = {"mask": mask, "skeleton": skeleton,
                                            "bounding_box": list(meta["bounding_box"])}
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    columns = 10
    row_count = int(np.ceil(len(review_rows) / columns))
    figure, axes = plt.subplots(row_count, columns,
                                figsize=(columns * 2.0, row_count * 2.15), squeeze=False)
    provenance_samples = []
    for axis, row in zip(axes.ravel(), review_rows):
        data, gray = loader(row["page_id"], grayscale=True)
        item = selected[row["sample_id"]]
        rendered, context = _render_context(gray, data["page"], item["bounding_box"],
                                             item["mask"], item["skeleton"])
        axis.imshow(rendered)
        axis.set_axis_off()
        axis.set_title(f"{row['sample_id']}\n{row['label']} | {row['review_reasons']}",
                       fontsize=5.5, pad=2)
        provenance_samples.append({
            "sample_id": row["sample_id"], "page_id": row["page_id"],
            "source_image_sha256": data["page"]["sha256"],
            "context_box_half_open": context, "bounding_box": item["bounding_box"],
            "review_reasons": row["review_reasons"],
        })
    for axis in axes.ravel()[len(review_rows):]:
        axis.set_axis_off()
    figure.suptitle("训练页精确掩膜复核　红色=掩膜与边界　青色=骨架", fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, .99))
    save_figure(figure, destination / "figures/mask_audit.png", {
        "source": "verified training masks and original page context",
        "features_sha256": digest(run / "baseline/features.csv"),
        "selection": "review_ids.csv; page/size strata and quality exceptions",
        "samples": provenance_samples,
        "native_visual_review": "pending_root_review",
    })
    methods = ("exact", "threshold_145", "threshold_155", "threshold_165",
               "erode_3x3", "dilate_3x3")
    figure, axes = plt.subplots(len(perturbation_rows), len(methods),
                                figsize=(13.2, max(3, len(perturbation_rows) * 1.55)),
                                squeeze=False)
    provenance_perturb = []
    for row_index, row in enumerate(perturbation_rows):
        sid = row["sample_id"]
        item = selected[sid]
        exact = item["mask"]
        data, gray = loader(row["page_id"], grayscale=True)
        x_min, y_min, x_max, y_max = item["bounding_box"]
        crop = gray[y_min:y_max, x_min:x_max]
        if row["raw_rethreshold_eligible"]:
            variants = {"exact": exact, **{
                f"threshold_{threshold}": threshold_mask(crop, threshold)
                for threshold in (145, 155, 165)}}
        else:
            variants = {"exact": exact}
        variants.update({"erode_3x3": perturb_mask(exact, "erode"),
                         "dilate_3x3": perturb_mask(exact, "dilate")})
        for column_index, method in enumerate(methods):
            axis = axes[row_index, column_index]
            if method in variants:
                axis.imshow(variants[method], cmap="gray_r", interpolation="nearest")
            else:
                axis.imshow(crop, cmap="gray", interpolation="nearest")
                axis.text(.5, .5, "not eligible", ha="center", va="center",
                          transform=axis.transAxes, color="red", fontsize=7)
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(method, fontsize=8)
            if column_index == 0:
                kind = "raw" if row["raw_rethreshold_eligible"] else "fallback"
                axis.set_ylabel(f"{sid}\n{row['label']} | {kind}", fontsize=6)
        provenance_perturb.append({
            "sample_id": sid, "page_id": row["page_id"],
            "source_image_sha256": data["page"]["sha256"],
            "raw_rethreshold_eligible": row["raw_rethreshold_eligible"],
            "exclusion_reason": row["raw_exclusion_reason"],
        })
    figure.suptitle("同样本配对扰动　阈值仅用于孤立样本；腐蚀/膨胀不是替代掩膜", fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, .99))
    save_figure(figure, destination / "figures/perturbations.png", {
        "samples": provenance_perturb, "methods": list(methods),
        "selection": "up to 6 raw-threshold and 6 fallback examples, seed 59",
        "thresholds": [145, 155, 165], "kernel": "3x3, one iteration",
        "native_visual_review": "pending_root_review",
    })
    table(destination / "tables/figure_examples.csv", [
        {"figure": "mask_audit", "sample_id": row["sample_id"]} for row in review_rows
    ] + [{"figure": "perturbations", "sample_id": row["sample_id"]}
         for row in perturbation_rows])


def run(run):
    """Execute EXP01. Source images are opened only for whitelisted training pages."""
    run = Path(run)
    destination = prepare_experiment(run, "exp01_qc")
    config = read(run / "config.json")
    if config["split"] != "train" or config["threshold"] != BASELINE_THRESHOLD:
        raise ValueError("configuration mismatch")
    loader = _page_loader(run)
    baseline_rows = read_table(run / "baseline/features.csv")
    baseline = {row["sample_id"]: row for row in baseline_rows}
    if len(baseline) != len(baseline_rows):
        raise ValueError("duplicate baseline IDs")
    baseline_failed = read(run / "baseline/failed.json")
    failed_ids = {row[0] for row in baseline_failed}
    if set(baseline) & failed_ids:
        raise ValueError("baseline success/failure overlap")
    warning_rows = read(run / "baseline/warnings.json")
    warnings = defaultdict(list)
    for row in warning_rows:
        warnings[row[0]].append(row[-1])
    input_ids = {row["sample_id"] for row in read_table(run / "inputs/train_ids.csv")}
    if set(baseline) | failed_ids != input_ids:
        raise ValueError("baseline does not close against training IDs")

    samples, failures, exceptions = [], [], []
    page_samples = defaultdict(list)
    # First read metadata only to determine confirmed-neighbor isolation.
    for meta, mask in iter_training(run):
        page_samples[meta["page_id"]].append(meta)
    for meta, mask in iter_training(run):
        sid, pid = meta["sample_id"], meta["page_id"]
        try:
            page = loader(pid)["page"]
            bbox = list(meta["bounding_box"])
            distance = neighbor_distance(sid, bbox, page_samples[pid])
            candidate = isolation_candidate(distance, bbox, page["width"], page["height"])
            exact = measure_variant(mask)
            if exact["area"] == 0:
                raise ValueError("empty exact mask")
            base = baseline.get(sid, {})
            point_contour = "point contour" in warnings[sid] or exact["point_contours"] > 0
            no_curvature = not int(base.get("usable") or 0)
            touches_edge = (bbox[0] == 0 or bbox[1] == 0 or
                            bbox[2] == page["width"] or bbox[3] == page["height"])
            width = exact["width_px"]
            row = {
                "sample_id": sid, "page_id": pid, "label": meta["character_label"],
                "character_type": meta["character_type"], "split": meta["split"],
                "bounding_box": bbox, "area": int(exact["area"]),
                "width": bbox[2] - bbox[0], "height": bbox[3] - bbox[1],
                "box_diagonal_px": float(np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])),
                "aspect": exact["aspect"], "complexity": exact["complexity"],
                "holes": exact["holes"], "euler": exact["euler"],
                "components": exact["components"], "contour_rings": exact["contour_rings"],
                "point_contours": exact["point_contours"],
                "usable_contours": exact["usable_contours"],
                "endpoints": exact["endpoints"], "junction_pixels": exact["junction_pixels"],
                "branches": exact["branches"], "isolated": exact["isolated"],
                "usable_curvature_branches": int(base.get("usable") or 0),
                "width_px": width, "page_width": page["width"], "page_height": page["height"],
                "touches_page_edge": touches_edge,
                "tiny_area": exact["area"] < 4,
                "isolated_pixel": exact["area"] == 1 or exact["isolated"] > 0,
                "point_contour": point_contour, "no_curvature": no_curvature,
                "has_holes": exact["holes"] > 0,
                "crossing_candidate": exact["junction_pixels"] > 0,
                "thin_stroke": width is not None and width <= 2.0,
                "small_attachment": (exact["area"] < 20 or
                                     np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 18),
                "eligible_geometry": True,
                "eligible_fourier": exact["usable_contours"] > 0,
                "eligible_topology": exact["branches"] > 0 or exact["isolated"] > 0,
                "eligible_curvature": not no_curvature,
                "baseline_failed": sid in failed_ids, "processing_failed": False,
                "neighbor_min_distance_px": distance, "isolation_candidate": candidate,
                "raw_rethreshold_eligible": False, "raw_exclusion_reason": "",
                "review_required": False,
            }
            row["extreme_value"] = False
            samples.append(row)
        except (ValueError, KeyError, cv2.error) as error:
            failures.append({"sample_id": sid, "stage": "exact_quality",
                             "reason": str(error), "affects_downstream": "all"})
            failed_bbox = list(meta["bounding_box"])
            samples.append({"sample_id": sid, "page_id": pid,
                            "label": meta["character_label"],
                            "character_type": meta["character_type"], "split": "train",
                            "bounding_box": failed_bbox, "area": 0,
                            "width": failed_bbox[2] - failed_bbox[0],
                            "height": failed_bbox[3] - failed_bbox[1],
                            "box_diagonal_px": float(np.hypot(
                                failed_bbox[2] - failed_bbox[0], failed_bbox[3] - failed_bbox[1])),
                            "aspect": None, "complexity": None, "holes": 0, "euler": 0,
                            "components": 0, "contour_rings": 0, "point_contours": 0,
                            "usable_contours": 0, "endpoints": 0, "junction_pixels": 0,
                            "branches": 0, "isolated": 0, "usable_curvature_branches": 0,
                            "width_px": None, "page_width": 0, "page_height": 0,
                            "touches_page_edge": False, "tiny_area": False,
                            "isolated_pixel": False, "point_contour": False,
                            "no_curvature": True, "has_holes": False,
                            "crossing_candidate": False, "thin_stroke": False,
                            "small_attachment": False, "neighbor_min_distance_px": None,
                            "extreme_value": False,
                            "processing_failed": True, "baseline_failed": sid in failed_ids,
                            "eligible_geometry": False, "eligible_fourier": False,
                            "eligible_topology": False, "eligible_curvature": False,
                            "raw_rethreshold_eligible": False, "review_required": True,
                            "isolation_candidate": False, "raw_exclusion_reason": "processing_failed"})
    # Extremes are defined separately within each character type using training rows only.
    for character_type in sorted({row["character_type"] for row in samples}):
        items = [row for row in samples if row["character_type"] == character_type and
                 row["area"] > 0]
        if not items:
            continue
        area_low, area_high = np.quantile([row["area"] for row in items], [.01, .99])
        complexities = [row["complexity"] for row in items if row["complexity"] is not None]
        complexity_high = np.quantile(complexities, .99) if complexities else None
        for row in items:
            row["extreme_value"] = bool(row["area"] <= area_low or row["area"] >= area_high or
                                        (row["complexity"] is not None and complexity_high is not None and
                                         row["complexity"] >= complexity_high))
    for row in samples:
        row["review_required"] = bool(_review_reasons(row) or row["processing_failed"] or
                                      row["baseline_failed"])
    sample_by_id = {row["sample_id"]: row for row in samples}

    # Re-thresholding is attempted only for isolated candidates. Other samples use
    # one-iteration erosion/dilation as perturbations, never as replacement masks.
    sensitivity = []
    for meta, mask in iter_training(run):
        sid, pid = meta["sample_id"], meta["page_id"]
        row = sample_by_id[sid]
        exact = measure_variant(mask)
        base_record = {"sample_id": sid, "page_id": pid, "label": row["label"],
                       "character_type": row["character_type"], "method": "exact",
                       "method_class": "verified_mask", "valid": exact["area"] > 0,
                       "exclusion_reason": "", "boundary_contact": False,
                       "mask_iou": 1.0, "added_pixels": 0, "removed_pixels": 0}
        for metric in ("area", "holes", "euler", "components", "endpoints",
                       "junction_pixels", "isolated", "branches", "aspect", "complexity", "width_px"):
            base_record[metric] = exact[metric]
            base_record[metric + "_delta"] = 0
        base_record["topology_changed"] = False
        sensitivity.append(base_record)
        if row["isolation_candidate"] and not row["processing_failed"]:
            data, gray = loader(pid, grayscale=True)
            x_min, y_min, x_max, y_max = meta["bounding_box"]
            crop = gray[y_min:y_max, x_min:x_max]
            threshold_variants = {f"threshold_{threshold}": threshold_mask(crop, threshold)
                                  for threshold in (145, 155, 165)}
            invalid_reasons = []
            for method, variant in threshold_variants.items():
                if not variant.any():
                    invalid_reasons.append(method + ":empty")
                if variant[0, :].any() or variant[-1, :].any() or variant[:, 0].any() or variant[:, -1].any():
                    invalid_reasons.append(method + ":crop_boundary")
            row["raw_rethreshold_eligible"] = not invalid_reasons
            row["raw_exclusion_reason"] = ";".join(invalid_reasons)
        else:
            row["raw_exclusion_reason"] = "neighbor_within_margin_or_page_boundary"
        variants = [("erode_3x3", perturb_mask(mask, "erode"), "morphological_perturbation"),
                    ("dilate_3x3", perturb_mask(mask, "dilate"), "morphological_perturbation")]
        if row["isolation_candidate"] and not row["processing_failed"]:
            if row["raw_rethreshold_eligible"]:
                variants.extend((method, variant, "raw_rethreshold")
                                for method, variant in threshold_variants.items())
            else:
                # Invalid attempts are retained with valid=False and an explicit reason.
                variants.extend((method, variant, "raw_rethreshold_invalid")
                                for method, variant in threshold_variants.items())
        for method, variant, method_class in variants:
            measured = measure_variant(mask=variant, exact=mask)
            valid = (measured["area"] > 0 and
                     (not method.startswith("threshold_") or row["raw_rethreshold_eligible"]))
            record = {"sample_id": sid, "page_id": pid, "label": row["label"],
                      "character_type": row["character_type"], "method": method,
                      "method_class": method_class, "valid": valid,
                      "exclusion_reason": (row["raw_exclusion_reason"] if not row["raw_rethreshold_eligible"]
                                           and method.startswith("threshold_") else
                                           "" if valid else "empty_variant"),
                      "boundary_contact": bool(method.startswith("threshold_") and
                                               (variant[0, :].any() or variant[-1, :].any() or
                                                variant[:, 0].any() or variant[:, -1].any())),
                      "topology_changed": bool(valid and any(
                          measured[key] != exact[key] for key in ("holes", "euler", "components")))}
            for metric in ("area", "holes", "euler", "components", "endpoints",
                           "junction_pixels", "isolated", "branches", "aspect", "complexity", "width_px"):
                record[metric] = measured[metric]
                record[metric + "_delta"] = (measured[metric] - exact[metric]
                                             if measured[metric] is not None and exact[metric] is not None else None)
            record.update({key: measured.get(key) for key in
                           ("mask_iou", "added_pixels", "removed_pixels")})
            sensitivity.append(record)

    labels = defaultdict(list)
    for row in samples:
        labels[row["label"], row["page_id"]].append(row)
    label_page = []
    for (label, pid), items in sorted(labels.items()):
        areas = [row["area"] for row in items]
        label_areas = [row["area"] for row in samples if row["label"] == label]
        label_page.append({
            "label": label, "page_id": pid, "character_type": items[0]["character_type"],
            "label_pages": len({row["page_id"] for row in samples if row["label"] == label}),
            "label_samples": len(label_areas), "samples": len(items),
            "area_median": float(np.median(areas)),
            "label_area_median": float(np.median(label_areas)),
            "area_median_ratio": (float(np.median(areas) / np.median(label_areas))
                                  if np.median(label_areas) > 0 else None),
            "small_attachment_count": sum(row["small_attachment"] for row in items),
            "page_edge_count": sum(row["touches_page_edge"] for row in items),
            "point_contour_count": sum(row["point_contour"] for row in items),
            "no_curvature_count": sum(row["no_curvature"] for row in items),
            "curvature_missing_rate": float(np.mean([row["no_curvature"] for row in items])),
            "fourier_missing_rate": float(np.mean([not row["eligible_fourier"] for row in items])),
            "raw_rethreshold_eligible_count": sum(row["raw_rethreshold_eligible"] for row in items),
        })
    review_rows = select_review_ids(samples, REVIEW_PER_TYPE, config["seed"])
    summary = sensitivity_summary(sensitivity)
    table(destination / "tables/samples.csv", [
        {**row, "bounding_box": json.dumps(row["bounding_box"])} for row in samples])
    table(destination / "tables/label_page.csv", label_page)
    review_columns = ["sample_id", "page_id", "label", "character_type", "review_reasons"]
    table(destination / "tables/review_ids.csv", [
        {key: row.get(key) for key in review_columns} for row in review_rows
    ], review_columns)
    table(destination / "tables/sensitivity.csv", sensitivity, SENSITIVITY_FIELDS)
    table(destination / "tables/sensitivity_summary.csv", summary)
    _replace_table(destination / "tables/failed.csv", failures,
                   ["sample_id", "stage", "reason", "affects_downstream"])
    for row in samples:
        if row["processing_failed"]:
            exceptions.append({"sample_id": row["sample_id"], "kind": "processing_failure",
                               "description": "exact quality computation failed",
                               "action": "isolate; no annotation change"})
        elif row["point_contour"] or row["no_curvature"] or row["tiny_area"]:
            kinds = [name for name, key in (("point_contour", "point_contour"),
                       ("no_usable_curvature", "no_curvature"), ("tiny_mask", "tiny_area")) if row[key]]
            exceptions.append({"sample_id": row["sample_id"], "kind": ";".join(kinds),
                               "description": "algorithmic quality limitation, not a label correction",
                               "action": "retain with feature-specific missing flags"})
    _replace_table(destination / "tables/exceptions.csv", exceptions,
                   ["sample_id", "kind", "description", "action"])
    write_json(destination / "sensitivity_parameters.json", {
        "baseline": "verified exact mask; source grayscale threshold 155 is historical only",
        "thresholds": [145, 155, 165], "comparison": "strict gray < threshold",
        "isolation_margin_px": MARGIN_PX, "crop": "exact bounding box; half-open coordinates",
        "raw_eligibility": "no confirmed neighbor within margin, nonempty variants, no variant foreground on crop boundary",
        "fallback": "one 3x3 erosion or dilation; quality perturbation only, not a replacement mask",
        "review_per_type": REVIEW_PER_TYPE, "seed": config["seed"],
        "thin_width_px": 2.0, "small_attachment": "area<20 or box diagonal<18",
        "extreme_rule": "within training character type: area 1st/99th percentile or complexity 99th",
    })
    _make_figures(run, destination, review_rows, sample_by_id, loader)
    counts = Counter(row["character_type"] for row in samples)
    eligible = sum(row["raw_rethreshold_eligible"] for row in samples)
    method_counts = Counter(row["method"] for row in sensitivity)
    report = f"""# EXP01 数据质量与敏感性

仅分析 17 个训练页的 {len(samples)} 个精确掩膜，字符类型计数为 {dict(counts)}。
原始成功基线 {len(baseline)} 例，基线失败 {len(failed_ids)} 例，本阶段计算失败 {len(failures)} 例。
成功与失败 ID 闭合核对通过，未打开留出页图像或特征。

## 质量与分层

- 可重阈值样本 {eligible} 例；其余只使用形态学扰动。阈值 145、155、165 均只在原精确框内比较，未生成替代标注。
- 轮廓、拓扑、曲率分项资格分别保存。点轮廓、无可用曲率、极小墨迹、碰原页边缘和交叉候选不自动等同错标。
- review_ids.csv 按字符类型最多 {REVIEW_PER_TYPE} 例，固定种子 {config['seed']}，先保留质量例外，再按页与面积三层抽样。所有原图例仍须原生视觉复核。
- 薄笔、小附标和极端值仅为复核候选，定义见 sensitivity_parameters.json。标签不改，异常只进入 exceptions.csv。

## 敏感性结果

|方法|可比较数|拓扑变化率|中位掩膜 IoU|面积 Spearman|宽高比 Spearman|
|---|---:|---:|---:|---:|---:|
"""
    for row in summary:
        report += (f"|{row['method']}|{row['comparable']}|{row['topology_change_rate']}"
                   f"|{row['median_mask_iou']}|{row['area_spearman']}|{row['aspect_spearman']}|\n")
    report += """
形态学腐蚀/膨胀是测量扰动，不是重新阈值化。若其变化与同字跨页差异同量级，相应特征应标为测量敏感。
当前检查只证明文件、计数、抽样与算法一致性；原生视觉结论另记 visual_review.csv，不从自动统计推断个人特征。

## 复现

`python -m src.profile_experiments exp01 <run>`
"""
    (destination / "report.md").write_text(report, encoding="utf-8")
    checks = {
        "status": "passed", "input_samples": len(input_ids), "qc_rows": len(samples),
        "baseline_success": len(baseline), "baseline_failed": len(failed_ids),
        "processing_failed": len(failures), "baseline_union_closed": True,
        "train_pages": len({row["page_id"] for row in samples}),
        "holdout_images_or_features_analyzed": 0,
        "raw_rethreshold_eligible": eligible,
        "review_rows": len(review_rows),
        "review_per_type": dict(Counter(row["character_type"] for row in review_rows)),
        "sensitivity_method_counts": dict(method_counts),
        "native_visual_review": "pending_root_review",
        "samples_sha256": digest(destination / "tables/samples.csv"),
        "sensitivity_sha256": digest(destination / "tables/sensitivity.csv"),
    }
    finish_experiment(run, destination, checks,
                      [run / "baseline/features.csv", run / "baseline/warnings.json",
                       run / "baseline/failed.json", run / "inputs/train_ids.csv"])
