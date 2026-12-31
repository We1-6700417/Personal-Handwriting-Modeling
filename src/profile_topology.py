"""Topology and internal layout measurements on exact binary masks.

Coordinates are image coordinates: x points right and y points down. Graph
branches follow skeleton connectivity, never an inferred writing order.
"""

from collections import deque

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


_FOREGROUND = np.ones((3, 3), dtype=np.uint8)
_BACKGROUND = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _validate_mask(mask):
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2 or array.size == 0 or not array.any():
        raise ValueError("mask must be a nonempty two-dimensional binary image")
    return array


def _contour_topology(mask):
    padded = np.pad(mask.astype(np.uint8), 1)
    contours, hierarchy = cv2.findContours(
        padded, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    hierarchy = hierarchy[0]
    parents = hierarchy[:, 3].astype(int)
    depths = []
    for parent in parents:
        depth = 0
        while parent >= 0:
            parent = int(parents[parent])
            depth += 1
        depths.append(depth)
    holes = sum(depth % 2 for depth in depths)
    components = len(contours) - holes
    tree = [
        {
            "ring_id": ring_id,
            "parent": int(parents[ring_id]),
            "depth": int(depths[ring_id]),
            "kind": "hole" if depths[ring_id] % 2 else "outer",
            "vertex_count": int(len(contours[ring_id])),
        }
        for ring_id in range(len(contours))
    ]
    return components, holes, tree


def build_pixel_graph(skeleton):
    """Return an undirected 8-neighbor graph with redundant diagonals removed."""
    array = np.asarray(skeleton, dtype=bool)
    pixels = {tuple(map(int, point)) for point in np.argwhere(array)}
    graph = {pixel: set() for pixel in pixels}
    for row, col in pixels:
        for row_offset, col_offset in _OFFSETS:
            neighbor = (row + row_offset, col + col_offset)
            if neighbor not in pixels:
                continue
            if row_offset and col_offset:
                if (row, neighbor[1]) in pixels or (neighbor[0], col) in pixels:
                    continue
            graph[(row, col)].add(neighbor)
            graph[neighbor].add((row, col))
    return graph


def _aggregate_nodes(graph):
    junctions = {pixel for pixel, neighbors in graph.items() if len(neighbors) > 2}
    roots = []
    pixel_root = {}

    unassigned = set(graph)
    while unassigned:
        component_start = min(unassigned)
        component = {component_start}
        queue = deque([component_start])
        unassigned.remove(component_start)
        while queue:
            current = queue.popleft()
            for neighbor in graph[current]:
                if neighbor in unassigned:
                    unassigned.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        component_junctions = component & junctions
        endpoints = {
            pixel for pixel in component if len(graph[pixel]) == 1
        }
        isolated = {
            pixel for pixel in component if len(graph[pixel]) == 0
        }
        if not component_junctions and not endpoints:
            virtual = bool(component - isolated)
            _add_root(
                roots, pixel_root, sorted(component), virtual
            )
            continue
        remaining = set(component_junctions)
        while remaining:
            start = min(remaining)
            remaining.remove(start)
            cluster = [start]
            cluster_queue = deque([start])
            while cluster_queue:
                current = cluster_queue.popleft()
                for row_offset in (-1, 0, 1):
                    for col_offset in (-1, 0, 1):
                        if row_offset == 0 and col_offset == 0:
                            continue
                        neighbor = (
                            current[0] + row_offset,
                            current[1] + col_offset,
                        )
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            cluster.append(neighbor)
                            cluster_queue.append(neighbor)
            _add_root(roots, pixel_root, sorted(cluster), False)
        for pixel in sorted(endpoints | isolated):
            _add_root(roots, pixel_root, [pixel], False)
    return roots, pixel_root, junctions


def _add_root(roots, pixel_root, pixels, virtual):
    root_id = len(roots)
    roots.append({"pixels": pixels, "virtual": virtual})
    for pixel in pixels:
        pixel_root[pixel] = root_id


def _edge_path(start, neighbor, pixel_root, graph):
    path = [start, neighbor]
    previous, current = start, neighbor
    while current not in pixel_root:
        candidates = graph[current] - {previous}
        if len(candidates) != 1:
            raise ValueError("ambiguous branch cannot be traced without pairing")
        following = min(candidates)
        path.append(following)
        previous, current = current, following
    target_root = pixel_root[current]
    return path


def _length_quantiles(lengths):
    values = np.asarray(lengths, dtype=float)
    if not len(values):
        return {name: None for name in ("min", "q25", "median", "q75", "max")}
    quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    return {
        name: float(value)
        for name, value in zip(
            ("min", "q25", "median", "q75", "max"), quantiles
        )
    }


def _component_metrics(nodes, edges, include_pruned=False):
    active = [
        edge for edge in edges if include_pruned or not edge["pruned"]
    ]
    adjacency = {node["node_id"]: [] for node in nodes}
    for edge in active:
        adjacency[edge["source"]].append(edge)
        adjacency[edge["target"]].append(edge)
    component_labels = {}
    component_lengths = []
    component_cycle_ranks = []
    for start in sorted(adjacency):
        if start in component_labels:
            continue
        component_id = len(component_lengths)
        queue = deque([start])
        component_labels[start] = component_id
        visited = []
        while queue:
            current = queue.popleft()
            visited.append(current)
            for edge in adjacency[current]:
                neighbor = (
                    edge["target"]
                    if edge["source"] == current
                    else edge["source"]
                )
                if neighbor not in component_labels:
                    component_labels[neighbor] = component_id
                    queue.append(neighbor)
        component_edge_count = sum(
            component_labels.get(edge["source"]) == component_id
            for edge in active
        )
        component_lengths.append(
            sum(edge["length_px"] for edge in active
                if component_labels.get(edge["source"]) == component_id)
        )
        component_cycle_ranks.append(
            component_edge_count - len(visited) + 1
        )
    for node in nodes:
        node["effective_degree"] = len(adjacency[node["node_id"]])
        node["effective_component"] = component_labels[node["node_id"]]
    total_length = float(sum(component_lengths))
    longest = max(component_lengths, default=0.0)
    active_lengths = [edge["length_px"] for edge in active]
    return {
        "edge_count": len(active),
        "node_count": len(nodes),
        "graph_component_count": len(component_lengths),
        "cycle_rank": int(sum(component_cycle_ranks)),
        "longest_component_length_px": float(longest),
        "longest_component_length_share": (
            float(longest / total_length) if total_length else 0.0
        ),
        "branch_lengths": active_lengths,
        "branch_length_quantiles": _length_quantiles(active_lengths),
        "effective_endpoints": sum(
            node["effective_degree"] == 1 for node in nodes
        ),
    }


def build_topology(mask, *, distance=None, prune=False, prune_factor=1.0):
    """Measure foreground topology and trace an unpruned skeleton graph.

    ``prune`` only marks short leaf edges for exclusion from effective graph
    metrics. All nodes, paths and the input mask are retained. A leaf is
    prunable when its length is at most ``prune_factor`` times its median
    local full width ``2 * distance_to_background``.
    """
    array = _validate_mask(mask)
    if not np.isfinite(prune_factor) or prune_factor <= 0:
        raise ValueError("prune_factor must be positive")
    padded = np.pad(array, 1)
    foreground_components = int(ndi.label(padded, structure=_FOREGROUND)[1])
    background_components = int(
        ndi.label(~padded, structure=_BACKGROUND)[1]
    )
    holes = background_components - 1
    euler = foreground_components - holes
    contour_components, contour_holes, contour_tree = _contour_topology(array)
    contour_euler = contour_components - contour_holes
    if (foreground_components, holes, euler) != (
        contour_components, contour_holes, contour_euler
    ):
        raise ValueError("foreground and contour topology disagree")

    skeleton = skeletonize(padded)[1:-1, 1:-1]
    if distance is None:
        distance = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
    else:
        distance = np.asarray(distance, dtype=float)
        if distance.shape != array.shape:
            raise ValueError("distance shape must match mask")
        if not np.isfinite(distance).all() or (distance < 0).any():
            raise ValueError("distance must be finite and nonnegative")
    graph = build_pixel_graph(skeleton)
    roots, pixel_root, junction_pixels = _aggregate_nodes(graph)
    edges = []
    path_fingerprints = set()
    for source, root in enumerate(roots):
        root_pixels = set(root["pixels"])
        if root["virtual"]:
            directed_starts = [
                (root["pixels"][0], min(graph[root["pixels"][0]]))
            ]
        else:
            directed_starts = [
                (start, neighbor)
                for start in root["pixels"]
                for neighbor in sorted(graph[start])
                if neighbor not in root_pixels
            ]
        for start, neighbor in directed_starts:
            path = _edge_path(start, neighbor, pixel_root, graph)
            target = pixel_root[path[-1]]
            fingerprint = tuple(sorted(
                tuple(sorted((current, following)))
                for current, following in zip(path, path[1:])
            ))
            if fingerprint in path_fingerprints:
                continue
            path_fingerprints.add(fingerprint)
            path_array = np.asarray(path, dtype=int)
            deltas = np.diff(path_array, axis=0)
            length = float(np.sum(np.hypot(deltas[:, 0], deltas[:, 1])))
            edges.append(
                {
                    "edge_id": len(edges),
                    "source": int(source),
                    "target": int(target),
                    "length_px": length,
                    "path_yx": path_array,
                    "path_xy": path_array[:, ::-1],
                    "prunable": False,
                    "pruned": False,
                }
            )

    raw_degree = {root_id: 0 for root_id in range(len(roots))}
    for edge in edges:
        raw_degree[edge["source"]] += 1
        raw_degree[edge["target"]] += 1
    nodes = []
    for root_id in range(len(roots)):
        root = roots[root_id]
        root_pixels = root["pixels"]
        junction_count = sum(pixel in junction_pixels for pixel in root_pixels)
        degree = raw_degree[root_id]
        kind = (
            "virtual" if root["virtual"] else
            "isolated" if degree == 0 else
            "endpoint" if degree == 1 else
            "junction" if junction_count else
            "interior"
        )
        nodes.append(
            {
                "node_id": root_id,
                "pixels_yx": root_pixels,
                "pixel_count": len(root_pixels),
                "junction_pixel_count": int(junction_count),
                "kind": kind,
                "degree": int(degree),
                "virtual": root["virtual"],
                "virtual_reason": (
                    "pure_cycle_anchor" if root["virtual"] else None
                ),
            }
        )

    components = _component_metrics(nodes, edges, include_pruned=True)
    for node in nodes:
        node["raw_component"] = node["effective_component"]

    if prune:
        for edge in edges:
            source_degree = raw_degree[edge["source"]]
            target_degree = raw_degree[edge["target"]]
            is_short_leaf = (
                (source_degree == 1) != (target_degree == 1)
                and max(source_degree, target_degree) > 1
            )
            local_width = 2.0 * np.median(distance[tuple(edge["path_yx"].T)])
            edge["prunable"] = bool(is_short_leaf and local_width > 0)
            edge["pruned"] = bool(
                edge["prunable"] and edge["length_px"] <= prune_factor * local_width
            )

    effective = _component_metrics(nodes, edges)
    raw_lengths = [edge["length_px"] for edge in edges]
    junction_counts = [node["junction_pixel_count"] for node in nodes]
    return {
        "skeleton": skeleton,
        "distance": distance,
        "nodes": nodes,
        "edges": edges,
        "branches": [edge["path_xy"] for edge in edges],
        "foreground_components": foreground_components,
        "holes": holes,
        "euler": int(euler),
        "contour_euler": int(contour_euler),
        "euler_consistent": True,
        "contour_tree": contour_tree,
        "junction_pixels": len(junction_pixels),
        "junction_nodes": sum(count > 0 for count in junction_counts),
        "isolated_nodes": sum(node["kind"] == "isolated" for node in nodes),
        "cycle_virtual_nodes": sum(node["virtual"] for node in nodes),
        "raw_edge_count": len(edges),
        "raw_graph_component_count": components["graph_component_count"],
        "raw_cycle_rank": components["cycle_rank"],
        "raw_longest_component_length_share": components[
            "longest_component_length_share"
        ],
        "raw_branch_length_quantiles": _length_quantiles(raw_lengths),
        "pruned": bool(prune),
        "prune_factor": float(prune_factor),
        "pruned_edge_count": sum(edge["pruned"] for edge in edges),
        **effective,
    }


def _area_allocation(length, bin_count):
    edges = np.arange(bin_count + 1, dtype=float) * length / bin_count
    left = np.arange(length, dtype=float)[:, None]
    right = left + 1.0
    overlap = np.maximum(
        0.0,
        np.minimum(right, edges[None, 1:])
        - np.maximum(left, edges[None, :-1]),
    )
    if not np.allclose(overlap.sum(axis=1), 1.0):
        raise AssertionError("pixel area was lost during bin allocation")
    return overlap


def analyze_layout(mask, topology=None):
    """Measure normalized ink projections, grid mass, holes and components.

    Each pixel contributes its unit area. Projections partition the tight
    bounding box into equal bins; center emptiness is one minus the central
    ninth's ink mass. Component distances are centroid distances normalized
    by the tight-box diagonal and do not identify character radicals.
    """
    array = _validate_mask(mask)
    rows, cols = np.nonzero(array)
    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())
    crop = array[row_min:row_max + 1, col_min:col_max + 1]
    height, width = crop.shape
    area = float(crop.sum())
    row_allocation = _area_allocation(height, 32)
    col_allocation = _area_allocation(width, 32)
    projection_y = row_allocation.T @ crop.sum(axis=1) / area
    projection_x = col_allocation.T @ crop.sum(axis=0) / area
    grid_rows = _area_allocation(height, 3)
    grid_cols = _area_allocation(width, 3)
    grid_mass = grid_rows.T @ crop.astype(float) @ grid_cols / area

    all_rows, all_cols = np.nonzero(array)
    ink_centroid = np.array([all_cols.mean(), all_rows.mean()])
    filled = ndi.binary_fill_holes(array)
    hole_mask = filled & ~array
    hole_area = int(hole_mask.sum())
    diagonal = float(np.hypot(width, height))
    if hole_area:
        hole_rows, hole_cols = np.nonzero(hole_mask)
        hole_centroid = np.array([hole_cols.mean(), hole_rows.mean()])
        relative_hole_centroid = (hole_centroid - ink_centroid) / diagonal
        hole_centroid_value = hole_centroid.tolist()
        relative_hole_centroid_value = relative_hole_centroid.tolist()
    else:
        hole_centroid_value = None
        relative_hole_centroid_value = None

    component_labels, component_count = ndi.label(array, structure=_FOREGROUND)
    component_ids = np.arange(1, component_count + 1)
    component_areas = np.bincount(component_labels.ravel(), minlength=component_count + 1)[1:]
    centers = ndi.center_of_mass(array, component_labels, component_ids)
    component_centroids = [
        {"component_id": int(component_id), "area": float(component_areas[index]),
         "area_fraction": float(component_areas[index] / area),
         "cx": float(center[1]), "cy": float(center[0])}
        for index, (component_id, center) in enumerate(zip(component_ids, centers))
    ]
    major = [item for item in component_centroids if item["area_fraction"] >= 0.05]
    major.sort(key=lambda item: (-item["area"], item["component_id"]))
    pairs = []
    for first_index, first in enumerate(major):
        for second in major[first_index + 1:]:
            distance = float(np.hypot(
                first["cx"] - second["cx"], first["cy"] - second["cy"]
            ))
            pairs.append(
                {"component_a": first["component_id"],
                 "component_b": second["component_id"],
                 "distance_px": distance,
                 "normalized_distance": distance / diagonal}
            )
    return {
        "bbox_xyxy": [col_min, row_min, col_max + 1, row_max + 1],
        "width": int(width),
        "height": int(height),
        "diagonal": diagonal,
        "projection_y": projection_y,
        "projection_x": projection_x,
        "grid_mass": grid_mass,
        "top_ratio": float(grid_mass[0].sum()),
        "center_ratio": float(grid_mass[1].sum()),
        "bottom_ratio": float(grid_mass[2].sum()),
        "left_ratio": float(grid_mass[:, 0].sum()),
        "middle_ratio": float(grid_mass[:, 1].sum()),
        "right_ratio": float(grid_mass[:, 2].sum()),
        "center_cell_emptiness": float(1.0 - grid_mass[1, 1]),
        "hole_area": hole_area,
        "hole_area_fraction": float(hole_area / area),
        "hole_centroid": hole_centroid_value,
        "hole_centroid_relative": relative_hole_centroid_value,
        "component_count": int(component_count),
        "component_centroids": component_centroids,
        "major_component_count": len(major),
        "major_component_distances": pairs,
        "max_major_component_distance": max(
            (pair["normalized_distance"] for pair in pairs), default=0.0
        ),
        "topology_euler_checked": None if topology is None else topology["euler"],
    }
