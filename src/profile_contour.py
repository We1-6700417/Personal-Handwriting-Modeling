"""Fourier descriptors and quality diagnostics for closed handwriting contours.

All coordinates remain in image axes (x right, y down). A ring description
keeps signed Fourier frequencies so reconstruction and paired-energy analyses
do not confuse contour direction with spectral magnitude.
"""

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as student_t


@dataclass
class RingDescription:
    """One closed contour, its normalization and signed Fourier coefficients."""

    points: np.ndarray
    center: complex
    scale: float
    coefficients: np.ndarray
    perimeter: float
    source_vertex_count: int
    depth: int = 0
    parent: int = -1

    @property
    def sample_count(self):
        return len(self.points)

    @property
    def frequencies(self):
        return np.fft.fftfreq(self.sample_count) * self.sample_count

    @property
    def positive_orders(self):
        return np.arange(1, self.sample_count // 2 + 1)

    @property
    def energy(self):
        return np.abs(self.coefficients) ** 2

    @property
    def paired_energy(self):
        """Energy at positive order n plus its negative-frequency partner."""

        energy = self.energy
        denominator = float(energy[1:].sum())
        if not math.isfinite(denominator):
            raise ValueError("invalid non-DC energy")
        half = self.sample_count // 2
        paired = energy[1:half] + energy[-1:half:-1]
        paired = np.concatenate((paired, energy[half:half + 1]))
        return paired / denominator if denominator > 0 else np.zeros_like(paired)

    def to_dict(self):
        """Return an NPZ-compatible mapping; callers add sample/ring keys."""

        return dict(points=self.points, center=self.center, scale=self.scale,
                    coefficients=self.coefficients, perimeter=self.perimeter,
                    source_vertex_count=self.source_vertex_count, depth=self.depth,
                    parent=self.parent, positive_orders=self.positive_orders,
                    paired_energy=self.paired_energy)


def resample_closed(points, sample_count):
    """Equal-arclength resampling without repeating the closing point."""

    coordinates = np.asarray(points, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("points must have shape (vertex_count, 2)")
    if coordinates.shape[0] < 2 or not np.isfinite(coordinates).all():
        raise ValueError("at least two finite vertices required")
    if sample_count < 4 or sample_count % 2:
        raise ValueError("sample_count must be even and at least four")

    keep = np.r_[True, np.linalg.norm(np.diff(coordinates, axis=0), axis=1) > 0]
    coordinates = coordinates[keep]
    had_closing_vertex = len(coordinates) > 1 and np.array_equal(coordinates[0], coordinates[-1])
    if had_closing_vertex:
        coordinates = coordinates[:-1]
    if len(coordinates) < 2:
        raise ValueError("point contour")
    closed = np.vstack((coordinates, coordinates[0]))
    arclength = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    perimeter = float(arclength[-1])
    if perimeter <= 0 or not math.isfinite(perimeter):
        raise ValueError("zero-scale contour")
    targets = np.arange(sample_count) * perimeter / sample_count
    resampled = np.column_stack([
        np.interp(targets, arclength, closed[:, axis]) for axis in range(2)
    ])
    source_count = int(keep.sum() - int(had_closing_vertex))
    return resampled, perimeter, source_count


def analyze_ring(points, sample_count=512, depth=0, parent=-1):
    """Describe one closed ring using the normalization in EXP03."""

    resampled, perimeter, source_count = resample_closed(points, sample_count)
    complex_points = resampled[:, 0] + 1j * resampled[:, 1]
    center = complex(complex_points.mean())
    scale = float(np.sqrt(np.mean(np.abs(complex_points - center) ** 2)))
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("zero-scale contour")
    normalized = (complex_points - center) / scale
    coefficients = np.fft.fft(normalized) / sample_count
    return RingDescription(resampled, center, scale, coefficients, perimeter,
                           source_count, depth, parent)


def reconstruct_ring(ring, order, restore=True):
    """Inverse transform frequencies with |n| <= order; return (N, 2) points."""

    if int(order) != order or order < 0:
        raise ValueError("order must be a nonnegative integer")
    order = int(order)
    retained = np.abs(ring.frequencies) <= order
    normalized = np.fft.ifft(np.where(retained, ring.coefficients, 0)) * ring.sample_count
    restored = normalized * ring.scale + ring.center if restore else normalized
    return np.column_stack((restored.real, restored.imag))


def reconstruction_errors(ring, orders=None):
    """Return projection errors and their independent omitted-energy checks."""

    if orders is None:
        orders = (1, 2, 4, 8, 16, 32, 64, 128)
    normalized = ((ring.points[:, 0] + 1j * ring.points[:, 1]) - ring.center) / ring.scale
    results = []
    for order in orders:
        reconstructed = reconstruct_ring(ring, order, restore=False)
        complex_reconstruction = reconstructed[:, 0] + 1j * reconstructed[:, 1]
        squared_error = float(np.mean(np.abs(complex_reconstruction - normalized) ** 2))
        omitted = float(ring.energy[np.abs(ring.frequencies) > order].sum())
        results.append(dict(order=int(order), relative_rmse=math.sqrt(max(squared_error, 0)),
                            omitted_energy=omitted,
                            projection_identity_error=abs(squared_error - omitted)))
    return results


def spectrum_features(ring):
    """Compute one-ring paired-energy summaries without taking log of zero."""

    paired = ring.paired_energy
    orders = ring.positive_orders
    cumulative = np.cumsum(paired)
    total = float(paired.sum())
    positive = paired > 0
    entropy_nats = float(-(paired[positive] * np.log(paired[positive])).sum())
    entropy_normalizer = math.log(len(paired)) if len(paired) > 1 else 1.0
    result = dict(energy_total=total,
                  low_1_4=float(paired[orders <= 4].sum()),
                  mid_5_12=float(paired[(orders >= 5) & (orders <= 12)].sum()),
                  high_above_12=float(paired[orders > 12].sum()),
                  spectral_entropy_nats=entropy_nats,
                  spectral_entropy=entropy_nats / entropy_normalizer)
    for threshold in (90, 95, 99):
        reached = np.flatnonzero(cumulative >= threshold / 100 - 1e-12)
        result[f"order_at_{threshold}"] = int(orders[reached[0]]) if reached.size else None
    return result


def aggregate_sample_spectra(rings, method="largest_outer"):
    """Give each glyph one spectrum using a declared outer/hole aggregation."""

    if not rings:
        raise ValueError("no rings")
    outer = [ring for ring in rings if ring.depth % 2 == 0]
    holes = [ring for ring in rings if ring.depth % 2 == 1]
    if not outer:
        raise ValueError("no outer ring")
    if method == "largest_outer":
        selected = [max(outer, key=lambda ring: ring.scale)]
        weights = np.ones(1)
    elif method == "outer_perimeter":
        selected = outer
        weights = np.array([ring.perimeter for ring in selected], dtype=float)
    elif method == "holes":
        if not holes:
            return dict(paired_energy=None, ring_count=0, method=method)
        selected = holes
        weights = np.ones(len(holes))
    else:
        raise ValueError("unknown spectrum aggregation method")
    paired = np.array([ring.paired_energy for ring in selected])
    weights = weights / weights.sum()
    largest = max(outer, key=lambda ring: ring.scale)
    return dict(paired_energy=np.einsum("r,ri->i", weights, paired),
                ring_count=len(selected), method=method,
                largest_outer_scale=float(largest.scale),
                largest_outer_perimeter_share=float(
                    largest.perimeter / sum(ring.perimeter for ring in outer)))


def _regression(x_values, y_values):
    """Ordinary least squares with analytic slope uncertainty."""

    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    count = len(x_values)
    x_centered = x_values - x_values.mean()
    y_centered = y_values - y_values.mean()
    sxx = float(np.sum(x_centered ** 2))
    if count < 3 or sxx <= 0:
        raise ValueError("regression needs at least three distinct x values")
    slope = float(np.sum(x_centered * y_centered) / sxx)
    intercept = float(y_values.mean() - slope * x_values.mean())
    residuals = y_values - (intercept + slope * x_values)
    rss = float(np.sum(residuals ** 2))
    total = float(np.sum(y_centered ** 2))
    r_squared = max(0.0, min(1.0, 1 - rss / total)) if total > 0 else 0.0
    residual_variance = rss / (count - 2)
    standard_error = math.sqrt(residual_variance / sxx)
    critical = float(student_t.ppf(0.975, count - 2))
    return dict(count=count, slope=slope, intercept=intercept, r_squared=r_squared,
                residual_rmse=math.sqrt(rss / count), slope_se=standard_error,
                slope_ci95=(slope - critical * standard_error,
                            slope + critical * standard_error), rss=rss)


def fit_decay(ring, min_points=6, r_squared_threshold=0.9):
    """Compare power-law and exponential decay on a common interval.

    Candidate intervals are contiguous runs of nonzero paired energies. The
    selected interval maximizes r^2 among intervals meeting the point and
    negative-slope requirements, then prefers more orders. If none qualifies,
    the full first nonzero run is returned and no power law is supported.
    These are descriptive fits, not evidence of a writing law.
    """

    orders = ring.positive_orders
    paired = ring.paired_energy
    positive = np.isfinite(paired) & (paired > 0)
    runs = []
    start = None
    for index, is_positive in enumerate(np.r_[positive, False]):
        if is_positive and start is None:
            start = index
        elif not is_positive and start is not None:
            if index - start >= min_points:
                runs.append((start, index))
            start = None
    if not runs:
        return dict(status="insufficient_nonzero_orders", power_law_supported=False)

    eligible = []
    for run_start, run_stop in runs:
        x_values = np.log(orders[run_start:run_stop])
        y_values = np.log(paired[run_start:run_stop])
        prefix = np.vstack((np.zeros(6), np.cumsum(np.column_stack((
            np.ones(len(x_values)), x_values, y_values, x_values ** 2,
            x_values * y_values, y_values ** 2)), axis=0)))
        for start in range(run_start, run_stop - min_points + 1):
            local_start = start - run_start
            stops = np.arange(start + min_points, run_stop + 1)
            local_stops = stops - run_start
            count = (local_stops - local_start).astype(float)
            sums = prefix[local_stops] - prefix[local_start]
            sum_x, sum_y = sums[:, 1], sums[:, 2]
            sxx = sums[:, 3] - sum_x ** 2 / count
            syy = sums[:, 5] - sum_y ** 2 / count
            sxy = sums[:, 4] - sum_x * sum_y / count
            valid = (sxx > 0) & (syy > 0) & np.isfinite(sxy)
            if not valid.any():
                continue
            slopes = np.full(len(stops), np.nan)
            r_squared = np.zeros(len(stops))
            slopes[valid] = sxy[valid] / sxx[valid]
            r_squared[valid] = 1 - (syy[valid] - slopes[valid] * sxy[valid]) / syy[valid]
            r_squared = np.clip(r_squared, 0, 1)
            accepted = valid & (slopes < 0) & (r_squared >= r_squared_threshold)
            if accepted.any():
                eligible.extend((int(start), int(stop), float(slopes[index]),
                                 float(r_squared[index]))
                                for index, stop in zip(np.flatnonzero(accepted), stops[accepted]))
    if eligible:
        start, stop, _, _ = max(eligible, key=lambda item: (round(item[3], 12), item[1] - item[0]))
    else:
        start, stop = runs[0]
    try:
        power = _regression(np.log(orders[start:stop]), np.log(paired[start:stop]))
    except ValueError:
        return dict(status="regression_unavailable", power_law_supported=False)

    selected_orders = orders[start:stop]
    exponential = _regression(selected_orders.astype(float), np.log(paired[start:stop]))
    count = power["count"]
    power_aic = count * math.log(max(power["rss"] / count, np.finfo(float).tiny)) + 4
    exponential_aic = count * math.log(max(exponential["rss"] / count, np.finfo(float).tiny)) + 4
    ratio = float(selected_orders[-1] / selected_orders[0])
    finite_interval = bool(np.isfinite(power["slope_ci95"]).all())
    supported = bool(eligible and finite_interval and power["slope_ci95"][1] < 0 and ratio >= 2)
    return dict(status="ok", order_start=int(selected_orders[0]),
                order_stop=int(selected_orders[-1]), order_ratio=ratio,
                power_law_supported=supported, power=power, exponential=exponential,
                aic_power=power_aic, aic_exponential=exponential_aic,
                delta_aic_power_minus_exponential=power_aic - exponential_aic)


def compare_decay_fits(first, second):
    """Compare two decay fits obtained at different sampling densities."""

    if first.get("status") != "ok" or second.get("status") != "ok":
        return dict(comparable=False, status="one_or_both_fits_unavailable")
    first_interval = first["power"]["slope_ci95"]
    second_interval = second["power"]["slope_ci95"]
    return dict(comparable=True,
                exponent_difference=abs(first["power"]["slope"] - second["power"]["slope"]),
                r_squared_difference=abs(first["power"]["r_squared"]
                                         - second["power"]["r_squared"]),
                slope_intervals_overlap=bool(
                    max(first_interval[0], second_interval[0])
                    <= min(first_interval[1], second_interval[1])),
                same_order_interval=(first["order_start"] == second["order_start"]
                                     and first["order_stop"] == second["order_stop"]))


def count_self_intersections(points):
    """Count nonadjacent segment pairs that intersect or touch collinearly."""

    vertices = np.asarray(points, dtype=float)
    if len(vertices) < 4:
        return 0
    vertex_count = len(vertices)
    # A spatial index removes distant pairs before the exact orientation tests.
    # For intersecting segments, centre distance is bounded by their half-length sum,
    # hence by the maximum segment length; this pruning is exact, not approximate.
    starts = vertices
    ends = np.roll(vertices, -1, axis=0)
    centers = (starts + ends) / 2
    lengths = np.linalg.norm(ends - starts, axis=1)
    local_first, local_second = cKDTree(centers).query_pairs(
        r=float(lengths.max()) + 1e-12, output_type="ndarray").T
    if not len(local_first):
        return 0
    first, second = local_first, local_second
    first_next = (first + 1) % vertex_count
    second_next = (second + 1) % vertex_count
    nonadjacent = (second != first_next) & (second_next != first)
    first, second = first[nonadjacent], second[nonadjacent]
    first_next, second_next = first_next[nonadjacent], second_next[nonadjacent]
    if not len(first):
        return 0

    def orientation(point_a, point_b, point_c):
        return ((point_b[..., 0] - point_a[..., 0]) * (point_c[..., 1] - point_a[..., 1])
                - (point_b[..., 1] - point_a[..., 1]) * (point_c[..., 0] - point_a[..., 0]))

    def between(point_a, point_b, point_c):
        return ((np.minimum(point_a[..., 0], point_b[..., 0]) - 1e-12 <= point_c[..., 0])
                & (point_c[..., 0] <= np.maximum(point_a[..., 0], point_b[..., 0]) + 1e-12)
                & (np.minimum(point_a[..., 1], point_b[..., 1]) - 1e-12 <= point_c[..., 1])
                & (point_c[..., 1] <= np.maximum(point_a[..., 1], point_b[..., 1]) + 1e-12))

    point_a, point_b = vertices[first], vertices[first_next]
    point_c, point_d = vertices[second], vertices[second_next]
    orientation_ab_c = orientation(point_a, point_b, point_c)
    orientation_ab_d = orientation(point_a, point_b, point_d)
    orientation_cd_a = orientation(point_c, point_d, point_a)
    orientation_cd_b = orientation(point_c, point_d, point_b)
    proper = ((orientation_ab_c * orientation_ab_d < -1e-20)
              & (orientation_cd_a * orientation_cd_b < -1e-20))
    collinear = ((np.abs(orientation_ab_c) <= 1e-20) & between(point_a, point_b, point_c))
    collinear |= ((np.abs(orientation_cd_a) <= 1e-20) & between(point_c, point_d, point_a))
    return int(np.count_nonzero(proper | collinear))


def rasterize_hierarchy(shape, rings):
    """Rasterize outer rings then holes according to their stored depths."""

    canvas = np.zeros(tuple(shape), dtype=np.uint8)
    for ring in sorted(rings, key=lambda item: item.depth):
        points = np.rint(ring.points).astype(np.int32)
        if len(points) == 0:
            continue
        cv2.fillPoly(canvas, [points], 1 if ring.depth % 2 == 0 else 0)
    return canvas.astype(bool)


def rasterize_reconstruction(shape, rings, order):
    reconstructed = [replace(ring, points=reconstruct_ring(ring, order)) for ring in rings]
    return rasterize_hierarchy(shape, reconstructed)


def raster_iou(reference, reconstructed):
    """Return foreground IoU and disagreement counts."""

    reference = np.asarray(reference, dtype=bool)
    reconstructed = np.asarray(reconstructed, dtype=bool)
    if reference.shape != reconstructed.shape:
        raise ValueError("mask shapes differ")
    union = np.logical_or(reference, reconstructed).sum()
    intersection = np.logical_and(reference, reconstructed).sum()
    return dict(iou=float(intersection / union) if union else 1.0,
                intersection=int(intersection), union=int(union),
                reference_only=int(np.logical_and(reference, ~reconstructed).sum()),
                reconstructed_only=int(np.logical_and(~reference, reconstructed).sum()))


def _raster_hole_count(mask):
    if not mask.any():
        return 0
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE,
                                            cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return 0
    holes = 0
    for index in range(len(contours)):
        depth = 0
        parent = int(hierarchy[0, index, 3])
        while parent >= 0:
            depth += 1
            parent = int(hierarchy[0, parent, 3])
        holes += depth % 2
    return holes


def compare_raster(reference, rings, order):
    """Compare a reconstructed ring hierarchy with its exact reference mask."""

    reconstructed_rings = [replace(ring, points=reconstruct_ring(ring, order))
                           for ring in rings]
    reconstructed = rasterize_hierarchy(reference.shape, reconstructed_rings)
    reference_holes = _raster_hole_count(reference)
    reconstructed_holes = _raster_hole_count(reconstructed)
    empty_rings = sum(int(ring.depth % 2 == 0 and not rasterize_hierarchy(
        reference.shape, [ring]).any()) for ring in reconstructed_rings)
    intersections = [count_self_intersections(ring.points)
                     for ring in reconstructed_rings]
    return dict(order=int(order), **raster_iou(reference, reconstructed),
                reference_holes=reference_holes, reconstructed_holes=reconstructed_holes,
                holes_disappeared=max(0, reference_holes - reconstructed_holes),
                holes_added=max(0, reconstructed_holes - reference_holes),
                empty_outer_rings=empty_rings,
                self_intersections=int(sum(intersections)),
                rings_with_self_intersections=int(sum(value > 0 for value in intersections)),
                components_reference=int(cv2.connectedComponents(reference.astype(np.uint8))[0] - 1),
                components_reconstructed=int(cv2.connectedComponents(reconstructed.astype(np.uint8))[0] - 1))
