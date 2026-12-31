"""Branch geometry for EXP06--EXP09.

Inputs use image coordinates (x right, y down).  Computations use (x, -y)
so that signed angles and curvature follow a conventional mathematical frame.
No function pairs strokes through a junction or joins disconnected branches.
"""

import numpy as np
from scipy import ndimage, signal, stats
from skimage.morphology import skeletonize


STEP = 1.0
SIGMA = 1.5
MIN_LENGTH = 12.0
TRIM_OPEN = 3
MIN_SPEED = 0.2


def polyline_length(points, closed=False):
    """Return arc length, including the closing segment for a closed path."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0
    differences = np.diff(points, axis=0)
    length = np.linalg.norm(differences, axis=1).sum()
    if closed:
        length += np.linalg.norm(points[0] - points[-1])
    return float(length)


def _withoutClosingDuplicate(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    if not np.isfinite(points).all():
        raise ValueError("non-finite branch coordinate")
    closed = len(points) > 1 and np.array_equal(points[0], points[-1])
    if closed:
        points = points[:-1]
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]
    points = points[keep]
    if len(points) < 2:
        raise ValueError("fewer than two distinct branch points")
    if closed and np.linalg.norm(points[0] - points[-1]) == 0:
        points = points[:-1]
    return points, closed


def resample_polyline(points, step=STEP, closed=False):
    """Equal-arc-length resampling without repeating the closed endpoint."""
    points = np.asarray(points, dtype=float)
    if step <= 0 or not np.isfinite(step):
        raise ValueError("step must be finite and positive")
    if closed and len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    extended = np.vstack([points, points[0]]) if closed else points
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(extended, axis=0), axis=1))]
    if arc[-1] <= 0 or not np.isfinite(arc[-1]):
        raise ValueError("zero or non-finite arc length")
    if closed:
        count = max(2, int(np.ceil(arc[-1] / step)))
        targets = np.linspace(0.0, arc[-1], count, endpoint=False)
    else:
        count = int(np.ceil(arc[-1] / step)) + 1
        targets = np.linspace(0.0, arc[-1], count)
    sampled = np.column_stack([np.interp(targets, arc, coordinate) for coordinate in extended.T])
    return sampled, targets


def _derivative(values, spacing, closed=False):
    if len(values) < 3:
        raise ValueError("at least three samples are needed for derivatives")
    if closed:
        return (np.roll(values, -1, axis=0) - np.roll(values, 1, axis=0)) / (2.0 * spacing)
    return np.gradient(values, spacing, axis=0, edge_order=2)


def _sourceCoordinates(points):
    # Invert (x, -y), then use nearest pixel centres for mask lookups.
    imageCoordinates = points.copy()
    imageCoordinates[:, 1] *= -1.0
    return np.rint(imageCoordinates).astype(int)


def distance_width(mask, skeleton=None, junction_mask=None):
    """Estimate stroke width from an exact binary mask.

    Padding ensures that image borders do not act as foreground.  Width is
    ``2 * distance_transform_edt`` at skeleton pixel centres; it is not a
    measurement of pressure or true pen width.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be a nonempty two-dimensional array")
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    if skeleton is None:
        skeleton = skeletonize(padded)[1:-1, 1:-1]
    skeleton = np.asarray(skeleton, dtype=bool)
    if skeleton.shape != mask.shape:
        raise ValueError("mask and skeleton shapes differ")
    if junction_mask is None:
        neighborCount = ndimage.convolve(
            skeleton.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
            mode="constant", cval=0,
        ) - skeleton.astype(np.uint8)
        junction_mask = (neighborCount > 2) & skeleton
    junction_mask = np.asarray(junction_mask, dtype=bool)
    if junction_mask.shape != mask.shape:
        raise ValueError("mask and junction mask shapes differ")
    return {
        "distance": distance,
        "width": 2.0 * distance,
        "skeleton": skeleton,
        "junction_mask": junction_mask,
    }


def _sampleAtPoints(array, points, closed):
    imageCoordinates = _sourceCoordinates(points)
    height, width = array.shape
    xIndices, yIndices = imageCoordinates[:, 0], imageCoordinates[:, 1]
    inside = (xIndices >= 0) & (xIndices < width) & (yIndices >= 0) & (yIndices < height)
    result = np.full(len(points), np.nan)
    result[inside] = array[yIndices[inside], xIndices[inside]]
    return result, inside, imageCoordinates


def attach_width(prepared, mask, *, junction_radius=0.0, end_radius=0.0,
                 junction_mask=None, width_model=None):
    """Return a copy of ``prepared`` with arc-length-aligned width samples."""
    if width_model is None:
        width_model = distance_width(mask, junction_mask=junction_mask)
    points = prepared["points"]
    values, inside, imageCoordinates = _sampleAtPoints(width_model["width"], points, prepared["closed"])
    valid = inside & np.isfinite(values) & (values > 0)
    if junction_radius > 0 and width_model["junction_mask"].any():
        junctionDistance = ndimage.distance_transform_edt(~width_model["junction_mask"])
        distances, insideJunction, _ = _sampleAtPoints(junctionDistance, points, prepared["closed"])
        valid &= insideJunction & (distances > junction_radius)
    if end_radius > 0 and not prepared["closed"]:
        endpoints = np.zeros(mask.shape, dtype=bool)
        source = np.rint(np.asarray(prepared["source_points"], dtype=float)).astype(int)
        for xIndex, yIndex in (source[0], source[-1]):
            if 0 <= yIndex < mask.shape[0] and 0 <= xIndex < mask.shape[1]:
                endpoints[yIndex, xIndex] = True
        if endpoints.any():
            endDistance = ndimage.distance_transform_edt(~endpoints)
            distances, insideEnd, _ = _sampleAtPoints(endDistance, points, prepared["closed"])
            valid &= insideEnd & (distances > end_radius)
    result = dict(prepared)
    result.update({
        "width": values,
        "width_valid": valid,
        "width_junction_radius": float(junction_radius),
        "width_end_radius": float(end_radius),
        "width_model": width_model,
        "width_sample_coordinates": imageCoordinates,
    })
    return result


def prepare_branch(
    path,
    *,
    mask=None,
    step=STEP,
    sigma=SIGMA,
    min_length=MIN_LENGTH,
    trim_open=TRIM_OPEN,
    relative_sigma=False,
    junction_mask=None,
    junction_radius=0.0,
    end_radius=0.0,
    max_gap=None,
):
    """Prepare one open or closed branch for curvature and direction analysis.

    ``sigma`` is in resampled samples.  With ``relative_sigma=True`` it is
    multiplied by the median initial width, requiring ``mask``.  The returned
    dictionary contains arrays ``s``, ``points``, ``tangent``, ``normal``,
    ``kappa``, ``speed`` and ``valid``.  Closed outputs omit the repeated last
    point.  Invalid samples and gaps are retained as masks, never interpolated
    across by the downstream integrators.

    Returns ``None`` when the branch is too short or has too few samples.
    """
    if relative_sigma and mask is None:
        raise ValueError("relative_sigma requires a mask")
    sourcePoints = np.asarray(path, dtype=float)
    if sourcePoints.ndim != 2 or sourcePoints.shape[1] != 2:
        raise ValueError("path must have shape (n, 2)")
    if not np.isfinite(sourcePoints).all():
        raise ValueError("non-finite path coordinate")
    if len(np.unique(sourcePoints, axis=0)) < 2:
        return None
    if max_gap is not None:
        gaps = np.linalg.norm(np.diff(sourcePoints, axis=0), axis=1)
        if len(gaps) and gaps.max() > max_gap + 1e-12:
            raise ValueError(f"branch gap {gaps.max():.6f} exceeds max_gap")
    points, closed = _withoutClosingDuplicate(sourcePoints)
    sourcePoints = points.copy()
    rawLength = polyline_length(points, closed)
    if rawLength < min_length:
        return None
    points = points.copy()
    points[:, 1] *= -1.0
    widthModel = None
    if mask is not None:
        widthModel = distance_width(mask, junction_mask=junction_mask)
    actualSigma = float(sigma)
    if relative_sigma:
        rawMathPoints = points.copy()
        initial = {
            "points": rawMathPoints,
            "source_points": sourcePoints,
            "closed": closed,
        }
        initialWidths = attach_width(initial, mask, width_model=widthModel)
        medianWidth = np.nanmedian(initialWidths["width"][initialWidths["width_valid"]])
        if not np.isfinite(medianWidth) or medianWidth <= 0:
            raise ValueError("relative_sigma requires positive finite width")
        actualSigma *= float(medianWidth)
    if actualSigma < 0 or not np.isfinite(actualSigma):
        raise ValueError("sigma must be finite and nonnegative")
    resampled, _ = resample_polyline(points, step, closed)
    if actualSigma > 0:
        resampled = ndimage.gaussian_filter1d(
            resampled, actualSigma, axis=0, mode="wrap" if closed else "nearest",
        )
    smoothed, arcLength = resample_polyline(resampled, step, closed)
    if len(smoothed) < 3 or (not closed and arcLength[-1] < min_length):
        return None
    spacing = float(arcLength[1] - arcLength[0])
    if not np.isclose(spacing, step) or spacing <= 0:
        spacing = float(np.median(np.diff(arcLength)))
    if closed:
        spacing = float(arcLength[-1] + np.linalg.norm(smoothed[0] - smoothed[-1])) / len(smoothed)
    velocity = _derivative(smoothed, spacing, closed)
    acceleration = _derivative(velocity, spacing, closed)
    speed = np.linalg.norm(velocity, axis=1)
    tangent = np.zeros_like(velocity)
    np.divide(velocity, speed[:, None], out=tangent, where=speed[:, None] >= MIN_SPEED)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    kappa = (velocity[:, 0] * acceleration[:, 1] - velocity[:, 1] * acceleration[:, 0]) / speed**3
    valid = speed >= MIN_SPEED
    if not closed:
        if trim_open > 0:
            valid[:min(trim_open, len(valid))] = False
            valid[max(0, len(valid) - trim_open):] = False
    if junction_radius > 0:
        if mask is None:
            raise ValueError("junction_radius requires a mask")
        effectiveJunction = junction_mask
        if effectiveJunction is None:
            effectiveJunction = widthModel["junction_mask"]
        junctionDistance = ndimage.distance_transform_edt(~effectiveJunction)
        distances, inside, _ = _sampleAtPoints(junctionDistance, smoothed, closed)
        valid &= inside & (distances > junction_radius)
    prepared = {
        "s": arcLength,
        "points": smoothed,
        "source_points": sourcePoints,
        "tangent": tangent,
        "normal": normal,
        "kappa": kappa,
        "speed": speed,
        "valid": valid,
        "closed": closed,
        "step": spacing,
        "requested_step": float(step),
        "sigma_samples": float(actualSigma),
        "relative_sigma": bool(relative_sigma),
        "raw_length": rawLength,
        "trim_open": int(trim_open) if not closed else 0,
        "coordinate_transform": "math=(x_image,-y_image); inverse=(x_math,-y_math)",
        "max_gap": max_gap,
    }
    if mask is not None:
        prepared = attach_width(
            prepared, mask,
            junction_radius=junction_radius,
            end_radius=end_radius,
            width_model=widthModel,
        )
    return prepared


def valid_runs(valid, closed=False):
    """Yield contiguous valid index arrays; closed wrap requires all valid."""
    valid = np.asarray(valid, dtype=bool)
    if len(valid) == 0:
        return []
    if closed and valid.all():
        return [np.arange(len(valid))]
    padded = np.r_[False, valid, False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return [np.arange(start, stop) for start, stop in zip(changes[::2], changes[1::2])]


def integration_weights(valid, spacing, closed=False):
    """Trapezoidal point weights, split at every invalid sample."""
    weights = np.zeros(len(valid), dtype=float)
    for run in valid_runs(valid, closed):
        if len(run) == 1:
            continue
        if closed and len(run) == len(valid):
            weights[run] = spacing
        else:
            weights[run[[0, -1]]] = spacing / 2.0
            weights[run[1:-1]] = spacing
    return weights


def _weightedQuantile(values, weights, quantile):
    if not len(values) or weights.sum() <= 0:
        return None
    order = np.argsort(values)
    sortedValues = np.asarray(values)[order]
    cumulative = np.cumsum(np.asarray(weights)[order])
    index = int(np.searchsorted(cumulative, quantile * cumulative[-1], side="left"))
    return float(sortedValues[min(index, len(sortedValues) - 1)])


def curvature_metrics(prepared, *, deadband=0.0, min_peak_separation=0.0):
    """Arc-length-weighted curvature summaries on valid samples only."""
    valid = prepared["valid"]
    kappa = prepared["kappa"]
    weights = integration_weights(valid, prepared["step"], prepared["closed"])
    selected = valid & (weights > 0)
    totalWeight = weights.sum()
    if totalWeight <= 0:
        return {
            "valid_length": 0.0,
            "abs_kappa_median": None,
            "abs_kappa_p90": None,
            "kappa_rms": None,
            "peak_density": None,
            "sign_changes": 0,
            "kappa_length_rms": None,
            "kappa_width_rms": None,
        }
    absolute = np.abs(kappa[selected])
    weights = weights[selected]
    median = _weightedQuantile(absolute, weights, 0.5)
    p90 = _weightedQuantile(absolute, weights, 0.9)
    rms = float(np.sqrt(np.sum(weights * kappa[selected] ** 2) / totalWeight))
    peakCount = 0
    for run in valid_runs(valid, prepared["closed"]):
        if len(run) < 3:
            continue
        distance = max(1, int(np.ceil(min_peak_separation / prepared["step"])))
        peaks, _ = signal.find_peaks(
            np.abs(kappa[run]), distance=distance,
            height=deadband if deadband > 0 else None,
        )
        peakCount += len(peaks)
    changes = []
    for run in valid_runs(valid, prepared["closed"]):
        lastSign = 0
        lastChange = -np.inf
        for index in run:
            value = kappa[index]
            if abs(value) <= deadband:
                lastSign = 0
                continue
            sign = 1 if value > 0 else -1
            if lastSign and sign != lastSign:
                position = prepared["s"][index]
                if position - lastChange >= min_peak_separation - 1e-12:
                    changes.append(float(position))
                    lastChange = position
            lastSign = sign
    medianWidth = None
    if "width" in prepared and prepared["width_valid"].any():
        medianWidth = float(np.nanmedian(prepared["width"][prepared["width_valid"]]))
    return {
        "valid_length": float(totalWeight),
        "abs_kappa_median": median,
        "abs_kappa_p90": p90,
        "kappa_rms": rms,
        "peak_density": float(peakCount / totalWeight),
        "sign_changes": len(changes),
        "sign_change_positions": np.asarray(changes, dtype=float),
        "kappa_length_rms": float(rms * totalWeight),
        "kappa_width_rms": float(rms * medianWidth) if medianWidth is not None else None,
        "deadband": float(deadband),
        "min_peak_separation": float(min_peak_separation),
    }


def orientation_metrics(prepared, *, bins=18, bin_offset=0.0, min_resultant=0.1):
    """Undirected tangent moments and weighted mod-pi histograms."""
    if bins < 2 or not 0 <= bin_offset < 1:
        raise ValueError("bins must exceed one and bin_offset must lie in [0,1)")
    weights = integration_weights(prepared["valid"], prepared["step"], prepared["closed"])
    selected = weights > 0
    totalWeight = weights.sum()
    if totalWeight <= 0:
        return {"coverage": 0.0, "resultant_2": None, "dominant_direction": None,
                "direction_entropy": None, "histogram": np.zeros(bins)}
    angles = np.arctan2(prepared["tangent"][selected, 1], prepared["tangent"][selected, 0]) % np.pi
    weights = weights[selected]
    complexMoments = {
        2 * order: np.sum(weights * np.exp(2j * order * angles)) / totalWeight
        for order in (1, 2, 3)
    }
    moments = {
        f"resultant_{order}": float(abs(value))
        for order, value in complexMoments.items()
    }
    for order, value in complexMoments.items():
        moments[f"moment_{order}_real"] = float(value.real)
        moments[f"moment_{order}_imag"] = float(value.imag)
        moments[f"moment_{order}_phase"] = float(np.angle(value))
    complexMoment = complexMoments[2]
    dominant = 0.5 * np.angle(complexMoment) % np.pi if abs(complexMoment) >= min_resultant else None
    shifted = (angles / np.pi + bin_offset) % 1.0
    histogram, _ = np.histogram(shifted, bins=bins, range=(0.0, 1.0), weights=weights)
    histogram = histogram / totalWeight
    positive = histogram[histogram > 0]
    entropy = float(-(positive * np.log(positive)).sum())
    return {
        **moments,
        "dominant_direction": dominant,
        "direction_entropy": entropy,
        "normalized_direction_entropy": float(entropy / np.log(bins)),
        "coverage": float(totalWeight / max(prepared["s"][-1] if not prepared["closed"] else prepared["step"] * len(prepared["s"]), 1e-12)),
        "histogram": histogram,
        "bin_edges": (np.arange(bins + 1) / bins - bin_offset) * np.pi,
        "bin_offset": float(bin_offset),
    }


def bending_metrics(prepared):
    """Compute K, B, J and chord ratio independently on each valid arc."""
    segmentRows = []
    for run in valid_runs(prepared["valid"], prepared["closed"]):
        if len(run) < 3:
            continue
        fullClosed = prepared["closed"] and len(run) == len(prepared["valid"])
        points = prepared["points"][run]
        kappa = prepared["kappa"][run]
        spacing = prepared["step"]
        length = spacing * len(kappa) if fullClosed else spacing * (len(kappa) - 1)
        if length <= 0:
            continue
        if fullClosed:
            totalCurvature = spacing * np.abs(kappa).sum()
            squaredCurvature = spacing * (kappa**2).sum()
        else:
            totalCurvature = np.trapezoid(np.abs(kappa), dx=spacing)
            squaredCurvature = np.trapezoid(kappa**2, dx=spacing)
        derivative = _derivative(kappa[:, None], spacing, fullClosed)[:, 0]
        if fullClosed:
            derivativeEnergy = spacing * (derivative**2).sum()
        else:
            derivativeEnergy = np.trapezoid(derivative**2, dx=spacing)
        chord = np.linalg.norm(points[-1] - points[0])
        chordRatio = None if fullClosed or chord <= 1e-12 * length else float(length / chord)
        sampleWeights = integration_weights(prepared["valid"], spacing, prepared["closed"])[run]
        if sampleWeights.sum() <= 0:
            sampleWeights = np.full(len(run), spacing)
        magnitudes = np.abs(kappa) * sampleWeights
        topCount = max(1, int(np.ceil(0.1 * len(run))))
        concentration = float(np.sort(magnitudes)[-topCount:].sum() / magnitudes.sum()) if magnitudes.sum() > 0 else None
        segmentRows.append({
            "start_index": int(run[0]),
            "end_index": int(run[-1]),
            "start_s": float(prepared["s"][run[0]]),
            "length": float(length),
            "total_absolute_curvature": float(totalCurvature),
            "bending_energy": float(length * squaredCurvature),
            "jerk_energy": float(length**3 * derivativeEnergy),
            "chord_ratio": chordRatio,
            "turn_concentration_top_10pct": concentration,
        })
    return {
        "segments": segmentRows,
        "segment_count": len(segmentRows),
        "total_absolute_curvature": float(sum(row["total_absolute_curvature"] for row in segmentRows)),
        "sum_bending_energy": float(sum(row["bending_energy"] for row in segmentRows)),
        "max_jerk_energy": float(max((row["jerk_energy"] for row in segmentRows), default=0.0)),
    }


def width_metrics(prepared, mask=None):
    """Summarize sampled width and its within-branch rank correlation."""
    if "width" not in prepared:
        raise ValueError("branch has no attached width")
    valid = prepared["valid"] & prepared["width_valid"] & np.isfinite(prepared["width"])
    values = prepared["width"][valid]
    if len(values) == 0:
        return {"width_median": None, "width_iqr": None, "width_mad": None,
                "width_relative_mad": None, "width_over_box_diagonal": None,
                "curvature_width_spearman": None}
    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    mad = float(np.median(np.abs(values - median)))
    if mask is not None:
        diagonal = float(np.hypot(*mask.shape))
    else:
        diagonal = None
    correlation = None
    if len(values) >= 3 and np.ptp(values) > 1e-12 and "kappa" in prepared:
        curvature = np.abs(prepared["kappa"][valid])
        if np.ptp(curvature) > 1e-12:
            correlation = float(stats.spearmanr(curvature, values).statistic)
    return {
        "width_median": median,
        "width_iqr": float(q75 - q25),
        "width_mad": mad,
        "width_relative_mad": float(mad / median) if median > 0 else None,
        "width_over_box_diagonal": float(median / diagonal) if diagonal else None,
        "curvature_width_spearman": correlation,
        "width_sample_count": int(len(values)),
    }


def estimate_noise_floor(*, step=STEP, sigma=SIGMA, lengths=(16, 24, 32, 48)):
    """Estimate a raster curvature deadband from straight synthetic strokes."""
    observed = []
    pathLengths = []
    for length in lengths:
        for kind in ("horizontal", "vertical", "diagonal", "slope_0.25", "slope_0.5", "slope_2", "slope_4"):
            size = length + 5
            mask = np.zeros((size, size), dtype=bool)
            if kind == "horizontal":
                mask[size // 2, 2:2 + length] = True
            elif kind == "vertical":
                mask[2:2 + length, size // 2] = True
            elif kind == "diagonal":
                for index in range(length):
                    mask[2 + index, 2 + index] = True
            else:
                from skimage.draw import line as raster_line
                slope = float(kind.split("_")[1])
                size = int(1.8 * length + 8)
                mask = np.zeros((size, size), dtype=bool)
                if slope <= 1:
                    end = (2 + length - 1, 2 + int(round((length - 1) * slope)))
                else:
                    end = (2 + int(round((length - 1) / slope)), 2 + length - 1)
                rows, columns = raster_line(2, 2, *end)
                mask[rows, columns] = True
            skeleton = skeletonize(np.pad(mask, 1))[1:-1, 1:-1]
            if not skeleton.any():
                continue
            # Local import avoids making skeleton tracing part of this module's API.
            from .skeleton import trace
            _, tracedPaths, _, _ = trace(mask)
            for path in tracedPaths:
                prepared = prepare_branch(path, step=step, sigma=sigma, min_length=4.0)
                if prepared is None:
                    continue
                weights = integration_weights(prepared["valid"], prepared["step"], prepared["closed"])
                selected = weights > 0
                if selected.any():
                    observed.extend(np.abs(prepared["kappa"][selected]).tolist())
                    pathLengths.append(float(prepared["raw_length"]))
    if not observed:
        raise ValueError("noise-floor simulation produced no valid samples")
    values = np.asarray(observed)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    p95 = float(np.percentile(values, 95))
    return {
        "deadband": max(p95, median + 3.0 * mad),
        "median": median,
        "mad": mad,
        "p95": p95,
        "max": float(values.max()),
        "sample_count": len(values),
        "path_count": len(pathLengths),
        "lengths": list(lengths),
        "step": float(step),
        "sigma_samples": float(sigma),
        "definition": "max(p95, median+3*MAD) of |kappa| on synthetic raster lines",
    }


def estimate_width_bias(*, widths=(1, 3, 5), angles=(0.0, np.pi / 4, np.pi / 2), length=41):
    """Measure distance-transform width bias on synthetic straight strips.

    Endpoints and their two-pixel neighbourhoods are excluded.  The result is
    an algorithm calibration diagnostic, never a personal-handwriting sample.
    """
    from skimage.draw import line as draw_line

    rows = []
    for width in widths:
        for angle in angles:
            size = length + 2 * width + 11
            mask = np.zeros((size, size), dtype=bool)
            centre = np.array([size // 2, size // 2], dtype=float)
            direction = np.array([np.cos(angle), np.sin(angle)])
            normal = np.array([-direction[1], direction[0]])
            start = centre - direction * (length / 2.0)
            end = centre + direction * (length / 2.0)
            for offset in range(-(width // 2), width - width // 2):
                shift = np.rint(normal * offset).astype(int)
                startPoint = np.rint(start).astype(int) + shift
                endPoint = np.rint(end).astype(int) + shift
                rowIndices, columnIndices = draw_line(
                    startPoint[1], startPoint[0], endPoint[1], endPoint[0],
                )
                mask[rowIndices, columnIndices] = True
            skeleton = skeletonize(np.pad(mask, 1))[1:-1, 1:-1]
            model = distance_width(mask, skeleton=skeleton)
            neighborCount = ndimage.convolve(
                skeleton.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
                mode="constant", cval=0,
            ) - skeleton.astype(np.uint8)
            endpoints = (neighborCount == 1) & skeleton
            excluded = ndimage.binary_dilation(endpoints, iterations=2)
            selected = skeleton & ~excluded & (model["width"] > 0)
            estimated = float(np.median(model["width"][selected])) if selected.any() else None
            rows.append({
                "true_width": int(width),
                "angle": float(angle),
                "estimated_median_width": estimated,
                "bias": None if estimated is None else estimated - width,
                "sample_count": int(selected.sum()),
            })
    biases = [abs(row["bias"]) for row in rows if row["bias"] is not None]
    return {
        "rows": rows,
        "median_absolute_bias": float(np.median(biases)) if biases else None,
        "max_absolute_bias": float(np.max(biases)) if biases else None,
        "length": int(length),
        "endpoint_exclusion_px": 2,
        "definition": "median(2*distance_transform_edt) - requested strip width",
    }


def analytic_circle(radius, count=361, closed=True):
    """Synthetic circle fixture, provided here for reproducible validation."""
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=closed)
    points = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    if closed:
        points[-1] = points[0]
    return points
