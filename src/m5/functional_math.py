"""Dimensionless, orientation-aware functional geometry for MESO EXP15.

Arrays are in the mathematical (x, -y) frame. A direction is a geometric
convention only. Closed arrays do not contain a repeated endpoint.
"""
from collections import Counter

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def weights(n, closed):
    w = np.ones(n)
    if not closed:
        w[[0, -1]] = .5
    return w / w.sum()


def dimensionless(s, k, closed=False, n=128):
    """Linear interpolation in fractional arc, without bridging invalid data."""
    s = np.asarray(s, float)
    k = np.asarray(k, float)
    if (len(s) < 2 or k.shape != s.shape or not np.isfinite(s + k).all()
            or not (np.diff(s) > 0).all()):
        raise ValueError("a single continuous valid arc is required")
    s = s - s[0]
    if closed:
        if not np.allclose(np.diff(s), s[1], atol=1e-9, rtol=1e-9):
            raise ValueError("a closed arc needs a known closing interval")
        s = np.r_[s, s[-1] + s[1]]
        k = np.r_[k, k[0]]
    u = np.linspace(0, 1, n, endpoint=not closed)
    return s[-1] * np.interp(u, s / s[-1], k)


def events(k, step, closed, deadband):
    """Detect peaks and adjacent sign changes outside deadband. Report u."""
    k = np.asarray(k)
    n = len(k)
    a = np.tile(k, 3) if closed else k
    spacing = max(1, int(np.ceil(2 / step)))
    peaks = find_peaks(abs(a), height=deadband, distance=spacing)[0]
    sign = np.where(abs(a) > deadband, np.sign(a), 0)
    flips = np.flatnonzero(sign[:-1] * sign[1:] < 0) + 1
    kept = []
    for j in flips:
        if not kept or j - kept[-1] >= spacing:
            kept.append(j)
    def positions(indices):
        if closed:
            return [(int(i) - n) / n for i in indices if n <= i < 2*n]
        return [int(i) / (n-1) for i in indices]
    return positions(peaks), positions(kept)


def reversed_k(k, closed=False):
    rev = -np.asarray(k)[..., ::-1]
    return np.roll(rev, 1, axis=-1) if closed else rev


def orientation(points, length):
    """Shortest-chord cases are left unoriented for invariant summaries only."""
    x, y = points[-1] - points[0]
    if np.hypot(x, y) < .1 * length:
        return None
    return bool(y < 0 if abs(x) <= length * 1e-9 else x < 0)


def transform(a, reverse, shift, closed, odd=False):
    """Use the same reindexing for points, tangents, and curvature."""
    if reverse:
        a = a[::-1]
        if odd:
            a = -a
        if closed:
            a = np.roll(a, 1, axis=0)
    return np.roll(a, shift, axis=0) if shift else a


def align(reference, curves, closed):
    """L2-optimal orientation and (for loops) all circular shifts.

    Returns minimum distances, reversal flags, np.roll shifts, and tie counts.
    RMS minima are recomputed directly to avoid cancellation near zero.
    """
    curves = np.atleast_2d(curves)
    n = curves.shape[1]
    reflected = reversed_k(curves, closed)
    if closed:
        f = np.fft.rfft(reference)
        corr = np.fft.irfft(f * np.conj(np.fft.rfft(np.stack(
            [curves, reflected], axis=1))), n=n).reshape(len(curves), 2*n)
        costs = (np.sum(reference**2) + np.sum(curves**2, axis=1)[:, None] - 2*corr)/n
    else:
        costs = ((np.stack([curves, reflected], axis=1) - reference)**2) @ weights(n, False)
    best = costs.argmin(axis=1)
    tie = np.isclose(costs, costs.min(axis=1)[:, None], atol=1e-9, rtol=1e-9)
    flags = best >= costs.shape[1]//2
    shifts = best % (costs.shape[1]//2)
    oriented = np.where(flags[:, None], reflected, curves)
    index = (np.arange(n) - shifts[:, None]) % n
    delta = np.take_along_axis(oriented, index, axis=1) - reference
    return np.sqrt((delta**2) @ weights(n, closed)), flags, shifts, tie.sum(axis=1)


def medoid(k, pages, rng):
    """Training-only reference. Sample the same number per page occurrence."""
    page_map = {}
    for i, page in enumerate(pages):
        page_map.setdefault(page, []).append(i)
    m = min(8, min(map(len, page_map.values())))
    ids = np.concatenate([rng.choice(row, m, replace=False) for row in page_map.values()])
    sampled = k[ids]
    loss = np.array([align(ref, sampled, True)[0].mean() for ref in sampled])
    return int(ids[np.argmin(loss)]), ids, loss


def balanced(pages, ids):
    """Equal pages, equal characters on each page, equal segments in each sample."""
    counts = Counter(zip(pages, ids))
    per_page = Counter(p for p, _ in counts)
    return np.array([1 / (len(per_page)*per_page[p]*counts[p, i]) for p, i in zip(pages, ids)])


def comparison_basis(n, closed):
    """W-orthonormal cosine or periodic Fourier basis, DC first."""
    u = np.linspace(0, 1, n, endpoint=not closed)
    if closed:
        basis = [np.ones(n)]
        for j in range(1, n//2+1):
            basis.extend([np.cos(2*np.pi*j*u), np.sin(2*np.pi*j*u)])
        b = np.asarray(basis[:n])
    else:
        b = np.cos(np.pi * np.arange(n)[:, None] * u)
    return b / np.sqrt((b*b) @ weights(n, closed))[:, None]


def fit(k, p, closed, audit=True):
    """Direct SVD of P^.5 X W^.5. Both scores and modes retain physical K units."""
    w = weights(k.shape[1], closed)
    if min(p) <= 0 or not np.isclose(p.sum(), 1, atol=1e-12, rtol=1e-12):
        raise ValueError("invalid row weights")
    mean = p @ k
    x = k - mean
    a = np.sqrt(p[:, None]) * x * np.sqrt(w)
    _, s, v = np.linalg.svd(a, full_matrices=False)
    rank = int(sum(s > np.finfo(float).eps * max(a.shape) * max(s[0], 1.)))
    phi = v[:rank] / np.sqrt(w)
    # Fix arbitrary signs by requiring the largest magnitude entry to be positive.
    phi *= np.sign(phi[np.arange(rank), abs(phi).argmax(axis=1)])[:, None]
    power = s[:rank] ** 2
    r95 = int(np.searchsorted(np.cumsum(power), .95*power.sum())+1) if rank else 0
    if audit:
        score = x @ (w[:, None]*phi.T)
        err = float(abs(x - score @ phi).max())
        ortho = float(abs((phi*w) @ phi.T - np.eye(rank)).max(initial=0.))
        residual = (x*x) @ w
        max_increase = 0.
        for j in range(rank):
            next_error = residual - score[:, j]**2
            max_increase = max(max_increase, float((next_error - residual).max()))
            residual = next_error
        if err > 1e-8 or ortho > 1e-9 or max_increase > 1e-9 or residual.min() < -1e-8:
            raise ArithmeticError("weighted basis failed reconstruction or orthogonality audit")
    else:
        err = ortho = max_increase = None
    return dict(mean=mean, phi=phi, weights=w, power=power, r95=r95, rank=rank,
                full_error=err, orthogonality=ortho, max_error_increase=max_increase)


def compare_modes(reference, candidate, limit=16):
    """Match signs and labels. Compare repeated eigenspaces using principal angles."""
    v = reference["phi"]
    z = candidate["phi"]
    dot = (v * reference["weights"]) @ z.T
    active = min(len(v), limit)
    rows, columns = linear_sum_assignment(-abs(dot[:active]))
    pairing = dict(zip(rows, columns))
    spectrum = reference["power"]
    # Take maximal contiguous groups with <= 5% adjacent relative eigengap.
    breaks = np.flatnonzero(spectrum[1:] < .95*spectrum[:-1])+1
    for group in np.split(np.arange(len(v)), breaks):
        if not len(group) or min(group) >= active:
            continue
        complete = all(i in pairing for i in group)
        angle = np.nan
        if complete:
            block = dot[group][:, [pairing[i] for i in group]]
            cosine = np.linalg.svd(block, compute_uv=False).min()
            angle = np.arccos(np.clip(cosine, 0, 1))
        for i in group:
            if i >= active:
                continue
            j = pairing.get(i)
            yield dict(axis=i+1, matched_axis=None if j is None else j+1,
                       abs_dot=np.nan if j is None else abs(dot[i, j]),
                       group_start=min(group)+1, group_end=max(group)+1,
                       max_principal_angle_rad=angle)


def replay(k, theta0, closed):
    """Integrate dimensionless K -> angle -> (r-r0)/L. Append loop seam."""
    y = np.atleast_2d(k)
    if closed:
        y = np.column_stack([y, y[:, 0]])
    du = 1/(y.shape[-1]-1)
    theta = np.asarray(theta0).reshape(-1, 1) + cumulative_trapezoid(y, dx=du, initial=0)
    return cumulative_trapezoid(np.exp(1j*theta), dx=du, initial=0)
