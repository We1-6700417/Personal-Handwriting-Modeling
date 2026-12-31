"""Axial moments in mathematical coordinates, spatial line integrals and mixtures."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e

PI = np.pi


def wrap(x):
    return np.angle(np.exp(2j*x)) / 2


def moment(theta, w):
    if not len(w) or sum(w) <= 0:
        return np.nan, np.nan, np.nan
    z = np.exp(2j*theta)
    a = np.sum(z*w)/np.sum(w)
    return (np.angle(a)/2 if abs(a) >= .1 else np.nan, abs(a), abs(np.sum(z*z*w)/np.sum(w)))


def stats(theta, w, window=20):
    theta, w = np.asarray(theta), np.asarray(w)
    mu, r, r4 = moment(theta, w)
    d = dict(length=w.sum(), axis=mu, R2=r, R4=r4)
    for key, angle in (("horizontal", 0), ("vertical", PI/2)):
        x = wrap(theta - angle)
        ok = np.abs(x) <= np.radians(window) + 1e-12
        d[key], d[key+"_R2"], _ = moment(x[ok], w[ok])
        d[key+"_length"] = w[ok].sum()
    d["right_angle_error"] = wrap(d["vertical"]-d["horizontal"])
    return d


def grid(p, q, theta, length, n):
    """Split each line at every crossed grid boundary, integrating a constant edge angle."""
    diff = q-p
    edges = np.arange(1, n)/n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((edges[None, None, :]-p[:, :, None])/diff[:, :, None]).reshape(len(p), 2*(n-1))
    t = np.sort(np.column_stack([np.zeros(len(p)), np.where((t>0)&(t<1), t, 1), np.ones(len(p))]))
    i, j = np.nonzero(np.diff(t) > 0)
    mid = p[i]+diff[i]*((t[i, j]+t[i, j+1])/2)[:, None]
    xy = np.clip(np.floor(mid*n).astype(int), 0, n-1)
    cell = xy[:, 1]*n + xy[:, 0]
    w = length[i]*(t[i, j+1]-t[i, j])
    out = np.array([np.bincount(cell, weights=x, minlength=n*n) for x in
                    (w, w*np.cos(2*theta[i]), w*np.sin(2*theta[i]))]).T
    if abs(out[:, 0].sum()-length.sum()) >= 1e-8:
        raise ArithmeticError("grid mass")
    return out


def concentration(r):
    if r < 1e-12:
        return 0.
    return brentq(lambda k: i1e(k)/i0e(k)-min(1-1e-6, r), 0., 1e6)


def log_density(theta, mu, k):
    return k*(np.cos(2*(theta-mu))-1)-np.log(PI*i0e(k))


def fit(theta, weight, components=2, iterations=2000):
    """Weighted EM. Input angles are the centres of full-domain quadrature bins."""
    w = weight / weight.sum()
    z = np.exp(2j*theta)
    mu, k, mix = np.arange(components)*PI/2, np.full(components, 2.), np.ones(components)/components
    previous = -np.inf
    converged = False
    for it in range(iterations):
        lp = log_density(theta[:, None], mu, k)+np.log(mix)
        total = np.logaddexp.reduce(lp, axis=1)
        ll = float(np.sum(w*total))
        if abs(ll-previous) < 1e-12:
            converged = True
            break
        previous = ll
        mass = np.exp(lp-total[:, None])*w[:, None]
        mix = mass.sum(axis=0)
        if np.min(mix) <= 1e-12:
            mix = np.maximum(mix, 1e-12)
            mix /= mix.sum()
            break
        a = np.sum(mass*z[:, None], axis=0)/mix
        mu = np.angle(a)/2
        k = np.array([concentration(r) for r in abs(a)])
    j = np.argsort(abs(mu))
    return dict(mu=mu[j].tolist(), k=k[j].tolist(), mix=mix[j].tolist(),
                converged=converged, iterations=it+1)


def log_mix(theta, model):
    return np.logaddexp.reduce(log_density(theta[:, None], np.array(model["mu"]), np.array(model["k"]))
                               + np.log(model["mix"]), axis=1)
