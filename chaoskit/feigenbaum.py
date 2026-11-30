"""Feigenbaum delta from measured or computed period-doubling points, with honest error bars.

delta_n = (r_n - r_{n-1}) / (r_{n+1} - r_n) -> 4.669201609... for any one-hump map with a
quadratic maximum, and for experiments that follow that route (Feldman videos 79-83).

estimate_deltas(points, sigmas)   every consecutive ratio, with first-order error propagation
                                  (and the covariance between neighbouring ratios, which share
                                  two points, so they are not independent measurements).
combine(values, sigmas)           inverse-variance weighted mean, its sigma, chi^2/dof, the
                                  Birge-inflated sigma when chi^2/dof > 1, and the tension with
                                  4.669201609 in sigma for the mean and for each input.
map_thresholds(spec, ...)         the doubling points of a 1-D map, computed by orbit continuation
                                  (reuses ``continuation.map_period_doubling``).
"""
from __future__ import annotations

import math

import numpy as np

DELTA = 4.669201609102990671853
ALPHA = -2.502907875095892822283


def estimate_deltas(points, sigmas=None, n_mc=0, seed=0):
    """All consecutive ratios delta_n = (r_n - r_{n-1}) / (r_{n+1} - r_n).

    points : increasing bifurcation parameters r_1 < r_2 < ... (at least 3).
    sigmas : their 1-sigma uncertainties (scalar or list); None = exact.
    n_mc   : optional Monte Carlo check of the linear propagation (useful when an interval
             is not much bigger than its error, where the ratio is skewed).

    Returns dict(deltas, sigmas, covariance, tension (vs 4.6692, in sigma), mc_sigmas).
    """
    r = np.asarray(points, float)
    if r.ndim != 1 or len(r) < 3:
        raise ValueError("need at least three bifurcation points")
    if np.any(np.diff(r) == 0):
        raise ValueError("bifurcation points must be distinct")
    s = np.zeros_like(r) if sigmas is None else np.broadcast_to(np.asarray(sigmas, float), r.shape).copy()
    D = np.diff(r)
    deltas = D[:-1] / D[1:]
    k = len(deltas)
    # Jacobian d delta_i / d r_j: delta_i depends on r_i, r_{i+1}, r_{i+2}
    G = np.zeros((k, len(r)))
    for i in range(k):
        a, b = D[i], D[i + 1]
        G[i, i] = -1.0 / b
        G[i, i + 1] = 1.0 / b + a / b ** 2
        G[i, i + 2] = -a / b ** 2
    cov = G @ np.diag(s ** 2) @ G.T
    sig = np.sqrt(np.diag(cov))
    out = {"points": r, "point_sigmas": s, "deltas": deltas, "sigmas": sig, "covariance": cov,
           "tension": np.where(sig > 0, (deltas - DELTA) / np.where(sig > 0, sig, 1), np.nan)}
    if n_mc and np.any(s > 0):
        rng = np.random.default_rng(seed)
        R = r + rng.standard_normal((n_mc, len(r))) * s
        Dm = np.diff(R, axis=1)
        dm = Dm[:, :-1] / Dm[:, 1:]
        out["mc_median"] = np.median(dm, axis=0)
        q = np.quantile(dm, [0.1587, 0.8413], axis=0)
        out["mc_interval_68"] = q.T
    return out


def combine(values, sigmas, reference=DELTA):
    """Inverse-variance weighted mean of independent measurements and its tension with ``reference``.

    Returns dict(mean, sigma, chi2, dof, chi2_per_dof, birge_sigma (sigma * sqrt(chi2/dof)
    when that exceeds 1), tension_sigma (|mean - ref| / sigma), tension_birge, and per-input
    tension). Measurements are assumed independent; two ratios computed from overlapping
    bifurcation points are not, so use ``estimate_deltas``' covariance for those.
    """
    v = np.asarray(values, float)
    s = np.asarray(sigmas, float)
    if np.any(s <= 0):
        raise ValueError("sigmas must be positive")
    w = 1.0 / s ** 2
    mean = float(np.sum(w * v) / np.sum(w))
    sig = float(1.0 / math.sqrt(np.sum(w)))
    chi2 = float(np.sum(w * (v - mean) ** 2))
    dof = len(v) - 1
    red = chi2 / dof if dof > 0 else np.nan
    birge = sig * math.sqrt(red) if dof > 0 and red > 1 else sig
    from scipy.stats import chi2 as chi2dist
    p_consistent = float(chi2dist.sf(chi2, dof)) if dof > 0 else np.nan
    # p-value of the reference given the combined estimate (two-sided Gaussian)
    from scipy.stats import norm
    tens = abs(mean - reference) / sig
    out = {"mean": mean, "sigma": sig, "chi2": chi2, "dof": dof, "chi2_per_dof": red,
           "p_mutually_consistent": p_consistent, "birge_sigma": birge,
           "tension_sigma": tens, "p_reference": float(2 * norm.sf(tens)),
           "tension_birge": abs(mean - reference) / birge,
           "per_input_tension": (v - reference) / s, "reference": reference, "weights": w / w.sum()}
    return out


def summarize(res, label="delta"):
    lines = [f"Weighted mean {label} = {res['mean']:.4f} +- {res['sigma']:.4f} "
             f"(chi2/dof = {res['chi2']:.2f}/{res['dof']} = {res['chi2_per_dof']:.2f}, "
             f"p = {res['p_mutually_consistent']:.2g} that the inputs agree with each other)."]
    lines.append(f"Tension with delta = {res['reference']:.9f}: {res['tension_sigma']:.1f} sigma"
                 + (f" ({res['tension_birge']:.1f} sigma after inflating the error by sqrt(chi2/dof))"
                    if res["birge_sigma"] > res["sigma"] else "") + ".")
    per = ", ".join(f"{t:+.1f}" for t in res["per_input_tension"])
    lines.append(f"Each input vs delta, in its own sigma: {per}.")
    return " ".join(lines)


def map_thresholds(spec, param, p_start, x0, p_stop, n_doublings=5, params=None):
    """Period-doubling points of a 1-D (or n-D) map from orbit continuation.

    spec : equation string(s) giving the next state, e.g. ["x' = r*x**2*(1-x)"], or a callable f(x, p).
    Returns dict(thresholds, deltas) where deltas are the consecutive ratios.
    """
    from .continuation import map_period_doubling
    if isinstance(spec, str):
        spec = [spec]
    r = map_period_doubling(spec, param, p_start, x0, p_stop, params=params, n_doublings=n_doublings)
    th = np.asarray(r["thresholds"], float)
    d = estimate_deltas(th)["deltas"] if len(th) >= 3 else np.array([])
    return {"thresholds": th, "deltas": d, "raw": r}
