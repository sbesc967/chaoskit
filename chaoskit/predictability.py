"""How far ahead can this be predicted, and what does better measurement buy?

The exponential cost of prediction (Feldman, Butterfly Effect videos 47-48 and 98):
an initial error delta0 grows as delta0 * e^(lambda t) until it reaches a tolerance Delta,
so the horizon is

    T = ln(Delta / delta0) / lambda,

and measuring k times more precisely buys only ln(k) / lambda extra time. Everything here
reports in the series' own time units (pass ``dt`` = sampling interval, and lambda per
time unit, as ``invariants.kantz_lyapunov`` returns it).

horizon_from_lambda       T for given lambda, delta0, Delta (with an optional unit label).
precision_gain            ln(k) / lambda, the extra horizon bought by k x better precision.
empirical_horizon         from data: out-of-sample k-NN forecast error vs lead time
                          (``predict.skill_vs_horizon``); horizon where NRMSE crosses a
                          threshold, plus the exponential error-growth rate.
twin_horizon              from a model: how long two orbits started delta0 apart stay
                          within Delta (the course's two-orbit applet), averaged over seeds.
lyapunov_spectrum_map     QR Lyapunov spectrum of a map with a known Jacobian.
map_lyapunov              lambda of a 1-D map in nats and bits (Feldman reports bits).
"""
from __future__ import annotations

import math

import numpy as np

LN2 = math.log(2.0)


def map_lyapunov(f, df, x0=0.3, n=100_000, n_transient=1000):
    """Lyapunov exponent of a 1-D map, in nats and bits per iterate (reuses maps.lyapunov_1d)."""
    from .maps import lyapunov_1d
    lam = lyapunov_1d(f, df, x0=x0, n=n, n_transient=n_transient)
    return {"nats": float(lam), "bits": float(lam / LN2)}


def lyapunov_spectrum_map(F, J, x0, n=100_000, n_transient=1000):
    """Full Lyapunov spectrum (nats per iterate) of a map with Jacobian J, by QR (Benettin)."""
    x = np.asarray(x0, float)
    for _ in range(n_transient):
        x = F(x)
    d = len(x)
    Q = np.eye(d)
    s = np.zeros(d)
    for _ in range(n):
        Q, R = np.linalg.qr(J(x) @ Q)
        s += np.log(np.abs(np.diag(R)))
        x = F(x)
    return np.sort(s / n)[::-1]


def horizon_from_lambda(lam, delta0, tolerance, dt=1.0, unit="samples"):
    """Prediction horizon T = ln(tolerance / delta0) / lambda.

    lam : largest Lyapunov exponent per *time unit* (natural log). If you have it per sample,
          pass dt=1 and read the answer in samples.
    Returns dict(horizon, horizon_samples, unit, note). A non-positive lambda gives an
    infinite horizon (errors do not grow exponentially; noise and model error set the limit).
    """
    if delta0 <= 0 or tolerance <= 0:
        raise ValueError("delta0 and tolerance must be positive")
    if not np.isfinite(lam) or lam <= 0:
        return {"horizon": math.inf, "horizon_samples": math.inf, "unit": unit,
                "note": "lambda <= 0: errors do not grow exponentially, so the horizon is set by noise, "
                        "drift and model error, not by the dynamics"}
    if delta0 >= tolerance:
        return {"horizon": 0.0, "horizon_samples": 0.0, "unit": unit,
                "note": "the initial uncertainty already exceeds the tolerance"}
    T = math.log(tolerance / delta0) / lam
    return {"horizon": T, "horizon_samples": T / dt, "unit": unit,
            "doubling_time": LN2 / lam, "efolding_time": 1.0 / lam}


def precision_gain(k, lam, dt=1.0, unit="samples"):
    """Extra horizon from measuring k times more precisely: ln(k) / lambda (time units).

    Feldman's 'work a million times as hard for a result five times better': the gain is
    additive in ln(k), so each factor of 10 buys the same ln(10)/lambda."""
    if not np.isfinite(lam) or lam <= 0:
        return {"k": k, "gain": math.inf, "gain_samples": math.inf, "unit": unit,
                "note": "lambda <= 0: better measurement helps without the exponential penalty"}
    g = math.log(k) / lam
    return {"k": k, "gain": g, "gain_samples": g / dt, "unit": unit,
            "per_factor_10": math.log(10) / lam}


def precision_table(lam, dt=1.0, unit="samples", factors=(2, 10, 100, 1e3, 1e6)):
    return [precision_gain(k, lam, dt, unit) for k in factors]


def empirical_horizon(x, m, tau, dt=1.0, threshold=0.5, horizons=None, k=4, train_frac=0.8, seed=0):
    """Data-driven horizon from out-of-sample k-NN forecast error growth.

    Uses ``predict.skill_vs_horizon`` (direct h-step analogue forecasts, held-out tail).
    Returns dict with the NRMSE curve, ``horizon`` = first lead time (time units) where
    NRMSE >= threshold (linear interpolation; inf if never), ``nrmse_1`` (one-step error:
    the noise/measurement floor), and ``growth_rate``: the slope of ln NRMSE vs lead time
    over the part of the curve between 2x the one-step error and 0.5 (an empirical
    error-growth exponent, comparable to lambda only when the error starts small).
    """
    from .predict import skill_vs_horizon
    x = np.asarray(x, float)
    N = len(x)
    if horizons is None:
        hmax = int(max(5, min(N // 10, 50 * max(tau, 1))))
        horizons = np.unique(np.r_[np.arange(1, min(hmax, 30) + 1),
                                   np.round(np.geomspace(1, hmax, 40)).astype(int)])
    horizons = np.asarray(horizons, int)
    horizons = horizons[horizons < (1 - train_frac) * N / 3]
    if horizons.size < 2:
        raise ValueError("series too short for an empirical horizon")
    r = skill_vs_horizon(x, m, tau, horizons, k=k, train_frac=train_frac, seed=seed)
    e = r["nrmse"]
    t = horizons * dt
    above = np.nonzero(e >= threshold)[0]
    if above.size == 0:
        T = math.inf
    elif above[0] == 0:
        T = float(t[0]) if e[0] == threshold else 0.0
        if e[0] > threshold:
            T = 0.0
    else:
        i = above[0]
        T = float(t[i - 1] + (threshold - e[i - 1]) * (t[i] - t[i - 1]) / (e[i] - e[i - 1]))
    lo = max(2 * e[0], 1e-6)
    sel = (e > lo) & (e < 0.5)
    rate = np.nan
    if sel.sum() >= 3:
        rate = float(np.polyfit(t[sel], np.log(e[sel]), 1)[0])
    return {"horizons": horizons, "times": t, "nrmse": e, "threshold": threshold, "horizon": T,
            "horizon_samples": T / dt if np.isfinite(T) else math.inf, "nrmse_1": float(e[0]),
            "growth_rate": rate}


def twin_horizon(F, x0s, delta0, tolerance, n_max=10_000, norm_index=None, direction=None):
    """Two-orbit experiment: steps until |x_n - y_n| > tolerance, for y_0 = x_0 + delta0 * direction.

    F : map acting on a state array (vectorised over rows: shape (k, d) -> (k, d)).
    x0s : (k, d) starting points (put them on the attractor first).
    Returns dict(steps (array), mean, median). Seeds that never separate count as n_max.
    """
    X = np.atleast_2d(np.asarray(x0s, float)).copy()
    k, d = X.shape
    u = np.ones(d) / math.sqrt(d) if direction is None else np.asarray(direction, float)
    Y = X + delta0 * u
    steps = np.full(k, n_max)
    alive = np.ones(k, bool)
    for n in range(1, n_max + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            X = F(X)
            Y = F(Y)
            diff = (X - Y) if norm_index is None else (X - Y)[:, [norm_index]]
            dist = np.sqrt(np.sum(diff ** 2, axis=1))
        dist = np.where(np.isfinite(dist), dist, np.inf)   # an escaped orbit has separated
        hit = alive & (dist > tolerance)
        steps[hit] = n
        alive &= ~hit
        if not alive.any():
            break
    return {"steps": steps, "mean": float(np.mean(steps)), "median": float(np.median(steps))}


def summarize(lam, dt=1.0, unit="samples", delta0=None, tolerance=None, empirical=None):
    """Plain-language predictability paragraph for a lambda (per time unit)."""
    lines = []
    if lam is None or not np.isfinite(lam):
        return "No usable Lyapunov exponent, so no dynamical prediction horizon."
    if lam <= 0:
        lines.append(f"lambda = {lam:.3g} per {unit.rstrip('s') or 'unit'} <= 0: nearby states converge, so "
                     f"forecasts are limited by noise and drift, not by the butterfly effect.")
    else:
        lines.append(f"lambda = {lam:.3g} per {unit.rstrip('s') or 'unit'} ({lam / LN2:.3g} bits): errors "
                     f"double every {LN2 / lam:.3g} {unit}.")
        if delta0 and tolerance:
            h = horizon_from_lambda(lam, delta0, tolerance, dt, unit)
            lines.append(f"From an initial error {delta0:.3g} to a tolerance {tolerance:.3g}: horizon ~ "
                         f"{h['horizon']:.3g} {unit}.")
        g = precision_gain(10, lam, dt, unit)
        g6 = precision_gain(1e6, lam, dt, unit)
        lines.append(f"Each 10x better measurement buys only {g['gain']:.3g} {unit}; a million-fold "
                     f"improvement buys {g6['gain']:.3g} {unit}.")
    if empirical is not None and np.isfinite(empirical.get("horizon", np.nan)):
        lines.append(f"Empirically, k-NN forecasts reach NRMSE {empirical['threshold']} after "
                     f"{empirical['horizon']:.3g} {unit} (one-step NRMSE {empirical['nrmse_1']:.2f}).")
    elif empirical is not None:
        lines.append(f"Empirically, k-NN forecast error stays below NRMSE {empirical['threshold']} over "
                     f"every lead time tested.")
    return " ".join(lines)
