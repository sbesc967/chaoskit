"""Delay-coordinate embedding, mutual-information tau, false-nearest-neighbour m (B14-B16)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def embed(x, m, tau):
    """Delay embedding (B14): rows [x[n], x[n+tau], ..., x[n+(m-1)tau]].

    ``tau`` is in samples and requires even sampling. Returns an (N-(m-1)tau, m) array
    (a copy, safe to modify).
    """
    x = np.asarray(x, dtype=float).ravel()
    m, tau = int(m), int(tau)
    if tau < 1:
        raise ValueError("tau must be >= 1 sample (tau=0 gives a degenerate embedding)")
    if m < 1:
        raise ValueError("m must be >= 1")
    n = len(x) - (m - 1) * tau
    if n <= 0:
        raise ValueError("series too short for this (m, tau)")
    idx = np.arange(n)[:, None] + tau * np.arange(m)[None, :]
    return x[idx]


def mutual_information(x, tau_max=50, bins=32):
    """Time-delayed mutual information I(tau), tau = 0..tau_max (B15), in nats.

    Equal-width bins over the data range (Fraser-Swinney style histogram estimate).
    """
    x = np.asarray(x, dtype=float).ravel()
    tau_max = int(min(tau_max, len(x) // 4))
    lo, hi = x.min(), x.max()
    b = np.clip(((x - lo) / (hi - lo + 1e-300) * bins).astype(int), 0, bins - 1)
    I = np.empty(tau_max + 1)
    for tau in range(tau_max + 1):
        a, c = b[: len(b) - tau], b[tau:]
        joint = np.bincount(a * bins + c, minlength=bins * bins).reshape(bins, bins).astype(float)
        joint /= joint.sum()
        pa, pc = joint.sum(1), joint.sum(0)
        nz = joint > 0
        I[tau] = np.sum(joint[nz] * np.log(joint[nz] / np.outer(pa, pc)[nz]))
    return I


def autocorrelation(x, max_lag):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return ac / ac[0]


def choose_tau(x, tau_max=None, bins=32, significance=0.1, map_like_max=5, seed=0):
    """tau* from time-delayed mutual information (B15).

    1. First local minimum of I(tau), provided it is a real dip: its excess over
       the estimator's noise floor (MI of a shuffled copy) must be at least
       ``significance`` x the excess at tau=1. A "minimum" sitting on the noise
       floor is just estimator jitter after I has already decayed.
    2. Otherwise, fallback (as in the notes): first tau where I drops below I(0)/e.
       If that happens within ``map_like_max`` samples the series decorrelates
       within a few samples (map-like or coarsely sampled), and tau = 1 is used,
       the standard choice for maps.
    3. If I never drops that far, the first 1/e drop of the autocorrelation.

    Returns (tau, info) where info has the MI curve, the noise floor and the rule used.
    """
    x = np.asarray(x, float)
    if tau_max is None:
        # look out to roughly where the autocorrelation has decayed
        ac = autocorrelation(x, min(len(x) // 4, 2000))
        below = np.nonzero(ac < 0.0)[0]
        tau_max = int(min(max(20, 2 * (below[0] if below.size else 50)), len(x) // 10, 500))
    I = mutual_information(x, tau_max, bins)
    floor = float(np.mean(mutual_information(np.random.default_rng(seed).permutation(x), 3, bins)[1:]))
    info = {"mi": I, "mi_floor": floor}
    e1 = I[1] - floor
    for t in range(1, len(I) - 1):
        if I[t] < I[t - 1] and I[t] <= I[t + 1]:
            if e1 > 0 and (I[t] - floor) >= significance * e1:
                info["rule"] = "first MI minimum"
                return int(t), info
            break
    below = np.nonzero(I < I[0] / np.e)[0]
    if below.size:
        t = int(below[0])
        if t <= map_like_max:
            info["rule"] = f"MI falls below I(0)/e within {t} samples (map-like): tau = 1"
            return 1, info
        info["rule"] = "MI 1/e fallback (no significant minimum)"
        return max(t, 1), info
    ac = autocorrelation(x, len(I) - 1)
    below = np.nonzero(ac < 1 / np.e)[0]
    info["rule"] = "ACF 1/e fallback"
    return max(int(below[0]) if below.size else 1, 1), info


def _nearest_excluding(tree, Y, query_idx, theiler, k_extra=0):
    """Nearest neighbour of Y[query_idx] in tree (built on Y) with |i-j| > theiler."""
    k = 2 * theiler + 2 + k_extra
    k = min(k, len(Y))
    d, j = tree.query(Y[query_idx], k=k)
    d = np.atleast_2d(d)
    j = np.atleast_2d(j)
    ok = np.abs(j - query_idx[:, None]) > theiler
    ok &= np.isfinite(d)
    first = np.argmax(ok, axis=1)
    has = ok[np.arange(len(query_idx)), first]
    return j[np.arange(len(query_idx)), first], d[np.arange(len(query_idx)), first], has


def false_nearest_neighbors(x, tau, m_max=8, r_tol=15.0, a_tol=2.0, theiler=None,
                            n_query=2000, seed=0):
    """Fraction of false nearest neighbours for m = 1..m_max (B16, Kennel criteria).

    A neighbour is false if the added coordinate separates it by more than
    r_tol times the m-dimensional distance, or if the (m+1)-distance exceeds
    a_tol * std(x). ``theiler`` excludes temporally close neighbours (default tau).
    Returns (ms, fnn_fraction).
    """
    x = np.asarray(x, float).ravel()
    sigma = np.std(x)
    if theiler is None:
        theiler = int(tau)
    rng = np.random.default_rng(seed)
    ms = np.arange(1, m_max + 1)
    out = np.empty(len(ms))
    for ii, m in enumerate(ms):
        Y = embed(x[: len(x) - tau], m, tau)  # leave room for the (m+1)-th coordinate
        n = len(Y)
        tree = cKDTree(Y)
        q = np.arange(n) if n <= n_query else np.sort(rng.choice(n, n_query, replace=False))
        j, Rm, has = _nearest_excluding(tree, Y, q, theiler)
        q, j, Rm = q[has], j[has], Rm[has]
        extra = np.abs(x[q + m * tau] - x[j + m * tau])
        Rm = np.maximum(Rm, 1e-12 * sigma)
        false = (extra / Rm > r_tol) | (np.sqrt(Rm ** 2 + extra ** 2) / sigma > a_tol)
        out[ii] = np.mean(false)
    return ms, out


def choose_m(x, tau, m_max=8, threshold=0.10, refine=True, zero_level=0.01, **kw):
    """m* = first m with FNN(m) < threshold (B16). Flags a plateau above threshold (suspect noise).

    ``refine`` (on by default) adds Kennel's "drops to ~zero" spirit to the 10%
    rule: after the first m under threshold, keep going while FNN(m) is still above
    ``zero_level`` and the next m at least halves it. On Lorenz x this moves m from
    2 (FNN ~5%) to 3 (FNN ~0), which matters because a 2-D embedding cannot hold a
    dimension-2.05 attractor without crossings. Set refine=False for the plain rule.

    Returns (m, info) with info = {ms, fnn, plateau_warning, rule, threshold}.
    """
    ms, f = false_nearest_neighbors(x, tau, m_max=m_max, **kw)
    below = np.nonzero(f < threshold)[0]
    plateau = False
    if below.size:
        i = int(below[0])
        rule = f"first m with FNN < {threshold:.0%}"
        if refine:
            while i + 1 < len(f) and f[i] > zero_level and f[i + 1] < 0.5 * f[i]:
                i += 1
                rule += f"; refined to m={ms[i]} (FNN still falling steeply)"
        m = int(ms[i])
    else:
        m = int(ms[np.argmin(f)])
        rule = "FNN never fell below threshold; using its minimum"
        plateau = True
    # plateau check: FNN levels off well above zero (classic noise signature, L43)
    tail = f[-3:]
    if np.min(f) > 0.5 * threshold and np.mean(tail) > threshold / 2:
        plateau = True
    return m, {"ms": ms, "fnn": f, "plateau_warning": plateau, "rule": rule, "threshold": threshold}
