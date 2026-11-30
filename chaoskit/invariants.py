"""Dynamical invariants: box-counting and correlation dimensions, largest
Lyapunov exponent by Wolf and by Kantz (B12, B13, B17, B18).

Every estimator returns the full curve it fitted plus the fit window, so a
human can (and should) look at the scaling region before believing the number.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .embed import embed

# ---------------------------------------------------------------------------
# Scaling-region finder (shared)
# ---------------------------------------------------------------------------


def find_scaling_region(logx, logy, valid=None, tol=0.15, min_points=4, smooth=1):
    """Longest contiguous run of points whose local slopes agree within ``tol``.

    ``tol`` is relative: max(slope) - min(slope) <= tol * |median(slope)| over the run.
    Returns (i0, i1) inclusive indices into logx (or None) and the local slopes.
    """
    logx = np.asarray(logx, float)
    logy = np.asarray(logy, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        slopes = np.gradient(logy, logx)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        slopes = np.convolve(slopes, k, mode="same")
    n = len(logx)
    if valid is None:
        valid = np.ones(n, bool)
    valid = valid & np.isfinite(slopes) & np.isfinite(logy)
    best, best_span, best_std = None, -1.0, np.inf
    for i in range(n):
        if not valid[i]:
            continue
        lo = hi = slopes[i]
        for j in range(i, n):
            if not valid[j]:
                break
            lo, hi = min(lo, slopes[j]), max(hi, slopes[j])
            med = np.median(slopes[i:j + 1])
            if hi - lo > tol * max(abs(med), 1e-9):
                break
            if j - i + 1 >= min_points:
                span = abs(logx[j] - logx[i])
                sd = np.std(slopes[i:j + 1])
                if span > best_span + 1e-12 or (abs(span - best_span) < 1e-12 and sd < best_std):
                    best, best_span, best_std = (i, j), span, sd
    return best, slopes


def _fit(logx, logy, region):
    i0, i1 = region
    p = np.polyfit(logx[i0:i1 + 1], logy[i0:i1 + 1], 1)
    return float(p[0]), float(p[1])


# ---------------------------------------------------------------------------
# B12: box counting
# ---------------------------------------------------------------------------


def box_counts(points, eps_list):
    P = np.asarray(points, float)
    if P.ndim == 1:
        P = P[:, None]
    mn = P.min(axis=0)
    out = []
    for eps in eps_list:
        idx = np.floor((P - mn) / eps).astype(np.int64)
        out.append(len(np.unique(idx, axis=0)))
    return np.array(out)


def box_counting_dimension(points, eps_list=None, n_eps=24, tol=0.15, region=None):
    """Capacity dimension (B12): slope of log N(eps) vs log(1/eps) in the scaling region.

    Auto eps: geometric from extent/2 down to where boxes ~ number of points.
    Points with N(eps) > n_points/10 (each-point-own-box plateau) or N < 4 (one box
    covers everything) are excluded from the fit.
    Returns dict(dim, eps, N, region, slopes).
    """
    P = np.asarray(points, float)
    if P.ndim == 1:
        P = P[:, None]
    n = len(P)
    extent = np.max(np.ptp(P, axis=0))
    if eps_list is None:
        eps_list = extent * np.logspace(np.log10(0.5), np.log10(0.5) - 6, n_eps)
    eps_list = np.asarray(eps_list, float)
    N = box_counts(P, eps_list)
    lx, ly = np.log(1 / eps_list), np.log(N)
    valid = (N >= 4) & (N <= n / 10)
    if region is None:
        region, slopes = find_scaling_region(lx, ly, valid, tol=tol)
    else:
        slopes = np.gradient(ly, lx)
    dim = _fit(lx, ly, region)[0] if region else np.nan
    return {"dim": dim, "eps": eps_list, "N": N, "region": region, "slopes": slopes}


def cantor_set_points(n=100_000, depth=25, seed=0):
    """Random points on the middle-thirds Cantor set (ternary digits 0 or 2)."""
    rng = np.random.default_rng(seed)
    digits = 2 * rng.integers(0, 2, size=(n, depth))
    return digits @ (3.0 ** -np.arange(1, depth + 1))


# ---------------------------------------------------------------------------
# B13: correlation sum and Grassberger-Procaccia dimension
# ---------------------------------------------------------------------------


def correlation_sum(Y, eps_list, theiler=0, n_ref=None, p=2, seed=0):
    """Correlation sum C(eps) with a Theiler window (B13), via KD-tree pair counts.

    Pairs (i, j) with |i - j| <= theiler (including i == j) are excluded exactly.
    ``n_ref`` subsamples reference points (speed vs quality). Returns (C, n_pairs).
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    N = len(Y)
    rng = np.random.default_rng(seed)
    ref = np.arange(N) if (n_ref is None or n_ref >= N) else np.sort(rng.choice(N, n_ref, replace=False))
    eps_list = np.asarray(eps_list, float)
    t_all = cKDTree(Y)
    t_ref = cKDTree(Y[ref])
    counts = t_ref.count_neighbors(t_all, eps_list, p=p).astype(float)
    # subtract the Theiler-excluded pairs exactly
    excl = np.zeros_like(eps_list)
    n_excl = 0
    for lag in range(-theiler, theiler + 1):
        j = ref + lag
        ok = (j >= 0) & (j < N)
        if not ok.any():
            continue
        diff = Y[ref[ok]] - Y[j[ok]]
        d = np.max(np.abs(diff), axis=1) if np.isinf(p) else np.linalg.norm(diff, ord=p, axis=1) if p != 2 else np.sqrt(np.sum(diff * diff, axis=1))
        d.sort()
        excl += np.searchsorted(d, eps_list, side="right")
        n_excl += ok.sum()
    n_pairs = len(ref) * N - n_excl
    return (counts - excl) / n_pairs, n_pairs


def correlation_dimension(Y, eps_list=None, theiler=0, n_ref=None, n_eps=30, tol=0.15,
                          min_pairs=200, c_max=0.1, p=2, seed=0):
    """Grassberger-Procaccia correlation dimension (B13).

    Fits log C vs log eps over the longest region of consistent local slope among
    eps with at least ``min_pairs`` pairs and C <= c_max.
    Returns dict(dim, eps, C, region, slopes, plateau_span_decades).
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if eps_list is None:
        ext = np.max(np.ptp(Y, axis=0))
        eps_list = ext * np.logspace(-3.5, 0, n_eps)
    eps_list = np.asarray(eps_list, float)
    C, n_pairs = correlation_sum(Y, eps_list, theiler=theiler, n_ref=n_ref, p=p, seed=seed)
    with np.errstate(divide="ignore"):
        lx, ly = np.log(eps_list), np.log(C)
    valid = (C * n_pairs >= min_pairs) & (C <= c_max)
    region, slopes = find_scaling_region(lx, ly, valid, tol=tol)
    dim = _fit(lx, ly, region)[0] if region else np.nan
    span = abs(lx[region[1]] - lx[region[0]]) / np.log(10) if region else 0.0
    return {"dim": dim, "eps": eps_list, "C": C, "region": region, "slopes": slopes,
            "plateau_span_decades": span, "n_pairs": n_pairs}


# ---------------------------------------------------------------------------
# B18: Kantz largest Lyapunov exponent
# ---------------------------------------------------------------------------


def kantz_divergence(Y, eps, theiler, max_horizon, n_ref=1500, scalar_series=None, seed=0,
                     min_neighbors=2, max_neighbors=40, chunk=200):
    """Kantz stretching curve S(Delta) for one eps (B18).

    S(Delta) = mean_n ln( mean_{k in U_n} |y_{n+Delta} - y_{k+Delta}| ), U_n the
    eps-ball neighbours of reference n with |k - n| > theiler (at most
    ``max_neighbors`` of them, chosen at random). If ``scalar_series`` is given
    (the last delay coordinate of each row), distances use it; otherwise the full
    vector norm. Returns (S, n_used_refs, mean_neighbors).
    """
    Y = np.asarray(Y, float)
    N = len(Y) - max_horizon
    if N <= 10:
        raise ValueError("series too short for this horizon")
    rng = np.random.default_rng(seed)
    refs = np.arange(N) if N <= n_ref else np.sort(rng.choice(N, n_ref, replace=False))
    tree = cKDTree(Y[:N])
    nbrs = tree.query_ball_point(Y[refs], eps)
    lags = np.arange(max_horizon + 1)
    s = None if scalar_series is None else np.asarray(scalar_series, float)
    acc = np.zeros(max_horizon + 1)
    g, sizes_all = 0, []
    batch_n, batch_k, batch_g = [], [], []

    def flush():
        nonlocal acc
        if not batch_n:
            return
        pn, pk, gr = np.concatenate(batch_n), np.concatenate(batch_k), np.concatenate(batch_g)
        if s is not None:
            D = np.abs(s[pn[:, None] + lags] - s[pk[:, None] + lags])
        else:
            D = np.linalg.norm(Y[pn[:, None] + lags] - Y[pk[:, None] + lags], axis=2)
        starts = np.r_[0, np.nonzero(np.diff(gr))[0] + 1]
        sizes = np.diff(np.r_[starts, len(gr)])
        mean_d = np.add.reduceat(D, starts, axis=0) / sizes[:, None]
        acc += np.sum(np.log(mean_d + 1e-300), axis=0)
        batch_n.clear(); batch_k.clear(); batch_g.clear()

    for r, ks in zip(refs, nbrs):
        ks = np.asarray(ks, int)
        ks = ks[np.abs(ks - r) > theiler]
        if ks.size < min_neighbors:
            continue
        if ks.size > max_neighbors:
            ks = rng.choice(ks, max_neighbors, replace=False)
        batch_n.append(np.full(ks.size, r))
        batch_k.append(ks)
        batch_g.append(np.full(ks.size, g))
        sizes_all.append(ks.size)
        g += 1
        if g % chunk == 0:
            flush()
    flush()
    if g == 0:
        return np.full(max_horizon + 1, np.nan), 0, 0.0
    return acc / g, g, float(np.mean(sizes_all))


def kantz_saturation_level(Y, scalar_series=None, n=2000, group=20, seed=0):
    """ln of the typical distance between unrelated points, in the same statistic as S(Delta).

    This is where S(Delta) saturates once neighbours have fully decorrelated.
    """
    rng = np.random.default_rng(seed)
    if scalar_series is not None:
        s = np.asarray(scalar_series, float)
        a = rng.integers(0, len(s), n)
        b = rng.integers(0, len(s), (n, group))
        d = np.abs(s[a][:, None] - s[b])
    else:
        Y = np.asarray(Y, float)
        a = rng.integers(0, len(Y), n)
        b = rng.integers(0, len(Y), (n, group))
        d = np.linalg.norm(Y[a][:, None, :] - Y[b], axis=2)
    return float(np.mean(np.log(np.mean(d, axis=1) + 1e-300)))


def fit_kantz_slope(S, dt, start=1, s_inf=None, gap=1.0, min_points=5, bend=None):
    """Slope of the linear region of S(Delta) (B18).

    Window: from Delta = ``start`` (skip the initial alignment transient; Kantz's
    curves typically settle after about one embedding window) up to the first Delta
    where S comes within ``gap`` nats of the saturation level ``s_inf``. Least-squares
    line over that window. Optional ``bend`` (e.g. 0.5; off by default because it
    made noisy Lorenz curves less stable in testing) also cuts the window where the
    slope of successive blocks drops below bend x its early value.
    Returns (lambda, (i0, i1), r2) or (nan, None, nan).
    """
    S = np.asarray(S, float)
    if not np.all(np.isfinite(S)):
        return np.nan, None, np.nan
    if s_inf is None:
        n_tail = max(3, len(S) // 10)
        s_inf = np.mean(S[-n_tail:]) + gap
    close = np.nonzero(S >= s_inf - gap)[0]
    i1 = int(close[0]) if close.size else len(S) - 1
    i0 = int(min(start, len(S) - 1))
    if i1 - i0 + 1 < min_points:
        return np.nan, None, np.nan
    t = dt * np.arange(len(S))
    # bend check: stop where the block-wise slope falls below half its early value
    # (slow approach to saturation would otherwise drag the fit down)
    w = max(i0, 5)
    blocks = list(range(i0, i1 - w + 1, max(1, w // 2)))
    if bend and len(blocks) >= 4:
        bs = np.array([np.polyfit(t[b:b + w + 1], S[b:b + w + 1], 1)[0] for b in blocks])
        ref = np.median(bs[: max(2, len(bs) // 3)])
        if ref > 0:
            low = np.nonzero(bs < bend * ref)[0]
            low = low[low >= 2]
            if low.size:
                i1 = max(i0 + min_points - 1, blocks[low[0]] + w // 2)
    tt, ss = t[i0:i1 + 1], S[i0:i1 + 1]
    p = np.polyfit(tt, ss, 1)
    resid = ss - np.polyval(p, tt)
    r2 = 1 - np.sum(resid ** 2) / max(np.sum((ss - ss.mean()) ** 2), 1e-300)
    return float(p[0]), (i0, i1), float(r2)


def kantz_lyapunov(x, m, tau, dt, eps_list=None, theiler=None, max_horizon=None, n_ref=1500,
                   use_scalar=True, gap=1.0, seed=0):
    """Largest Lyapunov exponent from a scalar series by Kantz's method (B18).

    Embeds x (m, tau), computes S(Delta) for several eps, fits each linear region
    (see ``fit_kantz_slope``), and returns the median slope plus every curve so the
    scaling region can be checked by eye.

    Defaults: theiler = max((m-1)*tau, 10) samples; fit starts at Delta = (m-1)*tau
    (min 2); max_horizon = min(60*tau, N/8) samples; eps = 0.5, 1, 2 x the median
    distance to the ~10th non-temporal neighbour.
    """
    x = np.asarray(x, float).ravel()
    Y = embed(x, m, tau)
    scal = Y[:, -1] if use_scalar else None
    if theiler is None:
        theiler = max(int(tau * (m - 1)), 10)
    if max_horizon is None:
        max_horizon = int(min(max(60 * tau, 50), len(Y) // 8))
    if eps_list is None:
        rng = np.random.default_rng(seed)
        q = rng.choice(len(Y), min(300, len(Y)), replace=False)
        tree = cKDTree(Y)
        k = min(len(Y), 2 * theiler + 12)
        d, j = tree.query(Y[q], k=k)
        ok = (np.abs(j - q[:, None]) > theiler) & np.isfinite(d)
        d10 = [row[o][min(9, o.sum() - 1)] for row, o in zip(d, ok) if o.sum() > 0]
        e0 = float(np.median(d10))
        eps_list = e0 * np.array([0.5, 1.0, 2.0])
    s_inf = kantz_saturation_level(Y, scal, seed=seed)
    start = max(int((m - 1) * tau), 2)
    curves, lams, regions, info = [], [], [], []
    for eps in eps_list:
        S, nref, nn = kantz_divergence(Y, eps, theiler, max_horizon, n_ref=n_ref, scalar_series=scal, seed=seed)
        lam, reg, r2 = fit_kantz_slope(S, dt, start=start, s_inf=s_inf, gap=gap)
        curves.append(S)
        lams.append(lam)
        regions.append(reg)
        info.append({"eps": float(eps), "n_refs": nref, "mean_neighbors": nn, "r2": r2})
    lams = np.array(lams)
    good = np.isfinite(lams)
    lam = float(np.median(lams[good])) if good.any() else np.nan
    spread = float(np.ptp(lams[good])) if good.sum() > 1 else np.nan
    return {"lambda1": lam, "lambdas": lams, "spread": spread, "eps": np.asarray(eps_list),
            "curves": curves, "regions": regions, "dt": dt, "theiler": theiler, "s_inf": s_inf,
            "max_horizon": max_horizon, "info": info}


# ---------------------------------------------------------------------------
# B17: Wolf largest Lyapunov exponent
# ---------------------------------------------------------------------------


def wolf_lyapunov(Y, dt, evolve=10, theiler=None, scale_max=None, scale_min=None,
                  max_angle=np.pi / 6, base=np.e):
    """Largest Lyapunov exponent by Wolf et al.'s renormalisation (B17).

    Follow one neighbour pair for ``evolve`` steps, accumulate ln(L1/L0); when the
    separation exceeds ``scale_max`` replace the neighbour with a point close in
    distance and in direction to the old separation vector. Uses natural log by
    default (base=2 gives Wolf's bits/time). Fragile to noise (single neighbour).
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    N = len(Y)
    ext = np.max(np.ptp(Y, axis=0))
    if scale_max is None:
        scale_max = 0.1 * ext
    if scale_min is None:
        scale_min = 1e-4 * ext
    if theiler is None:
        theiler = evolve
    tree = cKDTree(Y[: N - evolve])
    i = 0

    def neighbour(i, direction=None):
        k = min(N - evolve, 2 * theiler + 60)
        d, j = tree.query(Y[i], k=k)
        ok = (np.abs(j - i) > theiler) & (d > scale_min) & np.isfinite(d)
        if direction is not None:
            okd = ok & (d < scale_max)
            if okd.any():
                v = Y[j[okd]] - Y[i]
                cos = (v @ direction) / (np.linalg.norm(v, axis=1) * np.linalg.norm(direction) + 1e-300)
                ang = np.arccos(np.clip(cos, -1, 1))
                ang = np.minimum(ang, np.pi - ang)  # orientation, not sign
                best = np.argmin(ang + 0.0 * d[okd])
                if ang[best] <= max_angle:
                    return int(j[okd][best])
                # widen: accept the smallest-angle point anyway (Wolf's fallback)
                return int(j[okd][best])
        if not ok.any():
            return None
        return int(j[ok][0])

    j = neighbour(i)
    S, T, n_replace = 0.0, 0.0, 0
    while j is not None and i + evolve < N and j + evolve < N:
        L0 = np.linalg.norm(Y[i] - Y[j])
        L1 = np.linalg.norm(Y[i + evolve] - Y[j + evolve])
        if L0 > 0 and L1 > 0:
            S += np.log(L1 / L0)
            T += evolve * dt
        sep = Y[j + evolve] - Y[i + evolve]
        i += evolve
        if i >= N - evolve:
            break
        if L1 > scale_max:
            j = neighbour(i, sep)
            n_replace += 1
        else:
            j = j + evolve
            if j >= N - evolve:
                j = neighbour(i, sep)
    lam = S / T if T > 0 else np.nan
    return {"lambda1": float(lam / np.log(base)), "time": T, "replacements": n_replace}
