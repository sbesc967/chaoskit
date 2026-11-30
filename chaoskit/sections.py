"""Poincare sections and unstable periodic orbits by close returns (B10, B11)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def poincare_section(X, normal, c=0.0, direction=+1, t=None):
    """Crossings of the plane n.x = c by a sampled trajectory X (shape (N, d)).

    direction=+1 records g going from <0 to >=0, -1 the reverse, 0 both.
    Each crossing is linearly interpolated between the bracketing samples.
    Returns (points, times) where times are interpolated sample times
    (fractional indices if ``t`` is None).
    """
    X = np.asarray(X, dtype=float)
    n = np.asarray(normal, dtype=float)
    g = X @ n - c
    g0, g1 = g[:-1], g[1:]
    up = (g0 < 0) & (g1 >= 0)
    down = (g0 > 0) & (g1 <= 0)
    sel = up if direction > 0 else down if direction < 0 else (up | down)
    k = np.nonzero(sel)[0]
    alpha = g0[k] / (g0[k] - g1[k])
    pts = X[k] + alpha[:, None] * (X[k + 1] - X[k])
    tt = np.arange(len(X), dtype=float) if t is None else np.asarray(t, dtype=float)
    times = tt[k] + alpha * (tt[k + 1] - tt[k])
    return pts, times


def poincare_section_refined(F_t, X, t, normal, c=0.0, direction=+1, iters=40):
    """Like poincare_section but refines each crossing by bisection with RK4."""
    from .flows import rk4_step

    pts, times = poincare_section(X, normal, c, direction, t)
    n = np.asarray(normal, float)
    t = np.asarray(t, float)
    out = []
    for tc in times:
        k = int(np.searchsorted(t, tc) - 1)
        k = max(k, 0)
        x0, t0, h = X[k], t[k], t[k + 1] - t[k]
        lo, hi = 0.0, h
        g0 = x0 @ n - c
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            gm = rk4_step(F_t, t0, x0, mid) @ n - c
            if np.sign(gm) == np.sign(g0) and gm != 0:
                lo = mid
            else:
                hi = mid
        out.append(rk4_step(F_t, t0, x0, 0.5 * (lo + hi)))
    return np.array(out), times


def stroboscopic_section(t, X, period, t0=0.0):
    """Sample a driven system at t = t0 + k*period (linear interpolation)."""
    t = np.asarray(t, float)
    X = np.asarray(X, float)
    ts = np.arange(t0, t[-1], period)
    ts = ts[ts >= t[0]]
    return np.column_stack([np.interp(ts, t, X[:, j]) for j in range(X.shape[1])]), ts


def close_returns(P, q_max=8, eps=None, min_cluster=2):
    """Find unstable periodic orbits by close returns (B11, Gunaratne et al.).

    P: sequence of section points (or map iterates), shape (M, d) or (M,).
    A candidate (i, q) satisfies ||P[i+q] - P[i]|| < eps. Candidates with the
    same q whose points are within eps of each other are clustered and averaged
    into one orbit estimate (q points). Orbits whose minimal period is a divisor
    of q are reported only at the smallest q.

    Returns a list of dicts sorted by q: {period, points (q,d), n_returns, spread}.
    """
    P = np.asarray(P, float)
    if P.ndim == 1:
        P = P[:, None]
    M = len(P)
    if eps is None:
        eps = 0.01 * np.max(np.ptp(P, axis=0))
    found = []
    for q in range(1, q_max + 1):
        d = np.linalg.norm(P[q:] - P[:-q], axis=1)
        idx = np.nonzero(d < eps)[0]
        if idx.size == 0:
            continue
        # cluster the starting points (orbits are sets: also merge cyclic shifts)
        pts = P[idx]
        tree = cKDTree(pts)
        labels = -np.ones(len(idx), int)
        lab = 0
        for i in range(len(idx)):
            if labels[i] >= 0:
                continue
            stack = [i]
            labels[i] = lab
            while stack:
                j = stack.pop()
                for k in tree.query_ball_point(pts[j], eps):
                    if labels[k] < 0:
                        labels[k] = lab
                        stack.append(k)
            lab += 1
        for L in range(lab):
            members = idx[labels == L]
            if len(members) < min_cluster:
                continue
            orb = np.mean([P[m:m + q] for m in members], axis=0)  # (q, d)
            # discard if a shorter period already explains it
            dup = False
            for f in found:
                if q % f["period"] == 0 and np.min(np.linalg.norm(f["points"][:, None, :] - orb[None], axis=2)) < eps:
                    dup = True
                    break
                if f["period"] == q and np.min(np.linalg.norm(f["points"] - orb[0], axis=1)) < eps:
                    dup = True  # cyclic shift of an orbit already found
                    break
            if dup:
                continue
            # reject if minimal period is smaller (orbit points nearly coincide)
            if q > 1 and np.min(np.linalg.norm(orb[1:] - orb[0], axis=1)) < eps:
                continue
            found.append({"period": q, "points": orb, "n_returns": int(len(members)),
                          "spread": float(np.std(P[members], axis=0).max())})
    return sorted(found, key=lambda f: f["period"])


def refine_upo_map(f, orbit_points, tol=1e-12, maxit=50):
    """Refine a period-q orbit of a known map f by Newton on G(p) = f^q(p) - p."""
    from .fixedpoints import find_fixed_point

    q = len(orbit_points)

    def fq(p):
        for _ in range(q):
            p = f(p)
        return p

    p0 = find_fixed_point(fq, orbit_points[0], tol=tol, maxit=maxit, kind="map")
    pts = [p0]
    for _ in range(q - 1):
        pts.append(f(pts[-1]))
    return np.array(pts)
