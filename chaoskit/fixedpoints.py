"""Fixed points, linear stability and invariant manifolds (algorithms B5, B9).

Functions here take an autonomous field written as ``F(x)``. For a flow in the
``F(t, x)`` convention pass ``lambda x: lorenz(0, x)``.
"""
from __future__ import annotations

import numpy as np

from .flows import integrate


def jacobian(F, x, h=1e-6):
    """Central finite-difference Jacobian J_ij = dF_i/dx_j at x."""
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(F(x), dtype=float)
    J = np.empty((f0.size, x.size))
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h * max(1.0, abs(x[j]))
        J[:, j] = (np.asarray(F(x + e)) - np.asarray(F(x - e))) / (2 * e[j])
    return J


def find_fixed_point(F, x0, tol=1e-12, maxit=100, kind="flow"):
    """Newton's method for F(x*) = 0 (flow) or F(x*) = x* (map)."""
    x = np.asarray(x0, dtype=float).copy()
    G = (lambda z: np.asarray(F(z)) - z) if kind == "map" else F
    for _ in range(maxit):
        g = np.asarray(G(x), dtype=float)
        J = jacobian(G, x)
        dx = np.linalg.lstsq(J, -g, rcond=None)[0]
        x += dx
        if np.linalg.norm(dx) < tol * (1 + np.linalg.norm(x)):
            break
    return x


def classify(J, kind="flow", tol=1e-9):
    """Classify a fixed point from its Jacobian (B5).

    Flow: all Re(s)<0 stable, all >0 unstable, mixed saddle; complex pairs make
    spirals/foci, purely imaginary a (linear) center. Map: same with |s| vs 1.
    Returns dict(type, eigenvalues, eigenvectors, stable, n_unstable).
    """
    J = np.atleast_2d(np.asarray(J, dtype=float))
    s, V = np.linalg.eig(J)
    complex_pair = np.any(np.abs(s.imag) > tol)
    if kind == "flow":
        growth = s.real
        neutral = np.abs(growth) < tol
    else:
        growth = np.abs(s) - 1.0
        neutral = np.abs(growth) < tol
    n_unst = int(np.sum(growth > tol))
    n_stab = int(np.sum(growth < -tol))
    if np.all(neutral):
        typ = "center" if complex_pair else "degenerate (non-hyperbolic)"
    elif n_unst == 0 and np.any(neutral):
        typ = "non-hyperbolic (linearisation inconclusive)"
    elif n_unst == 0:
        typ = "stable focus/spiral" if complex_pair else "stable node"
    elif n_stab == 0 and not np.any(neutral):
        typ = "unstable focus/spiral" if complex_pair else "unstable node"
    else:
        typ = "saddle-focus" if complex_pair else "saddle"
    return {"type": typ, "eigenvalues": s, "eigenvectors": V,
            "stable": n_unst == 0 and not np.any(neutral), "n_unstable": n_unst}


def classify_2x2(tr, det):
    """By-hand 2x2 rule: s = [tr +- sqrt(tr^2 - 4 det)] / 2."""
    disc = tr * tr - 4 * det
    s = (tr + np.array([1, -1]) * np.sqrt(complex(disc))) / 2
    return s


def lorenz_fixed_points(sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    """Analytic Lorenz fixed points: origin and C+- = (+-sqrt(b(r-1)), +-sqrt(b(r-1)), r-1)."""
    pts = [np.zeros(3)]
    if rho > 1:
        c = np.sqrt(beta * (rho - 1))
        pts += [np.array([c, c, rho - 1]), np.array([-c, -c, rho - 1])]
    return pts


def manifolds(F_t, x_star, T=10.0, h=0.01, delta=1e-6, J=None):
    """Stable/unstable manifolds of a saddle of a flow (B9).

    Unstable branches: integrate forward from x* +- delta v_u. Stable branches:
    integrate F -> -F (backward time) from x* +- delta v_s. Uses every eigen-
    direction with Re(s) > 0 (unstable) or Re(s) < 0 (stable); complex pairs
    contribute their real part as a seed direction.

    Returns dict(unstable=[arrays], stable=[arrays], eigenvalues=...).
    """
    x_star = np.asarray(x_star, dtype=float)
    if J is None:
        J = jacobian(lambda x: F_t(0.0, x), x_star)
    s, V = np.linalg.eig(J)
    out = {"unstable": [], "stable": [], "eigenvalues": s}
    n = int(round(T / h))
    back = lambda t, x: -np.asarray(F_t(-t, x))
    for k in range(len(s)):
        v = np.real(V[:, k])
        if np.linalg.norm(v) == 0:
            continue
        v = v / np.linalg.norm(v)
        for sign in (+1, -1):
            x0 = x_star + sign * delta * v
            if s[k].real > 0:
                out["unstable"].append(integrate(F_t, x0, h, n)[1])
            elif s[k].real < 0:
                out["stable"].append(integrate(back, x0, h, n)[1])
    return out


def map_unstable_manifold(f, x_star, J, delta=1e-6, n_seed=200, n_iter=20):
    """Unstable manifold of a saddle fixed point of a 2-D map: iterate a short
    segment along the unstable eigenvector forward ``n_iter`` times."""
    s, V = np.linalg.eig(J)
    k = int(np.argmax(np.abs(s)))
    v = np.real(V[:, k])
    v /= np.linalg.norm(v)
    lam = abs(s[k])
    seg = np.linspace(delta, delta * lam, n_seed)
    pts = []
    for sign in (+1, -1):
        P = x_star + sign * seg[:, None] * v
        for _ in range(n_iter):
            P = f(P)
            pts.append(P.copy())
    return np.vstack(pts)
