"""Discrete-time maps (algorithms B1-B4).

Logistic, Henon and standard maps; orbits; bifurcation diagrams; cobwebs;
the Lyapunov exponent of a 1-D map; and a Feigenbaum delta estimate from
superstable parameter values.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Map definitions
# ---------------------------------------------------------------------------


def logistic(x, r=4.0):
    """Logistic map x -> r x (1 - x). Works on scalars or arrays (r may be an array)."""
    return r * x * (1.0 - x)


def logistic_deriv(x, r=4.0):
    """Derivative of the logistic map, r (1 - 2x)."""
    return r * (1.0 - 2.0 * x)


def henon(state, a=1.4, b=0.3):
    """Henon map (x, y) -> (1 - a x^2 + y, b x). ``state`` is shape (2,) or (n, 2)."""
    s = np.asarray(state, dtype=float)
    x, y = s[..., 0], s[..., 1]
    return np.stack([1.0 - a * x * x + y, b * x], axis=-1)


def henon_inverse(state, a=1.4, b=0.3):
    """Inverse Henon map (x', y') -> (y'/b, x' - 1 + a (y'/b)^2)."""
    s = np.asarray(state, dtype=float)
    xp, yp = s[..., 0], s[..., 1]
    x = yp / b
    return np.stack([x, xp - 1.0 + a * x * x], axis=-1)


def henon_jacobian(state, a=1.4, b=0.3):
    """Jacobian of the Henon map at ``state`` (shape (2,) -> (2,2); (n,2) -> (n,2,2))."""
    s = np.asarray(state, dtype=float)
    x = s[..., 0]
    J = np.zeros(s.shape[:-1] + (2, 2))
    J[..., 0, 0] = -2.0 * a * x
    J[..., 0, 1] = 1.0
    J[..., 1, 0] = b
    return J


def standard_map(state, K=0.971635):
    """Chirikov standard map (kicked rotor), area preserving, on the 2*pi torus.

    p' = p + K sin(theta);  theta' = theta + p'  (both mod 2*pi).
    """
    s = np.asarray(state, dtype=float)
    th, p = s[..., 0], s[..., 1]
    p2 = np.mod(p + K * np.sin(th), 2 * np.pi)
    th2 = np.mod(th + p2, 2 * np.pi)
    return np.stack([th2, p2], axis=-1)


# ---------------------------------------------------------------------------
# B1: orbits and bifurcation diagrams
# ---------------------------------------------------------------------------


def orbit(f, x0, n):
    """Iterate ``f`` n times from x0. Returns an array of n+1 states (x0 included)."""
    x = np.asarray(x0, dtype=float)
    out = np.empty((n + 1,) + x.shape)
    out[0] = x
    for i in range(n):
        x = np.asarray(f(x), dtype=float)
        out[i + 1] = x
    return out


def bifurcation_diagram(f_r=logistic, r_grid=None, x0=0.2, n_transient=1000, n_keep=200):
    """Bifurcation diagram (B1), vectorised over the parameter grid.

    ``f_r(x, r)`` must accept array x and array r. Returns (R, X): flat arrays of
    the parameter and the kept post-transient iterates; scatter them as dots and
    never connect them. Increase ``n_transient`` until periodic branches are crisp.
    """
    if r_grid is None:
        r_grid = np.linspace(2.5, 4.0, 1000)
    r = np.asarray(r_grid, dtype=float)
    x = np.full_like(r, x0)
    for _ in range(n_transient):
        x = f_r(x, r)
    X = np.empty((n_keep, r.size))
    for i in range(n_keep):
        x = f_r(x, r)
        X[i] = x
    R = np.broadcast_to(r, X.shape)
    return R.ravel(), X.ravel()


def plot_bifurcation(R, X, ax=None, **kw):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    ax.plot(R, X, ",", color=kw.pop("color", "k"), alpha=kw.pop("alpha", 0.3), **kw)
    ax.set_xlabel("r")
    ax.set_ylabel("x")
    return ax


# ---------------------------------------------------------------------------
# B2: cobweb
# ---------------------------------------------------------------------------


def cobweb(f, x0, n):
    """Cobweb path (B2): vertical to the curve, horizontal to the diagonal.

    Returns an array of (x, y) vertices starting at (x0, 0).
    """
    path = [(x0, 0.0)]
    x = float(x0)
    for _ in range(n):
        y = float(f(x))
        path += [(x, y), (y, y)]
        x = y
    return np.array(path)


def plot_cobweb(f, x0, n, ax=None, xlim=(0.0, 1.0)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    xs = np.linspace(*xlim, 400)
    ax.plot(xs, [f(v) for v in xs], "C0", label="f(x)")
    ax.plot(xs, xs, "k--", lw=0.8, label="y = x")
    p = cobweb(f, x0, n)
    ax.plot(p[:, 0], p[:, 1], "C3", lw=0.8, label="cobweb")
    ax.set_xlabel("x_n")
    ax.set_ylabel("x_{n+1}")
    ax.legend(loc="upper left")
    return ax


def fixed_point_stability_1d(df, x_star):
    """Stability of a 1-D map fixed point: stable iff |f'(x*)| < 1, oscillating approach iff f'(x*) < 0."""
    d = float(df(x_star))
    return {"derivative": d, "stable": abs(d) < 1.0, "oscillatory": d < 0.0}


# ---------------------------------------------------------------------------
# B4: Lyapunov exponent of a 1-D map
# ---------------------------------------------------------------------------


def lyapunov_1d(f, df, x0=0.3, n=100_000, n_transient=1000):
    """Lyapunov exponent of a 1-D map: mean of ln|f'(x)| along the orbit (B4).

    A zero derivative (superstable point) contributes -inf mathematically; it is
    clipped at ln(1e-300) so one exact hit does not poison the average.
    """
    x = float(x0)
    for _ in range(n_transient):
        x = f(x)
    s = 0.0
    for _ in range(n):
        s += np.log(max(abs(df(x)), 1e-300))
        x = f(x)
    return s / n


def logistic_lyapunov(r, x0=0.3, n=100_000, n_transient=1000):
    """Vectorised Lyapunov exponent of the logistic map for each r (array)."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    x = np.full_like(r, x0)
    for _ in range(n_transient):
        x = r * x * (1 - x)
    s = np.zeros_like(r)
    for _ in range(n):
        s += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-300))
        x = r * x * (1 - x)
        # floating point can collapse r=4 orbits onto 0 or 1; nudge back on
        bad = (x <= 0) | (x >= 1)
        if bad.any():
            x[bad] = np.random.default_rng().uniform(0.01, 0.99, bad.sum())
    return s / n


# ---------------------------------------------------------------------------
# B3: Feigenbaum delta from superstable parameters
# ---------------------------------------------------------------------------


def _superstable_newton(n, r_guess, tol=1e-14, maxit=100):
    """Newton solve of g(r) = f_r^(2^n)(1/2) - 1/2 = 0 (logistic map)."""
    r = r_guess
    p = 2 ** n
    for _ in range(maxit):
        x, dx = 0.5, 0.0
        for _ in range(p):
            dx = x * (1 - x) + r * (1 - 2 * x) * dx
            x = r * x * (1 - x)
        g = x - 0.5
        step = g / dx
        r -= step
        if abs(step) < tol:
            break
    return r


def superstable_parameters(n_max=10):
    """Superstable parameters R_0..R_{n_max} of the logistic map (x=1/2 on the 2^n cycle).

    R_0 = 2 and R_1 = 1 + sqrt(5); later ones by Newton from a geometric
    extrapolation of the previous two.
    """
    R = [2.0, 1.0 + np.sqrt(5.0)]
    delta = 4.7
    for n in range(2, n_max + 1):
        guess = R[-1] + (R[-1] - R[-2]) / delta
        R.append(_superstable_newton(n, guess))
        delta = (R[-2] - R[-3]) / (R[-1] - R[-2])
    return np.array(R)


def feigenbaum_delta(n_max=10):
    """Estimate Feigenbaum's delta (B3) from superstable parameters.

    Returns (delta_estimate, deltas, R) where deltas[k] = (R_k - R_{k-1}) / (R_{k+1} - R_k).
    """
    R = superstable_parameters(n_max)
    d = (R[1:-1] - R[:-2]) / (R[2:] - R[1:-1])
    return float(d[-1]), d, R
