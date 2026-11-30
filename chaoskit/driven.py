"""Periodically forced systems, Poincaré / stroboscopic maps and return maps
(SFI "Visual Approach", Units 2 and 4).

* :func:`stroboscopic` - sample x(t) once per drive period (the Poincaré map of a
  forced system) for any system x' = F(t, x).
* :func:`bifurcation_sweep` - the same for hundreds of drive amplitudes AT ONCE: one
  vectorised RK4 integration over the whole parameter grid, period of each attractor,
  bifurcation-diagram PNG + CSV. (400 amplitudes x 600 drive periods of the driven
  pendulum take a few seconds.)
* :func:`detect_period` - smallest p with x_{n+p} = x_n on the tail of a section
  sequence (angle variables compared mod 2π); ``None`` means aperiodic up to ``pmax``.
* :func:`peak_return_map` - successive maxima z_n -> z_{n+1} of one variable of a flow
  (Lorenz's map), with its fixed point and slope.
* :func:`limit_cycle_period` - period of a self-sustained oscillation from upward
  crossings (e.g. van der Pol relaxation oscillations, T ≈ (3 - 2 ln 2) μ).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .symbolic import ODESystem, parse_params

__all__ = ["detect_period", "stroboscopic", "bifurcation_sweep", "pendulum_system", "peak_return_map",
           "return_map_fixed_point", "limit_cycle_period", "plot_sweep", "van_der_pol_period_asymptotic"]

PENDULUM_EQS = ["phi' = p", "p' = -2*beta*p - w0**2*sin(phi) + g*w0**2*cos(w*t)"]
PENDULUM_TAYLOR = {"w": "2*pi", "w0": "3*pi", "beta": "3*pi/4"}   # J. R. Taylor ch. 12, drive period 1


def pendulum_system(gamma=None, **over):
    """Driven damped pendulum φ'' + 2βφ' + ω0² sin φ = γ ω0² cos ωt (Taylor's parameters).
    With ``gamma=None`` the drive strength ``g`` is left free for sweeps."""
    p = dict(PENDULUM_TAYLOR)
    p.update(over)
    if gamma is not None:
        p["g"] = gamma
        return ODESystem(PENDULUM_EQS, p)
    return ODESystem(PENDULUM_EQS, p, keep_symbolic=("g",))


def _wrap(d, angle_dims):
    d = np.array(d, float)
    for j in angle_dims or ():
        d[..., j] = np.mod(d[..., j] + np.pi, 2 * np.pi) - np.pi
    return d


def detect_period(P, pmax=32, tol=None, n_check=None, angle_dims=None):
    """Period of a sequence of section points P (M, d) or (M,).

    Compares the last ``n_check`` points with the points p steps earlier for p = 1..pmax;
    returns {"period": smallest matching p or None, "residual": max mismatch at that p}.
    ``tol`` defaults to 1e-5 x (spread of the tail + 1e-3).
    """
    P = np.asarray(P, float)
    if P.ndim == 1:
        P = P[:, None]
    M = len(P)
    n_check = n_check or max(8, min(M - pmax - 1, 2 * pmax))
    if M < n_check + 2:
        raise ValueError("sequence too short for the requested pmax")
    tail = P[-n_check:]
    spread = float(np.max(np.ptp(_wrap(tail, angle_dims), axis=0))) if angle_dims else float(np.max(np.ptp(tail, axis=0)))
    tol = tol if tol is not None else 1e-5 * (spread + 1e-3)
    for p in range(1, min(pmax, M - n_check) + 1):
        d = _wrap(P[-n_check:] - P[-n_check - p:-p], angle_dims)
        r = float(np.max(np.abs(d)))
        if r < tol:
            return {"period": p, "residual": r, "tol": tol}
    return {"period": None, "residual": None, "tol": tol}


def _rk4_vec(f, t, X, h, n):
    for _ in range(n):
        k1 = f(t, X)
        k2 = f(t + h / 2, X + h / 2 * k1)
        k3 = f(t + h / 2, X + h / 2 * k2)
        k4 = f(t + h, X + h * k3)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return t, X


def stroboscopic(spec, x0, period, n_transient=300, n_keep=100, params=None, steps_per_period=200,
                 method="rk4", t0=0.0, rtol=1e-10):
    """Stroboscopic (once-per-drive-period) samples of x' = F(t, x).

    spec: equation strings / ODESystem / callable F(t, x). Returns array (n_keep, dim)
    sampled at t = t0 + k·period after ``n_transient`` periods. ``method='rk4'`` uses fixed
    steps (fast, reproducible); ``'dop853'`` uses scipy's adaptive solver.
    """
    if callable(spec) and not isinstance(spec, ODESystem):
        f = lambda t, x: np.asarray(spec(t, x), float)
    else:
        sys = spec if isinstance(spec, ODESystem) else ODESystem(spec, params)
        f = sys.F_t
    x = np.asarray(x0, float)
    out = []
    if method == "rk4":
        h = period / steps_per_period
        t = t0
        for k in range(n_transient + n_keep):
            t, x = _rk4_vec(f, t, x, h, steps_per_period)
            t = t0 + (k + 1) * period
            if k >= n_transient:
                out.append(x.copy())
        return np.array(out)
    T = np.arange(n_transient + 1, n_transient + n_keep + 1) * period + t0
    s = solve_ivp(f, [t0, T[-1]], x, t_eval=T, method="DOP853", rtol=rtol, atol=rtol)
    return s.y.T


def bifurcation_sweep(spec, param, values, x0, period, params=None, n_transient=400, n_keep=64,
                      steps_per_period=200, angle_dims=None, pmax=16, var=0):
    """Stroboscopic bifurcation diagram over many parameter values in one vectorised integration.

    spec : equation strings with the swept parameter ``param`` free (e.g. the driven pendulum's
        ``g``), or an ODESystem built with keep_symbolic=(param,).
    angle_dims : indices of angle variables (compared and plotted mod 2π).
    Returns dict(values, points (n_values, n_keep, dim), periods, period_text).
    """
    if isinstance(spec, ODESystem) and param in spec.keep_symbolic:
        sys = spec
    else:
        pr = parse_params(params)
        if isinstance(spec, ODESystem):
            eqs = [f"{n}' = {e}" for n, e in zip(spec.var_names, spec.raw)]
            pr = {**spec.params, **pr}
        else:
            eqs = spec
        pr.pop(param, None)
        sys = ODESystem(eqs, pr, keep_symbolic=(param,))
    values = np.asarray(values, float)
    M = len(values)
    X = np.tile(np.asarray(x0, float)[:, None], (1, M))
    f = lambda t, Z: sys.F_t(t, Z, (values,))
    h = period / steps_per_period
    pts = np.empty((n_keep, sys.dim, M))
    t = 0.0
    for k in range(n_transient + n_keep):
        t, X = _rk4_vec(f, t, X, h, steps_per_period)
        t = (k + 1) * period
        if k >= n_transient:
            pts[k - n_transient] = X
    pts = np.transpose(pts, (2, 0, 1))  # (M, n_keep, dim)
    periods = [detect_period(pts[i], pmax=pmax, angle_dims=angle_dims)["period"] for i in range(M)]
    return {"values": values, "points": pts, "periods": periods, "param": param, "var_names": sys.var_names,
            "angle_dims": angle_dims, "var": var}


def plot_sweep(res, path=None, var=None, ax=None, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    var = res["var"] if var is None else var
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 5))
    P = res["points"][:, :, var]
    if res.get("angle_dims") and var in res["angle_dims"]:
        P = np.mod(P + np.pi, 2 * np.pi) - np.pi
    V = np.repeat(res["values"][:, None], P.shape[1], axis=1)
    ax.plot(V.ravel(), P.ravel(), ",", color="k", alpha=0.6)
    ax.set_xlabel(res["param"])
    ax.set_ylabel(f"{res['var_names'][var]} (stroboscopic)")
    ax.set_title(title or "stroboscopic bifurcation diagram")
    if own and path:
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return ax


def peak_return_map(spec, x0, var, T=2000.0, transient=50.0, params=None, rtol=1e-10, min_value=None):
    """Successive maxima of variable ``var`` (index or name) of an autonomous flow.

    Returns dict(z (maxima, in order), zn, zn1, fixed_point, slope_at_fixed_point, range).
    """
    sys = spec if isinstance(spec, ODESystem) else ODESystem(spec, params)
    j = sys.var_names.index(var) if isinstance(var, str) else int(var)
    f = lambda t, x: sys.F(x)
    ev = lambda t, x: f(t, x)[j]
    ev.direction = -1
    s0 = solve_ivp(f, [0, transient], np.asarray(x0, float), rtol=rtol, atol=rtol, method="DOP853")
    sol = solve_ivp(f, [0, T], s0.y[:, -1], events=ev, rtol=rtol, atol=rtol, method="DOP853")
    z = sol.y_events[0][:, j]
    if min_value is not None:
        z = z[z > min_value]
    zn, zn1 = z[:-1], z[1:]
    fp = return_map_fixed_point(zn, zn1)
    return {"z": z, "zn": zn, "zn1": zn1, "range": (float(z.min()), float(z.max())), **fp}


def return_map_fixed_point(zn, zn1, window=None):
    """Fixed point of a sampled 1-D return map: where z_{n+1} - z_n changes sign, refined by a
    local linear fit; returns the fixed point(s) and the local slope."""
    o = np.argsort(zn)
    a, b = zn[o], zn1[o]
    d = b - a
    idx = np.nonzero(np.diff(np.sign(d)) != 0)[0]
    out = []
    span = np.ptp(a)
    w = window or 0.03 * span
    for i in idx:
        c = 0.5 * (a[i] + a[i + 1])
        sel = np.abs(a - c) < w
        if sel.sum() < 3:
            continue
        k, m = np.polyfit(a[sel], b[sel], 1)
        if k == 1:
            continue
        out.append((m / (1 - k), k))
    if not out:
        return {"fixed_point": None, "slope_at_fixed_point": None, "fixed_points": []}
    # keep distinct fixed points
    fps = []
    for x, k in out:
        if not any(abs(x - y) < w for y, _ in fps):
            fps.append((x, k))
    return {"fixed_point": float(fps[0][0]), "slope_at_fixed_point": float(fps[0][1]),
            "fixed_points": [(float(x), float(k)) for x, k in fps]}


def limit_cycle_period(spec, x0, var=0, level=0.0, T_transient=None, n_cycles=10, params=None,
                       method="LSODA", rtol=1e-9, T_guess=10.0):
    """Period of an attracting oscillation from upward crossings of x_var = level.

    Stiff-safe (LSODA by default). Returns dict(period, std, n).
    """
    sys = spec if isinstance(spec, ODESystem) else ODESystem(spec, params)
    j = sys.var_names.index(var) if isinstance(var, str) else int(var)
    f = lambda t, x: sys.F_t(t, x)
    T_transient = T_transient or 5 * T_guess
    s0 = solve_ivp(f, [0, T_transient], np.asarray(x0, float), method=method, rtol=rtol, atol=rtol * 1e-3)
    ev = lambda t, x: x[j] - level
    ev.direction = 1
    s = solve_ivp(f, [0, (n_cycles + 2) * T_guess * 1.5], s0.y[:, -1], events=ev, method=method,
                  rtol=rtol, atol=rtol * 1e-3)
    tc = s.t_events[0]
    if len(tc) < 3:
        return {"period": None, "std": None, "n": len(tc)}
    d = np.diff(tc)
    return {"period": float(d.mean()), "std": float(d.std()), "n": int(len(d))}


def van_der_pol_period_asymptotic(mu):
    """Relaxation-oscillation period for μ >> 1: (3 - 2 ln 2) μ + 3 α μ^(-1/3), α = 2.338107...
    (first zero of Ai(-x)); the second term is the standard correction (Dorodnicyn)."""
    return (3 - 2 * np.log(2)) * mu + 3 * 2.338107410 * mu ** (-1.0 / 3.0)
