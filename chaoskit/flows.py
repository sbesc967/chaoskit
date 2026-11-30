"""Continuous-time flows and ODE solvers (algorithms B6-B8).

Right-hand sides use the scipy convention ``F(t, x) -> dx/dt``.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Vector fields
# ---------------------------------------------------------------------------


def lorenz(t, x, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    x = np.asarray(x, dtype=float)
    return np.array([sigma * (x[1] - x[0]),
                     x[0] * (rho - x[2]) - x[1],
                     x[0] * x[1] - beta * x[2]])


def rossler(t, x, a=0.2, b=0.2, c=5.7):
    x = np.asarray(x, dtype=float)
    return np.array([-x[1] - x[2], x[0] + a * x[1], b + x[2] * (x[0] - c)])


def pendulum(t, x, omega0=1.0, damping=0.0, drive_amp=0.0, drive_freq=2.0 / 3.0):
    """Damped, driven pendulum: theta'' = -omega0^2 sin(theta) - damping*theta' + A cos(w t)."""
    th, w = x
    return np.array([w, -omega0 ** 2 * np.sin(th) - damping * w + drive_amp * np.cos(drive_freq * t)])


def sho(t, x, omega=1.0):
    """Simple harmonic oscillator x' = v, v' = -omega^2 x."""
    return np.array([x[1], -omega ** 2 * x[0]])


def sho_energy(X, omega=1.0):
    X = np.atleast_2d(X)
    return 0.5 * X[:, 1] ** 2 + 0.5 * omega ** 2 * X[:, 0] ** 2


# ---------------------------------------------------------------------------
# One-step methods (B6)
# ---------------------------------------------------------------------------


def euler_step(F, t, x, h):
    """Forward Euler: x + h F(x). Adds numerical negative damping on the SHO."""
    return x + h * F(t, x)


def bradley_backward_euler_step(F, t, x, h):
    """Bradley's predictor 'backward Euler': x~ = x + hF(x); x' = x + h F(x~)."""
    xt = x + h * F(t, x)
    return x + h * F(t + h, xt)


def _fd_jacobian(fun, x, eps=1e-7):
    n = x.size
    J = np.empty((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = eps * max(1.0, abs(x[j]))
        J[:, j] = (fun(x + e) - fun(x - e)) / (2 * e[j])
    return J


def implicit_backward_euler_step(F, t, x, h, tol=1e-12, maxit=50):
    """True implicit backward Euler: solve y = x + h F(t+h, y) by Newton."""
    x = np.asarray(x, dtype=float)
    y = x + h * F(t, x)  # explicit predictor as initial guess
    I = np.eye(x.size)
    for _ in range(maxit):
        G = y - x - h * F(t + h, y)
        J = I - h * _fd_jacobian(lambda z: F(t + h, z), y)
        dy = np.linalg.solve(J, -G)
        y = y + dy
        if np.linalg.norm(dy) < tol * (1 + np.linalg.norm(y)):
            break
    return y


def trapezoid_step(F, t, x, h):
    """Trapezoid (Heun) with Bradley's predictor: average the slopes at x and x~."""
    k1 = F(t, x)
    xt = x + h * k1
    return x + 0.5 * h * (k1 + F(t + h, xt))


def rk4_step(F, t, x, h):
    k1 = F(t, x)
    k2 = F(t + h / 2, x + h * k1 / 2)
    k3 = F(t + h / 2, x + h * k2 / 2)
    k4 = F(t + h, x + h * k3)
    return x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


STEPPERS = {
    "euler": euler_step,
    "bradley_backward_euler": bradley_backward_euler_step,
    "backward_euler": implicit_backward_euler_step,
    "trapezoid": trapezoid_step,
    "rk4": rk4_step,
}


def integrate(F, x0, h, n_steps, method="rk4", t0=0.0, dtype=float, substeps=1):
    """Fixed-step integration. Returns (t, X) with n_steps+1 samples spaced h apart.

    ``substeps`` > 1 takes that many internal steps of h/substeps per output
    sample (smaller truncation error, same output sampling).
    """
    step = STEPPERS[method] if isinstance(method, str) else method
    x = np.asarray(x0, dtype=dtype)
    X = np.empty((n_steps + 1, x.size), dtype=dtype)
    X[0] = x
    t = t0
    hs = h / substeps
    for i in range(n_steps):
        for _ in range(substeps):
            x = np.asarray(step(F, t, x, hs), dtype=dtype)
            t += hs
        X[i + 1] = x
    return t0 + h * np.arange(n_steps + 1), X


# ---------------------------------------------------------------------------
# B7: adaptive step doubling
# ---------------------------------------------------------------------------


def adaptive_step_doubling(F, x0, T, h0=0.01, tol=1e-8, method="rk4", h_min=1e-10, h_max=1.0, t0=0.0):
    """Adaptive step size by step doubling (B7).

    Compare one step of h with two of h/2; reject and halve if the difference
    exceeds ``tol``; accept the two-half-step result otherwise and double h when
    the error is below tol/10. Returns (t, X, h_used).
    """
    step = STEPPERS[method] if isinstance(method, str) else method
    x = np.asarray(x0, dtype=float)
    t = t0
    h = h0
    ts, xs, hs = [t], [x.copy()], []
    while t < t0 + T - 1e-15:
        h = min(h, t0 + T - t)
        a = step(F, t, x, h)
        b = step(F, t + h / 2, step(F, t, x, h / 2), h / 2)
        err = np.linalg.norm(a - b)
        if err > tol and h > h_min:
            h = max(h / 2, h_min)
            continue
        x, t = b, t + h
        ts.append(t)
        xs.append(x.copy())
        hs.append(h)
        if err < tol / 10:
            h = min(2 * h, h_max)
        h = max(h, h_min)
    return np.array(ts), np.array(xs), np.array(hs)


# ---------------------------------------------------------------------------
# Symplectic: velocity Verlet
# ---------------------------------------------------------------------------


def velocity_verlet(accel, q0, v0, h, n_steps):
    """Velocity Verlet (symplectic) for q'' = accel(q). Returns (t, Q, V)."""
    q = np.atleast_1d(np.asarray(q0, dtype=float)).copy()
    v = np.atleast_1d(np.asarray(v0, dtype=float)).copy()
    Q = np.empty((n_steps + 1, q.size))
    V = np.empty((n_steps + 1, v.size))
    Q[0], V[0] = q, v
    a = accel(q)
    for i in range(n_steps):
        q = q + h * v + 0.5 * h * h * a
        a_new = accel(q)
        v = v + 0.5 * h * (a + a_new)
        a = a_new
        Q[i + 1], V[i + 1] = q, v
    return h * np.arange(n_steps + 1), Q, V


# ---------------------------------------------------------------------------
# Convenience generators and B8 due-diligence helper
# ---------------------------------------------------------------------------


def lorenz_series(n=10_000, dt=0.01, x0=(1.0, 1.0, 1.0), transient=20.0, substeps=2, **params):
    """Sample the Lorenz attractor every ``dt`` after a ``transient`` (RK4)."""
    F = (lambda t, x: lorenz(t, x, **params)) if params else lorenz
    n_tr = int(round(transient / dt))
    _, X = integrate(F, x0, dt, n_tr + n - 1, substeps=substeps)
    return X[n_tr:]


def rossler_series(n=10_000, dt=0.05, x0=(1.0, 1.0, 0.0), transient=100.0, substeps=2, **params):
    F = (lambda t, x: rossler(t, x, **params)) if params else rossler
    n_tr = int(round(transient / dt))
    _, X = integrate(F, x0, dt, n_tr + n - 1, substeps=substeps)
    return X[n_tr:]


def henon_series(n=10_000, x0=(0.1, 0.1), transient=1000, a=1.4, b=0.3):
    from .maps import henon

    x = np.asarray(x0, dtype=float)
    for _ in range(transient):
        x = henon(x, a, b)
    out = np.empty((n, 2))
    for i in range(n):
        out[i] = x
        x = henon(x, a, b)
    return out


def solver_due_diligence(F, x0, T, h0, invariant, methods=("rk4",), refinements=3, dtypes=(np.float64,)):
    """B8 harness: recompute ``invariant(t, X)`` while halving h, switching solver and dtype.

    Returns a list of dict rows. Agreement across rows raises belief; it never proves correctness.
    """
    rows = []
    for method in methods:
        for dt in dtypes:
            h = h0
            for _ in range(refinements + 1):
                n = int(round(T / h))
                t, X = integrate(F, x0, h, n, method=method, dtype=dt)
                rows.append({"method": method, "dtype": np.dtype(dt).name, "h": h,
                             "invariant": invariant(t, X)})
                h /= 2
    return rows
