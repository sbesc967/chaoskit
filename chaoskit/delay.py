"""Delay differential equations: solver and linear stability (SFI "Visual Approach", Unit 3).

Solver
------
:func:`solve_dde` integrates x'(t) = f(t, x(t), x(t - τ_1), ..., x(t - τ_m)) for any
number of constant delays and any history function φ(t), t ≤ t0, by the method of
steps: classical RK4 on a uniform grid with h ≤ min τ, delayed values read from a
cubic Hermite interpolant of the computed solution (it uses the stored derivatives,
so the scheme stays 4th order). The step is adjusted so that the smallest delay is
an integer number of steps, which keeps the derivative jump propagated from t0 on
grid points.

Equations can be written as strings with delayed terms in the natural notation::

    DDESystem(["N' = r*N*(1 - N(t - tau)/K)"], {"r": 1.2, "tau": 1, "K": 100})

Stability
---------
* :func:`scalar_roots` - exact characteristic roots of x' = a x(t) + b x(t-τ) via the
  Lambert W function, λ_k = a + W_k(b τ e^{-aτ}) / τ (all branches k).
* :func:`characteristic_roots` - rightmost roots of det(λI - A0 - Σ B_k e^{-λτ_k}) = 0 for
  systems with several delays: Chebyshev pseudospectral discretisation of the
  infinitesimal generator (Breda-Maset-Vermiglio), each root polished by Newton.
* :meth:`DDESystem.stability` - equilibrium + linearisation + rightmost roots, with a
  verdict: stable / unstable, monotone or oscillatory approach, oscillation period.

For x' = -r x(t-τ) (the linearised Hutchinson model): decay is monotone iff rτ < 1/e,
fastest (rate e·r) at rτ = 1/e, oscillatory but decaying for 1/e < rτ < π/2, neutral at
rτ = π/2 with period 4τ, growing beyond.
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp
from scipy.special import lambertw

from .symbolic import ODESystem, _ldict, _TRANS, parse_params, split_equation
from sympy.parsing.sympy_parser import parse_expr

__all__ = ["solve_dde", "DDESystem", "scalar_roots", "characteristic_roots", "linear_delay_regime",
           "oscillation_period"]


# ---------------------------------------------------------------- solver
def solve_dde(f, history, delays, t_span, h=0.01, dim=None, align=True):
    """Integrate x'(t) = f(t, x, xd), xd[k] = x(t - delays[k]), from t0 to t1.

    Parameters
    ----------
    f : callable(t, x, xd) -> dx/dt, with x shape (dim,), xd shape (m, dim)
    history : callable φ(t) for t ≤ t0, or a constant / array (constant history)
    delays : sequence of positive constant delays
    t_span : (t0, t1)
    h : requested step; reduced to ≤ min(delays) and (if ``align``) to min(delays)/integer

    Returns (t, X) with X shape (N, dim).
    """
    delays = np.atleast_1d(np.asarray(delays, float))
    if np.any(delays <= 0):
        raise ValueError("delays must be positive (use an ODE solver for zero delay)")
    t0, t1 = map(float, t_span)
    tau_min = float(delays.min())
    h = min(float(h), tau_min)
    if align:
        h = tau_min / np.ceil(tau_min / h - 1e-12)
    phi = history if callable(history) else (lambda t, c=np.atleast_1d(np.asarray(history, float)): c)
    x0 = np.atleast_1d(np.asarray(phi(t0), float))
    dim = dim or x0.size
    n = int(np.ceil((t1 - t0) / h - 1e-9))
    T = t0 + h * np.arange(n + 1)
    X = np.empty((n + 1, dim))
    Fv = np.empty((n + 1, dim))
    X[0] = x0

    def lag(s, i_cur):
        """x(s) for s <= T[i_cur] (history or Hermite interpolation of the solution)."""
        if s <= t0 + 1e-14 * (1 + abs(t0)):
            return np.atleast_1d(np.asarray(phi(s), float))
        u = (s - t0) / h
        k = int(np.floor(u))
        if k >= i_cur:
            return X[i_cur]
        th = u - k
        h00 = (1 + 2 * th) * (1 - th) ** 2
        h10 = th * (1 - th) ** 2
        h01 = th * th * (3 - 2 * th)
        h11 = th * th * (th - 1)
        return h00 * X[k] + h10 * h * Fv[k] + h01 * X[k + 1] + h11 * h * Fv[k + 1]

    def rhs(t, x, i_cur):
        xd = np.array([lag(t - d, i_cur) for d in delays])
        return np.asarray(f(t, x, xd), float)

    Fv[0] = rhs(t0, X[0], 0)
    for i in range(n):
        t, x = T[i], X[i]
        k1 = Fv[i]
        k2 = rhs(t + h / 2, x + h / 2 * k1, i)
        k3 = rhs(t + h / 2, x + h / 2 * k2, i)
        k4 = rhs(t + h, x + h * k3, i)
        X[i + 1] = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        Fv[i + 1] = rhs(T[i + 1], X[i + 1], i + 1)
        if not np.all(np.isfinite(X[i + 1])):
            return T[:i + 2], X[:i + 2]
    return T, X


# ---------------------------------------------------------------- stability
def scalar_roots(a, b, tau, branches=range(-6, 7)):
    """Characteristic roots of x' = a x(t) + b x(t - τ): λ = a + W_k(b τ e^{-aτ}) / τ.

    Returns roots sorted by decreasing real part (each conjugate pair appears once per branch).
    """
    z = b * tau * np.exp(-a * tau)
    if z == 0:   # no delayed feedback: single root a
        return np.array([complex(a)])
    lam = [a + complex(lambertw(z, k)) / tau for k in branches]
    lam = [c for c in lam if np.isfinite(c)]
    lam = np.array(sorted(lam, key=lambda c: (-c.real, -abs(c.imag))))
    return lam


def _cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    Xm = np.tile(x, (N + 1, 1)).T
    dX = Xm - Xm.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(1))
    return D, x


def _bary_weights(x):
    N = len(x) - 1
    w = (-1.0) ** np.arange(N + 1)
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def _lagrange_row(xnodes, s):
    """Values of all Lagrange basis polynomials at s (barycentric)."""
    w = _bary_weights(xnodes)
    d = s - xnodes
    if np.any(np.abs(d) < 1e-14):
        r = np.zeros(len(xnodes))
        r[np.argmin(np.abs(d))] = 1.0
        return r
    q = w / d
    return q / q.sum()


def characteristic_roots(A0, Bs, taus, N=40, n_roots=10, polish=True):
    """Rightmost roots of det(λ I - A0 - Σ_k B_k e^{-λ τ_k}) = 0.

    A0 : (n, n) matrix of the undelayed terms; Bs : list of (n, n) matrices; taus : delays.
    N : Chebyshev degree of the generator discretisation (accuracy grows quickly with N).
    Returns an array of roots sorted by decreasing real part (only Im ≥ 0 representatives
    of conjugate pairs are de-duplicated, both signs kept).
    """
    A0 = np.atleast_2d(np.asarray(A0, float))
    Bs = [np.atleast_2d(np.asarray(B, float)) for B in Bs]
    taus = np.asarray(taus, float)
    n = A0.shape[0]
    tmax = float(taus.max())
    D, x = _cheb(N)                 # nodes x_j = cos(jπ/N) in [-1,1], x_0 = 1 -> θ = 0
    theta = tmax * (x - 1) / 2      # in [-tmax, 0]
    Dt = D * (2 / tmax)
    M = np.zeros((n * (N + 1), n * (N + 1)))
    M[n:, :] = np.kron(Dt[1:, :], np.eye(n))
    row0 = np.kron(np.eye(1, N + 1, 0), A0)
    for B, tk in zip(Bs, taus):
        ell = _lagrange_row(x, 2 * (-tk) / tmax + 1)
        row0 = row0 + np.kron(ell[None, :], B)
    M[:n, :] = row0
    ev = np.linalg.eigvals(M)
    ev = ev[np.argsort(-ev.real)]
    cand = ev[: max(3 * n_roots, 10)]

    def Delta(l):
        return l * np.eye(n) - A0 - sum(B * np.exp(-l * tk) for B, tk in zip(Bs, taus))

    def dDelta(l):
        return np.eye(n) + sum(tk * B * np.exp(-l * tk) for B, tk in zip(Bs, taus))

    roots = []
    for l in cand:
        if polish:
            for _ in range(50):
                try:
                    step = 1.0 / np.trace(np.linalg.solve(Delta(l), dDelta(l)))
                except np.linalg.LinAlgError:
                    break
                l = l - step
                if abs(step) < 1e-13 * (1 + abs(l)):
                    break
            if abs(np.linalg.det(Delta(l))) > 1e-6 * (1 + abs(l)) ** n:
                continue
        if not any(abs(l - r) < 1e-8 * (1 + abs(l)) for r in roots):
            roots.append(complex(l))
    roots = np.array(sorted(roots, key=lambda c: (-c.real, -c.imag)))
    return roots[:n_roots]


def linear_delay_regime(r, tau):
    """Regime of m' = -r m(t - τ) (r > 0): returns dict(regime, rightmost_root, decay_rate, period)."""
    lam = scalar_roots(0.0, -r, tau)[0]
    rt = r * tau
    if rt < 1 / np.e:
        regime = "monotone decay"
    elif np.isclose(rt, 1 / np.e, rtol=1e-9):
        regime = "critical (fastest monotone decay, rate e·r)"
    elif rt < np.pi / 2 and not np.isclose(rt, np.pi / 2, rtol=1e-9):
        regime = "damped oscillation"
    elif np.isclose(rt, np.pi / 2, rtol=1e-9):
        regime = "neutral oscillation (period 4τ)"
    else:
        regime = "growing oscillation (unstable)"
    per = 2 * np.pi / abs(lam.imag) if abs(lam.imag) > 1e-9 else None
    return {"regime": regime, "rightmost_root": lam, "decay_rate": -lam.real, "period": per}


def oscillation_period(t, x, level=None, skip=0.5):
    """Mean period from upward crossings of ``level`` (default: mean of the tail) in the last
    (1 - skip) fraction of a series."""
    t, x = np.asarray(t), np.asarray(x)
    i0 = int(len(t) * skip)
    t, x = t[i0:], x[i0:]
    level = np.mean(x) if level is None else level
    s = x - level
    k = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(k) < 2:
        return None
    tc = t[k] - s[k] * (t[k + 1] - t[k]) / (s[k + 1] - s[k])
    return float(np.mean(np.diff(tc)))


# ---------------------------------------------------------------- string front end
_DELAYED = re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*t\s*-\s*([^()]+?)\s*\)")


class DDESystem:
    """Delay system from strings, e.g. ``["x' = -r*x(t - tau)"]`` or
    ``["S' = -b*S*I", "I' = b*S(t-T)*I(t-T) - g*I"]``.

    Each term ``v(t - expr)`` with v a state variable becomes a delayed argument; ``expr``
    is evaluated with the parameters (it must be a positive constant).
    """

    def __init__(self, equations, params=None):
        if isinstance(equations, str):
            equations = [e for e in re.split(r"[;\n]", equations) if e.strip()]
        pairs = [split_equation(e) for e in equations]
        if any(p[0] is None for p in pairs):
            raise ValueError("write each equation as \"x' = ...\"")
        self.var_names = [p[0] for p in pairs]
        self.params = parse_params(params)
        delay_exprs, placeholders = [], {}
        rhs = []
        for _, r in pairs:
            def sub(m):
                v, dexpr = m.group(1), m.group(2).strip()
                if v not in self.var_names:
                    return m.group(0)
                if dexpr not in delay_exprs:
                    delay_exprs.append(dexpr)
                k = delay_exprs.index(dexpr)
                name = f"__lag{k}_{v}"
                placeholders[name] = (k, self.var_names.index(v))
                return name
            rhs.append(_DELAYED.sub(sub, r))
        ld = _ldict(self.var_names + list(self.params) + list(placeholders) + ["t"])
        self.delays = []
        for d in delay_exprs:
            val = parse_expr(d, ld, transformations=_TRANS).subs({ld[k]: v for k, v in self.params.items()})
            self.delays.append(float(val))
        if any(d <= 0 for d in self.delays):
            raise ValueError(f"delays must be positive: {self.delays}")
        self.vars = [ld[v] for v in self.var_names]
        self.lag_syms = {name: ld[name] for name in placeholders}
        self.lag_index = placeholders
        subs = {ld[k]: v for k, v in self.params.items()}
        self.exprs = [parse_expr(r, ld, transformations=_TRANS).subs(subs) for r in rhs]
        known = set(self.vars) | set(self.lag_syms.values()) | {ld["t"]}
        unknown = set().union(*[e.free_symbols for e in self.exprs]) - known
        if unknown:
            raise ValueError(f"unknown symbols {sorted(map(str, unknown))}: give them as parameters")
        self.t = ld["t"]
        self.dim, self.m = len(self.vars), len(self.delays)
        # lag matrix symbols L[k][i] (delay k, variable i); unused ones are dummies
        self.L = [[self.lag_syms.get(f"__lag{k}_{v}", sp.Symbol(f"__unused{k}_{v}")) for v in self.var_names]
                  for k in range(self.m)]
        flatL = [s for row in self.L for s in row]
        self._f = sp.lambdify([self.t] + self.vars + flatL, self.exprs, "numpy")
        self.A0_sym = sp.Matrix(self.exprs).jacobian(self.vars)
        self.B_sym = [sp.Matrix(self.exprs).jacobian(row) for row in self.L]

    def f(self, t, x, xd):
        return np.array(self._f(t, *x, *np.asarray(xd).ravel()), dtype=float)

    def solve(self, history, t_end, h=0.01, t0=0.0):
        return solve_dde(self.f, history, self.delays, (t0, t_end), h=h, dim=self.dim)

    def _at(self, xs):
        sub = {v: x for v, x in zip(self.vars, xs)}
        for row in self.L:
            sub.update({s: x for s, x in zip(row, xs)})
        return sub

    def equilibria(self, box=None, **kw):
        """Constant solutions: set every delayed value equal to the current one."""
        from .phaseplane import fixed_points
        eqs = [f"{n}' = {sp.sstr(e.subs({s: v for row in self.L for s, v in zip(row, self.vars)}))}"
               for n, e in zip(self.var_names, self.exprs)]
        return [d["x"] for d in fixed_points(ODESystem(eqs), box=box, classify=False, **kw)]

    def linearize(self, x_star):
        sub = self._at(np.asarray(x_star, float))
        A0 = np.array(self.A0_sym.subs(sub).evalf(), dtype=float)
        Bs = [np.array(B.subs(sub).evalf(), dtype=float) for B in self.B_sym]
        return A0, Bs

    def stability(self, x_star, N=40, n_roots=6):
        """Linear stability of the equilibrium x_star. Returns dict(roots, stable, oscillatory,
        period (of the rightmost complex pair), verdict)."""
        A0, Bs = self.linearize(x_star)
        if self.dim == 1 and self.m == 1:
            roots = scalar_roots(A0[0, 0], Bs[0][0, 0], self.delays[0])[:n_roots]
        else:
            roots = characteristic_roots(A0, Bs, self.delays, N=N, n_roots=n_roots)
        lead = roots[0]
        stable = lead.real < -1e-10
        osc = abs(lead.imag) > 1e-9
        per = 2 * np.pi / abs(lead.imag) if osc else None
        if abs(lead.real) <= 1e-10:
            verdict = "marginal (rightmost root on the imaginary axis)" + (f", period {per:.6g}" if osc else "")
        elif stable:
            verdict = ("stable, oscillatory approach" if osc else "stable, monotone approach") + f" (rate {-lead.real:.6g})"
        else:
            verdict = ("unstable, growing oscillation" if osc else "unstable, monotone growth") + f" (rate {lead.real:.6g})"
        return {"roots": roots, "stable": bool(stable), "oscillatory": bool(osc), "period": per,
                "verdict": verdict, "A0": A0, "B": Bs}
