"""Phase-plane / phase-space analysis of user-supplied ODEs (SFI "Visual Approach", Units 1-2).

Give a system as equation strings (any dimension) with parameters, or as a callable,
and get:

* every fixed point in a box: exact ``sympy.solve`` first, then a numerical
  multistart (``scipy.optimize.root``) that also catches transcendental roots;
* Jacobian, eigenvalues, eigenvectors and a classification that includes the
  non-hyperbolic cases the course glosses over (half-stable / nonlinearly stable
  1-D points, centres flagged as linear-only, degenerate nodes and stars, Δ = 0);
* trace-determinant location for 2-D points;
* nullclines (symbolic where sympy can solve them, numeric contour paths always);
* conserved quantities, searched as linear combinations of ln x_i, ln(Σx_i) and
  monomials (the course's "divide by the variable / take logs" trick, made
  systematic: d H / dt ≡ 0 becomes a linear null-space problem);
* finite-time blow-up time for 1-D flows (t* = ∫ dx / f(x) to ±∞);
* a phase-portrait PNG (streamlines, nullclines, filled/open fixed points).

Example
-------
>>> from chaoskit import phaseplane as pp
>>> sys = pp.ODESystem(["r' = 3*r - 2*r*f", "f' = -f + 2*r*f"])
>>> pp.conserved_quantities(sys)[0]           # log(r) + 3*log(f) - 2*r - 2*f (up to scale)
"""
from __future__ import annotations

import itertools
import signal
import threading

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root

from .symbolic import ODESystem, as_system, parse_params  # noqa: F401  (re-exported)

__all__ = ["ODESystem", "fixed_points", "classify_fixed_point", "trace_det_region", "nullclines",
           "conserved_quantities", "check_conserved", "blowup_time", "trajectory", "analyze_system",
           "plot_phase_portrait", "report"]


# ---------------------------------------------------------------- helpers
class _Timeout(Exception):
    pass


def _with_timeout(fn, seconds):
    """Run fn() with a SIGALRM timeout (main thread only; elsewhere no timeout)."""
    if seconds is None or threading.current_thread() is not threading.main_thread():
        return fn()

    def handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _dedupe(points, tol):
    out = []
    for p in points:
        if not any(np.linalg.norm(p - q) <= tol * (1 + np.linalg.norm(q)) for q in out):
            out.append(p)
    return out


def _box(sys, box):
    if box is None:
        return np.array([[-10.0, 10.0]] * sys.dim)
    if isinstance(box, dict):
        return np.array([box.get(n, (-10, 10)) for n in sys.var_names], float)
    b = np.asarray(box, float)
    if b.ndim == 1:
        b = np.tile(b, (sys.dim, 1))
    return b


# ---------------------------------------------------------------- fixed points
def _sympy_fixed_points(sys, timeout):
    def go():
        sols = sp.solve(sys.exprs, sys.vars, dict=True)
        return sols

    try:
        sols = _with_timeout(go, timeout)
    except (_Timeout, NotImplementedError, ValueError, TypeError):
        return [], []
    pts, families = [], []
    for s in sols:
        if len(s) < sys.dim or any(set(v.free_symbols) & set(sys.vars) for v in s.values()):
            families.append({str(k): str(v) for k, v in s.items()})   # curve/surface of fixed points
            continue
        try:
            vals = [complex(sp.N(s[v], 30)) for v in sys.vars]
        except (TypeError, ValueError):
            continue
        if all(abs(c.imag) < 1e-12 * (1 + abs(c.real)) for c in vals):
            pts.append(np.array([c.real for c in vals]))
    return pts, families


def fixed_points(sys, box=None, n_starts=300, seed=0, use_sympy=True, sympy_timeout=10.0, tol=1e-7,
                 params=None, classify=True):
    """All fixed points of ``sys`` inside ``box`` (list of (lo, hi) per variable, or a dict).

    Returns a list of dicts sorted by coordinates: ``x``, ``source`` ("sympy"/"numeric"),
    and, if ``classify``, everything :func:`classify_fixed_point` gives. Non-isolated
    solution families found by sympy are attached to the first entry under ``families``
    and also returned via ``fixed_points.last_families``.
    """
    sys = as_system(sys, params)
    B = _box(sys, box)
    found, families = [], []
    if use_sympy and sys.symbolic and sys.autonomous:
        sp_pts, families = _sympy_fixed_points(sys, sympy_timeout)
        found += [(p, "sympy") for p in sp_pts]
    rng = np.random.default_rng(seed)
    starts = B[:, 0] + rng.random((n_starts, sys.dim)) * (B[:, 1] - B[:, 0])
    if sys.dim == 1:
        starts = np.concatenate([starts, np.linspace(B[0, 0], B[0, 1], 201)[:, None]])
    for s in starts:
        try:
            r = root(lambda z: sys.F(z), s, jac=lambda z: sys.J(z), method="hybr", tol=1e-13)
        except (FloatingPointError, ValueError, ZeroDivisionError, OverflowError):
            continue
        if r.success or np.linalg.norm(sys.F(r.x)) < 1e-10:
            x = r.x
            if np.all(np.isfinite(x)) and np.linalg.norm(sys.F(x)) < 1e-9 * (1 + np.linalg.norm(x)):
                found.append((x, "numeric"))
    # dedupe, preferring sympy values; keep those in the box (sympy ones always kept)
    pts = []
    for x, src in found:
        inside = np.all((x >= B[:, 0] - 1e-9) & (x <= B[:, 1] + 1e-9))
        if src == "numeric" and not inside:
            continue
        if not any(np.linalg.norm(x - q["x"]) <= tol * (1 + np.linalg.norm(q["x"])) for q in pts):
            pts.append({"x": np.array(x, float), "source": src})
    pts.sort(key=lambda d: tuple(np.round(d["x"], 9)))
    if classify:
        for d in pts:
            d.update(classify_fixed_point(sys, d["x"]))
    fixed_points.last_families = families
    if families and pts:
        pts[0]["families"] = families
    return pts


fixed_points.last_families = []


def trace_det_region(tr, det, tol=1e-9):
    """Name the region of the trace-determinant plane (2-D linear classification)."""
    scale = max(1.0, abs(tr), abs(det))
    t0 = abs(tr) < tol * scale
    if det < -tol * scale:
        return "saddle (Δ<0)"
    if abs(det) <= tol * scale:
        return "Δ=0 line: one zero eigenvalue (non-isolated or non-hyperbolic)"
    disc = tr * tr - 4 * det
    if t0:
        return "τ=0, Δ>0: centre (linear)"
    side = "stable" if tr < 0 else "unstable"
    if abs(disc) <= tol * scale ** 2:
        return f"parabola τ²=4Δ: {side} degenerate node / star"
    if disc < 0:
        return f"inside parabola τ²<4Δ, τ{'<' if tr < 0 else '>'}0: {side} spiral"
    return f"outside parabola τ²>4Δ, τ{'<' if tr < 0 else '>'}0: {side} node"


def _higher_derivative_1d(sys, x, k):
    if sys.symbolic:
        d = sp.diff(sys.exprs[0], sys.vars[0], k)
        return float(d.subs(sys.vars[0], x).evalf())
    h = 1e-2
    from math import comb
    return sum((-1) ** j * comb(k, j) * float(sys.F([x + (k / 2 - j) * h])[0]) for j in range(k + 1)) / h ** k


def classify_fixed_point(sys, x, tol=1e-9):
    """Jacobian, eigen-data and a human-readable type for one fixed point."""
    x = np.asarray(x, float)
    J = sys.J(x)
    ev, V = np.linalg.eig(J)
    scale = max(1.0, float(np.max(np.abs(J))) if J.size else 1.0)
    eps = tol * scale
    out = {"J": J, "eigenvalues": ev, "eigenvectors": V}
    if sys.dim == 1:
        lam = float(J[0, 0])
        if lam < -eps:
            typ, stable = "stable (linear)", True
        elif lam > eps:
            typ, stable = "unstable (linear)", False
        else:
            typ, stable = "degenerate (f'=0, f^(k)=0 for k<=6: non-isolated?)", False
            for k in range(2, 7):
                dk = _higher_derivative_1d(sys, x[0], k)
                if abs(dk) > 1e-7:
                    if k % 2 == 0:
                        side = "left" if dk > 0 else "right"
                        typ = f"half-stable (f'=0, f^({k}){'>' if dk > 0 else '<'}0: attracts from the {side})"
                        stable = False
                    else:
                        typ = (f"nonlinearly stable (f'=0, f^({k})<0: algebraic approach)" if dk < 0
                               else f"nonlinearly unstable (f'=0, f^({k})>0)")
                        stable = dk < 0
                    break
        out.update(type=typ, stable=stable, n_unstable=int(lam > eps))
        return out
    re_, im = ev.real, ev.imag
    n_u, n_s = int(np.sum(re_ > eps)), int(np.sum(re_ < -eps))
    n_0 = sys.dim - n_u - n_s
    cplx = bool(np.any(np.abs(im) > eps))
    if sys.dim == 2:
        tr, det = float(np.trace(J)), float(np.linalg.det(J))
        out.update(trace=tr, det=det, td_region=trace_det_region(tr, det, tol))
        disc = tr * tr - 4 * det
        if det < -eps:
            typ = "saddle"
        elif abs(det) <= eps:
            typ = "non-isolated / non-hyperbolic (Δ=0, one zero eigenvalue)"
        elif abs(tr) <= eps:
            typ = "center (linear centre: nonlinear terms may turn it into a weak spiral)"
        elif abs(disc) <= eps * scale:
            side = "stable" if tr < 0 else "unstable"
            star = np.allclose(J, J[0, 0] * np.eye(2), atol=eps)
            typ = f"{side} {'star' if star else 'degenerate node'}"
        elif disc < 0:
            typ = f"{'stable' if tr < 0 else 'unstable'} spiral"
            out["rotation"] = "counter-clockwise" if J[1, 0] > 0 else "clockwise"
        else:
            typ = f"{'stable' if tr < 0 else 'unstable'} node"
    else:
        if n_0:
            typ = f"non-hyperbolic ({n_0} eigenvalue(s) with Re=0)"
        elif n_u == 0:
            typ = "stable focus" if cplx else "stable node"
        elif n_s == 0:
            typ = "unstable focus" if cplx else "unstable node"
        else:
            typ = f"saddle{'-focus' if cplx else ''} (index {n_u})"
    out.update(type=typ, stable=(n_u == 0 and n_0 == 0), n_unstable=n_u)
    return out


# ---------------------------------------------------------------- nullclines
def nullclines(sys, box=None, n=300):
    """Nullclines of a 2-D system: symbolic solutions (where sympy manages) and contour paths.

    Returns {var: {"symbolic": ["y = ...", ...], "paths": [array (k,2), ...]}} where var's
    nullcline is F_var = 0.
    """
    sys = as_system(sys)
    if sys.dim != 2:
        raise ValueError("nullclines() is for 2-D systems")
    B = _box(sys, box)
    gx = np.linspace(B[0, 0], B[0, 1], n)
    gy = np.linspace(B[1, 0], B[1, 1], n)
    Xg, Yg = np.meshgrid(gx, gy)
    vals = sys.F([Xg, Yg])
    import contourpy

    out = {}
    for i, name in enumerate(sys.var_names):
        sym = []
        if sys.symbolic:
            for v in sys.vars[::-1]:
                try:
                    sols = _with_timeout(lambda: sp.solve(sys.exprs[i], v), 5)
                    sym += [f"{v} = {s}" for s in sols]
                except (_Timeout, NotImplementedError):
                    pass
                if sym:
                    break
        gen = contourpy.contour_generator(gx, gy, vals[i])
        out[name] = {"symbolic": sym, "paths": list(gen.lines(0.0))}
    return out


# ---------------------------------------------------------------- conserved quantities
def _monomials(vars_, degree):
    out = []
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(vars_, d):
            out.append(sp.Mul(*combo))
    return out


def conserved_quantities(sys, degree=2, log_terms=True, log_sum=True, extra=(), params=None, simplify=True):
    """Conserved quantities H with dH/dt ≡ 0, as combinations of a candidate basis.

    Basis: ln(x_i) (the divide-by-variable trick), ln(Σ x_i), monomials up to ``degree``,
    plus any ``extra`` expressions (strings in the system's variables). dH/dt = Σ c_k ∇φ_k·F
    is put over a common denominator; requiring every polynomial coefficient to vanish is a
    linear system whose null space is the set of conserved quantities. Exact rational
    arithmetic, so parameters should be given as exact numbers (floats are rationalised).

    Returns a list of sympy expressions (empty if none in this basis). Log terms are valid
    where their arguments are positive (populations).
    """
    sys = as_system(sys, params)
    if not (sys.symbolic and sys.autonomous):
        raise ValueError("conserved_quantities needs a symbolic autonomous system")
    V = sys.vars
    basis = []
    if log_terms:
        basis += [sp.log(v) for v in V]
    if log_sum and len(V) >= 2:
        basis.append(sp.log(sp.Add(*V)))
    basis += _monomials(V, degree)
    ld = {v.name: v for v in V}
    ld.update({"ln": sp.log})
    from sympy.parsing.sympy_parser import parse_expr
    basis += [parse_expr(e, ld) if isinstance(e, str) else sp.sympify(e) for e in extra]
    F = sys.exprs
    nums, dens = [], []
    for phi in basis:
        g = sp.together(sum(sp.diff(phi, v) * f for v, f in zip(V, F)))
        nm, dn = sp.fraction(g)
        nums.append(sp.expand(nm))
        dens.append(dn)
    L = sp.lcm_list(dens) if len(dens) > 1 else dens[0]
    c = sp.symbols(f"c0:{len(basis)}")
    total = sp.expand(sum(ci * sp.cancel(nm * L / dn) for ci, nm, dn in zip(c, nums, dens)))
    if total == 0:
        return [sp.Integer(1)]
    poly = sp.Poly(total, *V)
    rows = [[sp.diff(coef, ci) for ci in c] for coef in poly.coeffs()]
    A = sp.Matrix(rows)
    null = A.nullspace()
    if not null:
        return []
    # nicer basis: reduced row echelon of the null-space vectors
    M = sp.Matrix.hstack(*null).T.rref()[0]
    out = []
    for r in range(M.rows):
        vec = M.row(r)
        if all(x == 0 for x in vec):
            continue
        # scale: first nonzero coefficient -> 1, clear denominators
        nz = [x for x in vec if x != 0]
        vec = vec / nz[0]
        den = sp.ilcm(*[sp.fraction(sp.nsimplify(x))[1] for x in vec]) if all(x.is_Rational for x in vec) else 1
        vec = vec * den
        H = sum(ci * b for ci, b in zip(vec, basis))
        out.append(sp.simplify(H) if simplify and len(str(H)) < 200 else H)
    return out


def check_conserved(sys, H, x0, T=20.0, rtol=1e-11, atol=1e-12, n=2000):
    """Integrate from x0 and return max |H(x(t)) - H(x0)| (numerical sanity check)."""
    sys = as_system(sys)
    Hf = sp.lambdify(sys.vars, H, "numpy")
    t, X = trajectory(sys, x0, T, n=n, rtol=rtol, atol=atol)
    h = np.array([Hf(*x) for x in X])
    return float(np.max(np.abs(h - h[0]))), float(h[0])


# ---------------------------------------------------------------- blow-up
def blowup_time(f, x0, params=None, x_far=1e8, check_ode=True):
    """Finite-time blow-up of a 1-D flow x' = f(x) started at x0.

    ``f`` is a string ("x*(1-x)"), an ODESystem, or a callable of one float.
    Returns dict(blows_up, direction, t_star, growth_exponent, reason). The time is
    t* = ∫_{x0}^{±∞} dx / f(x), finite iff that integral converges (f grows faster than |x|,
    e.g. |x|^p with p > 1, or exponentially) and no fixed point lies between x0 and infinity.
    Convergence is judged from 8-decade blocks of the integral shrinking geometrically, so
    growth within ~0.05 of linear (|x|^1.03, x log x) is reported as no blow-up.
    """
    if isinstance(f, str):
        f = f.split("=", 1)[1] if "=" in f else f
        sys = ODESystem([f"x' = {f}"], params) if "x" in f else None
        if sys is None:
            raise ValueError("write the 1-D right-hand side in the variable x")
    elif callable(f) and not isinstance(f, ODESystem):
        sys = ODESystem.from_callable(lambda z: [f(float(z[0]))], 1)
    else:
        sys = as_system(f, params)
    def g(x):
        with np.errstate(over="ignore", invalid="ignore"):
            return float(sys.F([x])[0])
    f0 = g(x0)
    if f0 == 0:
        return {"blows_up": False, "reason": "x0 is a fixed point", "t_star": None}
    s = np.sign(f0)
    # any fixed point between x0 and infinity in the direction of motion? (sign change scan)
    grid = x0 + s * np.concatenate([np.linspace(0, 10, 2001)[1:], np.logspace(1, np.log10(x_far), 400)])
    vals = np.array([g(x) for x in grid])
    if np.any(np.sign(vals) != s):
        k = int(np.argmax(np.sign(vals) != s))
        return {"blows_up": False, "direction": int(s), "t_star": None,
                "reason": f"trajectory stops at a fixed point near x={grid[k]:.6g}"}
    a, b = abs(g(x0 + s * x_far / 100)), abs(g(x0 + s * x_far))
    with np.errstate(all="ignore"):
        p = float(np.log(b / a) / np.log(100.0)) if a > 0 and np.isfinite(b) else np.inf
    # convergence test on decade blocks: ∫ dx/f = ∫ x/f(x) d(ln x); tails must shrink geometrically
    edges = [abs(x0) + 1.0] + [10.0 ** k for k in range(8, 129, 8)]
    edges = sorted(set(edges))
    tails = []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        val, _ = quad(lambda u: (s * np.exp(u)) / g(s * np.exp(u)) if np.isfinite(g(s * np.exp(u))) else 0.0,
                      np.log(a_), np.log(b_), limit=200)
        tails.append(abs(val))
    tl = np.array(tails[-6:])
    ratios = tl[1:] / np.maximum(tl[:-1], 1e-300)
    if not (np.all(ratios < 0.5) or tl[-1] < 1e-12):
        return {"blows_up": False, "direction": int(s), "t_star": None, "growth_exponent": p,
                "reason": f"|f| ~ |x|^{p:.3g}; ∫dx/f to infinity diverges (tail does not shrink geometrically): no finite-time blow-up"}
    upper = np.inf if s > 0 else -np.inf
    T, err = quad(lambda x: 1.0 / g(x), x0, upper, limit=500, epsabs=1e-13, epsrel=1e-12)
    T = abs(T)
    grow = "faster than any power" if not np.isfinite(p) else f"like |x|^{p:.3g}"
    out = {"blows_up": True, "direction": int(s), "t_star": T, "quad_error": err, "growth_exponent": p,
           "reason": f"|f| grows {grow}: t* = ∫dx/f to {'+' if s > 0 else '-'}∞ converges"}
    if check_ode:
        ev = lambda t, y: abs(y[0]) - 1e7
        ev.terminal = True
        sol = solve_ivp(lambda t, y: [g(y[0])], [0, 10 * T + 1], [x0], events=ev, rtol=1e-11, atol=1e-12)
        out["t_ode_to_1e7"] = float(sol.t_events[0][0]) if len(sol.t_events[0]) else None
    return out


# ---------------------------------------------------------------- integration / report / plot
def trajectory(sys, x0, T, n=2000, rtol=1e-10, atol=1e-12, method="DOP853", t0=0.0):
    sys = as_system(sys)
    t_eval = np.linspace(t0, t0 + T, n)
    sol = solve_ivp(lambda t, x: sys.F_t(t, x), [t0, t0 + T], np.asarray(x0, float), t_eval=t_eval,
                    rtol=rtol, atol=atol, method=method)
    return sol.t, sol.y.T


def _fmt(z):
    z = complex(z)
    if abs(z.imag) < 1e-12:
        return f"{z.real:.6g}"
    return f"{z.real:.6g}{'+' if z.imag >= 0 else '-'}{abs(z.imag):.6g}i"


def report(sys, fps, cons=None):
    lines = [repr(sys)]
    for d in fps:
        coord = ", ".join(f"{n}={v:.6g}" for n, v in zip(sys.var_names, d["x"]))
        ev = ", ".join(_fmt(e) for e in d["eigenvalues"])
        extra = f"; {d['td_region']}" if "td_region" in d else ""
        lines.append(f"  FP ({coord}): {d['type']}; eigenvalues [{ev}]{extra}")
    fam = fixed_points.last_families
    if fam:
        lines.append(f"  non-isolated fixed-point families: {fam}")
    if cons is not None:
        lines.append("  conserved quantities: " + ("; ".join(str(h) for h in cons) if cons else "none in the search basis"))
    return "\n".join(lines)


def analyze_system(equations, params=None, box=None, conserved=True, degree=2, plot=None, **kw):
    """One call: fixed points (+classification), conserved quantities, optional portrait."""
    sys = as_system(equations, params)
    fps = fixed_points(sys, box=box, **kw)
    cons = None
    if conserved and sys.symbolic and sys.autonomous:
        try:
            cons = conserved_quantities(sys, degree=degree)
        except Exception as exc:  # pragma: no cover - reported, not fatal
            cons = [f"(search failed: {exc})"]
    if plot and sys.dim == 2:
        plot_phase_portrait(sys, box=box, fps=fps, path=plot)
    return {"system": sys, "fixed_points": fps, "conserved": cons, "text": report(sys, fps, cons)}


def plot_phase_portrait(sys, box=None, fps=None, path=None, n=40, trajectories=(), T=20.0, ax=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys = as_system(sys)
    B = _box(sys, box)
    if fps is None:
        fps = fixed_points(sys, box=B)
    gx = np.linspace(B[0, 0], B[0, 1], n)
    gy = np.linspace(B[1, 0], B[1, 1], n)
    Xg, Yg = np.meshgrid(gx, gy)
    U, W = sys.F([Xg, Yg])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.streamplot(gx, gy, U, W, color="0.65", density=1.3, linewidth=0.7, arrowsize=0.8)
    nc = nullclines(sys, box=B, n=300)
    for (name, d), col in zip(nc.items(), ["tab:blue", "tab:orange"]):
        for i, P in enumerate(d["paths"]):
            ax.plot(P[:, 0], P[:, 1], color=col, lw=1.8, label=f"{name}' = 0" if i == 0 else None)
    for x0 in trajectories:
        _, X = trajectory(sys, x0, T)
        ax.plot(X[:, 0], X[:, 1], "k-", lw=1)
    for d in fps:
        x = d["x"]
        ax.plot(x[0], x[1], "o", ms=9, mfc="k" if d.get("stable") else "w", mec="k", zorder=5)
        ax.annotate(d["type"].split(" (")[0], x, textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlim(B[0]); ax.set_ylim(B[1])
    ax.set_xlabel(sys.var_names[0]); ax.set_ylabel(sys.var_names[1])
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("phase portrait (filled = stable)")
    if own and path:
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return ax
