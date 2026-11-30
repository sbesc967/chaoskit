"""Numerical continuation and bifurcation detection (SFI "Visual Approach", Units 1-3).

* :func:`continue_equilibria` - pseudo-arclength continuation of equilibria of
  x' = F(x; p) in one parameter, for any dimension. Passes round folds, records
  eigenvalues and stability along the branch and detects / refines

  - saddle-node (fold) points (tangent's p-component changes sign; refined with a
    Moore-Spence extended system),
  - branch points, labelled transcritical or (super/sub-critical) pitchfork by counting
    the equilibria on each side,
  - Hopf points (a complex pair crossing Re = 0; frequency and optional
    super/sub-critical test by direct simulation),
  - hysteresis loops (two folds bounding an unstable middle segment, with the jump
    destination at each fold).
* :func:`quasi_static_sweep` - what an experiment sees: ramp p up then down, letting the
  system settle at each value; flags hysteresis and onset of oscillation.
* :func:`map_period_doubling` - follow a period-1 orbit of a map, detect the multiplier
  crossing -1, switch to the doubled orbit and repeat (logistic: 3, 1+√6, 3.5441, ...).
* :func:`flow_period_doubling` - period of the Poincaré-section sequence of a flow
  across a parameter sweep, flagging doublings.

Systems are equation strings (with the continuation parameter named in ``param``)
or a callable F(x, p).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from .symbolic import ODESystem, parse_params

__all__ = ["ParamSystem", "continue_equilibria", "quasi_static_sweep", "map_period_doubling",
           "flow_period_doubling", "plot_branches", "summarize"]


class ParamSystem:
    """F(x, p) with Jacobians, from equation strings (param kept symbolic) or a callable."""

    def __init__(self, spec, param=None, params=None, dim=None, names=None, map_=False):
        self.map = map_
        if callable(spec) and not isinstance(spec, ODESystem):
            if dim is None:
                raise ValueError("callable F(x, p) needs dim=")
            self._F = lambda x, p: np.asarray(spec(np.asarray(x, float), p), float)
            self.dim, self.param = dim, param or "p"
            self.var_names = list(names) if names else [f"x{i}" for i in range(dim)]
            self.sys = None
            return
        if param is None:
            raise ValueError("name the continuation parameter: param='r'")
        pr = parse_params(params)
        if isinstance(spec, ODESystem):
            eqs = [f"{n}' = {e}" for n, e in zip(spec.var_names, spec.raw)]
            pr = {**spec.params, **pr}
        elif isinstance(spec, str):
            eqs = [e for e in spec.replace("\n", ";").split(";") if e.strip()]
        else:
            eqs = list(spec)
        pr.pop(param, None)
        self.sys = ODESystem(eqs, pr, keep_symbolic=(param,))
        self.dim, self.param, self.var_names = self.sys.dim, param, self.sys.var_names

    def F(self, x, p):
        if self.sys is None:
            out = self._F(x, p)
        else:
            out = self.sys.F(x, (p,))
        return out - np.asarray(x, float) if self.map else out

    def Fmap(self, x, p):
        """Raw map (for map_=True) or vector field."""
        return self.sys.F(x, (p,)) if self.sys is not None else self._F(x, p)

    def Jx(self, x, p):
        if self.sys is not None:
            J = self.sys.J(x, (p,))
        else:
            J = _fd(lambda z: self._F(z, p), x)
        return J - np.eye(self.dim) if self.map else J

    def Jmap(self, x, p):
        return self.sys.J(x, (p,)) if self.sys is not None else _fd(lambda z: self._F(z, p), x)

    def Fp(self, x, p):
        if self.sys is not None:
            return self.sys.Fp(x, (p,))[:, 0]
        h = 1e-7 * (1 + abs(p))
        return (self.F(x, p + h) - self.F(x, p - h)) / (2 * h)

    def rhs(self, p):
        return lambda t, x: self.Fmap(x, p)


def _fd(f, x, h=1e-7):
    x = np.asarray(x, float)
    f0 = np.asarray(f(x), float)
    J = np.empty((f0.size, x.size))
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h * max(1.0, abs(x[j]))
        J[:, j] = (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * e[j])
    return J


def _newton_fixed_p(ps, x, p, tol=1e-12, maxit=50):
    x = np.array(x, float)
    for _ in range(maxit):
        f = ps.F(x, p)
        try:
            dx = np.linalg.solve(ps.Jx(x, p), -f)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(ps.Jx(x, p), -f, rcond=None)[0]
        x += dx
        if not np.all(np.isfinite(x)):
            return None
        if np.linalg.norm(dx) < tol * (1 + np.linalg.norm(x)):
            return x if np.linalg.norm(ps.F(x, p)) < 1e-8 * (1 + np.linalg.norm(x)) else None
    return x if np.linalg.norm(ps.F(x, p)) < 1e-9 else None


def _tangent(ps, x, p, prev=None, direction=1):
    A = np.hstack([ps.Jx(x, p), ps.Fp(x, p)[:, None]])
    _, _, Vt = np.linalg.svd(A)
    t = Vt[-1]
    if prev is not None:
        if t @ prev < 0:
            t = -t
    elif t[-1] * direction < 0 or (t[-1] == 0 and direction < 0):
        t = -t
    return t / np.linalg.norm(t)


def _eig_info(ps, x, p):
    J = ps.Jmap(x, p) if ps.map else ps.Jx(x, p)
    ev = np.linalg.eigvals(J)
    if ps.map:
        stable = bool(np.all(np.abs(ev) < 1 - 1e-9))
        n_u = int(np.sum(np.abs(ev) > 1 + 1e-9))
    else:
        stable = bool(np.all(ev.real < -1e-9))
        n_u = int(np.sum(ev.real > 1e-9))
    return ev, stable, n_u


def continue_equilibria(spec, param=None, p_range=(0.0, 1.0), x0=None, p0=None, params=None, ds=0.01,
                        ds_min=1e-6, ds_max=None, max_steps=20000, direction=1, x_max=1e6, dim=None,
                        detect=True, criticality=False, map_=False):
    """Pseudo-arclength continuation of one branch of equilibria F(x, p) = 0.

    Parameters
    ----------
    spec : equation strings / ODESystem / callable F(x, p) (then give ``dim``)
    param : name of the continuation parameter
    p_range : (p_min, p_max) - the branch is followed until p leaves this interval
    x0, p0 : starting guess (p0 defaults to p_range[0] if direction>0 else p_range[1])
    criticality : run short simulations at each Hopf point to call it super/sub-critical

    Returns dict(p, x (N,dim), eigenvalues, stable, n_unstable, events, hysteresis, system).
    ``events`` is a list of dicts with ``type`` in {"saddle-node", "transcritical",
    "pitchfork", "branch point", "hopf"} plus location and details.
    """
    ps = spec if isinstance(spec, ParamSystem) else ParamSystem(spec, param, params, dim=dim, map_=map_)
    pmin, pmax = p_range
    if p0 is None:
        p0 = pmin if direction > 0 else pmax
    if x0 is None:
        x0 = np.zeros(ps.dim)
    x = _newton_fixed_p(ps, np.atleast_1d(np.asarray(x0, float)), p0)
    if x is None:
        raise RuntimeError(f"Newton did not converge to an equilibrium from x0={x0} at {ps.param}={p0}")
    ds_max = ds_max or 20 * ds
    p = float(p0)
    t = _tangent(ps, x, p, direction=direction)
    P, X, T = [p], [x.copy()], [t.copy()]
    h = ds
    for _ in range(max_steps):
        y0 = np.append(x, p)
        ok = False
        while h >= ds_min:
            ypred = y0 + h * t
            y = ypred.copy()
            for it in range(15):
                xx, pp = y[:-1], y[-1]
                G = np.append(ps.F(xx, pp), t @ (y - ypred))
                DG = np.vstack([np.hstack([ps.Jx(xx, pp), ps.Fp(xx, pp)[:, None]]), t[None, :]])
                try:
                    dy = np.linalg.solve(DG, -G)
                except np.linalg.LinAlgError:
                    break
                y += dy
                if np.linalg.norm(dy) < 1e-11 * (1 + np.linalg.norm(y)):
                    ok = True
                    break
            if ok and np.linalg.norm(y - y0) < 3 * h:
                break
            ok = False
            h *= 0.5
        if not ok:
            break
        x, p = y[:-1], y[-1]
        t = _tangent(ps, x, p, prev=t)
        P.append(p); X.append(x.copy()); T.append(t.copy())
        h = min(h * (1.3 if it < 4 else 1.0), ds_max)
        if p < pmin - 1e-12 or p > pmax + 1e-12 or np.linalg.norm(x) > x_max:
            break
        if len(P) > 10 and np.linalg.norm(np.append(x, p) - np.append(X[0], P[0])) < 0.5 * h:
            break  # closed loop
    P, X, T = np.array(P), np.array(X), np.array(T)
    info = [_eig_info(ps, X[i], P[i]) for i in range(len(P))]
    res = {"param": ps.param, "var_names": ps.var_names, "p": P, "x": X, "tangent": T,
           "eigenvalues": [e for e, _, _ in info], "stable": np.array([s for _, s, _ in info]),
           "n_unstable": np.array([n for _, _, n in info]), "events": [], "hysteresis": [], "system": ps}
    if detect:
        res["events"] = _detect(ps, res, criticality)
        res["hysteresis"] = _hysteresis(res)
    return res


# ---------------------------------------------------------------- event detection
def _moore_spence(ps, x, p, v):
    n = ps.dim
    c = v / np.linalg.norm(v)

    def G(z):
        xx, pp, vv = z[:n], z[n], z[n + 1:]
        return np.concatenate([ps.F(xx, pp), ps.Jx(xx, pp) @ vv, [c @ vv - 1]])

    r = root(G, np.concatenate([x, [p], c]), method="hybr", tol=1e-13)
    if r.success or np.linalg.norm(G(r.x)) < 1e-9:
        return r.x[:n], r.x[n]
    return x, p


def _resolve_at(ps, xa, pa, xb, pb, p):
    w = (p - pa) / (pb - pa) if pb != pa else 0.5
    return _newton_fixed_p(ps, xa + w * (xb - xa), p)


def _count_nearby(ps, xb, pb, v, delta, radius):
    counts, stab = [], []
    for side in (-1, 1):
        pp = pb + side * delta
        sols = []
        for s in np.linspace(-radius, radius, 41):
            z = _newton_fixed_p(ps, xb + s * v, pp)
            if z is not None and np.linalg.norm(z - xb) < 1.5 * radius:
                if not any(np.linalg.norm(z - q) < 1e-6 * (1 + radius) for q in sols):
                    sols.append(z)
        counts.append(len(sols))
        stab.append([_eig_info(ps, z, pp)[1] for z in sols])
    return counts, stab


def _hopf_criticality(ps, xh, ph, omega, side, d_re):
    """Simulate on the unstable side at two distances; supercritical if the cycle is small and
    its amplitude grows like sqrt(distance)."""
    amps = []
    for k in (1, 4):
        dp = side * k * 0.01 * omega / max(abs(d_re), 1e-12)
        p = ph + dp
        xs = _newton_fixed_p(ps, xh, p)
        if xs is None:
            return "unknown"
        rate = abs(d_re * dp)
        T = min(60.0 / rate, 4000 * 2 * np.pi / omega)
        x0 = xs + 1e-3 * (1 + np.linalg.norm(xs)) * np.ones(ps.dim) / np.sqrt(ps.dim)
        sol = solve_ivp(ps.rhs(p), [0, T], x0, rtol=1e-9, atol=1e-11, method="LSODA",
                        t_eval=np.linspace(0.8 * T, T, 2000))
        if not sol.success:
            return "unknown"
        amps.append(float(np.max(np.linalg.norm(sol.y.T - xs, axis=1))))
    scale = 1 + np.linalg.norm(xh)
    ratio = amps[1] / max(amps[0], 1e-300)
    if amps[0] < 0.2 * scale and 1.4 < ratio < 2.9:
        return f"supercritical (stable cycle, amplitude ∝ √Δp: ratio {ratio:.2f} for 4×Δp)"
    if amps[0] > 0.2 * scale:
        return f"subcritical (no small cycle: trajectory leaves to amplitude {amps[0]:.3g})"
    return f"undetermined (amplitudes {amps[0]:.3g}, {amps[1]:.3g})"


def _detect(ps, res, criticality):
    P, X, T = res["p"], res["x"], res["tangent"]
    ev = res["eigenvalues"]
    events = []
    for i in range(len(P) - 1):
        # fold: dp/ds changes sign
        if T[i, -1] * T[i + 1, -1] < 0:
            Jl = ps.Jx(X[i], P[i])
            _, _, Vt = np.linalg.svd(Jl)
            xf, pf = _moore_spence(ps, 0.5 * (X[i] + X[i + 1]), 0.5 * (P[i] + P[i + 1]), Vt[-1])
            events.append({"type": "saddle-node", "p": float(pf), "x": xf, "index": i,
                           "note": "fold: two equilibria collide and annihilate"})
            continue
        if ps.map:
            continue
        d0, d1 = np.linalg.det(ps.Jx(X[i], P[i])), np.linalg.det(ps.Jx(X[i + 1], P[i + 1]))
        if d0 * d1 < 0:   # real eigenvalue through 0 without a fold: branch point
            a, b = 0.0, 1.0
            xa, pa, xb_, pb_ = X[i], P[i], X[i + 1], P[i + 1]
            for _ in range(60):
                m = 0.5 * (a + b)
                pm = pa + m * (pb_ - pa)
                xm = _resolve_at(ps, xa, pa, xb_, pb_, pm)
                if xm is None:
                    break
                dm = np.linalg.det(ps.Jx(xm, pm))
                if dm * d0 < 0:
                    b = m
                else:
                    a = m
            pb = pa + 0.5 * (a + b) * (pb_ - pa)
            xbp = _resolve_at(ps, xa, pa, xb_, pb_, pb)
            if xbp is None:
                xbp = 0.5 * (xa + xb_)
            _, _, Vt = np.linalg.svd(ps.Jx(xbp, pb))
            v = Vt[-1]
            scale = 1 + abs(pb)
            delta = 1e-4 * scale
            counts, stab = _count_nearby(ps, xbp, pb, v, delta, 0.05 * (1 + np.linalg.norm(xbp)))
            if sorted(counts) == [1, 3]:
                side = int(np.argmax(counts))
                others = [s for s in stab[side]]
                n_stable = sum(others)
                crit = "supercritical" if (n_stable >= 2) else "subcritical"
                typ = "pitchfork"
                note = f"{crit}: 3 equilibria for {ps.param} {'>' if side else '<'} {pb:.6g}, 1 on the other side"
            elif counts == [2, 2]:
                typ, note = "transcritical", "two branches cross and exchange stability"
            else:
                typ, note = "branch point", f"equilibria near the point: {counts[0]} below, {counts[1]} above"
            events.append({"type": typ, "p": float(pb), "x": xbp, "index": i, "note": note})
        # Hopf: number of complex eigenvalues with Re > 0 changes
        tol = 1e-9
        c0 = np.sum((ev[i].real > 0) & (np.abs(ev[i].imag) > tol))
        c1 = np.sum((ev[i + 1].real > 0) & (np.abs(ev[i + 1].imag) > tol))
        if c0 != c1 and T[i, -1] != 0:
            def hfun(xx, pp):
                e = np.linalg.eigvals(ps.Jx(xx, pp))
                e = e[np.abs(e.imag) > tol]
                if e.size == 0:
                    return np.nan, 0.0
                k = int(np.argmin(np.abs(e.real)))
                return e[k].real, abs(e[k].imag)

            xa, pa, xb_, pb_ = X[i], P[i], X[i + 1], P[i + 1]
            fa, _ = hfun(xa, pa)
            fb, _ = hfun(xb_, pb_)
            if not (np.isfinite(fa) and np.isfinite(fb)) or fa * fb > 0:
                continue
            a, b = pa, pb_
            for _ in range(60):
                m = 0.5 * (a + b)
                xm = _resolve_at(ps, xa, pa, xb_, pb_, m)
                if xm is None:
                    break
                fm, _ = hfun(xm, m)
                if fm * fa < 0:
                    b = m
                else:
                    a = m
            ph = 0.5 * (a + b)
            xh = _resolve_at(ps, xa, pa, xb_, pb_, ph)
            if xh is None:
                xh = 0.5 * (xa + xb_)
            _, om = hfun(xh, ph)
            d_re = (fb - fa) / (pb_ - pa)
            evt = {"type": "hopf", "p": float(ph), "x": xh, "index": i, "omega": om,
                   "period": 2 * np.pi / om if om > 0 else np.inf, "dRe_dp": d_re,
                   "note": "complex pair crosses Re=0: oscillation born/destroyed"}
            if criticality:
                side = 1 if d_re > 0 else -1   # side where the equilibrium is unstable
                evt["criticality"] = _hopf_criticality(ps, xh, ph, om, side, d_re)
            events.append(evt)
    return events


def _hysteresis(res):
    folds = [e for e in res["events"] if e["type"] == "saddle-node"]
    P, X, stable = res["p"], res["x"], res["stable"]
    out = []
    for a, b in zip(folds[:-1], folds[1:]):
        seg = slice(a["index"] + 1, b["index"] + 1)
        if np.any(stable[seg]):
            continue   # middle segment must be unstable
        lo, hi = sorted([a["p"], b["p"]])
        loop = {"p_low": lo, "p_high": hi, "width": hi - lo, "jumps": []}
        for f in (a, b):
            # jump destination: another stable equilibrium on this branch at the fold's p
            best = None
            for i in range(len(P) - 1):
                if stable[i] and stable[i + 1] and (P[i] - f["p"]) * (P[i + 1] - f["p"]) <= 0 and P[i] != P[i + 1]:
                    w = (f["p"] - P[i]) / (P[i + 1] - P[i])
                    xi = X[i] + w * (X[i + 1] - X[i])
                    d = np.linalg.norm(xi - f["x"])
                    if d > 1e-6 and (best is None or d < best[1]):
                        best = (xi, d)
            to = None
            if best is not None:
                to = _newton_fixed_p(res["system"], best[0], f["p"])
                to = best[0] if to is None else to
            loop["jumps"].append({"at_p": f["p"], "from_x": f["x"], "to_x": to})
        out.append(loop)
    return out


def summarize(res):
    lines = [f"branch in {res['param']}: {len(res['p'])} points, {res['param']} ∈ [{res['p'].min():.6g}, {res['p'].max():.6g}]"]
    for e in res["events"]:
        xs = ", ".join(f"{n}={v:.6g}" for n, v in zip(res["var_names"], np.atleast_1d(e["x"])))
        extra = ""
        if e["type"] == "hopf":
            extra = f", ω={e['omega']:.6g}, period={e['period']:.6g}" + (f", {e['criticality']}" if "criticality" in e else "")
        lines.append(f"  {e['type']:13s} at {res['param']}={e['p']:.8g} ({xs}){extra} - {e['note']}")
    for h in res["hysteresis"]:
        lines.append(f"  HYSTERESIS: bistable for {res['param']} ∈ [{h['p_low']:.6g}, {h['p_high']:.6g}] (width {h['width']:.6g})")
        for j in h["jumps"]:
            to = "?" if j["to_x"] is None else np.array2string(np.atleast_1d(j["to_x"]), precision=4)
            lines.append(f"    at {res['param']}={j['at_p']:.6g} the state jumps from {np.array2string(np.atleast_1d(j['from_x']), precision=4)} to {to}")
    return "\n".join(lines)


# ---------------------------------------------------------------- experiment-style sweep
def quasi_static_sweep(spec, param, values, x0, params=None, T_settle=200.0, T_measure=50.0, dim=None,
                       tol=1e-3, rtol=1e-8):
    """Ramp the parameter up through ``values`` then back down, integrating the ODE at each step
    from the previous end state (as a slow experiment would). Returns dict with ``up`` and
    ``down`` arrays of (mean state, oscillation amplitude) and the ``hysteresis`` intervals where
    the two passes disagree."""
    ps = spec if isinstance(spec, ParamSystem) else ParamSystem(spec, param, params, dim=dim)
    values = np.asarray(values, float)

    def run(vals, x):
        means, amps = [], []
        for p in vals:
            sol = solve_ivp(ps.rhs(p), [0, T_settle + T_measure], x, rtol=rtol, atol=rtol * 1e-2, method="LSODA",
                            t_eval=np.linspace(T_settle, T_settle + T_measure, 400))
            Y = sol.y.T
            x = Y[-1]
            means.append(Y.mean(0))
            amps.append(0.5 * np.ptp(Y, axis=0))
        return np.array(means), np.array(amps)

    mu, au = run(values, np.asarray(x0, float))
    md, ad = run(values[::-1], mu[-1])
    md, ad = md[::-1], ad[::-1]
    diff = np.linalg.norm(mu - md, axis=1) > tol * (1 + np.linalg.norm(mu, axis=1))
    intervals = []
    i = 0
    while i < len(values):
        if diff[i]:
            j = i
            while j + 1 < len(values) and diff[j + 1]:
                j += 1
            intervals.append((values[i], values[j]))
            i = j + 1
        else:
            i += 1
    return {"values": values, "up": mu, "down": md, "amp_up": au, "amp_down": ad, "hysteresis": intervals}


# ---------------------------------------------------------------- maps: period doubling
def map_period_doubling(spec, param, p_start, x0, p_stop, params=None, n_doublings=5, dim=None, dp=None,
                        tol=1e-12):
    """Follow the period-1, 2, 4, ... orbits of a map x -> f(x; p) and return the flip points.

    ``spec``: equation strings giving the NEXT state ("x' = a*x*(1-x)") or a callable f(x, p).
    At each stage the orbit of period k is continued in p (natural continuation with Newton
    on f^k(x) - x) until a multiplier of D f^k crosses -1; the crossing is refined by
    bisection, then the period-2k orbit is seeded from x* ± small·v and continued.

    Returns dict(thresholds=[p_1, p_2, ...], periods=[1,2,4..], delta_estimates, orbits).
    """
    ps = spec if isinstance(spec, ParamSystem) else ParamSystem(spec, param, params, dim=dim, map_=True)
    n = ps.dim

    def fk(x, p, k):
        for _ in range(k):
            x = ps.Fmap(x, p)
        return x

    def Dfk(x, p, k):
        J = np.eye(n)
        for _ in range(k):
            J = ps.Jmap(x, p) @ J
            x = ps.Fmap(x, p)
        return J

    def solve(x, p, k):
        x = np.array(x, float)
        for _ in range(60):
            g = fk(x, p, k) - x
            A = Dfk(x, p, k) - np.eye(n)
            try:
                dx = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                return None
            x += dx
            if not np.all(np.isfinite(x)):
                return None
            if np.linalg.norm(dx) < tol:
                return x if np.linalg.norm(fk(x, p, k) - x) < 1e-9 else None
        return None

    def mult(x, p, k):
        ev = np.linalg.eigvals(Dfk(x, p, k))
        return ev[np.argmin(ev.real)].real if np.all(np.abs(ev.imag) < 1e-12) else np.nan

    with np.errstate(over="ignore", invalid="ignore"):
        return _map_pd(ps, fk, Dfk, solve, mult, p_start, x0, p_stop, n_doublings, dp)


def _map_pd(ps, fk, Dfk, solve, mult, p_start, x0, p_stop, n_doublings, dp):
    dp = dp or (p_stop - p_start) / 2000.0
    p = p_start
    x = solve(np.atleast_1d(np.asarray(x0, float)), p, 1)
    if x is None:
        raise RuntimeError("no period-1 orbit found from x0")
    k = 1
    thresholds, orbits = [], []
    step = dp
    while len(thresholds) < n_doublings and p < p_stop:
        m0 = mult(x, p, k)
        p1 = p + step
        x1 = solve(x, p1, k)
        if x1 is None:
            step *= 0.5
            if step < 1e-14:
                break
            continue
        m1 = mult(x1, p1, k)
        if m0 > -1 >= m1:
            a, b, xa = p, p1, x
            for _ in range(80):
                c = 0.5 * (a + b)
                xc = solve(xa, c, k)
                if xc is None:
                    break
                if mult(xc, c, k) > -1:
                    a, xa = c, xc
                else:
                    b = c
                if b - a < 1e-15:
                    break
            pf = 0.5 * (a + b)
            thresholds.append(pf)
            orbits.append({"period": k, "p": pf, "orbit": [fk(xa, pf, j) for j in range(k)]})
            # switch to period 2k just beyond the flip
            J = Dfk(xa, pf, k)
            w, V = np.linalg.eig(J)
            v = np.real(V[:, np.argmin(w.real)])
            k2 = 2 * k
            p_new = pf + max(1e-7, 1e-3 * (pf - (thresholds[-2] if len(thresholds) > 1 else p_start)))
            xn = None
            for eps in (1e-3, 1e-2, 3e-2, 1e-4):
                z = solve(xa + eps * v, p_new, k2)
                if z is not None and np.linalg.norm(z - fk(z, p_new, k)) > 1e-8:
                    xn = z
                    break
            if xn is None:
                break
            x, p, k = xn, p_new, k2
            span = pf - (thresholds[-2] if len(thresholds) > 1 else p_start)
            step = max(span / (4.669 * 400), 1e-12)
            continue
        x, p = x1, p1
        step = min(step * 1.2, dp)
    th = np.array(thresholds)
    deltas = (th[1:-1] - th[:-2]) / (th[2:] - th[1:-1]) if len(th) >= 3 else np.array([])
    return {"thresholds": th, "periods": [2 ** i for i in range(len(th))], "delta_estimates": deltas, "orbits": orbits}


# ---------------------------------------------------------------- flows: period doubling via sections
def flow_period_doubling(spec, param, values, x0, section, params=None, T_transient=300.0, n_returns=64,
                         dim=None, pmax=32, rtol=1e-9, var_index=None):
    """Sweep a parameter of an autonomous flow, take a Poincaré section at each value, and
    report the period of the section sequence (1, 2, 4, ... or None = aperiodic/chaotic).

    section : (normal, c) for the plane n·x = c, crossed upward.
    Returns dict(values, periods, doublings=[(p_before, p_after, k -> 2k)], points).
    """
    from .driven import detect_period

    ps = spec if isinstance(spec, ParamSystem) else ParamSystem(spec, param, params, dim=dim)
    normal, c = np.asarray(section[0], float), float(section[1])
    x = np.asarray(x0, float)
    periods, pts_all = [], []
    for p in values:
        f = ps.rhs(p)
        sol = solve_ivp(f, [0, T_transient], x, rtol=rtol, atol=rtol * 1e-3, method="DOP853")
        x = sol.y[:, -1]
        ev = lambda t, y: normal @ y - c
        ev.direction = 1
        pts, T = [], 0.0
        tt = 0.0
        while len(pts) < n_returns and tt < 50 * T_transient:
            s = solve_ivp(f, [tt, tt + T_transient], x, rtol=rtol, atol=rtol * 1e-3, method="DOP853", events=ev)
            pts += list(s.y_events[0])
            x = s.y[:, -1]
            tt = s.t[-1]
        P = np.array(pts[:n_returns])
        pts_all.append(P)
        Q = P if var_index is None else P[:, [var_index]]
        periods.append(detect_period(Q, pmax=pmax)["period"])
    doublings = []
    for i in range(len(values) - 1):
        a, b = periods[i], periods[i + 1]
        if a and b and b == 2 * a:
            doublings.append((values[i], values[i + 1], f"{a} -> {b}"))
    return {"values": np.asarray(values), "periods": periods, "doublings": doublings, "points": pts_all}


def plot_branches(results, path=None, var=0, ax=None, events=True):
    """Bifurcation diagram x_var vs p: solid = stable, dashed = unstable, events marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(results, dict):
        results = [results]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
    marks = {"saddle-node": "s", "transcritical": "D", "pitchfork": "^", "branch point": "x", "hopf": "*"}
    for res in results:
        P, Xv, st = res["p"], res["x"][:, var], res["stable"]
        for i in range(len(P) - 1):
            ax.plot(P[i:i + 2], Xv[i:i + 2], "-" if st[i] and st[i + 1] else "--", color="k", lw=1.6 if st[i] else 1)
        if events:
            for e in res["events"]:
                ax.plot(e["p"], np.atleast_1d(e["x"])[var], marks.get(e["type"], "o"), ms=9, mfc="tab:red", mec="k")
                ax.annotate(e["type"], (e["p"], np.atleast_1d(e["x"])[var]), textcoords="offset points",
                            xytext=(5, 5), fontsize=8)
    ax.set_xlabel(results[0]["param"])
    ax.set_ylabel(results[0]["var_names"][var])
    ax.set_title("equilibrium branches (solid stable, dashed unstable)")
    if own and path:
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return ax
