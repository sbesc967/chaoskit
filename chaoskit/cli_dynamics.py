"""Command-line front ends for phaseplane, continuation, delay, heteroclinic and driven.

All commands take equations as quoted strings (repeat --eq per variable) and parameters
as --param name=value (repeatable; values may be expressions such as 3*pi/4).
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np


def _params(lst):
    out = {}
    for item in lst or []:
        for part in item.split(","):
            if part.strip():
                k, v = part.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def _floats(s):
    return [float(eval(v, {"pi": np.pi, "e": np.e, "sqrt": np.sqrt, "np": np})) for v in s.split(",")]


def _range(s):
    a, b = s.split(":")[:2]
    return _floats(a)[0], _floats(b)[0]


def _box(items, names):
    if not items:
        return None
    box = {}
    for it in items:
        if "=" in it:
            k, r = it.split("=", 1)
            box[k.strip()] = _range(r)
        else:
            for n in names:
                box[n] = _range(it)
    return box


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if k not in ("system", "J", "eigenvectors")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (complex, np.complexfloating)):
        return {"re": float(np.real(o)), "im": float(np.imag(o))} if abs(np.imag(o)) > 0 else float(np.real(o))
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (int, float, str, bool)) or o is None:
        return o
    return str(o)


def _dump(path, obj):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(_jsonable(obj), fh, indent=1)
        print(f"wrote {path}")


def add_parsers(sub):
    eq = dict(action="append", required=True, help="equation, e.g. \"x' = a*x - x**3\" (repeat per variable)")
    pa = dict(action="append", default=[], help="parameter name=value (repeatable)")

    p = sub.add_parser("phaseplane", help="fixed points, classification, nullclines, conserved quantities of an ODE")
    p.add_argument("--eq", **eq); p.add_argument("--param", **pa)
    p.add_argument("--box", action="append", help="search box: 'x=-1:3' per variable or '-5:5' for all")
    p.add_argument("--plot", help="phase-portrait PNG (2-D systems)")
    p.add_argument("--json", help="write results as JSON")
    p.add_argument("--degree", type=int, default=2, help="max monomial degree in the conserved-quantity search")
    p.add_argument("--no-conserved", action="store_true")

    p = sub.add_parser("blowup", help="finite-time blow-up of a 1-D flow x' = f(x)")
    p.add_argument("--f", required=True, help="right-hand side in x, e.g. 'x*(1-x)'")
    p.add_argument("--x0", type=float, required=True); p.add_argument("--param", **pa)

    p = sub.add_parser("continue", help="continuation of equilibria / map period doubling, bifurcation detection")
    p.add_argument("--eq", **eq); p.add_argument("--param", **pa)
    p.add_argument("--vary", required=True, help="continuation parameter name")
    p.add_argument("--range", required=True, help="pmin:pmax (write --range=-1:1 when pmin is negative)")
    p.add_argument("--x0", required=True, help="starting state, comma separated")
    p.add_argument("--p0", type=float, help="starting parameter value (default: range start)")
    p.add_argument("--ds", type=float, default=0.01)
    p.add_argument("--down", action="store_true", help="continue from pmax downward")
    p.add_argument("--criticality", action="store_true", help="classify Hopf points by simulation")
    p.add_argument("--map", action="store_true", help="equations define a MAP (next state); detect period doubling")
    p.add_argument("--doublings", type=int, default=6)
    p.add_argument("--plot"); p.add_argument("--json")

    p = sub.add_parser("dde", help="solve a delay differential equation and/or its linear stability")
    p.add_argument("--eq", **eq); p.add_argument("--param", **pa)
    p.add_argument("--history", default="1", help="history per variable, comma separated; may use t (e.g. '50+5*sin(t)')")
    p.add_argument("--t-end", type=float, default=100.0); p.add_argument("--h", type=float, default=0.01)
    p.add_argument("--out", help="CSV of the solution"); p.add_argument("--plot")
    p.add_argument("--stability", nargs="?", const="auto", help="equilibrium (comma separated) or 'auto'")

    p = sub.add_parser("heteroclinic", help="detect heteroclinic-cycle switching in a trajectory CSV")
    p.add_argument("csv", nargs="?", help="CSV with a time column and state columns")
    p.add_argument("--time-column", default="t"); p.add_argument("--columns", help="state columns, comma separated")
    p.add_argument("--may-leonard", help="simulate May-Leonard alpha,beta instead of reading a CSV")
    p.add_argument("--x0", default="0.3,0.3,0.35"); p.add_argument("--t-end", type=float, default=4000.0)
    p.add_argument("--radius", type=float); p.add_argument("--skip", type=int, default=2)
    p.add_argument("--plot"); p.add_argument("--json")

    p = sub.add_parser("driven", help="stroboscopic map / bifurcation sweep of a periodically forced system")
    p.add_argument("--eq", action="append", help="equations with explicit t (default: driven pendulum)")
    p.add_argument("--param", **pa)
    p.add_argument("--pendulum", action="store_true", help="Taylor's driven damped pendulum (drive period 1)")
    p.add_argument("--sweep", help="name=start:stop:count, e.g. g=1.03:1.14:400")
    p.add_argument("--period", default="1", help="drive period (expression allowed, e.g. 2*pi/1.2)")
    p.add_argument("--x0", default="-pi/2,0"); p.add_argument("--angle", help="angle variables (mod 2π), comma separated")
    p.add_argument("--transient", type=int, default=400); p.add_argument("--keep", type=int, default=64)
    p.add_argument("--steps", type=int, default=200, help="RK4 steps per drive period")
    p.add_argument("--var", default=None, help="variable to plot")
    p.add_argument("--plot"); p.add_argument("--csv")

    p = sub.add_parser("returnmap", help="successive-maxima return map of a flow (Lorenz map)")
    p.add_argument("--eq", **eq); p.add_argument("--param", **pa)
    p.add_argument("--x0", required=True); p.add_argument("--var", required=True)
    p.add_argument("--T", type=float, default=1000.0); p.add_argument("--plot")

    p = sub.add_parser("cycle", help="period of an attracting oscillation (stiff-safe)")
    p.add_argument("--eq", **eq); p.add_argument("--param", **pa)
    p.add_argument("--x0", required=True); p.add_argument("--var", default="0")
    p.add_argument("--T-guess", type=float, default=10.0)


def run(args):
    cmd = args.cmd
    if cmd == "phaseplane":
        from . import phaseplane as pp
        sys = pp.ODESystem(args.eq, _params(args.param))
        res = pp.analyze_system(sys, box=_box(args.box, sys.var_names), conserved=not args.no_conserved,
                                degree=args.degree, plot=args.plot)
        print(res["text"])
        if sys.dim == 2:
            nc = pp.nullclines(sys, box=_box(args.box, sys.var_names))
            for k, v in nc.items():
                print(f"  nullcline {k}'=0: " + ("; ".join(v["symbolic"]) or f"{len(v['paths'])} numeric path(s)"))
        if args.plot:
            print(f"wrote {args.plot}")
        _dump(args.json, {"fixed_points": res["fixed_points"], "conserved": [str(c) for c in (res["conserved"] or [])]})
        return 0
    if cmd == "blowup":
        from .phaseplane import blowup_time
        r = blowup_time(args.f, args.x0, params=_params(args.param))
        print(("BLOWS UP at t* = %.10g (" % r["t_star"]) + r["reason"] + ")" if r["blows_up"] else "no finite-time blow-up: " + r["reason"])
        return 0
    if cmd == "continue":
        from . import continuation as ct
        pr = _params(args.param)
        lo, hi = _range(args.range)
        if args.map:
            r = ct.map_period_doubling(args.eq, args.vary, lo, _floats(args.x0), hi, params=pr, n_doublings=args.doublings)
            for k, (p, per) in enumerate(zip(r["thresholds"], r["periods"])):
                print(f"  flip {per} -> {2 * per} at {args.vary} = {p:.10g}")
            if len(r["delta_estimates"]):
                print("  Feigenbaum ratio estimates:", np.round(r["delta_estimates"], 4))
            _dump(args.json, r)
            return 0
        r = ct.continue_equilibria(args.eq, args.vary, (lo, hi), x0=_floats(args.x0), p0=args.p0, params=pr,
                                   ds=args.ds, direction=-1 if args.down else 1, criticality=args.criticality)
        print(ct.summarize(r))
        if args.plot:
            ct.plot_branches(r, args.plot)
            print(f"wrote {args.plot}")
        _dump(args.json, {k: r[k] for k in ("param", "p", "x", "stable", "events", "hysteresis")})
        return 0
    if cmd == "dde":
        import sympy as sp
        from . import delay as dl
        S = dl.DDESystem(args.eq, _params(args.param))
        hist_exprs = [sp.sympify(h, {"pi": sp.pi}) for h in args.history.split(",")]
        if len(hist_exprs) == 1 and S.dim > 1:
            hist_exprs *= S.dim
        tt = sp.Symbol("t")
        hf = [sp.lambdify(tt, h, "numpy") for h in hist_exprs]
        history = lambda s: np.array([float(f(s)) for f in hf])
        print(f"delays: {S.delays}")
        if args.stability:
            eqs = S.equilibria() if args.stability == "auto" else [np.array(_floats(args.stability))]
            for x in eqs:
                st = S.stability(x)
                print(f"  equilibrium {np.round(x, 6)}: {st['verdict']}; rightmost roots "
                      + ", ".join(f"{z.real:.5g}{z.imag:+.5g}i" for z in st["roots"][:4]))
        t, X = S.solve(history, args.t_end, h=args.h)
        tail = X[len(X) // 2:]
        print(f"  solved to t={t[-1]:g} with h={t[1] - t[0]:.4g}: final state {np.round(X[-1], 6)}, "
              f"late-time range {np.round(tail.min(0), 4)}..{np.round(tail.max(0), 4)}")
        per = dl.oscillation_period(t, X[:, 0])
        if per and np.ptp(tail[:, 0]) > 1e-6 * (1 + abs(tail[:, 0]).max()):
            print(f"  oscillation period ≈ {per:.6g}")
        if args.out:
            with open(args.out, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t"] + S.var_names)
                w.writerows(np.column_stack([t, X]).tolist())
            print(f"wrote {args.out}")
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 4))
            for i, n in enumerate(S.var_names):
                ax.plot(t, X[:, i], label=n)
            ax.set_xlabel("t"); ax.legend(); fig.tight_layout(); fig.savefig(args.plot, dpi=130)
            print(f"wrote {args.plot}")
        return 0
    if cmd == "heteroclinic":
        from . import heteroclinic as hc
        if args.may_leonard:
            a, b = _floats(args.may_leonard)
            sysm = hc.may_leonard(a, b)
            t, U = hc.integrate_log(sysm, _floats(args.x0), args.t_end, n_out=200000)
            X, names = np.exp(U), sysm.var_names
            print(f"May-Leonard alpha={a}, beta={b}: d ln(N1N2N3)/dt ≈ {np.polyfit(t[t > 200], U[t > 200].sum(1), 1)[0]:.4f}"
                  f" (theory -(alpha+beta-2) = {-(a + b - 2):.4f})")
        else:
            from .__main__ import load_column
            with open(args.csv) as fh:
                header = [h.strip() for h in fh.readline().split(",")]
            cols = args.columns.split(",") if args.columns else [h for h in header if h != args.time_column]
            t = load_column(args.csv, args.time_column)[0]
            X = np.column_stack([load_column(args.csv, c)[0] for c in cols])
            names = cols
        r = hc.analyze_dwell(t, X, radius=args.radius, skip=args.skip)
        print(r["verdict"])
        print("  saddles:", np.round(r["saddles"], 4).tolist())
        if r.get("rho_fit"):
            print("  dwell times:", np.round(r["durations"], 2).tolist())
            print("  successive ratios:", np.round(r["ratios"], 3).tolist())
            print(f"  next switch expected near t ≈ {r['next_switch_estimate']:.4g}")
        if args.may_leonard and r.get("cycle"):
            pr = hc.predicted_dwell_ratio(sysm, r["saddles"], r["cycle"])
            print(f"  ratio predicted from saddle eigenvalues: {pr['per_visit_ratio']:.4f} per visit "
                  f"(cycle {'attracting' if pr['attracting'] else 'repelling'})")
        if args.plot:
            hc.plot_dwell(t, X, r, args.plot, names=names)
            print(f"wrote {args.plot}")
        _dump(args.json, {k: v for k, v in r.items() if k != "episodes"})
        return 0
    if cmd == "driven":
        from . import driven as dr
        pr = _params(args.param)
        eqs = args.eq
        if args.pendulum or not eqs:
            eqs = dr.PENDULUM_EQS
            pr = {**dr.PENDULUM_TAYLOR, **pr}
            angle = [0]
        else:
            angle = None
        from .symbolic import ODESystem
        names = [ODESystem(eqs, {**pr, **({args.sweep.split('=')[0]: 0} if args.sweep else {})}).var_names][0]
        if args.angle:
            angle = [names.index(a) for a in args.angle.split(",")]
        var = names.index(args.var) if args.var else 0
        args.period = _floats(args.period)[0]
        if args.sweep:
            name, rng = args.sweep.split("=")
            a, b, n = rng.split(":")
            vals = np.linspace(float(a), float(b), int(n))
            r = dr.bifurcation_sweep(eqs, name, vals, _floats(args.x0), args.period, params=pr,
                                     n_transient=args.transient, n_keep=args.keep, steps_per_period=args.steps,
                                     angle_dims=angle, var=var)
            # summarise the period structure
            runs, prev = [], object()
            for v, p in zip(vals, r["periods"]):
                if p != prev:
                    runs.append([v, v, p]); prev = p
                else:
                    runs[-1][1] = v
            for lo, hi, p in runs:
                print(f"  {name} ∈ [{lo:.6g}, {hi:.6g}]: {'period ' + str(p) if p else 'no period <= 16 (chaotic, or still transient near a bifurcation)'}")
            if args.plot:
                dr.plot_sweep(r, args.plot, var=var)
                print(f"wrote {args.plot}")
            if args.csv:
                with open(args.csv, "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow([name, "period"] + [f"{names[var]}_{k}" for k in range(r["points"].shape[1])])
                    for v, p, P in zip(vals, r["periods"], r["points"][:, :, var]):
                        w.writerow([v, p or ""] + P.tolist())
                print(f"wrote {args.csv}")
        else:
            P = dr.stroboscopic(eqs, _floats(args.x0), args.period, n_transient=args.transient, n_keep=args.keep,
                                params=pr, steps_per_period=args.steps)
            per = dr.detect_period(P, angle_dims=angle)["period"]
            Pw = P.copy()
            for j in angle or []:
                Pw[:, j] = np.mod(Pw[:, j] + np.pi, 2 * np.pi) - np.pi
            print(f"  stroboscopic period: {per if per else 'aperiodic (chaotic or > 16)'}")
            print("  last section points:", np.round(Pw[-(per or 4):], 5).tolist())
        return 0
    if cmd == "returnmap":
        from . import driven as dr
        r = dr.peak_return_map(args.eq, _floats(args.x0), args.var, T=args.T, params=_params(args.param))
        print(f"  {len(r['z'])} maxima of {args.var} in [{r['range'][0]:.4f}, {r['range'][1]:.4f}]")
        if r["fixed_point"] is not None:
            print(f"  return-map fixed point {r['fixed_point']:.4f}, slope {r['slope_at_fixed_point']:.3f}"
                  f" ({'unstable' if abs(r['slope_at_fixed_point']) > 1 else 'stable'})")
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(r["zn"], r["zn1"], ".", ms=2, color="k")
            lim = r["range"]
            ax.plot(lim, lim, "-", color="tab:red", lw=0.8)
            ax.set_xlabel(f"{args.var}_n"); ax.set_ylabel(f"{args.var}_n+1"); fig.tight_layout(); fig.savefig(args.plot, dpi=130)
            print(f"wrote {args.plot}")
        return 0
    if cmd == "cycle":
        from . import driven as dr
        v = args.var if not args.var.isdigit() else int(args.var)
        r = dr.limit_cycle_period(args.eq, _floats(args.x0), var=v, params=_params(args.param), T_guess=args.T_guess)
        print(f"  period {r['period']:.8g} (std {r['std']:.2g} over {r['n']} cycles)" if r["period"] else "  no oscillation found")
        return 0
    raise SystemExit(f"unknown command {cmd}")
