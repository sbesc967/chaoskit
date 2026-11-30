"""Command-line front ends for the chance-or-chaos tools (v0.3).

  chance      classify a series (periodic / chaos / noise / mixtures) + predictability report
  complexity  permutation entropy, statistical complexity, forbidden patterns, block-entropy,
              LZ76 and zlib entropy rates of a series
  horizon     prediction horizon and the ln(k)/lambda table, from a lambda or from data
  feigenbaum  Feigenbaum delta from bifurcation points (with errors), from a map, or a
              weighted combination of measured deltas with the tension vs 4.669201609

Every data command reads CSV / TSV / ';' / whitespace text or .npy/.npz (``--column`` = header
name or 0-based index; ``--missing -1`` adds missing-value markers; ``--time-column`` sets dt),
prints a human report and writes the full result with ``--json``.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np


def _load_args(p):
    p.add_argument("file", help="CSV/TSV/text/.npy/.npz time series")
    p.add_argument("--column", default=None, help="header name or 0-based index (default: first numeric, non-time)")
    p.add_argument("--time-column", default=None, help="time column; its median spacing becomes dt")
    p.add_argument("--missing", action="append", type=float, default=[],
                   help="extra missing-value marker (repeatable), e.g. --missing -1 for SILSO")
    p.add_argument("--dt", type=float, default=None, help="sampling interval (overrides --time-column)")
    p.add_argument("--unit", default=None, help="time unit label, e.g. years, s, days")
    p.add_argument("--transform", choices=["log", "log10", "sqrt", "diff", "detrend"], default=None)
    p.add_argument("--json", default=None, help="write the full result as JSON here")


def add_parsers(sub):
    p = sub.add_parser("chance", help="chance or chaos: classify a series and report its predictability")
    _load_args(p)
    p.add_argument("--name", default=None)
    p.add_argument("--surrogates", type=int, default=19, help="surrogates per null (19 -> p = 0.05 at rank 0)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", type=float, default=None, help="measurement uncertainty delta0 (data units)")
    p.add_argument("--tolerance", type=float, default=None, help="acceptable forecast error (default std/2)")
    p.add_argument("--no-trim", action="store_true", help="do not trim a detected transient")
    p.add_argument("--max-gap", type=int, default=None, help="longest NaN run to interpolate (samples)")
    p.add_argument("--out", default=None, help="directory for the summary PNG")

    p = sub.add_parser("complexity", help="ordinal-pattern, symbolic and compression entropy measures")
    _load_args(p)
    p.add_argument("--order", type=int, default=None, help="ordinal pattern length d (default: 5 d! < N rule)")
    p.add_argument("--tau", type=int, default=1, help="delay between pattern elements (samples)")
    p.add_argument("--symbols", type=int, default=2, help="quantile symbols when no --cuts / --generating")
    p.add_argument("--cuts", default=None, help="comma-separated partition cut points")
    p.add_argument("--generating", action="store_true",
                   help="cut at the critical point(s) of a fitted 1-D return map (generating partition)")
    p.add_argument("--blocks", type=int, default=6, help="print block frequencies up to this length (binary)")

    p = sub.add_parser("horizon", help="prediction horizon: T = ln(tol/delta0)/lambda and ln(k)/lambda")
    p.add_argument("file", nargs="?", help="optional data file: estimates lambda (Kantz) and the k-NN horizon")
    p.add_argument("--column", default=None)
    p.add_argument("--missing", action="append", type=float, default=[])
    p.add_argument("--lambda", dest="lam", type=float, default=None, help="largest Lyapunov exponent per time unit")
    p.add_argument("--bits", action="store_true", help="--lambda is in bits (log2) instead of nats")
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--unit", default=None)
    p.add_argument("--delta0", type=float, default=None, help="initial error / measurement precision")
    p.add_argument("--tolerance", type=float, default=None, help="largest acceptable error")
    p.add_argument("--factors", default="2,10,100,1000,1e6", help="precision improvement factors")
    p.add_argument("--json", default=None)

    p = sub.add_parser("feigenbaum", help="Feigenbaum delta from bifurcation points or measured deltas")
    p.add_argument("--points", default=None, help="comma-separated bifurcation parameters r1,r2,r3,...")
    p.add_argument("--sigmas", default=None, help="their uncertainties (one value or one per point)")
    p.add_argument("--measurements", default=None,
                   help="measured deltas as value:sigma,value:sigma,... (combined by weighted mean)")
    p.add_argument("--map", default=None, help="1-D map, e.g. \"x' = r*x**2*(1-x)\": compute its doubling points")
    p.add_argument("--vary", default="r")
    p.add_argument("--range", default=None, help="start:stop of the parameter (start in the period-1 regime)")
    p.add_argument("--x0", type=float, default=0.5)
    p.add_argument("--doublings", type=int, default=5)
    p.add_argument("--mc", type=int, default=0, help="Monte Carlo samples to check error propagation")
    p.add_argument("--json", default=None)


def _write_json(path, obj):
    from .analyze import to_jsonable
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(to_jsonable(obj), fh, indent=1)
        print(f"\nJSON written to {os.path.abspath(path)}")


def _load(args):
    from .series import load_series
    x, name, info = load_series(args.file, column=args.column, time_column=getattr(args, "time_column", None),
                                missing=args.missing, return_info=True)
    dt = args.dt if args.dt is not None else (info["dt"] or 1.0)
    return x, name, info, dt


def run(args):
    if args.cmd == "chance":
        from .chance import chance_or_chaos
        x, col, info, dt = _load(args)
        name = args.name or (os.path.splitext(os.path.basename(args.file))[0] + f"_{col}")
        unit = args.unit or ("samples" if dt == 1.0 else "time units")
        res = chance_or_chaos(x, dt=dt, unit=unit, name=name, n_surrogates=args.surrogates, seed=args.seed,
                              trim_transient=not args.no_trim, precision=args.precision,
                              tolerance=args.tolerance, max_gap=args.max_gap, out_dir=args.out,
                              transform=args.transform)
        print(res["text"])
        if res.get("plot"):
            print(f"\nplot: {os.path.abspath(res['plot'])}")
        res["input"] = info
        _write_json(args.json, res)
        return 0

    if args.cmd == "complexity":
        from . import complexity as cx
        from .series import prepare_series
        from .chance import apply_transform
        x, col, info, dt = _load(args)
        x, prep = prepare_series(x)
        if args.transform:
            x = apply_transform(x, args.transform)
        d = args.order or cx.default_order(len(x) - 6 * args.tau)
        cuts = [float(c) for c in args.cuts.split(",")] if args.cuts else None
        gen = None
        if args.generating:
            gen = cx.generating_partition_1d(x)
            cuts = gen["cuts"] or None
        prof = cx.randomness_profile(x, tau=args.tau, d=d, cuts=cuts, n_symbols=args.symbols)
        s = cx.symbolize(x[::args.tau], cuts=cuts, n_symbols=args.symbols)
        a = prof["alphabet"]
        print(f"{col}: N = {len(x)}" + (f" ({'; '.join(prep['notes'])})" if prep["notes"] else ""))
        print(f"  permutation entropy (d={d}, tau={args.tau}): {prof['permutation_entropy']:.4f}  "
              f"[1 = white noise]; statistical complexity C_JS = {prof['complexity']:.4f}")
        fp = prof["forbidden"]
        print(f"  forbidden patterns: {fp['missing']} of {fp['possible']} never seen "
              f"(i.i.d. noise of this length would miss ~{fp['expected_missing_iid']:.2g})")
        part = (f"cuts {np.round(cuts, 6).tolist()}" if cuts is not None else f"{args.symbols} quantile symbols")
        if gen is not None:
            part += f" ({gen['reason']})"
        print(f"  symbolic partition: {part}")
        er = prof["block_entropy"]
        print("  block entropies H_k (bits): " + ", ".join(f"{h:.3f}" for h in er["H"]))
        print("  entropy-rate estimates h_k: " + ", ".join(f"{h:.3f}" for h in er["h"])
              + f"  -> {er['estimate']:.4f} bits/symbol")
        print(f"  LZ76 entropy rate: {prof['lz76_rate_bits']:.4f} bits/symbol; zlib: "
              f"{prof['zlib']['bits_per_symbol']:.3f} bits/symbol, {prof['zlib']['ratio_to_shuffled']:.3f} of a "
              f"shuffled copy")
        if a == 2:
            for k in range(1, min(args.blocks, 4) + 1):
                f = cx.block_frequencies(s, k, 2)
                print(f"  length-{k} block frequencies (2^-{k} = {2 ** -k:.4f} for a fair coin): "
                      + " ".join(f"{v:.4f}" for v in f))
        prof["partition_info"] = None if gen is None else {k: v for k, v in gen.items() if k != "model"}
        _write_json(args.json, prof)
        return 0

    if args.cmd == "horizon":
        from .predictability import horizon_from_lambda, precision_gain, empirical_horizon, LN2
        unit = args.unit or ("samples" if args.dt == 1.0 else "time units")
        out = {}
        lam = args.lam
        if lam is not None and args.bits:
            lam *= LN2
        z = None
        if args.file:
            from .series import load_series, prepare_series
            from .embed import choose_tau, choose_m
            from .invariants import kantz_lyapunov
            x, col = load_series(args.file, column=args.column, missing=args.missing)
            x, _ = prepare_series(x)
            sd = float(np.std(x))
            z = (x - x.mean()) / sd
            tau, _ = choose_tau(z)
            m, _ = choose_m(z, tau)
            if lam is None:
                kz = kantz_lyapunov(z, m, tau, args.dt, n_ref=1000)
                lam = kz["lambda1"]
                out["kantz"] = {"lambda1": lam, "lambdas": kz["lambdas"], "m": m, "tau": tau}
                print(f"Kantz lambda1 = {lam:.4g} per {unit.rstrip('s')} (per-eps {np.round(kz['lambdas'], 4).tolist()}, "
                      f"m = {m}, tau = {tau}). Check it is positive and eps-independent before trusting it.")
            emp = empirical_horizon(z, m, tau, dt=args.dt)
            out["empirical"] = emp
            print(f"k-NN forecasts: one-step NRMSE {emp['nrmse_1']:.3f}; NRMSE reaches {emp['threshold']} after "
                  f"{emp['horizon']:.4g} {unit}" + (f"; error growth rate {emp['growth_rate']:.3g} per "
                                                    f"{unit.rstrip('s')}" if np.isfinite(emp['growth_rate']) else ""))
            if args.delta0 is None:
                args.delta0 = 0.01 * sd
                print(f"(delta0 not given: using 1% of the spread = {args.delta0:.4g})")
            if args.tolerance is None:
                args.tolerance = 0.5 * sd
        if lam is None:
            raise SystemExit("give --lambda or a data file")
        out["lambda"] = lam
        print(f"lambda = {lam:.5g} per {unit.rstrip('s')} = {lam / LN2:.5g} bits; doubling time "
              f"{LN2 / lam if lam > 0 else math.inf:.4g} {unit}")
        if args.delta0 and args.tolerance:
            h = horizon_from_lambda(lam, args.delta0, args.tolerance, args.dt, unit)
            out["horizon"] = h
            print(f"horizon from delta0 = {args.delta0:g} to tolerance {args.tolerance:g}: {h['horizon']:.4g} {unit}"
                  + (f" ({h['note']})" if "note" in h else ""))
        rows = []
        for k in [float(v) for v in args.factors.split(",")]:
            g = precision_gain(k, lam, args.dt, unit)
            rows.append(g)
            print(f"  {k:>10g}x better measurement buys {g['gain']:.4g} {unit}")
        out["gains"] = rows
        _write_json(args.json, out)
        return 0

    if args.cmd == "feigenbaum":
        from . import feigenbaum as fb
        out = {}
        if args.map:
            if not args.range:
                raise SystemExit("--map needs --range start:stop")
            a, b = [float(v) for v in args.range.split(":")[:2]]
            r = fb.map_thresholds(args.map, args.vary, a, [args.x0], b, n_doublings=args.doublings)
            out["map"] = {"thresholds": r["thresholds"], "deltas": r["deltas"]}
            print("doubling points: " + ", ".join(f"{v:.8f}" for v in r["thresholds"]))
            print("delta_n: " + ", ".join(f"{v:.4f}" for v in r["deltas"]) + f"   (delta = {fb.DELTA:.9f})")
        if args.points:
            pts = [float(v) for v in args.points.split(",")]
            sig = None
            if args.sigmas:
                sv = [float(v) for v in args.sigmas.split(",")]
                sig = sv[0] if len(sv) == 1 else sv
            r = fb.estimate_deltas(pts, sig, n_mc=args.mc)
            out["points"] = r
            for i, (d, s) in enumerate(zip(r["deltas"], r["sigmas"]), start=1):
                extra = f" +- {s:.4f}  ({(d - fb.DELTA) / s:+.1f} sigma vs delta)" if s > 0 else ""
                mc = (f"  [MC 68%: {r['mc_interval_68'][i - 1][0]:.4f} .. {r['mc_interval_68'][i - 1][1]:.4f}]"
                      if "mc_interval_68" in r else "")
                print(f"delta_{i} = {d:.4f}{extra}{mc}")
            if sig is not None and len(r["deltas"]) > 1:
                cov = r["covariance"]
                rho = cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]) if cov[0, 0] > 0 and cov[1, 1] > 0 else 0
                print(f"(consecutive estimates share points: correlation {rho:+.2f}; do not average them as independent)")
        if args.measurements:
            vals, sigs = [], []
            for item in args.measurements.split(","):
                v, s = item.split(":")
                vals.append(float(v))
                sigs.append(float(s))
            r = fb.combine(vals, sigs)
            out["combined"] = r
            print(fb.summarize(r))
        if not out:
            raise SystemExit("give --points, --measurements or --map")
        _write_json(args.json, out)
        return 0
    raise SystemExit(f"unknown command {args.cmd}")


COMMANDS = ("chance", "complexity", "horizon", "feigenbaum")
