"""CLI: python -m chaoskit <command> ...

  analyze       chaos-detection pipeline on one CSV column
  phaseplane    fixed points / classification / nullclines / conserved quantities of an ODE
  blowup        finite-time blow-up of a 1-D flow
  continue      equilibrium continuation + bifurcations (or --map period doubling)
  dde           delay differential equation: solve + linear stability
  heteroclinic  heteroclinic-cycle detection in a trajectory CSV (or May-Leonard demo)
  driven        stroboscopic map / bifurcation sweep of a forced system
  returnmap     successive-maxima return map (Lorenz map)
  cycle         period of an attracting oscillation
  chance        chance or chaos: periodic / chaos / noise / mixture verdict + predictability (v0.3)
  complexity    permutation entropy, complexity, forbidden patterns, block/LZ/zlib entropy rates
  horizon       prediction horizon ln(tol/delta0)/lambda and what k-fold better precision buys
  feigenbaum    Feigenbaum delta from bifurcation points / a map / measured values, with tension
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np


def load_column(path, column=None):
    """Read one numeric column from a CSV. ``column`` is a header name or a 0-based index.

    Without a header, columns are addressed by index. Default: the first numeric column.
    """
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
    if not rows:
        raise SystemExit(f"{path}: empty file")

    def isnum(s):
        try:
            float(s)
            return True
        except ValueError:
            return False

    header = None if all(isnum(c) for c in rows[0] if c.strip()) else [c.strip() for c in rows[0]]
    data = rows[1:] if header else rows
    if column is None:
        j = 0
        if header:
            for j0 in range(len(header)):
                if all(isnum(r[j0]) for r in data[:20] if len(r) > j0):
                    j = j0
                    break
    elif header and column in header:
        j = header.index(column)
    else:
        try:
            j = int(column)
        except ValueError:
            raise SystemExit(f"column {column!r} not found; header is {header}")
    vals = []
    for r in data:
        try:
            vals.append(float(r[j]))
        except (ValueError, IndexError):
            vals.append(np.nan)
    name = header[j] if header else f"col{j}"
    return np.array(vals), name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chaoskit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="run the chaos-detection pipeline on one CSV column")
    a.add_argument("csv")
    a.add_argument("--column", default=None, help="header name or 0-based index (default: first numeric)")
    a.add_argument("--dt", type=float, default=1.0, help="sampling interval")
    a.add_argument("--out", default="chaoskit_out", help="output directory for plots and report")
    a.add_argument("--name", default=None)
    a.add_argument("--surrogates", type=int, default=19)
    a.add_argument("--surrogate-kind", default="iaaft", choices=["iaaft", "phase", "aaft", "shuffle"])
    a.add_argument("--seed", type=int, default=0)
    from .cli_dynamics import add_parsers, run
    from . import cli_chance
    add_parsers(sub)
    cli_chance.add_parsers(sub)
    args = ap.parse_args(argv)
    if args.cmd in cli_chance.COMMANDS:
        return cli_chance.run(args)
    if args.cmd != "analyze":
        return run(args)

    from .analyze import analyze, to_jsonable

    x, col = load_column(args.csv, args.column)
    name = args.name or os.path.splitext(os.path.basename(args.csv))[0] + f"_{col}"
    res = analyze(x, dt=args.dt, name=name, out_dir=args.out, n_surrogates=args.surrogates,
                  surrogate=args.surrogate_kind, seed=args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{name}_report.txt"), "w") as fh:
        fh.write(res["verdict_text"] + "\n")
    slim = {k: v for k, v in res.items() if k not in ("mi_curve",)}
    with open(os.path.join(args.out, f"{name}_result.json"), "w") as fh:
        json.dump(to_jsonable(slim), fh, indent=1)
    print(res["verdict_text"])
    print(f"\nplots and report in {os.path.abspath(args.out)} ({res['timing']['total']:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
