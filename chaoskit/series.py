"""Real-data front end: load a scalar time series, handle missing values, find and trim transients.

load_series(path, column=None, ...)
    CSV / TSV / semicolon / whitespace-separated text (header or not), .npy, .npz.
    ``column`` is a header name or 0-based index; default = first numeric column that is
    not an obvious time/index column. Missing markers (empty, NA, NaN, ``missing=``
    values such as SILSO's -1) become NaN. An optional ``time_column`` gives dt.

prepare_series(x, max_gap=...)
    Interpolate short NaN gaps (linear), keep the longest clean stretch when a gap is
    too long, and report exactly what was done.

detect_transient(x)
    Distance of each early delay vector to the set visited in the second half of the
    series ("is this point already on the attractor?"). Points far from that set form
    the transient; the end is where the off-attractor fraction drops for good.
    Also measures slow geometric convergence (critical slowing down) so a long
    transient can be flagged even when it is not trimmed.
"""
from __future__ import annotations

import csv
import io
import os

import numpy as np
from scipy.spatial import cKDTree

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "?", "missing", "--"}
TIME_NAMES = {"t", "time", "date", "year", "yr", "month", "day", "index", "idx", "rownames", "", "decimal_year",
              "fracyear", "timestamp", "datetime"}


def _isnum(s):
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


def _sniff_rows(text):
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("empty file")
    sample = "\n".join(lines[:50])
    for delim in [",", ";", "\t", "|"]:
        counts = [ln.count(delim) for ln in lines[:50]]
        if min(counts) > 0 and len(set(counts)) <= 2:
            return [[c.strip() for c in r] for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)], delim
    del sample
    return [ln.split() for ln in lines], "whitespace"


def load_series(path, column=None, time_column=None, missing=None, return_info=False):
    """Load one numeric column from a text or numpy file.

    Parameters
    ----------
    path : file path (.csv, .tsv, .txt, .dat, .npy, .npz, anything text-like).
    column : header name or 0-based index; None = first numeric non-time column.
    time_column : optional name/index of a time column; its median spacing becomes ``dt``.
    missing : extra values to treat as missing (e.g. [-1] for SILSO sunspots, [-999]).

    Returns (x, name) or, with return_info=True, (x, name, info) where info has
    dt (or None), n_missing, delimiter, header, columns.
    """
    ext = os.path.splitext(str(path))[1].lower()
    info = {"path": str(path), "dt": None}
    if ext in (".npy", ".npz"):
        arr = np.load(path, allow_pickle=False)
        name = "x"
        if ext == ".npz":
            keys = list(arr.keys())
            if column is not None and str(column) in keys:
                key = str(column)
            else:
                key = keys[int(column)] if column is not None and _isnum(column) else keys[0]
            arr, name, column = arr[key], str(key), None
        arr = np.asarray(arr, float)
        if arr.ndim == 2:
            j = int(column) if column is not None else 0
            x, name = arr[:, j], f"{name}[:, {j}]"
        else:
            x = arr.ravel()
        info.update(delimiter=None, header=None, columns=1 if arr.ndim == 1 else arr.shape[1])
    else:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
        rows, delim = _sniff_rows(text)
        first = rows[0]
        header = None
        if not all(_isnum(c) or c.lower() in MISSING_TOKENS for c in first):
            header = [c.strip().strip('"') for c in first]
            rows = rows[1:]
        ncol = max(len(r) for r in rows)
        info.update(delimiter=delim, header=header, columns=ncol)

        def col_index(c):
            if c is None:
                return None
            if header and str(c) in header:
                return header.index(str(c))
            if _isnum(c):
                return int(c)
            raise ValueError(f"column {c!r} not found; header is {header}")

        def numeric_fraction(j):
            vals = [r[j] for r in rows[:200] if len(r) > j]
            return np.mean([_isnum(v) for v in vals]) if vals else 0.0

        j = col_index(column)
        if j is None:
            cands = [k for k in range(ncol) if numeric_fraction(k) > 0.8]
            if not cands:
                raise ValueError("no numeric column found")
            j = cands[0]
            # skip an obvious time/index column when another numeric column exists
            if len(cands) > 1:
                for k in cands:
                    nm = header[k].lower() if header and k < len(header) else None
                    v = np.array([float(r[k]) for r in rows[:200] if len(r) > k and _isnum(r[k])])
                    monotone = len(v) > 3 and (np.all(np.diff(v) > 0))
                    if (nm is not None and nm in TIME_NAMES) or (nm is None and monotone):
                        continue
                    j = k
                    break
        vals = []
        for r in rows:
            s = r[j].strip().strip('"') if len(r) > j else ""
            vals.append(float(s) if _isnum(s) else np.nan)
        x = np.array(vals, float)
        name = header[j] if header and j < len(header) and header[j] else f"col{j}"
        tj = col_index(time_column) if time_column is not None else None
        if tj is not None:
            tv = np.array([float(r[tj]) if len(r) > tj and _isnum(r[tj]) else np.nan for r in rows])
            d = np.diff(tv[np.isfinite(tv)])
            if d.size:
                info["dt"] = float(np.median(d))
                info["time_irregularity"] = float(np.std(d) / (abs(np.median(d)) + 1e-300))
    for mv in (missing or []):
        x[x == float(mv)] = np.nan
    info["n_missing"] = int(np.sum(~np.isfinite(x)))
    info["column_index"] = None if ext in (".npy", ".npz") else j
    if return_info:
        return x, name, info
    return x, name


def prepare_series(x, max_gap=None, min_length=50):
    """Handle missing values. Returns (clean_x, report).

    Gaps (runs of NaN/inf) up to ``max_gap`` samples are filled by linear interpolation
    (default: 3 samples or 0.5% of N, whichever is larger). If a longer gap exists the
    longest stretch without one is kept instead: interpolating across a long hole
    invents dynamics. Leading/trailing NaNs are dropped.
    """
    x = np.asarray(x, float).ravel()
    n0 = len(x)
    rep = {"n_input": n0, "n_missing": int(np.sum(~np.isfinite(x))), "interpolated": 0,
           "segment": (0, n0), "long_gaps": [], "notes": []}
    if max_gap is None:
        max_gap = max(3, int(0.005 * n0))
    rep["max_gap"] = int(max_gap)
    ok = np.isfinite(x)
    if not ok.any():
        raise ValueError("series has no finite values")
    # find NaN runs
    runs = []
    i = 0
    while i < n0:
        if not ok[i]:
            j = i
            while j < n0 and not ok[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    long_runs = [(a, b) for a, b in runs if (b - a) > max_gap and a > 0 and b < n0]
    # split at long gaps and at leading/trailing NaNs; keep the longest piece
    cuts = [0] + [v for a, b in long_runs for v in (a, b)] + [n0]
    pieces = [(cuts[k], cuts[k + 1]) for k in range(0, len(cuts), 2)]
    best = max(pieces, key=lambda p: np.sum(ok[p[0]:p[1]]))
    a, b = best
    seg_ok = ok[a:b]
    idx = np.nonzero(seg_ok)[0]
    a, b = a + idx[0], a + idx[-1] + 1
    y = x[a:b].copy()
    bad = ~np.isfinite(y)
    if bad.any():
        t = np.arange(len(y))
        y[bad] = np.interp(t[bad], t[~bad], y[~bad])
    rep["interpolated"] = int(bad.sum())
    rep["segment"] = (int(a), int(b))
    rep["long_gaps"] = [(int(p), int(q)) for p, q in long_runs]
    if long_runs:
        rep["notes"].append(f"{len(long_runs)} gap(s) longer than {max_gap} samples; kept the longest clean "
                            f"stretch [{a}, {b}) of {n0} samples instead of interpolating across them")
    if rep["interpolated"]:
        rep["notes"].append(f"linearly interpolated {rep['interpolated']} missing sample(s) in short gaps")
    if a > 0 or b < n0:
        if not long_runs:
            rep["notes"].append(f"dropped {a} leading and {n0 - b} trailing missing samples")
    if len(y) < min_length:
        raise ValueError(f"only {len(y)} usable samples after handling missing values")
    if np.std(y) == 0:
        raise ValueError("constant series")
    rep["n_output"] = len(y)
    return y, rep


def _delay(x, m, tau):
    n = len(x) - (m - 1) * tau
    return np.column_stack([x[i * tau: i * tau + n] for i in range(m)])


def cycle_convergence(x, p, min_points=4):
    """Geometric convergence of a period-p orbit: fits |x_{n+p} - x_n| ~ C mu^(n/p).

    Returns dict(multiplier=|mu| per cycle, efold_samples, r2) or None when the mismatch
    is not decaying cleanly (noise, chaos, or already converged to round-off).
    For a fixed point (p=1) of a 1-D map, |mu| = |f'(x*)| and log2|mu| is the Lyapunov
    exponent in bits per iterate; for a p-cycle, log|mu|/p per iterate.
    """
    x = np.asarray(x, float)
    if len(x) <= p + min_points:
        return None
    e = np.abs(x[p:] - x[:-p])
    scale = np.std(x) + 1e-300
    floor = 1e-11 * max(scale, float(np.max(np.abs(x))), 1e-300)
    n = np.arange(len(e))
    # decaying part only: stop at round-off; fit only the linear regime (mismatch small vs the
    # size of the orbit), so the early nonlinear approach does not bias the multiplier
    stop = np.nonzero(e <= floor * 1e2)[0]
    end = int(stop[0]) if stop.size else len(e)
    lin = e < 0.05 * max(np.ptp(x[-max(4 * p, 20):]), scale)
    slopes, r2s = [], []
    for ph in range(p):
        ii = n[ph:end:p]
        ii = ii[lin[ii]]
        if len(ii) < min_points:
            continue
        le = np.log(e[ii])
        A = np.column_stack([ii / p, np.ones(len(ii))])
        c, *_ = np.linalg.lstsq(A, le, rcond=None)
        pred = A @ c
        ss = np.sum((le - le.mean()) ** 2)
        r2 = 1 - np.sum((le - pred) ** 2) / ss if ss > 0 else 0.0
        slopes.append(c[0])
        r2s.append(r2)
    if not slopes:
        return None
    s, r2 = float(np.median(slopes)), float(np.median(r2s))
    if not (s < -1e-4 and r2 > 0.9):
        return None
    mu = float(np.exp(s))
    return {"multiplier": mu, "efold_samples": float(p / -s), "r2": r2,
            "lyapunov_per_sample": float(s / p)}


def detect_transient(x, ref_frac=0.5, m=3, tau=1, factor=3.0, window=None, rel_floor=1e-3):
    """Find a non-stationary start: early points that are not yet on the attractor.

    Each delay vector (m, tau) before the reference block (the last ``ref_frac`` of the
    series) is compared with its nearest neighbour inside the reference block. The
    threshold is ``factor`` x the 99th percentile of nearest-neighbour distances within
    the reference block itself (plus a floor of ``rel_floor`` x its spread, so an exactly
    periodic tail still has a finite threshold). The transient ends where the fraction of
    off-attractor points in a sliding window drops below 0.2 and never again rises above 0.5.

    Returns dict(n_transient, distances, threshold, window, long, warning).
    """
    x = np.asarray(x, float)
    N = len(x)
    n_ref0 = int(N * (1 - ref_frac))
    Y = _delay(x, m, tau)
    if len(Y) < 40 or n_ref0 < 10:
        return {"n_transient": 0, "distances": np.array([]), "threshold": np.nan, "window": 0,
                "long": False, "warning": None}
    ref = Y[n_ref0:]
    head = Y[:n_ref0]
    tree = cKDTree(ref)
    d_head, _ = tree.query(head, k=1)
    # null distribution: distance from on-attractor points that are NOT in a reference set
    # to that set. Split the reference block in two halves and query one against the other
    # (half-size set -> distances a bit larger -> conservative threshold). This captures the
    # gaps between strands of a sparsely sampled attractor, which a within-set nearest
    # neighbour distance would not.
    half = len(ref) // 2
    if half >= 10:
        d_null, _ = cKDTree(ref[half:]).query(ref[:half], k=1)
    else:
        d_null = np.array([0.0])
    spread = float(np.std(ref[:, 0])) + 1e-300
    thr = factor * float(np.quantile(d_null, 0.99)) + rel_floor * spread
    exceed = (d_head > thr).astype(float)
    if window is None:
        window = int(np.clip(N // 200, 5, 50))
    if exceed.sum() == 0:
        n_tr = 0
    else:
        k = np.ones(window) / window
        s = np.convolve(exceed, k, mode="full")[:len(exceed)]  # trailing mean ending at i
        # last time the trailing window is mostly off-attractor
        hi = np.nonzero(s > 0.5)[0]
        if hi.size == 0:
            n_tr = 0
        else:
            n_tr = int(hi[-1]) + 1
            # extend to the last individual exceedance within the following window
            tail_ex = np.nonzero(exceed[n_tr:n_tr + window])[0]
            if tail_ex.size:
                n_tr += int(tail_ex[-1]) + 1
    n_tr = int(min(n_tr + (m - 1) * tau if n_tr else 0, n_ref0))
    out = {"n_transient": n_tr, "distances": d_head, "threshold": thr, "window": window,
           "fraction": n_tr / N, "long": False, "warning": None}
    if n_tr >= 0.4 * N:
        out["long"] = True
        out["warning"] = (f"transient occupies {n_tr} of {N} samples: the series may never settle "
                          f"(drift / non-stationarity) or needs a much longer record")
    elif n_tr > max(100, 0.1 * N):
        out["long"] = True
        out["warning"] = (f"long transient: the first {n_tr} samples ({n_tr / N:.0%}) are off the "
                          f"final attractor and were trimmed")
    return out


def stationarity_check(x, n_blocks=4):
    """Cheap drift check: block means/stds relative to the whole series, and a linear trend's R^2."""
    x = np.asarray(x, float)
    N = len(x)
    s = np.std(x) + 1e-300
    blocks = np.array_split(x, n_blocks)
    means = np.array([b.mean() for b in blocks])
    stds = np.array([b.std() for b in blocks])
    t = np.arange(N)
    c = np.polyfit(t, x, 1)
    r2 = 1 - np.var(x - np.polyval(c, t)) / (s ** 2)
    out = {"block_means": (means - x.mean()) / s, "block_std_ratio": stds / s,
           "trend_r2": float(r2), "warnings": []}
    out["notes"] = []
    if r2 > 0.5:
        out["warnings"].append(f"a linear trend explains {r2:.0%} of the variance: detrend or difference "
                               f"before reading the verdict (trends mimic long memory and low entropy)")
    elif r2 > 0.2:
        out["notes"].append(f"a linear trend explains {r2:.0%} of the variance (can happen by chance in a short "
                            f"record of a slowly switching system; check with a longer record)")
    if np.max(stds) / (np.min(stds) + 1e-300) > 3:
        out["warnings"].append("variance changes by more than 3x between quarters of the record "
                               "(non-stationary amplitude)")
    return out
