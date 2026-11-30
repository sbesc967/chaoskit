"""analyze(x, dt, name): the full observer-problem pipeline with due diligence (B12-B19, B25).

MI -> tau, FNN -> m, embed, correlation dimension (with saturation over m),
Kantz lambda1, k-NN prediction skill vs a surrogate ensemble, and a due-
diligence block (tau/m perturbation, downsampling, split halves, N vs K^d,
FNN plateau). Returns a dict and a plain-English verdict. Scaling regions are
chosen automatically, so the saved plots are part of the result: look at them.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .embed import choose_m, choose_tau, embed
from .invariants import correlation_dimension, kantz_lyapunov
from .predict import skill_vs_horizon
from .surrogates import make_surrogates


def _d2(x, m, tau, theiler, n_ref, seed):
    Y = embed(x, m, tau)
    r = correlation_dimension(Y, theiler=theiler, n_ref=n_ref, seed=seed)
    return r


def _lam(x, m, tau, dt, seed, n_ref=1000):
    return kantz_lyapunov(x, m, tau, dt, n_ref=n_ref, seed=seed)


def _rel(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return np.inf
    return abs(a - b) / abs(b)


def _f(v):
    return None if v is None or not np.isfinite(v) else float(v)


def analyze(x, dt=1.0, name="series", out_dir=None, m_max=8, n_surrogates=19,
            surrogate="iaaft", seed=0, plots=True, n_ref=2000, verbose=False):
    """Run the full pipeline on a scalar, evenly sampled series.

    Parameters
    ----------
    x : 1-D array. NaNs are dropped; the series is standardised internally.
    dt : sampling interval (sets the time unit of lambda1 and horizons).
    name : used in plot file names and the report.
    out_dir : where PNG plots go (created). None -> no plots.
    n_surrogates : size of the surrogate ensemble for the prediction test
        (19 gives a one-sided rank test at p = 0.05).
    surrogate : "iaaft" (default), "phase", "aaft" or "shuffle".

    Returns a dict with tau, m, D2, lambda1, prediction, due_diligence, warnings,
    evidence, verdict ("strong" / "weak" / "none"), verdict_text, plots, timing.
    """
    t_start = time.time()
    timing = {}
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    N = len(x)
    if N < 500:
        raise ValueError("need at least ~500 samples for any of this to mean something")
    raw_mean, raw_std = float(np.mean(x)), float(np.std(x))
    if raw_std == 0:
        raise ValueError("constant series")
    z = (x - raw_mean) / raw_std
    res = {"name": name, "N": N, "dt": dt, "mean": raw_mean, "std": raw_std}

    # 1. tau by mutual information
    tau, tinfo = choose_tau(z)
    res["tau"], res["tau_rule"], res["mi_curve"] = tau, tinfo["rule"], tinfo["mi"]
    # 2. m by false nearest neighbours
    m_max_eff = int(min(m_max, max(2, (N // 10) // max(tau, 1))))
    m, finfo = choose_m(z, tau, m_max=m_max_eff, seed=seed)
    res["m"], res["fnn"] = m, finfo
    timing["tau_m"] = time.time() - t_start
    theiler = max(m * tau, 10)
    res["theiler"] = theiler

    # 3. correlation dimension with saturation over m
    t0 = time.time()
    dims = {}
    for mm in range(max(1, m - 1), m + 3):
        if (N - (mm - 1) * tau) < 200:
            continue
        dims[mm] = _d2(z, mm, tau, theiler, n_ref, seed)
    res["dimension_by_m"] = dims
    D2 = dims[m]["dim"]
    res["D2"] = _f(D2)
    timing["dimension"] = time.time() - t0

    # 4. Kantz lambda1
    t0 = time.time()
    kz = _lam(z, m, tau, dt, seed, n_ref=1500)
    res["kantz"] = kz
    res["lambda1"] = _f(kz["lambda1"])
    timing["lyapunov"] = time.time() - t0

    # 5. prediction skill vs surrogates
    t0 = time.time()
    horizons = np.unique(np.r_[1, np.round(np.geomspace(1, max(10 * tau, 10), 12)).astype(int)])
    horizons = horizons[horizons < N // 20]
    h_test = int(max(1, tau))
    if h_test not in horizons:
        horizons = np.unique(np.r_[horizons, h_test])
    pr = skill_vs_horizon(z, m, tau, horizons, seed=seed)
    surrs = make_surrogates(z, n_surrogates, kind=surrogate, seed=seed + 1)
    S = np.array([skill_vs_horizon(s, m, tau, horizons, seed=seed)["nrmse"] for s in surrs])
    hi = int(np.nonzero(horizons == h_test)[0][0])
    e0 = float(pr["nrmse"][hi])
    es = S[:, hi]
    rank = int(np.sum(es <= e0))  # number of surrogates doing at least as well
    zscore = float((es.mean() - e0) / (es.std(ddof=1) + 1e-12))
    p_value = (rank + 1) / (n_surrogates + 1)
    res["prediction"] = {"horizons": horizons, "nrmse": pr["nrmse"], "skill": pr["skill"],
                         "surrogate_nrmse": S, "surrogate_kind": surrogate, "test_horizon": h_test,
                         "nrmse_at_test": e0, "surrogate_nrmse_at_test_mean": float(es.mean()),
                         "surrogate_nrmse_at_test_std": float(es.std(ddof=1)),
                         "z": zscore, "rank": rank, "p_value": p_value,
                         "skill_at_test": float(1 - e0 ** 2)}
    timing["prediction"] = time.time() - t0

    # 6. due diligence (B25)
    t0 = time.time()
    variants = [{"variant": f"baseline (tau={tau}, m={m})", "tau": tau, "m": m, "N": N, "dt": dt,
                 "D2": _f(D2), "lambda1": _f(kz["lambda1"])}]

    def run_variant(label, xx, mm, tt, ddt):
        if len(xx) - (mm - 1) * tt < 300 or mm < 1 or tt < 1:
            return
        th = max(mm * tt, 10)
        try:
            d = _d2(xx, mm, tt, th, min(n_ref, 1500), seed)["dim"]
        except Exception:  # noqa: BLE001
            d = np.nan
        try:
            lam = _lam(xx, mm, tt, ddt, seed, n_ref=800)["lambda1"]
        except Exception:  # noqa: BLE001
            lam = np.nan
        variants.append({"variant": label, "tau": tt, "m": mm, "N": len(xx), "dt": ddt,
                         "D2": _f(d), "lambda1": _f(lam)})

    dtau = max(1, int(round(0.25 * tau)))
    run_variant(f"tau-{dtau}", z, m, tau - dtau, dt)
    run_variant(f"tau+{dtau}", z, m, tau + dtau, dt)
    if m > 1:
        run_variant("m-1", z, m - 1, tau, dt)
    run_variant("m+1", z, m + 1, tau, dt)
    for fct in (4, 9):
        zz = z[::fct]
        if len(zz) < 500:
            continue
        tt, _ = choose_tau(zz)
        run_variant(f"keep 1 of {fct}", zz, m, tt, dt * fct)
    half = N // 2
    run_variant("first half", z[:half], m, tau, dt)
    run_variant("second half", z[half:], m, tau, dt)

    def stable(row, key, tol):
        return _rel(row[key], variants[0][key]) <= tol

    checks = []
    for r in variants[1:]:
        # m-1 is allowed to under-embed; downsampling to 1 of 9 is a stress test
        r["D2_stable"] = bool(stable(r, "D2", 0.20))
        r["lambda1_stable"] = bool(stable(r, "lambda1", 0.30))
        checks += [r["D2_stable"], r["lambda1_stable"]]
    frac_stable = float(np.mean(checks)) if checks else np.nan
    # data length: N vs K^d
    d_eff = max(1, math.ceil(D2)) if np.isfinite(D2) else m
    length = {"d_used": d_eff, "N": N, "K_effective": N ** (1.0 / d_eff),
              "N_needed_K3": 3 ** d_eff, "N_needed_K10": 10 ** d_eff,
              "N_needed_K10_for_m": 10 ** m}
    if N < 3 ** d_eff:
        length["status"] = "insufficient"
    elif N < 10 ** max(d_eff, m):
        length["status"] = "marginal"
    else:
        length["status"] = "ok"
    res["due_diligence"] = {"variants": variants, "fraction_stable": frac_stable, "data_length": length,
                            "fnn_plateau": bool(finfo["plateau_warning"])}
    timing["due_diligence"] = time.time() - t0

    # 7. evidence and verdict
    ev, reasons, caveats = {}, [], []
    p = res["prediction"]
    signif = p["rank"] == 0 and p["p_value"] <= 0.05 + 1e-12
    ev["nonlinear_determinism"] = 2 if (signif and zscore >= 3) else 1 if signif else 0
    if ev["nonlinear_determinism"]:
        reasons.append(f"k-NN forecasts {h_test * dt:.3g} time units ahead beat all {n_surrogates} {surrogate} "
                       f"surrogates (NRMSE {e0:.3f} vs {es.mean():.3f}+-{es.std(ddof=1):.3f}, z={zscore:.1f}, "
                       f"p={p['p_value']:.2f})")
    else:
        reasons.append(f"forecasts are no better than {surrogate} surrogates that share the spectrum "
                       f"and amplitude distribution (NRMSE {e0:.3f} vs {es.mean():.3f}+-{es.std(ddof=1):.3f}, "
                       f"{rank} of {n_surrogates} surrogates did as well): no sign of nonlinear determinism")
    short_skill = float(p["skill"][0])
    if short_skill < 0.2:
        caveats.append(f"one-step forecast skill is only {short_skill:.2f} (1 = perfect, 0 = guessing the mean)")

    dvals = {k: v["dim"] for k, v in dims.items() if k >= m}
    dv = np.array([v for v in dvals.values() if np.isfinite(v)])
    span = dims[m]["plateau_span_decades"]
    saturates = (len(dv) >= 2 and np.ptp(dv) <= max(0.15 * np.mean(dv), 0.25)
                 and np.isfinite(D2)
                 and dv.max() < max(dvals.keys()) - 0.75     # not just tracking the embedding dimension
                 and span >= 0.4)
    ev["low_dimension"] = 1 if saturates else 0
    if saturates:
        reasons.append(f"correlation dimension {D2:.2f} levels off as m grows "
                       f"({', '.join(f'm={k}: {v:.2f}' for k, v in sorted(dvals.items()))}) over "
                       f"{span:.1f} decades of eps")
    else:
        reasons.append("correlation dimension does not settle to a low value as m grows "
                       f"({', '.join(f'm={k}: {v:.2f}' for k, v in sorted(dvals.items()))})")
    lam = kz["lambda1"]
    lams = np.asarray(kz["lambdas"], float)
    lam_ok = (np.isfinite(lam) and lam > 0 and np.all(lams[np.isfinite(lams)] > 0)
              and np.isfinite(kz["spread"]) and kz["spread"] <= 0.5 * abs(lam))
    ev["positive_lyapunov"] = 1 if lam_ok else 0
    if lam_ok:
        reasons.append(f"Kantz lambda1 = {lam:.3g} per time unit, positive and consistent across "
                       f"{len(lams)} neighbourhood sizes (range {np.nanmin(lams):.3g} to {np.nanmax(lams):.3g})")
    elif not np.isfinite(lam):
        reasons.append("Kantz S(Delta) shows no linear stretching region (neighbours are already "
                       "as far apart as random points), so no lambda1 could be fitted")
    else:
        reasons.append(f"Kantz lambda1 = {lam:.3g} is not a clean, eps-independent positive slope "
                       f"(per-eps values {', '.join(f'{v:.3g}' for v in lams)})")
    ev["stable_under_diligence"] = 1 if (np.isfinite(frac_stable) and frac_stable >= 0.7) else 0
    unstable = [f"{r['variant']} ({'D2' if not r['D2_stable'] else ''}{'/' if not r['D2_stable'] and not r['lambda1_stable'] else ''}{'lambda1' if not r['lambda1_stable'] else ''})"
                for r in variants[1:] if not (r["D2_stable"] and r["lambda1_stable"])]
    if ev["stable_under_diligence"]:
        reasons.append(f"estimates hold within tolerance in {frac_stable:.0%} of due-diligence checks")
    else:
        reasons.append(f"estimates move under due diligence (stable in only {frac_stable:.0%} of checks)")
    if unstable:
        caveats.append("changed under: " + ", ".join(unstable))
    penalty = 0
    if finfo["plateau_warning"]:
        penalty += 1
        caveats.append(f"FNN plateaus at {100 * np.min(finfo['fnn']):.0f}% instead of falling to ~0: suspect noise (denoise and redo)")
    if length["status"] != "ok":
        if length["status"] == "insufficient":
            penalty += 1
        caveats.append(f"data length: N={N} vs K^d with d={d_eff}, m={m} is {length['status']} "
                       f"(10^{max(d_eff, m)} = {10 ** max(d_eff, m):,} points would be comfortable)")
    score = sum(ev.values()) - penalty
    if ev["nonlinear_determinism"] == 0:
        verdict = "none"
    elif ev["nonlinear_determinism"] == 2 and score >= 4 and ev["low_dimension"] and ev["positive_lyapunov"]:
        verdict = "strong"
    else:
        verdict = "weak"
    res["evidence"] = ev
    res["score"] = score
    res["verdict"] = verdict
    res["reasons"] = reasons
    res["caveats"] = caveats
    text = [f"{name}: evidence of low-dimensional chaos: {verdict.upper()}.",
            f"Embedding: tau = {tau} samples ({tau * dt:.3g} time units, {tinfo['rule']}), m = {m} ({finfo['rule']}).",
            "Reasons:"] + [f"  - {r}" for r in reasons]
    if caveats:
        text += ["Caveats:"] + [f"  - {c}" for c in caveats]
    text.append("Scaling regions were picked automatically; check the dimension and Lyapunov plots before trusting the numbers.")
    res["verdict_text"] = "\n".join(text)

    # 8. plots
    res["plots"] = {}
    if out_dir and plots:
        t0 = time.time()
        from . import plotting

        os.makedirs(out_dir, exist_ok=True)
        res["plots"]["embedding"] = plotting.plot_embedding(res, z, out_dir, name)
        res["plots"]["dimension"] = plotting.plot_dimension(res, out_dir, name)
        res["plots"]["lyapunov"] = plotting.plot_lyapunov(res, out_dir, name)
        res["plots"]["prediction"] = plotting.plot_prediction(res, out_dir, name)
        res["plots"]["diligence"] = plotting.plot_diligence(res, out_dir, name)
        timing["plots"] = time.time() - t0
    timing["total"] = time.time() - t_start
    res["timing"] = timing
    if verbose:
        print(res["verdict_text"])
    return res


def to_jsonable(obj):
    """Convert an analyze() result (numpy arrays etc.) to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
