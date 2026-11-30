"""Chance or chaos? Classify a scalar series as periodic, deterministic chaos, noise, or a mixture,
and say how predictable it is (Feldman, "Dynamical Systems and Chaos": Butterfly Effect and
Randomness units; Bandt-Pompe, Lempel-Ziv, Theiler surrogates).

    from chaoskit.chance import chance_or_chaos
    res = chance_or_chaos(x, dt=1/12, unit="years", name="sunspots")
    print(res["text"]); res["verdict"], res["confidence"], res["evidence"]

Pipeline (each step is reported):
 1. missing values (``series.prepare_series``), transient detection and trimming
    (``series.detect_transient``) and a drift check;
 2. exact periodicity (x_{n+p} = x_n) and the variance share of the best fixed-frequency
    harmonic fit (periodic component), plus slow geometric convergence to a cycle
    (critical slowing down: "looks period 4, is period 2");
 3. embedding (``embed.choose_tau`` / ``choose_m``) and, for map-like data, a polynomial
    return-map model whose Jacobian gives lambda directly;
 4. randomness/structure measures (``complexity``): permutation entropy, statistical
    complexity, forbidden ordinal patterns, block-entropy rate on a generating (1-D map)
    or median partition, LZ76 and zlib rates;
 5. determinism test: k-NN forecast error vs shuffled surrogates (any temporal structure?)
    and vs IAAFT surrogates (structure beyond a linear Gaussian process?), rank p-values;
    forbidden-pattern count vs the IAAFT surrogates;
 6. Kantz lambda1 and correlation dimension (``invariants``);
 7. verdict + confidence from the weighted evidence, and the predictability report
    (``predictability``): horizon from lambda, empirical k-NN horizon, ln(k)/lambda table.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import complexity as cx
from .embed import choose_m, choose_tau, embed
from .invariants import correlation_dimension, kantz_lyapunov
from .predictability import empirical_horizon, horizon_from_lambda, precision_gain, LN2
from .series import (cycle_convergence, detect_transient, prepare_series, stationarity_check)
from .surrogates import make_surrogates

PERIODIC_PART = 0.5   # variance share of a fixed-frequency fit that counts as a periodic component
PERIODIC_PURE = 0.97  # ... that counts as periodic outright

LABELS = {
    "periodic": "periodic",
    "periodic+noise": "periodic signal plus noise",
    "chaos": "deterministic chaos",
    "chaos+noise": "deterministic chaos with noise",
    "chaos+periodic": "chaotic with a strong periodic component (phase-coherent chaos or periodic forcing)",
    "white noise": "noise: no temporal structure (i.i.d.)",
    "linear noise": "noise: linearly correlated (coloured / red) noise, no nonlinear determinism",
    "nonlinear, not chaotic": "nonlinear structure without evidence of chaos (nonlinear stochastic process, "
                              "noisy nonlinear oscillator or quasi-periodic; no positive Lyapunov exponent)",
    "undetermined": "undetermined",
}


# ---------------------------------------------------------------------------
# periodicity
# ---------------------------------------------------------------------------


def period_mismatch(x, p_max=None):
    """Relative mismatch e(p) = rms(x_{n+p} - x_n) / (sqrt(2) std) for p = 1..p_max (1 = unrelated)."""
    x = np.asarray(x, float)
    N = len(x)
    p_max = p_max or int(min(max(N // 4, 2), 512))
    s = np.std(x) * math.sqrt(2) + 1e-300
    return np.array([np.sqrt(np.mean((x[p:] - x[:-p]) ** 2)) / s for p in range(1, p_max + 1)])


def exact_period(x, tol=1e-3, p_max=None):
    """Smallest p with e(p) < tol (and within 10x of the best p), else None."""
    e = period_mismatch(x, p_max)
    if e.size == 0 or e.min() >= tol:
        return None, e
    ok = np.nonzero((e < tol) & (e <= 10 * e.min() + 1e-12))[0]
    return int(ok[0]) + 1, e


def harmonic_fit(x, n_harmonics=10, pad=4, refine=41):
    """Best fixed-frequency periodic component: fundamental from the periodogram, refined by
    maximising the R^2 of a harmonic regression with up to ``n_harmonics`` harmonics.

    Returns dict(period (samples), frequency, r2 (variance share of the periodic part),
    fitted, residual). A global fit: a cycle whose period wanders (sunspots) scores low.
    """
    x = np.asarray(x, float)
    N = len(x)
    z = x - x.mean()
    n_fft = pad * N
    P = np.abs(np.fft.rfft(z * np.hanning(N), n_fft)) ** 2
    f = np.fft.rfftfreq(n_fft)
    P[f < 2.0 / N] = 0.0
    f0 = f[int(np.argmax(P))]
    t = np.arange(N)

    def fit(ff):
        cols = [np.ones(N)]
        for k in range(1, n_harmonics + 1):
            if k * ff < 0.5 - 1e-9:
                cols += [np.cos(2 * np.pi * k * ff * t), np.sin(2 * np.pi * k * ff * t)]
            elif abs(k * ff - 0.5) < 1e-9:
                cols.append(np.cos(np.pi * t))
        A = np.column_stack(cols)
        c, *_ = np.linalg.lstsq(A, z, rcond=None)
        fitted = A @ c
        return 1 - np.var(z - fitted) / (np.var(z) + 1e-300), fitted

    best = (-np.inf, None, f0)
    df = 1.0 / n_fft
    for ff in np.linspace(max(f0 - 2 * df, 1e-9), f0 + 2 * df, refine):
        r2, fitted = fit(ff)
        if r2 > best[0]:
            best = (r2, fitted, ff)
    r2, fitted, ff = best
    band = (f >= f0 / 1.25) & (f <= f0 * 1.25)
    band_power = float(P[band].sum() / (P.sum() + 1e-300))
    return {"period": float(1.0 / ff), "frequency": float(ff), "r2": float(max(r2, 0.0)),
            "band_power": band_power, "peak_period": float(1.0 / f0),
            "fitted": fitted + x.mean(), "residual": x - fitted - x.mean()}


# ---------------------------------------------------------------------------
# determinism test
# ---------------------------------------------------------------------------


def loo_nrmse(z, m, tau, h, k=4, theiler=None, n_query=3000, seed=0):
    """In-sample (leave-temporal-neighbours-out) k-NN forecast error, NRMSE at lead h.

    Every delay vector with a future h steps ahead is a query; its k nearest neighbours are
    taken from the whole series excluding |i - j| <= theiler (default m*tau, at least h), and
    their h-step images are averaged. Using all points (instead of one held-out block) cuts the
    variance of the statistic a lot for short records, which is what the surrogate test needs.
    """
    from scipy.spatial import cKDTree
    z = np.asarray(z, float)
    Y = embed(z, m, tau)
    last = np.arange(len(Y)) + (m - 1) * tau
    ok = last + h < len(z)
    Y, last = Y[ok], last[ok]
    n = len(Y)
    if n < 3 * k + 10:
        raise ValueError("series too short for the forecast test")
    w = int(theiler if theiler is not None else max(m * tau, h, 1))
    rng = np.random.default_rng(seed)
    q = np.arange(n) if n <= n_query else np.sort(rng.choice(n, n_query, replace=False))
    tree = cKDTree(Y)
    kk = min(n, k + 2 * w + 1)
    d, j = tree.query(Y[q], k=kk)
    valid = np.abs(j - q[:, None]) > w
    # first k valid neighbours per row
    csum = np.cumsum(valid, axis=1)
    use = valid & (csum <= k)
    cnt = use.sum(axis=1)
    targ = z[np.minimum(last[j] + h, len(z) - 1)]
    pred = np.where(cnt > 0, (targ * use).sum(axis=1) / np.maximum(cnt, 1), 0.0)
    truth = z[last[q] + h]
    good = cnt > 0
    return float(np.sqrt(np.mean((pred[good] - truth[good]) ** 2)) / (np.std(truth[good]) + 1e-300))


def determinism_test(z, m, tau, horizon=None, n_surrogates=19, seed=0, kinds=("shuffle", "iaaft"),
                     order=None):
    """Nonlinear-prediction determinism test against surrogate ensembles.

    For each null (``shuffle``: no temporal structure; ``iaaft``: linear Gaussian process
    through a monotone transform, same spectrum and histogram) the in-sample k-NN forecast
    NRMSE at ``horizon`` (default tau; ``loo_nrmse``) is compared with the same forecast on
    each surrogate.
    p = (rank + 1) / (n + 1), rank = number of surrogates forecast at least as well
    (one-sided; 19 surrogates give p = 0.05 at rank 0). ``passed`` needs rank 0 and z >= 2.
    The IAAFT ensemble also gives the null distribution of forbidden ordinal patterns.
    """
    z = np.asarray(z, float)
    h = int(horizon or max(1, tau))
    e0 = loo_nrmse(z, m, tau, h, seed=seed)
    d = order or cx.default_order(len(z) // max(tau, 1))
    fp0 = cx.forbidden_patterns(z, d, tau)["missing"]
    pe0 = cx.permutation_entropy(z, d, tau)
    out = {"horizon": h, "nrmse": e0, "m": m, "tau": tau, "n_surrogates": n_surrogates,
           "forbidden_data": fp0, "order": d}
    for kind in kinds:
        surrs = make_surrogates(z, n_surrogates, kind=kind, seed=seed + (1 if kind == "iaaft" else 2))
        es = np.array([loo_nrmse(s, m, tau, h, seed=seed) for s in surrs])
        rank = int(np.sum(es <= e0))
        sd = float(es.std(ddof=1)) if len(es) > 1 else 0.0
        zsc = float((es.mean() - e0) / (sd + 1e-12))
        r = {"surrogate_nrmse": es, "mean": float(es.mean()), "std": sd, "rank": rank,
             "p": (rank + 1) / (n_surrogates + 1), "z": zsc, "passed": bool(rank == 0 and zsc >= 2)}
        if kind == "iaaft":
            fps = np.array([cx.forbidden_patterns(s, d, tau)["missing"] for s in surrs])
            pes = np.array([cx.permutation_entropy(s, d, tau) for s in surrs])
            r["forbidden_surrogates"] = fps
            frank = int(np.sum(fps >= fp0))
            r["forbidden_p"] = (frank + 1) / (n_surrogates + 1)
            sd_f = float(fps.std(ddof=1)) if len(fps) > 1 else 0.0
            r["forbidden_z"] = float((fp0 - fps.mean()) / (sd_f + 1e-12)) if sd_f > 0 else (np.inf if fp0 > fps.max() else 0.0)
            # rank 0 alone is p = 1/(n+1); also require a clear margin so one extra missing
            # pattern in a heavily oversampled series does not count
            r["forbidden_excess"] = bool(frank == 0 and fp0 > fps.max() and r["forbidden_z"] >= 3)
            r["pe_surrogates"] = pes
            r["pe_data"] = pe0
            r["pe_p"] = (int(np.sum(pes <= pe0)) + 1) / (n_surrogates + 1)
        out[kind] = r
    return out


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------


def _jsonable_model(model):
    if model is None:
        return None
    return {k: v for k, v in model.items() if not callable(v)}


def chance_or_chaos(x, dt=1.0, unit=None, name="series", n_surrogates=19, seed=0, trim_transient=True,
                    max_n=20000, precision=None, tolerance=None, max_gap=None, out_dir=None,
                    plot=True, dimension=True, transform=None):
    """Classify a scalar series and report how predictable it is.

    Parameters
    ----------
    x : 1-D array-like (NaNs allowed: short gaps are interpolated, long ones cut).
    dt : sampling interval in ``unit`` (e.g. dt=1/12 with unit="years" for monthly data).
    precision : measurement uncertainty delta0 in the data's units (default: the data's
        resolution, i.e. the smallest step between distinct values).
    tolerance : forecast error you can live with (default: half the series' std).
    transform : None, "log", "log10", "sqrt", "diff" or "detrend", applied after gap handling
        (log for multiplicative data such as animal counts; diff/detrend for trends).
    max_n : longer series are cut to their last ``max_n`` samples for the heavy steps.

    Returns a dict with ``verdict`` (key of LABELS), ``label``, ``confidence`` (0-1) and
    ``confidence_label``, ``evidence`` (list of tests with values and which way they point),
    ``warnings``, ``predictability``, every intermediate number, and ``text``.
    """
    unit = unit or ("samples" if dt == 1.0 else "time units")
    warnings, notes = [], []
    raw = np.asarray(x, float).ravel()
    xc, prep = prepare_series(raw, max_gap=max_gap)
    notes += prep["notes"]
    if transform:
        xc = apply_transform(xc, transform)
        notes.append(f"analysed the {transform}-transformed series")
    res = {"name": name, "dt": dt, "unit": unit, "preprocessing": prep}

    # ---- transient ----
    tau0, _ = choose_tau((xc - xc.mean()) / xc.std()) if len(xc) >= 100 else (1, None)
    tr = detect_transient(xc, m=3 if tau0 > 1 else 2, tau=max(int(tau0), 1))
    res["transient"] = {k: v for k, v in tr.items() if k != "distances"}
    n_tr = tr["n_transient"] if trim_transient else 0
    if tr["warning"]:
        warnings.append(tr["warning"])
    elif n_tr:
        notes.append(f"trimmed a transient of {n_tr} samples ({n_tr * dt:.3g} {unit})")
    xs = xc[n_tr:]
    if len(xs) > max_n:
        notes.append(f"using the last {max_n} of {len(xs)} samples for the heavy steps")
        xs = xs[-max_n:]
    N = len(xs)
    res["N_used"] = N
    stat = stationarity_check(xs)
    res["stationarity"] = stat
    warnings += stat["warnings"]
    notes += stat.get("notes", [])
    mu, sd = float(xs.mean()), float(xs.std())
    if sd <= 1e-12 * max(1.0, abs(mu)):
        return _fixed_point_result(res, xc, n_tr, mu, dt, unit, warnings, notes)
    z = (xs - mu) / sd
    evidence = []

    def ev(test, value, favours, weight, text):
        evidence.append({"test": test, "value": value, "favours": favours, "weight": weight, "text": text})

    # ---- periodicity ----
    p_exact, mis = exact_period(z)
    res["period_mismatch_min"] = float(mis.min()) if mis.size else None
    conv = None
    looks_like = None
    if p_exact is not None:
        conv = cycle_convergence(xc, p_exact)
        # near-degenerate cycle: half-period mismatch small and still shrinking -> slow transient
        if p_exact % 2 == 0 and mis[p_exact // 2 - 1] < 0.2:
            c_half = cycle_convergence(xc, p_exact // 2)
            if c_half is not None:
                looks_like = p_exact
                p_exact = p_exact // 2
                conv = c_half
        res["periodic"] = {"period": p_exact, "mismatch": float(mis[p_exact - 1]),
                           "cycle": xs[-p_exact:].tolist() if p_exact <= 64 else None}
    hf = harmonic_fit(z) if N >= 16 else {"r2": 0.0, "period": np.nan, "residual": z, "fitted": z * 0}
    res["harmonic"] = {"period_samples": hf["period"], "period": hf["period"] * dt, "r2": hf["r2"],
                       "band_power": hf.get("band_power", 0.0)}
    cyc = hf.get("band_power", 0.0) >= 0.3 and hf["period"] < N / 3
    if conv is not None:
        mu_c = conv["multiplier"]
        res["convergence"] = conv
        conv_txt = (f"the approach to the period-{p_exact} cycle is geometric: perturbations shrink by "
                    f"|multiplier| = {mu_c:.4f} per cycle (e-folding time {conv['efold_samples']:.3g} samples)")
        if looks_like:
            warnings.append(f"LONG TRANSIENT: the record looks period {looks_like}, but the period-{looks_like // 2} "
                            f"mismatch is still shrinking ({conv_txt}). This is critical slowing down near a "
                            f"period-doubling: the attractor is period {looks_like // 2}; skip more samples "
                            f"(~{int(5 * conv['efold_samples'])} for 99% convergence) before believing a period")
        elif mu_c > 0.9:
            warnings.append("long transient: " + conv_txt + " (near a bifurcation)")
        else:
            notes.append(conv_txt)

    # ---- embedding ----
    if N >= 100:
        tau, tinfo = choose_tau(z)
        m_max = int(min(8, max(2, (N // 10) // max(tau, 1))))
        m, finfo = choose_m(z, tau, m_max=m_max, seed=seed)
    else:
        tau, tinfo, m, finfo = 1, {"rule": "short series: tau = 1"}, 2, {"plateau_warning": False, "rule": "short"}
        warnings.append(f"only {N} samples: surrogate tests and Lyapunov estimates are skipped")
    m = max(int(m), 1)
    res.update(tau=int(tau), m=m, tau_rule=tinfo["rule"], m_rule=finfo["rule"],
               fnn_plateau=bool(finfo.get("plateau_warning", False)))

    # ---- map model (map-like data only) ----
    map_model, lam_map, map_exact = None, None, False
    if tau == 1 and p_exact is None and N >= 100:
        fits = [cx.fit_return_map(xs, lags=lags) for lags in (1, 2, 3)]
        r2s = [f["r2_holdout"] for f in fits]
        # fewest lags that come within 0.002 of the best held-out R^2 (noise-aware model order)
        best_i = next(i for i, r in enumerate(r2s) if r >= max(r2s) - 0.002)
        if r2s[best_i] >= 0.8:
            map_model = fits[best_i]
            map_exact = r2s[best_i] > 0.9999
        if map_model is not None:
            spec = cx.poly_jacobian_lyapunov(xs, map_model)
            lam_map = float(spec[0])
            res["map_model"] = {"lags": map_model["lags"], "degree": map_model["degree"],
                                "r2_holdout": map_model["r2_holdout"], "exact": map_exact,
                                "lyapunov_spectrum_per_sample": spec,
                                "lambda_per_sample": lam_map, "lambda_bits_per_sample": lam_map / LN2}
            if map_exact:
                notes.append(f"the series is (numerically) a {map_model['lags']}-D map: a degree-{map_model['degree']} "
                             f"polynomial in {map_model['lags']} lag(s) predicts it with held-out R^2 "
                             f"{map_model['r2_holdout']:.6f}; lambda from its Jacobian = {lam_map:.4f} per sample "
                             f"({lam_map / LN2:.4f} bits)")
            else:
                notes.append(f"a noisy map model fits: degree-{map_model['degree']} polynomial in "
                             f"{map_model['lags']} lag(s), held-out R^2 {map_model['r2_holdout']:.3f} "
                             f"(~{1 - map_model['r2_holdout']:.0%} of the variance unexplained); lambda of its "
                             f"deterministic skeleton = {lam_map:.3f} per sample. Noise in the regressor biases this "
                             f"(usually low): treat it as an estimate")

    # ---- randomness profile ----
    d_pe = cx.default_order(N - 6 * tau)
    cuts, gen = None, None
    if map_model is not None and map_model["lags"] == 1 and map_exact:
        gen = cx.generating_partition_1d(xs, model=map_model)
        cuts = gen["cuts"] if gen["cuts"] else None
    prof = cx.randomness_profile(xs[-20000:], tau=tau, d=d_pe, cuts=cuts, seed=seed)
    prof["partition"] = ("generating (critical point of the fitted 1-D map)" if (gen and gen["generating"])
                         else "median split (not a generating partition: entropy rate is a lower bound "
                              "for chaos, and an estimate for noise)")
    prof["cuts"] = cuts if cuts is not None else [float(np.median(xs))]
    res["randomness"] = prof
    H, C = prof["permutation_entropy"], prof["complexity"]
    h_bits = prof["entropy_rate_bits"]
    lz = prof["lz76_rate_bits"]
    fpb = prof["forbidden"]

    # ---- exact periodic short-cut ----
    lam_k, kz, det, dims = None, None, None, None
    if p_exact is not None:
        verdict = "periodic"
        if looks_like:
            ev("repetition", float(mis[looks_like - 1]), ["periodic"], 3,
               f"x(n+{looks_like}) = x(n) to {mis[looks_like - 1]:.1e}, and the period-{p_exact} mismatch "
               f"({mis[p_exact - 1]:.1e}) is shrinking geometrically: period {p_exact} with a slow transient")
        else:
            ev("exact repetition", float(mis[p_exact - 1]), ["periodic"], 3,
               f"x(n+{p_exact}) = x(n) to a relative error of {mis[p_exact - 1]:.1e}")
        ev("entropy rate", lz, ["periodic"], 1, f"LZ76 entropy rate {lz:.3f} bits/symbol (periodic -> 0 as N grows)")
        if conv is not None:
            lam_cyc = math.log(conv["multiplier"]) / (p_exact)
            res["lambda_from_convergence_per_sample"] = lam_cyc
            ev("convergence multiplier", conv["multiplier"], ["periodic"], 1,
               f"perturbations shrink by {conv['multiplier']:.4f} per cycle: lambda = {lam_cyc:.4f} per sample "
               f"({lam_cyc / LN2:.3f} bits) < 0")
    else:
        verdict = None

    # ---- determinism + invariants ----
    if verdict is None and N >= 100:
        periodic_part = hf["r2"] >= PERIODIC_PART
        target = (hf["residual"] / (np.std(hf["residual"]) + 1e-300)) if periodic_part else z
        if periodic_part and hf["r2"] < PERIODIC_PURE:
            tau_r, _ = choose_tau(target)
            m_r, _ = choose_m(target, tau_r, m_max=int(min(8, max(2, (N // 10) // max(tau_r, 1)))), seed=seed)
            tau_t, m_t = int(tau_r), int(m_r)
        else:
            tau_t, m_t = tau, m
        if hf["r2"] < PERIODIC_PURE:
            det = determinism_test(target, m_t, tau_t, n_surrogates=n_surrogates, seed=seed, order=d_pe)
            res["determinism"] = det
            res["determinism_target"] = "residual after removing the periodic component" if periodic_part else "series"
        if N >= 500 and hf["r2"] < PERIODIC_PURE:
            try:
                kz = kantz_lyapunov(z, m, tau, dt, n_ref=1000, seed=seed)
                lam_k = kz["lambda1"]
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Kantz lambda1 failed: {exc}")
            if dimension:
                dims = {}
                theiler = max(m * tau, 10)
                for mm in range(m, m + 3):
                    if N - (mm - 1) * tau < 300:
                        continue
                    try:
                        r = correlation_dimension(embed(z, mm, tau), theiler=theiler, n_ref=min(1500, N), seed=seed)
                        dims[mm] = {"dim": float(r["dim"]), "span": float(r.get("plateau_span_decades", 0.0))}
                    except Exception:  # noqa: BLE001
                        pass
        res["kantz"] = None if kz is None else {"lambda1": lam_k, "lambdas": kz["lambdas"], "spread": kz["spread"]}
        res["dimension_by_m"] = dims

        lams = np.asarray(kz["lambdas"], float) if kz is not None else np.array([])
        kantz_ok = (lam_k is not None and np.isfinite(lam_k) and lam_k > 0 and lams.size
                    and np.all(lams[np.isfinite(lams)] > 0) and np.isfinite(kz["spread"])
                    and kz["spread"] <= 0.5 * abs(lam_k))
        lam_pos = (lam_map is not None and lam_map > 1e-3) or (lam_map is None and kantz_ok)
        lam_best = (lam_map / dt) if lam_map is not None else (lam_k if kantz_ok else None)
        res["lambda_per_time"] = lam_best
        res["lambda_source"] = ("fitted map Jacobian" if lam_map is not None else
                                "Kantz (data)" if kantz_ok else None)
        low_dim = False
        if dims:
            dv = np.array([v["dim"] for v in dims.values() if np.isfinite(v["dim"])])
            low_dim = bool(len(dv) >= 2 and np.ptp(dv) <= max(0.15 * np.mean(dv), 0.25)
                           and dv.max() < max(dims.keys()) - 0.75)
        res["dimension_saturates"] = low_dim

        if hf["r2"] >= PERIODIC_PURE:
            verdict = "periodic"
            ev("periodic component", hf["r2"], ["periodic"], 3,
               f"a fixed-frequency harmonic fit (period {hf['period'] * dt:.4g} {unit}) explains "
               f"{hf['r2']:.1%} of the variance")
        else:
            sh, ia = det["shuffle"], det["iaaft"]
            if periodic_part:
                ev("periodic component", hf["r2"], ["periodic+noise", "chaos+periodic"], 2,
                   f"a fixed-frequency harmonic fit (period {hf['period'] * dt:.4g} {unit}) explains "
                   f"{hf['r2']:.0%} of the variance; tests below are on the residual")
            else:
                ev("no dominant period", hf["r2"], ["chaos", "chaos+noise", "white noise", "linear noise",
                                                    "nonlinear, not chaotic"], 1,
                   f"the best fixed-frequency harmonic fit explains only {hf['r2']:.0%} of the variance")
            ev("vs shuffled surrogates", sh["p"],
               ["chaos", "chaos+noise", "linear noise", "nonlinear, not chaotic", "chaos+periodic"] if sh["passed"]
               else ["white noise", "periodic+noise"], 3,
               f"k-NN forecasts {det['horizon'] * dt:.3g} {unit} ahead: NRMSE {det['nrmse']:.3f} vs "
               f"{sh['mean']:.3f}+-{sh['std']:.3f} for {n_surrogates} shuffled copies (p = {sh['p']:.2f}"
               f"{', temporal structure' if sh['passed'] else ', no temporal structure'})")
            borderline = (not ia["passed"]) and ia["z"] >= 1.5
            ev("vs IAAFT surrogates", ia["p"],
               ["chaos", "chaos+noise", "nonlinear, not chaotic", "chaos+periodic"] if ia["passed"]
               else ["linear noise", "white noise", "periodic+noise"], 1.5 if borderline else 3,
               f"same forecast vs {n_surrogates} IAAFT surrogates (same spectrum and histogram): "
               f"{ia['mean']:.3f}+-{ia['std']:.3f}, p = {ia['p']:.2f}, z = {ia['z']:.1f}"
               f"{' -> nonlinear determinism' if ia['passed'] else ' -> explainable by a linear Gaussian process'}")
            if borderline:
                ev("borderline nonlinearity", ia["z"], ["chaos", "chaos+noise", "nonlinear, not chaotic",
                                                        "chaos+periodic"], 1.5,
                   f"the data forecast better than the average IAAFT surrogate (z = {ia['z']:.1f}) but not "
                   f"significantly (p = {ia['p']:.2f}): weak nonlinearity cannot be ruled out; more data or more "
                   f"surrogates would sharpen this")
            ev("forbidden ordinal patterns", det["forbidden_data"],
               ["chaos", "chaos+noise", "nonlinear, not chaotic", "chaos+periodic"] if ia["forbidden_excess"]
               else ["linear noise", "white noise", "periodic+noise"], 1,
               f"{det['forbidden_data']} of {math.factorial(det['order'])} order-{det['order']} patterns never occur "
               f"(IAAFT surrogates: {int(np.min(ia['forbidden_surrogates']))}-{int(np.max(ia['forbidden_surrogates']))}; "
               f"i.i.d. expectation {fpb['expected_missing_iid']:.2g})")
            if lam_map is not None:
                ev("lambda (fitted map)" if map_exact else "lambda (noisy map model)", lam_map, ["chaos", "chaos+noise"] if lam_map > 1e-3 else
               ["periodic", "periodic+noise", "linear noise", "nonlinear, not chaotic"], 2,
                   f"lambda = {lam_map:.4f} per sample ({lam_map / LN2:.4f} bits) from the fitted map's Jacobian")
            if kz is not None:
                if kantz_ok:
                    ev("Kantz lambda1", lam_k, ["chaos", "chaos+noise", "chaos+periodic", "linear noise"]
                       if not ia["passed"] else ["chaos", "chaos+noise", "chaos+periodic"], 1 if not ia["passed"] else 2,
                       f"Kantz lambda1 = {lam_k:.3g} per {unit.rstrip('s')} at every neighbourhood size"
                       + ("" if ia["passed"] else " (but a positive Kantz slope on data that fail the "
                          "surrogate test is the classic red-noise false positive: noise also makes "
                          "neighbours separate)"))
                else:
                    ev("Kantz lambda1", lam_k if lam_k is not None and np.isfinite(lam_k) else None,
                       ["white noise", "linear noise", "nonlinear, not chaotic", "periodic+noise"], 1,
                       "no clean, neighbourhood-independent positive Kantz slope")
            if dims:
                ev("correlation dimension", {k: round(v["dim"], 3) for k, v in dims.items()},
                   ["chaos", "chaos+noise", "chaos+periodic"] if low_dim else
                   ["white noise", "linear noise", "nonlinear, not chaotic", "periodic+noise", "chaos+noise"], 1,
                   ("D2 levels off at " if low_dim else "D2 keeps growing with m: ")
                   + ", ".join(f"m={k}: {v['dim']:.2f}" for k, v in dims.items()))
            ev("permutation entropy", H, ["white noise"] if H > 0.98 else
               ["chaos", "chaos+noise", "linear noise", "periodic+noise", "nonlinear, not chaotic", "chaos+periodic"], 0.5,
               f"normalised permutation entropy {H:.3f} (1 = all orderings equally likely), "
               f"statistical complexity {C:.3f}")

            # ---- decision tree ----
            if periodic_part:
                if ia["passed"] and (lam_pos or kantz_ok):
                    verdict = "chaos+periodic"
                else:
                    verdict = "periodic+noise"
            elif not sh["passed"]:
                verdict = "white noise"
            elif not ia["passed"]:
                # forbidden ordinal patterns beyond what IAAFT surrogates show = time asymmetry /
                # nonlinearity a linear Gaussian process cannot produce, even if forecasts are not better
                verdict = "nonlinear, not chaotic" if ia["forbidden_excess"] else "linear noise"
            elif lam_pos:
                noisy = ((det["nrmse"] > 0.3 and map_model is None) or res["fnn_plateau"]
                         or (map_model is not None and not map_exact))
                verdict = "chaos+noise" if noisy else "chaos"
                if noisy:
                    ev("noise level", det["nrmse"], ["chaos+noise"], 1,
                       f"forecast error {det['nrmse']:.2f} of the spread even {det['horizon']} step(s) ahead"
                       + (" and FNN plateaus above zero" if res["fnn_plateau"] else "")
                       + ": a deterministic core plus substantial noise")
            else:
                verdict = "nonlinear, not chaotic"
    if verdict is None:
        verdict = "undetermined"
        warnings.append("too short for the surrogate tests")

    # ---- confidence ----
    sup = sum(e["weight"] for e in evidence if verdict in e["favours"])
    tot = sum(e["weight"] for e in evidence)
    conf = sup / tot if tot > 0 else 0.0
    # a rank test with n surrogates cannot give p < 1/(n+1): never claim more than 1 - p_min
    if res.get("determinism"):
        conf = min(conf, 1.0 - 1.0 / (n_surrogates + 1))
    elif p_exact is not None:
        conf = min(conf, 0.99)
    penalty = 0.0
    if N < 1000:
        penalty += 0.15 if N >= 300 else 0.3
        warnings.append(f"N = {N} is short: confidence reduced" + (
            "; Kantz lambda and correlation dimension need >= 500 samples and were skipped" if N < 500 else ""))
    if tr.get("long"):
        penalty += 0.1
    if res.get("stationarity", {}).get("warnings"):
        penalty += 0.1
    conf = float(max(0.0, min(1.0, conf - penalty)))
    res["verdict"] = verdict
    res["label"] = LABELS[verdict]
    if verdict in ("linear noise", "nonlinear, not chaotic") and cyc:
        kind = ("noise-driven damped oscillator" if verdict == "linear noise" else
                "noisy nonlinear oscillator whose period and amplitude wander")
        res["label"] += (f", with a dominant ~{hf['peak_period'] * dt:.3g}-{unit.rstrip('s')} cycle "
                         f"({hf['band_power']:.0%} of the power within 25% of that period): consistent with a {kind}")
    res["confidence"] = conf
    res["confidence_label"] = "high" if conf >= 0.8 else "moderate" if conf >= 0.6 else "low"
    res["evidence"] = evidence

    # ---- predictability ----
    pred = {}
    lam_use = res.get("lambda_per_time")
    if verdict == "periodic" and conv is not None:
        lam_use = math.log(conv["multiplier"]) / (p_exact * dt)
    q = quantization_step(xs)
    if precision:
        delta0, src = float(precision), "given precision"
    elif q is not None:
        delta0, src = q, "data resolution (values are quantised in steps of this size)"
    else:
        delta0, src = 0.01 * sd, "assumed 1% of the spread; pass precision= for your instrument"
    tol = float(tolerance) if tolerance else 0.5 * sd
    pred["delta0"] = delta0
    pred["delta0_source"] = src
    pred["tolerance"] = tol
    pred["lambda_per_time"] = lam_use
    if lam_use is not None and np.isfinite(lam_use):
        hz = horizon_from_lambda(lam_use, delta0, tol, dt, unit)
        pred["horizon"] = hz
        pred["precision_gains"] = {f"{k:g}x": precision_gain(k, lam_use, dt, unit)["gain"]
                                   for k in (2, 10, 100, 1000, 1e6)}
    if verdict in ("periodic+noise", "chaos+periodic"):
        pred["periodic_share"] = hf["r2"]
        pred["error_floor_nrmse"] = math.sqrt(max(0.0, 1 - hf["r2"]))
    if verdict not in ("periodic",) and N >= 500:
        try:
            pred["empirical"] = empirical_horizon(z, m, tau, dt=dt, seed=seed)
        except ValueError as exc:
            notes.append(f"empirical horizon skipped: {exc}")
    res["predictability"] = pred

    # ---- entropy vs lambda (Pesin) ----
    if gen is not None and gen["generating"] and lam_map is not None:
        res["pesin"] = {"entropy_rate_bits": h_bits, "lambda_bits": lam_map / LN2,
                        "agree": bool(abs(h_bits - lam_map / LN2) < 0.1 * max(abs(lam_map / LN2), 0.1))}

    res["warnings"] = warnings
    res["notes"] = notes
    res["text"] = _text(res)
    if out_dir and plot:
        res["plot"] = plot_summary(res, xc, n_tr, z, out_dir)
    return res


def apply_transform(x, kind):
    x = np.asarray(x, float)
    if kind in ("log", "log10"):
        if np.any(x <= 0):
            shift = 1.0 if np.all(x >= 0) else 1.0 - x.min()
            x = x + shift
        return np.log(x) if kind == "log" else np.log10(x)
    if kind == "sqrt":
        return np.sqrt(np.clip(x, 0, None))
    if kind == "diff":
        return np.diff(x)
    if kind == "detrend":
        t = np.arange(len(x))
        return x - np.polyval(np.polyfit(t, x, 1), t)
    raise ValueError(f"unknown transform {kind!r}")


def quantization_step(x, max_unique_frac=0.5):
    """Grid step if the values sit on a regular grid (integer counts, rounded readings), else None."""
    u = np.unique(np.asarray(x, float))
    if len(u) < 3 or len(u) > max_unique_frac * len(x):
        return None
    d = np.diff(u)
    q = float(d.min())
    if q <= 0:
        return None
    k = d / q
    if np.mean(np.abs(k - np.round(k)) < 0.02) > 0.95:
        return q
    return None


def _fixed_point_result(res, xc, n_tr, mu, dt, unit, warnings, notes):
    """The series settles to a constant: report the fixed point and the contraction rate."""
    conv = cycle_convergence(xc, 1)
    ev = [{"test": "constant after transient", "value": mu, "favours": ["periodic"], "weight": 3,
           "text": f"after {n_tr} samples the series sits at x* = {mu:.6g} (a stable fixed point, period 1)"}]
    lam = None
    if conv is not None:
        lam = math.log(conv["multiplier"])
        ev.append({"test": "convergence multiplier", "value": conv["multiplier"], "favours": ["periodic"],
                   "weight": 1, "text": f"|x(n) - x*| shrinks by {conv['multiplier']:.4f} per step: lambda = "
                                        f"{lam:.4f} per sample ({lam / LN2:.3f} bits)"})
        res["convergence"] = conv
        res["lambda_from_convergence_per_sample"] = lam
    res.update(verdict="periodic", label="periodic (fixed point)", confidence=0.99, confidence_label="high",
               evidence=ev, periodic={"period": 1, "mismatch": 0.0, "cycle": [mu]}, N_used=len(xc) - n_tr,
               tau=1, m=1, randomness=None, harmonic=None,
               predictability={"lambda_per_time": None if lam is None else lam / dt},
               warnings=warnings, notes=notes)
    L = [f"{res['name']}: PERIODIC (FIXED POINT)  (confidence 0.99, high)",
         f"Settles to x* = {mu:.6g} after {n_tr} samples ({n_tr * dt:.3g} {unit})."]
    L += [f"  [+] {e['text']}" for e in ev]
    L.append("Predictability: perfect once settled; perturbations decay (lambda < 0).")
    res["text"] = "\n".join(L)
    return res


def _fmt_time(v, unit):
    if v is None or not np.isfinite(v):
        return "unbounded"
    return f"{v:.3g} {unit}"


def _text(res):
    u = res["unit"]
    L = [f"{res['name']}: {res['label'].upper()}  (verdict '{res['verdict']}', confidence "
         f"{res['confidence']:.2f}, {res['confidence_label']})"]
    tr = res["transient"]["n_transient"]
    L.append(f"N = {res['N_used']} used, dt = {res['dt']:g} {u}; transient trimmed: {tr} samples; "
             f"tau = {res['tau']}, m = {res['m']}.")
    if "periodic" in res:
        p = res["periodic"]["period"]
        L.append(f"Period {p} samples ({p * res['dt']:.4g} {u})"
                 + (f": cycle {np.round(res['periodic']['cycle'], 5).tolist()}" if res["periodic"]["cycle"] and p <= 8 else "")
                 + ".")
    L.append("Evidence:")
    for e in res["evidence"]:
        mark = "+" if res["verdict"] in e["favours"] else "-"
        L.append(f"  [{mark}] {e['test']}: {e['text']}")
    r = res["randomness"]
    L.append(f"Randomness: permutation entropy {r['permutation_entropy']:.3f} (order {r['order']}), complexity "
             f"{r['complexity']:.3f}, {r['forbidden']['missing']}/{r['forbidden']['possible']} forbidden patterns; "
             f"block-entropy rate {r['entropy_rate_bits']:.3f} bits/symbol on a {r['partition']}; "
             f"LZ76 {r['lz76_rate_bits']:.3f} bits/symbol; zlib/shuffled {r['zlib']['ratio_to_shuffled']:.3f}.")
    if "pesin" in res:
        ps = res["pesin"]
        L.append(f"Pesin check: entropy rate {ps['entropy_rate_bits']:.3f} bits vs lambda {ps['lambda_bits']:.3f} bits "
                 f"per iterate ({'agree' if ps['agree'] else 'DISAGREE'}).")
    pr = res["predictability"]
    lam = pr.get("lambda_per_time")
    L.append("Predictability:")
    if lam is not None and np.isfinite(lam):
        if lam > 0:
            L.append(f"  lambda = {lam:.4g} per {u.rstrip('s')} ({lam / LN2:.4g} bits); errors double every "
                     f"{LN2 / lam:.3g} {u}.")
            hz = pr["horizon"]
            L.append(f"  from delta0 = {pr['delta0']:.3g} ({pr['delta0_source']}) to tolerance "
                     f"{pr['tolerance']:.3g}: horizon {_fmt_time(hz['horizon'], u)}.")
            g = pr["precision_gains"]
            L.append(f"  measuring 10x better buys {g['10x']:.3g} {u}; 100x buys {g['100x']:.3g}; "
                     f"a million-fold buys {g['1e+06x']:.3g} {u} (ln(k)/lambda).")
        else:
            L.append(f"  lambda = {lam:.4g} per {u.rstrip('s')} <= 0: perturbations decay; forecasts are limited by "
                     f"noise and drift, not by sensitive dependence.")
    elif res["verdict"] == "periodic":
        L.append("  periodic: forecast by repeating the cycle, good indefinitely (limited only by noise and by "
                 "drift of the period).")
    elif res["verdict"] in ("white noise", "linear noise"):
        L.append("  no dynamical horizon: for noise the best forecast is the mean (white) or a linear model "
                 "(coloured), and its skill decays with the autocorrelation.")
    else:
        L.append("  no trustworthy positive lambda, so no butterfly-effect horizon can be quoted; use the "
                 "empirical forecast horizon below.")
    if "periodic_share" in pr:
        L.append(f"  the periodic part ({pr['periodic_share']:.0%} of the variance, period "
                 f"{res['harmonic']['period']:.4g} {u}) can be extrapolated for as long as its phase and period "
                 f"hold; the rest is unpredictable beyond a few steps, so the best long-range forecast error is "
                 f"about {pr['error_floor_nrmse']:.2f} of the spread.")
    emp = pr.get("empirical")
    if emp:
        if np.isfinite(emp["horizon"]):
            L.append(f"  empirical: k-NN forecast error reaches {emp['threshold']} of the spread after "
                     f"{emp['horizon']:.3g} {u} (one-step error {emp['nrmse_1']:.2f}).")
        else:
            L.append(f"  empirical: k-NN forecast error stays below {emp['threshold']} of the spread at every lead "
                     f"time tested (one-step {emp['nrmse_1']:.2f}).")
    if res["warnings"]:
        L.append("Warnings:")
        L += [f"  ! {w}" for w in res["warnings"]]
    if res["notes"]:
        L.append("Notes:")
        L += [f"  - {n}" for n in res["notes"]]
    return "\n".join(L)


def plot_summary(res, x_clean, n_tr, z, out_dir):
    """Four-panel summary PNG: series (transient shaded), return/delay plot, forecast error vs
    lead time with surrogate bands, ordinal-pattern distribution."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    t = np.arange(len(x_clean)) * res["dt"]
    a = ax[0, 0]
    a.plot(t, x_clean, lw=0.5, color="0.2")
    if n_tr:
        a.axvspan(t[0], t[n_tr - 1], color="tab:orange", alpha=0.25, label=f"transient ({n_tr})")
        a.legend(loc="upper right", fontsize=8)
    a.set_xlabel(res["unit"])
    a.set_title(f"{res['name']}  ->  {res['verdict']} ({res['confidence']:.2f})")
    a = ax[0, 1]
    tau = res["tau"]
    a.plot(z[:-tau], z[tau:], ".", ms=1.5, alpha=0.5, color="tab:blue")
    a.set_xlabel("x(n)")
    a.set_ylabel(f"x(n+{tau})")
    a.set_title("delay / return plot")
    a = ax[1, 0]
    emp = res["predictability"].get("empirical")
    if emp:
        a.plot(emp["times"], emp["nrmse"], "o-", ms=3, label="data (k-NN)")
        a.axhline(emp["threshold"], ls=":", color="0.5")
    det = res.get("determinism")
    if det:
        for kind, col in (("shuffle", "tab:red"), ("iaaft", "tab:green")):
            r = det[kind]
            a.errorbar([det["horizon"] * res["dt"]], [r["mean"]], yerr=[2 * r["std"]], fmt="s", color=col,
                       label=f"{kind} surrogates (p={r['p']:.2f})")
    a.set_xscale("log")
    a.set_xlabel(f"lead time ({res['unit']})")
    a.set_ylabel("NRMSE")
    a.legend(fontsize=8)
    a.set_title("forecast error vs lead time")
    a = ax[1, 1]
    r = res["randomness"]
    p, _ = cx.ordinal_distribution(z, r["order"], r["tau"])
    a.bar(np.arange(len(p)), np.sort(p)[::-1], width=1.0, color="tab:purple")
    a.axhline(1.0 / len(p), color="k", ls="--", lw=0.8, label="uniform (white noise)")
    a.set_yscale("log")
    a.set_xlabel(f"order-{r['order']} ordinal patterns, ranked")
    a.set_ylabel("probability")
    a.set_title(f"PE={r['permutation_entropy']:.3f}, C={r['complexity']:.3f}, "
                f"forbidden {r['forbidden']['missing']}/{r['forbidden']['possible']}")
    a.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, f"{res['name']}_chance.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
