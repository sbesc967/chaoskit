"""Randomness and structure measures: how much new information does each sample carry?

Ordinal patterns (Bandt & Pompe 2002)
    ``ordinal_distribution``, ``permutation_entropy`` (normalised to [0, 1]),
    ``statistical_complexity`` (Rosso et al. 2007 Jensen-Shannon complexity C_JS) and
    ``forbidden_patterns`` (Amigo et al.: deterministic maps never produce some orderings;
    finite i.i.d. noise misses only ~ d! exp(-N/d!) of them by chance).
    ``complexity_entropy_bounds`` gives the C_min / C_max curves of the C-H plane.

Symbolic dynamics (Feldman, "Randomness?" videos 52-55)
    ``fit_return_map`` (polynomial x_{n+1} = f(x_n), held-out R^2) and
    ``generating_partition_1d`` (cut at the critical points of the fitted map: the
    generating partition of a unimodal map), ``symbolize``, ``block_entropies`` and
    ``entropy_rate`` (h_k = H_k - H_{k-1} in bits/symbol, with a finite-sample cap on k).
    For a 1-D map with a generating partition, h = lambda (Pesin) in bits.

Compression
    ``lz76_complexity`` / ``lz_entropy_rate`` (Lempel-Ziv 1976, Kaspar-Schuster counting;
    rate c log2 n / n, which converges to the entropy rate) and ``zlib_entropy_rate``
    (bits per symbol after deflate, reported relative to a shuffled copy, so the
    compressor's overhead cancels).
"""
from __future__ import annotations

import math
import zlib
from itertools import permutations

import numpy as np

# ---------------------------------------------------------------------------
# Ordinal patterns
# ---------------------------------------------------------------------------


def default_order(n, d_max=7, d_min=3, per_pattern=5):
    """Largest d with d! <= n / per_pattern (the usual 5 d! < N rule), clipped to [3, 7]."""
    d = d_min
    while d < d_max and math.factorial(d + 1) * per_pattern <= n:
        d += 1
    return d


def ordinal_patterns(x, d=4, tau=1):
    """Integer code (Lehmer rank of the argsort) of each length-d ordinal pattern."""
    x = np.asarray(x, float)
    n = len(x) - (d - 1) * tau
    if n <= 0:
        raise ValueError("series too short for this order/delay")
    W = np.column_stack([x[i * tau: i * tau + n] for i in range(d)])
    # stable sort: exact ties (periodic or quantised data) are ordered by time
    order = np.argsort(W, axis=1, kind="stable")
    # Lehmer code -> rank in [0, d!)
    code = np.zeros(n, dtype=np.int64)
    for i in range(d):
        smaller = np.sum(order[:, i + 1:] < order[:, i:i + 1], axis=1)
        code = code * (d - i) + smaller
    return code


def ordinal_distribution(x, d=4, tau=1):
    codes = ordinal_patterns(x, d, tau)
    counts = np.bincount(codes, minlength=math.factorial(d))
    return counts / counts.sum(), counts


def _shannon(p):
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def permutation_entropy(x, d=None, tau=1, normalize=True):
    """Bandt-Pompe permutation entropy. 1 = every ordering equally likely (white noise),
    0 = a single monotone pattern. Normalised by ln d!."""
    x = np.asarray(x, float)
    d = d or default_order(len(x))
    p, _ = ordinal_distribution(x, d, tau)
    H = _shannon(p)
    return H / math.log(math.factorial(d)) if normalize else H


def _js_divergence(p, q):
    m = 0.5 * (p + q)
    return _shannon(m) - 0.5 * _shannon(p) - 0.5 * _shannon(q)


def statistical_complexity(x=None, d=None, tau=1, p=None):
    """Jensen-Shannon statistical complexity C_JS = Q_J[P, P_e] * H_S[P] (Rosso et al. 2007).

    Zero for both perfect order (H=0) and perfect randomness (P = uniform); chaotic maps
    sit near the upper C_max curve, noises near the lower right. Returns (H, C).
    """
    if p is None:
        x = np.asarray(x, float)
        d = d or default_order(len(x))
        p, _ = ordinal_distribution(x, d, tau)
    N = len(p)
    pe = np.full(N, 1.0 / N)
    H = _shannon(p) / math.log(N)
    q0 = -2.0 / (((N + 1.0) / N) * math.log(N + 1) - 2 * math.log(2 * N) + math.log(N))
    C = q0 * _js_divergence(p, pe) * H
    return float(H), float(C)


def complexity_entropy_bounds(d, n_points=200):
    """C_min(H) and C_max(H) curves of the complexity-entropy plane for order d (Martin et al. 2006)."""
    N = math.factorial(d)
    Hs, Cmin = [], []
    for pk in np.linspace(1.0 / N, 1.0, n_points):
        p = np.full(N, (1 - pk) / (N - 1))
        p[0] = pk
        h, c = statistical_complexity(p=p)
        Hs.append(h)
        Cmin.append(c)
    Hmax, Cmax = [], []
    for n0 in range(0, N - 1):
        for pk in np.linspace(0.0, 1.0 / (N - n0), 40):
            p = np.zeros(N)
            p[0] = pk
            p[1:N - n0] = (1 - pk) / (N - n0 - 1)
            h, c = statistical_complexity(p=p)
            Hmax.append(h)
            Cmax.append(c)
    Hmax, Cmax = np.array(Hmax), np.array(Cmax)
    # upper envelope on a grid; empty bins filled by interpolation
    grid = np.linspace(0, 1, n_points)
    idx = np.clip(np.round(Hmax * (n_points - 1)).astype(int), 0, n_points - 1)
    env = np.full(n_points, np.nan)
    np.fmax.at(env, idx, Cmax)
    ok = np.isfinite(env)
    env = np.interp(grid, grid[ok], env[ok])
    return {"H_min_curve": np.array(Hs), "C_min": np.array(Cmin), "H_max_curve": grid, "C_max": env}


def forbidden_patterns(x, d=None, tau=1):
    """Number of ordinal patterns never seen, with the count expected for i.i.d. noise.

    For white noise of n patterns the expected number missing is d! (1 - 1/d!)^n.
    Correlated noise can make some patterns rare, so compare with surrogates
    (``chance.determinism_test`` does) before calling a missing pattern 'forbidden'.
    """
    x = np.asarray(x, float)
    d = d or default_order(len(x))
    p, counts = ordinal_distribution(x, d, tau)
    n = int(counts.sum())
    total = math.factorial(d)
    missing = int(np.sum(counts == 0))
    expected = total * (1 - 1.0 / total) ** n
    return {"d": d, "tau": tau, "n_patterns": n, "possible": total, "missing": missing,
            "fraction_missing": missing / total, "expected_missing_iid": float(expected)}


# ---------------------------------------------------------------------------
# Symbolic dynamics
# ---------------------------------------------------------------------------


def fit_return_map(x, max_degree=8, lags=1, train_frac=0.7):
    """Polynomial model x_{n+1} = P(x_n, ..., x_{n-lags+1}) chosen by held-out R^2.

    Returns dict(degree, lags, r2_holdout, coef, predict(Xlag), deriv(x) for lags=1).
    A held-out R^2 > 0.999 at lags=1 means the series is (numerically) a 1-D map.
    """
    x = np.asarray(x, float)
    mu, sd = x.mean(), x.std() + 1e-300
    z = (x - mu) / sd
    n = len(z) - lags
    X = np.column_stack([z[lags - 1 - i: lags - 1 - i + n] for i in range(lags)])
    y = z[lags:]
    ntr = int(train_frac * n)
    best = None
    for deg in range(1, max_degree + 1):
        if lags > 1 and deg > 4:
            break
        F = _poly_features(X, deg)
        if F.shape[1] * 5 > ntr:
            break
        c, *_ = np.linalg.lstsq(F[:ntr], y[:ntr], rcond=None)
        r2 = 1 - np.mean((F[ntr:] @ c - y[ntr:]) ** 2) / (np.var(y[ntr:]) + 1e-300)
        if best is None or r2 > best["r2_holdout"] + 1e-7:
            c_all, *_ = np.linalg.lstsq(F, y, rcond=None)
            best = {"degree": deg, "lags": lags, "r2_holdout": float(r2), "coef": c_all}
    best["mean"], best["std"] = float(mu), float(sd)
    deg, c = best["degree"], best["coef"]

    def predict(Xraw):
        Xa = np.asarray(Xraw, float)
        Xa = Xa.reshape(-1, 1) if (Xa.ndim <= 1 and lags == 1) else np.atleast_2d(Xa)
        Xz = (Xa - mu) / sd
        return _poly_features(Xz, deg) @ c * sd + mu

    best["predict"] = predict
    if lags == 1:
        # univariate polynomial in z: coefficients of z^0..z^deg
        def deriv(xr):
            zz = (np.asarray(xr, float) - mu) / sd
            return sum(k * c[k] * zz ** (k - 1) for k in range(1, deg + 1))  # dz'/dz = dx'/dx
        best["deriv"] = deriv
    return best


def _poly_features(X, deg):
    X = np.atleast_2d(X)
    n, k = X.shape
    cols = [np.ones(n)]
    if k == 1:
        for p in range(1, deg + 1):
            cols.append(X[:, 0] ** p)
        return np.column_stack(cols)
    from itertools import combinations_with_replacement
    for p in range(1, deg + 1):
        for comb in combinations_with_replacement(range(k), p):
            cols.append(np.prod(X[:, list(comb)], axis=1))
    return np.column_stack(cols)


def poly_jacobian_lyapunov(x, model, n_max=20000):
    """Lyapunov spectrum of a fitted polynomial delay map (x_{n+1} = P(x_n..x_{n-L+1})),
    evaluated along the data with QR re-orthonormalisation (Eckmann-Ruelle / Sano-Sawada
    with a global model). Per sample, natural log. Only meaningful when the fit is near-perfect."""
    from itertools import combinations_with_replacement
    L, deg, c = model["lags"], model["degree"], model["coef"]
    mu, sd = model["mean"], model["std"]
    z = (np.asarray(x, float)[:n_max] - mu) / sd
    terms = []
    for p in range(1, deg + 1):
        terms += list(combinations_with_replacement(range(L), p)) if L > 1 else [(0,) * p]
    Q = np.eye(L)
    s = np.zeros(L)
    cnt = 0
    for t in range(L - 1, len(z) - 1):
        v = np.array([z[t - i] for i in range(L)])
        g = np.zeros(L)
        for k, comb in enumerate(terms, start=1):
            for j in set(comb):
                cj = comb.count(j)
                rest = [i for i in comb]
                rest.remove(j)
                g[j] += c[k] * cj * (np.prod(v[rest]) if rest else 1.0)
        J = np.zeros((L, L))
        J[0] = g
        for i in range(1, L):
            J[i, i - 1] = 1.0
        Q, R = np.linalg.qr(J @ Q)
        d = np.abs(np.diag(R))
        s += np.log(np.maximum(d, 1e-300))
        cnt += 1
    return np.sort(s / max(cnt, 1))[::-1]


def generating_partition_1d(x, model=None, max_degree=8):
    """Cut points at the critical points (f'(x) = 0) of a fitted 1-D return map.

    For a unimodal map this is the generating partition (Feldman vid 52: the L/R cut at the
    maximum; a cut anywhere else, e.g. 0.4 for the r = 4 logistic map, is not generating).
    Returns dict(cuts, generating(bool), r2, reason).
    """
    x = np.asarray(x, float)
    model = model or fit_return_map(x, max_degree=max_degree, lags=1)
    lo, hi = float(np.min(x)), float(np.max(x))
    grid = np.linspace(lo, hi, 4001)
    d = model["deriv"](grid)
    sign = np.sign(d)
    idx = np.nonzero(sign[:-1] * sign[1:] < 0)[0]
    cuts = []
    for i in idx:
        a, b = grid[i], grid[i + 1]
        for _ in range(60):
            m = 0.5 * (a + b)
            if np.sign(model["deriv"](m)) == np.sign(model["deriv"](a)):
                a = m
            else:
                b = m
        cuts.append(0.5 * (a + b))
    ok = model["r2_holdout"] > 0.999
    if not ok:
        reason = (f"return map is not a function of one variable (held-out R^2 {model['r2_holdout']:.4f}); "
                  "a critical-point cut is not a generating partition here")
    elif not cuts:
        reason = "fitted map is monotone: no critical point, a single symbol carries no information"
    else:
        reason = (f"cut at the critical point{'s' if len(cuts) > 1 else ''} of a fitted degree-"
                  f"{model['degree']} map (held-out R^2 {model['r2_holdout']:.6f}): generating for a 1-D map")
    return {"cuts": cuts, "generating": bool(ok and cuts), "r2": model["r2_holdout"], "reason": reason,
            "model": model}


def symbolize(x, cuts=None, n_symbols=2):
    """Symbols 0..k from cut points (sorted). Default: quantile cuts into ``n_symbols`` (median for 2)."""
    x = np.asarray(x, float)
    if cuts is None:
        cuts = np.quantile(x, np.linspace(0, 1, n_symbols + 1)[1:-1])
    return np.searchsorted(np.sort(np.atleast_1d(cuts)), x, side="right").astype(np.int64)


def block_counts(s, k, alphabet=None):
    s = np.asarray(s, np.int64)
    a = alphabet or int(s.max()) + 1
    n = len(s) - k + 1
    code = np.zeros(n, dtype=np.int64)
    for i in range(k):
        code = code * a + s[i:i + n]
    return np.bincount(code, minlength=a ** k) if a ** k <= 2 ** 24 else np.unique(code, return_counts=True)[1]


def block_frequencies(s, k, alphabet=None):
    c = block_counts(s, k, alphabet)
    return c / c.sum()


def block_entropies(s, k_max=None, alphabet=None, min_count=20):
    """Shannon block entropies H_k (bits) for k = 1..k_max.

    Default k_max keeps a^k <= n / min_count, so most blocks are seen many times
    (past that, H_k saturates at log2 n and h_k is biased low)."""
    s = np.asarray(s, np.int64)
    a = alphabet or int(s.max()) + 1
    a = max(a, 2)
    if k_max is None:
        k_max = max(1, int(math.floor(math.log(max(len(s) / min_count, 2)) / math.log(a))))
    H = []
    for k in range(1, k_max + 1):
        p = block_frequencies(s, k, a)
        p = p[p > 0]
        H.append(float(-np.sum(p * np.log2(p))))
    return np.array(H)


def entropy_rate(s, k_max=None, alphabet=None):
    """Entropy-rate estimates h_k = H_k - H_{k-1} (h_1 = H_1), bits per symbol.

    Returns dict(H, h, estimate, k_max). ``estimate`` is h at the largest reliable k;
    h_k decreases with k toward the true rate (finite-k values are upper bounds when the
    partition is generating; a non-generating partition gives only a lower bound on h_KS).
    """
    H = block_entropies(s, k_max, alphabet)
    h = np.diff(np.r_[0.0, H])
    return {"H": H, "h": h, "estimate": float(h[-1]), "k_max": len(H)}


# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------


def lz76_complexity(s):
    """Number of phrases in the Lempel-Ziv (1976) exhaustive-history parsing.

    Each new phrase is the shortest prefix of the remaining sequence that has not occurred
    starting earlier (overlap allowed), as counted by Kaspar & Schuster (1987). Implemented
    with C-level substring search on bytes; symbols must be < 256.
    """
    a = np.asarray(s, np.int64)
    n = len(a)
    if n == 0:
        return 0
    if a.min() < 0 or a.max() > 255:
        raise ValueError("symbols must be in 0..255")
    b = a.astype(np.uint8).tobytes()
    c, i = 0, 0
    while i < n:
        L = 1
        while i + L <= n and b.find(b[i:i + L], 0, i + L - 1) != -1:
            L += 1
        c += 1
        i += L
    return c


def lz_entropy_rate(s, alphabet=None):
    """LZ76 entropy-rate estimate c(n) log_a(n) / n * log2(a): bits per symbol.

    Converges (slowly, from above for finite n) to the Shannon entropy rate for stationary
    ergodic sources. For a fair coin -> 1 bit; for a periodic sequence -> 0.
    """
    s = np.asarray(s)
    n = len(s)
    a = alphabet or max(int(s.max()) + 1, 2)
    c = lz76_complexity(s)
    return float(c * math.log(n, a) / n * math.log2(a))


def zlib_entropy_rate(s, alphabet=None, shuffled_reference=True, seed=0):
    """Deflate-compressed size in bits per symbol, and the ratio to a shuffled copy.

    The ratio cancels the compressor's overhead and the symbol histogram: 1 means the
    order of the symbols carries no compressible structure; << 1 means it does.
    """
    s = np.asarray(s, np.int64)
    a = alphabet or max(int(s.max()) + 1, 2)
    if a > 256:
        raise ValueError("at most 256 symbols")
    s = s - s.min() if s.min() < 0 else s
    width = max(1, int(math.ceil(math.log2(a))))

    def pack(seq):
        bits = ((seq[:, None] >> np.arange(width - 1, -1, -1)) & 1).astype(np.uint8).ravel()
        return np.packbits(bits).tobytes()

    bits = 8 * len(zlib.compress(pack(s), 9)) / len(s)
    out = {"bits_per_symbol": float(bits), "max_bits": math.log2(a)}
    if shuffled_reference:
        sh = np.random.default_rng(seed).permutation(s)
        ref = 8 * len(zlib.compress(pack(sh), 9)) / len(s)
        out["shuffled_bits_per_symbol"] = float(ref)
        out["ratio_to_shuffled"] = float(bits / ref) if ref > 0 else np.nan
    return out


def randomness_profile(x, tau=1, d=None, cuts=None, n_symbols=2, seed=0):
    """All the cheap measures at once (no surrogates). ``cuts`` overrides the median partition."""
    x = np.asarray(x, float)
    d = d or default_order(len(x) // max(tau, 1))
    H, C = statistical_complexity(x, d, tau)
    fp = forbidden_patterns(x, d, tau)
    s = symbolize(x[::tau], cuts=cuts, n_symbols=n_symbols)
    a = max(n_symbols, len(np.atleast_1d(cuts)) + 1 if cuts is not None else n_symbols)
    er = entropy_rate(s, alphabet=a)
    return {"order": d, "tau": tau, "permutation_entropy": H, "complexity": C, "forbidden": fp,
            "entropy_rate_bits": er["estimate"], "block_entropy": er,
            "lz76_rate_bits": lz_entropy_rate(s, a), "zlib": zlib_entropy_rate(s, a, seed=seed),
            "alphabet": a}
