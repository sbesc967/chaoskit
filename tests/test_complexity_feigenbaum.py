"""v0.3: randomness / structure measures, symbolic dynamics, Feigenbaum delta with errors.

Course numbers are from Feldman's "Dynamical Systems and Chaos" (videos 52-57, 79-83).
"""
import math

import numpy as np
import pytest

from chaoskit import complexity as cx
from chaoskit import feigenbaum as fb


def logistic_orbit(r, n, x0=0.1234567, skip=0):
    x = x0
    out = np.empty(n)
    for i in range(n + skip):
        x = r * x * (1 - x)
        if i >= skip:
            out[i - skip] = x
    return out


@pytest.fixture(scope="module")
def log4():
    return logistic_orbit(4.0, 100_000)


# ---------------------------------------------------------------- symbolic dynamics


def test_feldman_symbol_example():
    # vid 52: x0 = 0.613 -> 0.613, 0.949, 0.194, 0.625, 0.937 -> R R L R R
    x = np.r_[0.613, logistic_orbit(4.0, 4, x0=0.613)]
    assert np.allclose(x, [0.613, 0.949, 0.194, 0.625, 0.937], atol=1e-3)
    s = cx.symbolize(x, cuts=[0.5])
    assert "".join("LR"[v] for v in s) == "RRLRR"


def test_r4_generating_partition_is_fair_coin(log4):
    gen = cx.generating_partition_1d(log4)
    assert gen["generating"]
    assert len(gen["cuts"]) == 1 and abs(gen["cuts"][0] - 0.5) < 1e-3     # cut at the critical point
    s = cx.symbolize(log4, gen["cuts"])
    for k in range(1, 6):
        f = cx.block_frequencies(s, k, 2)
        assert np.max(np.abs(f / 2.0 ** -k - 1)) < 0.03 * 2 ** (k / 2), (k, f)   # every block ~ 2^-k
    er = cx.entropy_rate(s)
    assert abs(er["estimate"] - 1.0) < 0.02                                  # 1 bit per iterate
    assert abs(cx.lz_entropy_rate(s[:20000]) - 1.0) < 0.05
    assert cx.zlib_entropy_rate(s)["ratio_to_shuffled"] > 0.98             # incompressible ordering


def test_non_generating_cut_loses_entropy(log4):
    # vid 52: a cut at 0.4 is not generating; its entropy rate falls below lambda = 1 bit
    h_gen = cx.entropy_rate(cx.symbolize(log4, [0.5]))["estimate"]
    h_04 = cx.entropy_rate(cx.symbolize(log4, [0.4]))["estimate"]
    assert h_04 < 0.92 < h_gen


def test_pesin_lambda_from_fitted_map(log4):
    mdl = cx.fit_return_map(log4[:20000])
    assert mdl["degree"] == 2 and mdl["r2_holdout"] > 0.999999
    lam_bits = cx.poly_jacobian_lyapunov(log4, mdl)[0] / math.log(2)
    assert abs(lam_bits - 1.0) < 0.01                                        # vid 57: lambda = 1 bit


def test_henon_two_lag_model_lyapunov():
    from chaoskit.flows import henon_series
    x = henon_series(20_000)[:, 0]
    one, two = cx.fit_return_map(x, lags=1), cx.fit_return_map(x, lags=2)
    assert one["r2_holdout"] < 0.95 < 0.99999 < two["r2_holdout"]         # Henon x is a 2-D map, not 1-D
    spec = cx.poly_jacobian_lyapunov(x, two)
    assert abs(spec[0] - 0.418) < 0.01                                       # course: lambda1 ~ 0.418
    assert abs(spec.sum() - math.log(0.3)) < 0.01                            # area contraction ln b


# ---------------------------------------------------------------- ordinal patterns


def test_ordinal_codes_are_a_bijection():
    from itertools import permutations
    d = 4
    rows = [np.array(p, float) for p in permutations(range(d))]
    codes = {int(cx.ordinal_patterns(r, d)[0]) for r in rows}
    assert codes == set(range(math.factorial(d)))


def test_permutation_entropy_and_forbidden_patterns(log4):
    w = np.random.default_rng(0).standard_normal(20_000)
    Hw, Cw = cx.statistical_complexity(w, 5)
    Hl, Cl = cx.statistical_complexity(log4[:20_000], 5)
    assert Hw > 0.99 and Cw < 0.02
    assert Hl < 0.8 and Cl > 0.3                                             # chaos: lower H, higher C
    fw, fl = cx.forbidden_patterns(w, 5), cx.forbidden_patterns(log4[:20_000], 5)
    assert fw["missing"] == 0 and fw["expected_missing_iid"] < 1e-50
    assert fl["missing"] >= 60                                               # deterministic map forbids orderings
    # monotone ramp: one pattern only
    assert cx.permutation_entropy(np.arange(100.0), 4) == 0.0


def test_complexity_bounds_contain_points(log4):
    b = cx.complexity_entropy_bounds(4)
    H, C = cx.statistical_complexity(log4[:20_000], 4)
    i = np.argmin(np.abs(b["H_max_curve"] - H))
    assert C <= b["C_max"][i] + 0.02


# ---------------------------------------------------------------- compression


def test_lz76_known_values():
    # Kaspar & Schuster (1987) example: 0001101001000101 parses 0.001.10.100.1000.101 -> 6 phrases
    s = [int(c) for c in "0001101001000101"]
    assert cx.lz76_complexity(s) == 6
    assert cx.lz76_complexity([0] * 50) == 2
    rng = np.random.default_rng(1)
    assert abs(cx.lz_entropy_rate(rng.integers(0, 2, 20000)) - 1) < 0.05
    assert cx.lz_entropy_rate(np.tile([0, 1, 1, 0], 5000)) < 0.01
    assert cx.zlib_entropy_rate(np.tile([0, 1, 1], 10000))["ratio_to_shuffled"] < 0.05


# ---------------------------------------------------------------- Feigenbaum delta


def test_delta_from_course_points():
    r = fb.estimate_deltas([3, 3.4494897, 3.5440904, 3.5644073])
    assert np.allclose(r["deltas"], [4.751, 4.656], atol=1e-3)               # vid 79-80


def test_delta_error_propagation_matches_monte_carlo():
    r = fb.estimate_deltas([3, 3.4494897, 3.5440904, 3.5644073], sigmas=2e-4, n_mc=40_000)
    mc_sig = (r["mc_interval_68"][:, 1] - r["mc_interval_68"][:, 0]) / 2
    assert np.allclose(r["sigmas"], mc_sig, rtol=0.1)
    # consecutive ratios share points and are anti-correlated
    c = r["covariance"]
    assert c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]) < -0.3


def test_experimental_deltas_weighted_mean_and_tension():
    vals, sig = [4.3, 3.5, 4.4, 4.5, 4.3], [0.8, 1.5, 0.1, 0.6, 0.1]          # vid 83
    r = fb.combine(vals, sig)
    assert abs(r["mean"] - 4.3498) < 5e-4 and abs(r["sigma"] - 0.0699) < 5e-4
    assert abs(r["tension_sigma"] - 4.57) < 0.05                             # mean is 4.6 sigma below 4.6692
    assert np.allclose(r["per_input_tension"][[2, 4]], [-2.69, -3.69], atol=0.01)
    assert r["chi2_per_dof"] < 1                                              # mutually consistent
    assert "4.6 sigma" in fb.summarize(r)


def test_cubic_map_delta():
    # vid 80: cubic map r x^2 (1 - x): doublings at 16/3 and 5.76365, delta_1 = 4.419 (quiz delta_2 = 4.618)
    r = fb.map_thresholds("x' = r*x**2*(1-x)", "r", 5.0, [0.72], 6.0, n_doublings=4)
    th = r["thresholds"]
    assert abs(th[0] - 16 / 3) < 1e-7 and abs(th[1] - 5.76365) < 1e-5
    assert abs(r["deltas"][0] - 4.419) < 1e-3
    assert abs(r["deltas"][1] - 4.618) < 1e-3


def test_logistic_thresholds_from_map():
    r = fb.map_thresholds("x' = r*x*(1-x)", "r", 2.5, [0.6], 3.57, n_doublings=4)
    assert np.allclose(r["thresholds"], [3, 3.4494897, 3.5440904, 3.5644073], atol=2e-7)
