"""v0.3: chance-or-chaos classifier, transients, predictability, real-data loader and CLI."""
import json
import math
import os

import numpy as np
import pytest

from chaoskit import maps
from chaoskit.chance import chance_or_chaos
from chaoskit.flows import henon_series
from chaoskit.predictability import (horizon_from_lambda, lyapunov_spectrum_map, map_lyapunov,
                                     precision_gain, twin_horizon, empirical_horizon)
from chaoskit.series import detect_transient, load_series, prepare_series

LN2 = math.log(2)
SUNSPOTS = "/workspace/web/downloads/SN_m_tot_V2.0.csv"


def logistic_orbit(r, n, x0=0.3, skip=0):
    x = x0
    out = np.empty(n)
    for i in range(n + skip):
        x = r * x * (1 - x)
        if i >= skip:
            out[i - skip] = x
    return out


def ar1(n, phi=0.9, seed=7):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    a = np.zeros(n)
    for i in range(1, n):
        a[i] = phi * a[i - 1] + e[i]
    return a


# ---------------------------------------------------------------- classification


@pytest.mark.parametrize("name,series,dt,expected", [
    ("logistic r=4", lambda: logistic_orbit(4.0, 5000), 1, {"chaos"}),
    ("logistic r=3.5", lambda: logistic_orbit(3.5, 3000), 1, {"periodic"}),
    ("white noise", lambda: np.random.default_rng(1).standard_normal(5000), 1, {"white noise"}),
    ("AR(1) red noise", lambda: ar1(5000), 1, {"linear noise"}),
    ("Henon x", lambda: henon_series(5000)[:, 0], 1, {"chaos"}),
    ("sine + noise", lambda: np.sin(2 * np.pi * np.arange(5000) / 50)
     + 0.3 * np.random.default_rng(2).standard_normal(5000), 1, {"periodic+noise"}),
])
def test_classification(name, series, dt, expected):
    r = chance_or_chaos(series(), dt=dt, name=name)
    assert r["verdict"] in expected, r["text"]
    assert r["confidence"] >= 0.6, r["text"]
    assert r["text"].startswith(name)


def test_red_noise_is_not_chaos():
    r = chance_or_chaos(ar1(5000), name="ar1")
    assert r["verdict"] == "linear noise"
    assert r["determinism"]["shuffle"]["passed"] and not r["determinism"]["iaaft"]["passed"]
    assert not r["determinism"]["iaaft"]["forbidden_excess"]
    # the noisy linear map model recovers ln(phi) < 0: no exponential divergence
    assert abs(r["lambda_per_time"] - math.log(0.9)) < 0.03


def test_linear_oscillator_is_not_called_nonlinear():
    rng = np.random.default_rng(3)
    th, rr = 2 * np.pi / 130, 0.995
    y = np.zeros(5000)
    for i in range(2, 5000):
        y[i] = 2 * rr * np.cos(th) * y[i - 1] - rr ** 2 * y[i - 2] + rng.standard_normal()
    r = chance_or_chaos(y, name="ar2")
    assert r["verdict"] == "linear noise", r["text"]
    assert "dominant" in r["label"]


@pytest.mark.slow
def test_lorenz_x_is_chaos(lorenz):
    r = chance_or_chaos(lorenz[:, 0], dt=0.01, unit="time units", name="lorenz_x")
    assert r["verdict"] == "chaos", r["text"]
    assert r["transient"]["n_transient"] < 200
    assert abs(r["lambda_per_time"] - 0.906) / 0.906 < 0.25
    assert np.isfinite(r["predictability"]["horizon"]["horizon"])


@pytest.mark.slow
def test_noisy_logistic_is_chaos_plus_noise():
    x = logistic_orbit(4.0, 5000) + 0.05 * np.random.default_rng(4).standard_normal(5000)
    r = chance_or_chaos(x, name="noisy logistic")
    assert r["verdict"] == "chaos+noise", r["text"]
    assert 0.4 < r["lambda_per_time"] < 0.75          # skeleton lambda, biased low by noise


def test_r4_report_numbers():
    r = chance_or_chaos(logistic_orbit(4.0, 5000), name="r4")
    assert abs(r["map_model"]["lambda_bits_per_sample"] - 1.0) < 0.01
    assert r["pesin"]["agree"]
    assert r["randomness"]["partition"].startswith("generating")
    g = r["predictability"]["precision_gains"]
    assert abs(g["10x"] - math.log(10) / LN2) < 0.05     # 10x better = 3.32 more iterates


# ---------------------------------------------------------------- transients and fixed points


def test_fixed_point_lambda_r24():
    # vid 47/57: r = 2.4 -> x* = 0.58333, lambda = log2|2 - r| = -1.32 bits
    r = chance_or_chaos(logistic_orbit(2.4, 300, x0=0.2), name="r2.4")
    assert r["verdict"] == "periodic" and r["periodic"]["period"] == 1
    assert abs(r["periodic"]["cycle"][0] - 7 / 12) < 1e-9
    assert abs(r["lambda_from_convergence_per_sample"] / LN2 - math.log2(0.4)) < 0.01
    assert abs(map_lyapunov(lambda x: maps.logistic(x, 2.4), lambda x: maps.logistic_deriv(x, 2.4),
                            n=20000)["bits"] - (-1.3219)) < 1e-3


def test_long_transient_just_below_period_4():
    # vid 74: r = 3.44568 from 0.5 looks period 4 after 100 steps; it is period 2 (multiplier -0.98135)
    x = logistic_orbit(3.44568, 3000, x0=0.5)
    r = chance_or_chaos(x, name="slow")
    assert r["verdict"] == "periodic" and r["periodic"]["period"] == 2
    assert np.allclose(sorted(r["periodic"]["cycle"]), [0.44085, 0.84937], atol=2e-4)
    assert abs(r["convergence"]["multiplier"] - 0.98135) < 0.003
    assert any("LONG TRANSIENT" in w for w in r["warnings"])
    # the app's view: skip 100, plot 200 -> still recognised as a slowly converging period 2
    r2 = chance_or_chaos(x[100:300], name="skip100")
    assert r2["periodic"]["period"] == 2
    assert any("looks period 4" in w for w in r2["warnings"])


def test_transient_detected_and_trimmed():
    rng = np.random.default_rng(5)
    chaos = logistic_orbit(4.0, 4000)
    lead = 3.0 + np.linspace(0, 1, 500) + 0.01 * rng.standard_normal(500)    # off-attractor start
    d = detect_transient(np.r_[lead, chaos], m=2, tau=1)
    assert 480 <= d["n_transient"] <= 560
    r = chance_or_chaos(np.r_[lead, chaos], name="lead+chaos")
    assert r["verdict"] == "chaos" and r["transient"]["n_transient"] >= 480
    # no transient in a stationary series
    assert detect_transient(np.random.default_rng(6).standard_normal(4000))["n_transient"] == 0


# ---------------------------------------------------------------- predictability


def test_horizon_course_numbers():
    # vid 47: r = 4, delta0 = 1e-7, tolerance 0.1 -> ~19.9 steps; twins split at n = 4 and n = 20
    h = horizon_from_lambda(LN2, 1e-7, 0.1)
    assert abs(h["horizon"] - 19.93) < 0.01
    f = lambda X: 4 * X * (1 - X)  # noqa: E731
    assert twin_horizon(f, [[0.2]], 0.01, 0.1)["steps"][0] == 4
    assert twin_horizon(f, [[0.2]], 1e-7, 0.1)["steps"][0] == 20
    # vid 48: Lorenz, delta0 1e-1 -> 1e-8 buys ln(1e7)/0.906 = 17.8 time units
    assert abs(precision_gain(1e7, 0.906)["gain"] - 17.79) < 0.01


def test_henon_100x_precision_buys_ln100_over_lambda():
    lam = lyapunov_spectrum_map(maps.henon, maps.henon_jacobian, [0.1, 0.1], n=100_000)[0]
    assert abs(lam - 0.419) < 0.006
    F = maps.henon
    u = np.array([1, 1]) / math.sqrt(2)
    # vid 98: (0.2, 0.2) vs (0.21, 0.21) split at n = 12; vs (0.2001, 0.2001) at n = 26 (x 2.2)
    assert twin_horizon(F, [[0.2, 0.2]], 0.01 * math.sqrt(2), 0.5, direction=u)["steps"][0] == 12
    assert twin_horizon(F, [[0.2, 0.2]], 1e-4 * math.sqrt(2), 0.5, direction=u)["steps"][0] == 26
    X0 = henon_series(2000, x0=(0.1, 0.1))
    gain = twin_horizon(F, X0, 1e-4, 0.5)["mean"] - twin_horizon(F, X0, 1e-2, 0.5)["mean"]
    predicted = precision_gain(100, lam)["gain"]
    assert abs(predicted - 10.99) < 0.2
    assert abs(gain - predicted) / predicted < 0.1


def test_empirical_horizon_henon():
    x = henon_series(8000)[:, 0]
    e = empirical_horizon(x, 2, 1)
    assert e["nrmse_1"] < 0.05 and 3 < e["horizon"] < 25
    assert e["growth_rate"] > 0.2


# ---------------------------------------------------------------- real-data input


def test_loader_formats_and_missing(tmp_path):
    x = logistic_orbit(4.0, 600)
    # SILSO style: ';' separated, no header, -1 marks missing
    rows = [f"{1749 + i // 12};{i % 12 + 1:02d};{1749 + i / 12:.3f};{v * 100:6.1f}; -1.0;   -1;1"
            for i, v in enumerate(x)]
    rows[10] = rows[10].split(";")[0] + ";11;1749.875;  -1.0; -1.0;   -1;1"
    p = tmp_path / "silso.csv"
    p.write_text("\n".join(rows) + "\n")
    y, name, info = load_series(p, column=3, time_column=2, missing=[-1], return_info=True)
    assert info["delimiter"] == ";" and len(y) == 600 and np.isnan(y[10]) and info["n_missing"] == 1
    assert abs(info["dt"] - 1 / 12) < 0.01
    clean, rep = prepare_series(y)
    assert rep["interpolated"] == 1 and len(clean) == 600
    # header CSV, default column skips the time column
    q = tmp_path / "h.csv"
    q.write_text("time,value\n" + "\n".join(f"{i * 0.5},{v}" for i, v in enumerate(x)))
    y2, name2 = load_series(q)
    assert name2 == "value" and np.allclose(y2, x)
    # whitespace text and numpy
    w = tmp_path / "w.txt"
    w.write_text("\n".join(f"{i}  {v}  NA" for i, v in enumerate(x)))
    y3, _ = load_series(w, column=1)
    assert np.allclose(y3, x)
    np.save(tmp_path / "a.npy", x)
    assert np.allclose(load_series(tmp_path / "a.npy")[0], x)


def test_long_gap_keeps_longest_segment():
    x = np.arange(1000.0)
    x[300:400] = np.nan          # too long to interpolate
    x[700] = np.nan              # short: interpolated
    y, rep = prepare_series(x, max_gap=5)
    assert rep["segment"] == (400, 1000) and len(y) == 600 and rep["interpolated"] == 1
    assert rep["long_gaps"] == [(300, 400)]


# ---------------------------------------------------------------- CLI


def test_cli_chance_complexity_horizon_feigenbaum(tmp_path, capsys):
    from chaoskit.__main__ import main
    x = logistic_orbit(4.0, 3000)
    x[50] = np.nan
    f = tmp_path / "s.csv"
    f.write_text("t,x\n" + "\n".join(f"{i},{'' if np.isnan(v) else v}" for i, v in enumerate(x)))
    js = tmp_path / "r.json"
    assert main(["chance", str(f), "--column", "x", "--json", str(js), "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "DETERMINISTIC CHAOS" in out and "interpolated 1" in out
    d = json.loads(js.read_text())
    assert d["verdict"] == "chaos" and os.path.exists(d["plot"])
    assert main(["complexity", str(f), "--column", "x", "--generating"]) == 0
    assert "fair coin" in capsys.readouterr().out
    assert main(["horizon", "--lambda", "1", "--bits", "--delta0", "1e-7", "--tolerance", "0.1"]) == 0
    assert "19.93" in capsys.readouterr().out
    assert main(["feigenbaum", "--measurements", "4.3:0.8,3.5:1.5,4.4:0.1,4.5:0.6,4.3:0.1",
                 "--points", "3,3.4494897,3.5440904,3.5644073"]) == 0
    out = capsys.readouterr().out
    assert "4.3498" in out and "4.6 sigma" in out and "4.7514" in out


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(SUNSPOTS), reason="sunspot file not downloaded")
def test_sunspots_are_not_low_dimensional_chaos():
    x, _ = load_series(SUNSPOTS, column=3, missing=[-1])
    r = chance_or_chaos(x, dt=1 / 12, unit="years", name="sunspots")
    assert r["verdict"] not in ("chaos", "chaos+noise", "white noise")
    assert 10 < r["harmonic"]["period"] < 12.5
