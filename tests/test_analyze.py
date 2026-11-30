import os
import subprocess
import sys
import time

import numpy as np
import pytest

from chaoskit import analyze
from chaoskit.surrogates import phase_randomized

RANK = {"none": 0, "weak": 1, "strong": 2}


@pytest.fixture(scope="module")
def results(lorenz, tmp_path_factory):
    out = tmp_path_factory.mktemp("analyze")
    x = lorenz[:, 0]
    t0 = time.time()
    lor = analyze(x, dt=0.01, name="lorenz_x", out_dir=str(out))
    elapsed = time.time() - t0
    noise = analyze(np.random.default_rng(3).standard_normal(10_000), dt=0.01, name="white_noise", out_dir=str(out))
    surr = analyze(phase_randomized(x, seed=5), dt=0.01, name="lorenz_phase_surrogate", out_dir=str(out))
    return {"lorenz": lor, "noise": noise, "surr": surr, "elapsed": elapsed, "out": out}


def test_analyze_lorenz_says_chaos(results):
    r = results["lorenz"]
    assert r["verdict"] == "strong", r["verdict_text"]
    assert "STRONG" in r["verdict_text"]
    assert r["m"] <= 4 and 10 <= r["tau"] <= 25
    assert abs(r["D2"] - 2.05) < 0.2
    assert abs(r["lambda1"] - 0.906) / 0.906 < 0.25


def test_analyze_white_noise_says_none(results):
    r = results["noise"]
    assert r["verdict"] == "none", r["verdict_text"]
    assert r["due_diligence"]["fnn_plateau"]


def test_analyze_phase_surrogate_is_weaker(results):
    lor, s = results["lorenz"], results["surr"]
    assert RANK[s["verdict"]] < RANK[lor["verdict"]], s["verdict_text"]
    assert s["score"] < lor["score"]


def test_analyze_runtime_and_outputs(results):
    assert results["elapsed"] < 60, results["elapsed"]
    r = results["lorenz"]
    for key in ("embedding", "dimension", "lyapunov", "prediction", "diligence"):
        assert os.path.exists(r["plots"][key])
    dd = r["due_diligence"]
    labels = [v["variant"] for v in dd["variants"]]
    for want in ("tau-", "tau+", "m-1", "m+1", "keep 1 of 4", "keep 1 of 9", "first half", "second half"):
        assert any(l.startswith(want) for l in labels), want
    assert dd["data_length"]["status"] in ("ok", "marginal", "insufficient")


def test_cli(lorenz, tmp_path):
    csv = tmp_path / "lorenz.csv"
    with open(csv, "w") as fh:
        fh.write("t,x,y\n")
        for i, row in enumerate(lorenz[:4000]):
            fh.write(f"{0.01 * i:.2f},{row[0]:.8f},{row[1]:.8f}\n")
    out = tmp_path / "out"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, "-m", "chaoskit", "analyze", str(csv), "--column", "x", "--dt", "0.01",
                        "--out", str(out), "--surrogates", "9"], cwd=root, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "evidence of low-dimensional chaos" in p.stdout
    assert (out / "lorenz_x_report.txt").exists() and (out / "lorenz_x_result.json").exists()


def test_analyze_maps_use_tau1_and_find_chaos(henon):
    from chaoskit import maps
    lg = maps.orbit(lambda x: maps.logistic(x, 4.0), 0.3, 5000)[100:]
    r = analyze(lg, dt=1.0, name="logistic", out_dir=None)
    assert r["tau"] == 1 and r["m"] == 1
    assert r["verdict"] == "strong", r["verdict_text"]
    assert abs(r["lambda1"] - np.log(2)) < 0.05
    h = analyze(henon[:5000, 0], dt=1.0, name="henon", out_dir=None)
    assert h["tau"] == 1 and h["m"] == 2 and h["verdict"] == "strong", h["verdict_text"]
