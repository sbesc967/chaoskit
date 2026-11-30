"""Command-line entry points for the dynamics tools (real inputs: equation strings, CSV files)."""
import csv

import numpy as np
import pytest

from chaoskit.__main__ import main
from chaoskit import heteroclinic as hc


def run(capsys, *argv):
    assert main(list(argv)) == 0
    return capsys.readouterr().out


def test_cli_phaseplane(capsys, tmp_path):
    out = run(capsys, "phaseplane", "--eq", "r' = 3*r - 2*r*f", "--eq", "f' = -f + 2*r*f", "--box", "0:3",
              "--plot", str(tmp_path / "p.png"), "--json", str(tmp_path / "p.json"))
    assert "center" in out and "3*log(f)" in out and "saddle" in out
    assert (tmp_path / "p.png").exists() and (tmp_path / "p.json").exists()


def test_cli_blowup(capsys):
    out = run(capsys, "blowup", "--f", "x*(1-x)", "--x0", "-1")
    assert "0.6931471806" in out


def test_cli_continue_and_map(capsys, tmp_path):
    out = run(capsys, "continue", "--eq", "x' = x - x**3 + h", "--vary", "h", "--range=-1:1", "--x0", "-1.3",
              "--plot", str(tmp_path / "b.png"))
    assert "HYSTERESIS" in out and "0.3849" in out
    out = run(capsys, "continue", "--eq", "x' = a*x*(1-x)", "--vary", "a", "--range", "2.5:3.56", "--x0", "0.5",
              "--map", "--doublings", "2")
    assert "a = 3.449489743" in out


def test_cli_dde(capsys, tmp_path):
    f = tmp_path / "h.csv"
    out = run(capsys, "dde", "--eq", "N' = r*N*(1 - N(t - tau)/K)", "--param", "r=1,tau=1.7,K=100",
              "--history", "50", "--t-end", "120", "--stability", "auto", "--out", str(f))
    assert "unstable, growing oscillation" in out
    rows = list(csv.reader(open(f)))
    assert rows[0] == ["t", "N"] and len(rows) > 10000


def test_cli_heteroclinic_from_csv(capsys, tmp_path):
    s = hc.may_leonard(0.8, 1.3)
    t, U = hc.integrate_log(s, [0.3, 0.3, 0.35], 3000, n_out=60000)
    f = tmp_path / "ml.csv"
    np.savetxt(f, np.column_stack([t, np.exp(U)]), delimiter=",", header="t,N1,N2,N3", comments="")
    out = run(capsys, "heteroclinic", str(f), "--plot", str(tmp_path / "d.png"))
    assert out.startswith("heteroclinic cycle") and (tmp_path / "d.png").exists()


def test_cli_driven_single_and_returnmap(capsys):
    out = run(capsys, "driven", "--pendulum", "--param", "g=1.07", "--steps", "100")
    assert "stroboscopic period: 2" in out
    out = run(capsys, "returnmap", "--eq", "x'=10*(y-x)", "--eq", "y'=28*x-y-x*z", "--eq", "z'=x*y-8/3*z",
              "--x0", "1,1,1", "--var", "z", "--T", "300")
    assert "fixed point 39.8" in out


def test_cli_analyze_still_works_help(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "phaseplane" in capsys.readouterr().out
