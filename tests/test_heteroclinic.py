"""heteroclinic: May-Leonard cyclic competition (course videos 57-63)."""
import numpy as np
import pytest

from chaoskit import heteroclinic as hc
from chaoskit import phaseplane as pp


@pytest.fixture(scope="module")
def ml_run():
    s = hc.may_leonard(0.8, 1.3)
    t, U = hc.integrate_log(s, [0.3, 0.3, 0.35], 4000, n_out=200000)
    return s, t, U


def test_interior_eigenvalues_corrected_video_59():
    for (a, b), want in [((0.5, 0.7), -0.1818 + 0.0787j), ((0.8, 1.3), 0.0161 + 0.1397j)]:
        s = hc.may_leonard(a, b)
        Ns = 1 / (1 + a + b)
        d = pp.classify_fixed_point(s, [Ns] * 3)
        ev = sorted(d["eigenvalues"], key=lambda z: z.imag)
        assert ev[1].real == pytest.approx(-1, abs=1e-12)          # radial eigenvalue exactly -1
        assert ev[2] == pytest.approx(want, abs=1e-4)
        exact = -Ns * (1 - (a + b) / 2) + 1j * Ns * np.sqrt(3) / 2 * abs(a - b)
        assert ev[2] == pytest.approx(exact, abs=1e-12)


def test_two_species_eigenvalues_corrected_video_59():
    a, b = 0.5, 0.7
    s = hc.may_leonard(a, b)
    N1, N2 = (1 - a) / (1 - a * b), (1 - b) / (1 - a * b)
    ev = sorted(pp.classify_fixed_point(s, [N1, N2, 0])["eigenvalues"].real)
    want = sorted([-1, -(1 - a) * (1 - b) / (1 - a * b), (1 - a - b + a * a + b * b - a * b) / (1 - a * b)])
    assert ev == pytest.approx(want, abs=1e-12)
    assert ev == pytest.approx([-1, -0.2308, 0.2923], abs=1e-4)     # no zero eigenvalue


def test_log_product_slope_and_dwell_ratio(ml_run):
    s, t, U = ml_run
    sel = t > 200
    assert np.polyfit(t[sel], U[sel].sum(1), 1)[0] == pytest.approx(-0.1, abs=0.005)
    res = hc.analyze_dwell(t, np.exp(U))
    assert res["verdict"].startswith("heteroclinic cycle")
    assert len(res["cycle"]) == 3
    assert np.allclose(sorted(map(tuple, np.round(res["saddles"], 3))), [(0, 0, 1), (0, 1, 0), (1, 0, 0)], atol=1e-3)
    r = res["ratios"]
    assert np.all(np.diff(np.abs(r - 1.5)) < 0)          # each ratio closer to 1.5 than the last
    assert abs(r[-1] - 1.5) < abs(r[0] - 1.5) and r[-1] == pytest.approx(1.5, abs=0.02)
    assert res["r2"] > 0.99
    pred = hc.predicted_dwell_ratio(s, res["saddles"], res["cycle"])
    assert pred["per_visit_ratio"] == pytest.approx((1.3 - 1) / (1 - 0.8), rel=1e-10) and pred["attracting"]
    # visiting order: N1 -> N3 -> N2 -> N1 (species with beta>1 is invaded by the alpha<1 species)
    lab = {tuple(np.round(x).astype(int)): i for i, x in enumerate(res["saddles"])}
    seq = [lab[(1, 0, 0)], lab[(0, 0, 1)], lab[(0, 1, 0)]]
    cyc = res["cycle"]
    k = cyc.index(seq[0])
    assert cyc[k:] + cyc[:k] == seq
    ls, sd = res["log_time_spacing"]
    lt = res["log_time_spacing_all"]
    assert np.all(np.diff(lt) > 0) and lt[-1] < np.log(1.5)      # Δ ln t_switch climbs toward ln 1.5 = 0.405
    assert ls == pytest.approx(np.log(1.5), abs=0.07) and sd < 0.03


def test_alpha_plus_beta_2_conserved_ratio_videos_61_62():
    s = hc.may_leonard(0.5, 1.5)
    t, X = pp.trajectory(s, [0.2, 0.3, 0.4], 60, rtol=1e-12, atol=1e-14)
    N = X.sum(1)
    q = X.prod(1) / N ** 3
    assert q[0] == pytest.approx(0.024 / 0.729, rel=1e-12) and q[0] == pytest.approx(0.03292, abs=1e-5)
    assert np.max(np.abs(q - q[0])) < 1e-9
    assert N[-1] == pytest.approx(1, abs=1e-9)


def test_periodic_signal_is_not_called_heteroclinic():
    t = np.linspace(0, 400, 40001)
    X = np.column_stack([np.clip(np.cos(t / 3 + k * 2 * np.pi / 3), 0, None) ** 8 for k in range(3)])
    res = hc.analyze_dwell(t, X)
    assert not res["verdict"].startswith("heteroclinic")
