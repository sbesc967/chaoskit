"""continuation: folds, branch points, Hopf, hysteresis, period doubling (course videos 9-17, 37, 48-50, 71)."""
import numpy as np
import pytest

from chaoskit import continuation as ct

LORENZ = ["x' = s*(y - x)", "y' = r*x - y - x*z", "z' = x*y - b*z"]


def _types(res):
    return [e["type"] for e in res["events"]]


def test_imperfect_pitchfork_folds_and_hysteresis_videos_13_15():
    res = ct.continue_equilibria(["x' = x - x**3 + h"], "h", (-1, 1), x0=[-1.3])
    hc = 2 / (3 * np.sqrt(3))
    folds = sorted(e["p"] for e in res["events"] if e["type"] == "saddle-node")
    assert folds == pytest.approx([-hc, hc], abs=1e-9)
    assert hc == pytest.approx(0.3849, abs=1e-4)
    (loop,) = res["hysteresis"]
    assert loop["width"] == pytest.approx(4 / (3 * np.sqrt(3)), abs=1e-8)   # 0.7698
    jump = [j for j in loop["jumps"] if j["at_p"] < 0][0]                    # upper branch dies at -h_c
    assert jump["from_x"][0] == pytest.approx(1 / np.sqrt(3), abs=1e-6)
    assert jump["to_x"][0] == pytest.approx(-2 / np.sqrt(3), abs=1e-6)


def test_cusp_boundary_video_14():
    for r, h in [(3, 2.0), (0.75, 0.25)]:
        res = ct.continue_equilibria([f"x' = {r}*x - x**3 + h"], "h", (-3, 3), x0=[-3])
        assert sorted(e["p"] for e in res["events"]) == pytest.approx([-h, h], abs=1e-8)


@pytest.mark.parametrize("eq,typ,extra", [("r + x**2", "saddle-node", None), ("r*x - x**2", "transcritical", None),
                                          ("r*x - x**3", "pitchfork", "supercritical"),
                                          ("r*x + x**3", "pitchfork", "subcritical")])
def test_normal_forms_videos_9_12(eq, typ, extra):
    res = ct.continue_equilibria([f"x' = {eq}"], "r", (-1, 1), x0=[-1.0 if typ == "saddle-node" else 0.0])
    (e,) = res["events"]
    assert e["type"] == typ and abs(e["p"]) < 1e-8
    if extra:
        assert e["note"].startswith(extra)


def test_budworm_hysteresis_K10():
    res = ct.continue_equilibria(["n' = r*n*(1 - n/K) - n**2/(1 + n**2)"], "r", (0.1, 0.8), x0=[0.2],
                                 params={"K": 10}, ds=0.005)
    folds = sorted((e["p"], e["x"][0]) for e in res["events"] if e["type"] == "saddle-node")
    # analytic fold curve (Strogatz 3.7): K = 2n^3/(n^2-1), r = 2n^3/(1+n^2)^2  ->  n^3 - 5n^2 + 5 = 0 for K=10
    ns = sorted(z.real for z in np.roots([1, -5, 0, 5]) if z.real > 1 and abs(z.imag) < 1e-12)
    rs = [2 * n ** 3 / (1 + n * n) ** 2 for n in ns]
    assert [f[0] for f in folds] == pytest.approx(sorted(rs), abs=1e-8)
    assert len(res["hysteresis"]) == 1
    # r = 0.5 lies INSIDE the bistable window, with three distinct roots (0.6834, 2, 7.3166), not on its edge
    lo, hi = res["hysteresis"][0]["p_low"], res["hysteresis"][0]["p_high"]
    assert lo < 0.5 < hi and lo == pytest.approx(0.38397, abs=1e-5) and hi == pytest.approx(0.55953, abs=1e-5)


def test_lorenz_pitchfork_at_r1_and_subcritical_hopf_video_70_71():
    P = {"s": 10, "b": "8/3"}
    res0 = ct.continue_equilibria(LORENZ, "r", (0, 2), x0=[0, 0, 0], params=P)
    (e,) = res0["events"]
    assert e["type"] == "pitchfork" and e["p"] == pytest.approx(1, abs=1e-9) and "supercritical" in e["note"]
    c = np.sqrt(8 / 3)
    res = ct.continue_equilibria(LORENZ, "r", (2, 30), x0=[c, c, 1], params=P, ds=0.05, criticality=True)
    (h,) = [e for e in res["events"] if e["type"] == "hopf"]
    rH = 10 * (10 + 8 / 3 + 3) / (10 - 8 / 3 - 1)
    assert h["p"] == pytest.approx(rH, abs=1e-6) and rH == pytest.approx(24.74, abs=0.01)
    assert h["criticality"].startswith("subcritical")


def test_glycolysis_hopf_bubble_video_37_43():
    a = 0.08
    res = ct.continue_equilibria(["x' = -x + a*y + x**2*y", "y' = b - a*y - x**2*y"], "b", (0.1, 1.2),
                                 x0=[0.1, 1], params={"a": a}, criticality=True)
    hopf = sorted(e["p"] for e in res["events"] if e["type"] == "hopf")
    exact = sorted(np.sqrt(0.5 * (1 - 2 * a + s * np.sqrt(1 - 8 * a))) for s in (-1, 1))
    assert hopf == pytest.approx(exact, abs=1e-7)
    assert hopf == pytest.approx([0.3464, 0.8485], abs=1e-4)
    assert all(e["criticality"].startswith("supercritical") for e in res["events"] if e["type"] == "hopf")
    mid = np.argmin(abs(res["p"] - 0.6))
    assert not res["stable"][mid]          # inside the bubble: unstable FP -> limit cycle


def test_logistic_period_doubling_videos_48_50():
    r = ct.map_period_doubling(["x' = a*x*(1 - x)"], "a", 2.5, [0.5], 3.57, n_doublings=6)
    th = r["thresholds"]
    assert th[0] == pytest.approx(3.0, abs=1e-9)
    assert th[1] == pytest.approx(1 + np.sqrt(6), abs=1e-9)        # 3.449490, not the lecturer's 3.4646
    assert th[2] == pytest.approx(3.544090, abs=1e-6)
    assert th[3] == pytest.approx(3.564407, abs=1e-6)
    assert r["delta_estimates"][-1] == pytest.approx(4.6692, abs=0.01)


def test_henon_period_doubling():
    r = ct.map_period_doubling(["x' = 1 - a*x**2 + y", "y' = b*x"], "a", 0.1, [0.5, 0.1], 1.06,
                               params={"b": 0.3}, n_doublings=3)
    assert r["thresholds"][0] == pytest.approx(3 * 0.7 ** 2 / 4, abs=1e-9)     # a1 = 3(1-b)^2/4
    assert r["thresholds"][1] == pytest.approx(0.9125, abs=1e-6)


def test_quasi_static_sweep_shows_hysteresis():
    vals = np.linspace(-0.6, 0.6, 25)
    r = ct.quasi_static_sweep(["x' = x - x**3 + h"], "h", vals, x0=[-1.2], T_settle=40, T_measure=5)
    (lo, hi), = r["hysteresis"]
    assert -0.4 < lo < -0.3 and 0.3 < hi < 0.4


@pytest.mark.slow
def test_rossler_period_doubling_via_poincare_section():
    eqs = ["x' = -y - z", "y' = x + a*y", "z' = b + z*(x - c)"]
    r = ct.flow_period_doubling(eqs, "c", [2.5, 3.5, 4.0], [1, 1, 0], ([1, 0, 0], 0.0),
                                params={"a": 0.2, "b": 0.2}, T_transient=400, n_returns=64, var_index=1)
    assert r["periods"] == [1, 2, 4]
    assert [d[2] for d in r["doublings"]] == ["1 -> 2", "2 -> 4"]


def test_callable_interface():
    res = ct.continue_equilibria(lambda x, p: np.array([p + x[0] ** 2]), "mu", (-1, 0.5), x0=[-1.0], dim=1)
    assert [e["type"] for e in res["events"]] == ["saddle-node"]
