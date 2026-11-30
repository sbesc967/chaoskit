"""driven: stroboscopic maps, pendulum cascade, Lorenz map, van der Pol (course videos 39, 64-66, 73)."""
import numpy as np
import pytest

from chaoskit import driven as dr


def test_pendulum_cascade_video_66():
    g = [1.06, 1.07, 1.08, 1.0826, 1.105, 1.13]
    res = dr.bifurcation_sweep(dr.PENDULUM_EQS, "g", g, [-np.pi / 2, 0], 1.0, params=dr.PENDULUM_TAYLOR,
                               n_transient=400, n_keep=64, steps_per_period=100, angle_dims=[0])
    assert res["periods"] == [1, 2, 4, 8, None, 3]
    wrap = lambda a: np.mod(a + np.pi, 2 * np.pi) - np.pi
    assert wrap(res["points"][0, -1, 0]) == pytest.approx(-0.2466, abs=1e-4)
    assert sorted(wrap(res["points"][1, -2:, 0])) == pytest.approx([-0.3202, -0.1467], abs=1e-4)


def test_linear_small_drive_amplitude_video_65():
    P = dr.stroboscopic(dr.PENDULUM_EQS, [0, 0], 1.0, n_transient=60, n_keep=40, params={**dr.PENDULUM_TAYLOR, "g": 0.01},
                        steps_per_period=100)
    w, w0 = 2 * np.pi, 3 * np.pi
    b = w0 / 4
    A = 0.01 * w0 ** 2 / np.sqrt((w0 ** 2 - w ** 2) ** 2 + 4 * b * b * w * w)
    assert A * 20 == pytest.approx(0.309, abs=0.001)          # gamma = 0.2 linear amplitude
    t = np.linspace(0, 1, 401)
    from chaoskit.phaseplane import trajectory
    sys = dr.pendulum_system(0.01)
    _, X = trajectory(sys, P[-1], 1.0, n=401)
    assert 0.5 * np.ptp(X[:, 0]) == pytest.approx(A, rel=2e-3)


def test_detect_period_basic():
    x = np.tile([0.1, 0.5, 0.9], 30)
    assert dr.detect_period(x)["period"] == 3
    rng = np.random.default_rng(0)
    assert dr.detect_period(rng.random(80))["period"] is None


def test_lorenz_return_map_fixed_point_fast():
    r = dr.peak_return_map(["x' = 10*(y - x)", "y' = 28*x - y - x*z", "z' = x*y - 8/3*z"], [1, 1, 1], "z",
                           T=600, rtol=1e-9)
    assert r["fixed_point"] == pytest.approx(39.8, abs=0.15)
    assert r["slope_at_fixed_point"] < -1                      # |f'| > 1: unstable, chaos
    assert 29.5 < r["range"][0] < 32 and 45.5 < r["range"][1] < 47.6


@pytest.mark.slow
def test_lorenz_return_map_range_long_run_video_73():
    r = dr.peak_return_map(["x' = 10*(y - x)", "y' = 28*x - y - x*z", "z' = x*y - 8/3*z"], [1, 1, 1], "z",
                           T=2000, rtol=1e-10)
    assert r["range"][0] == pytest.approx(30.2, abs=0.4) and r["range"][1] == pytest.approx(47.1, abs=0.4)
    assert r["fixed_point"] == pytest.approx(39.8, abs=0.1)


@pytest.mark.parametrize("mu,rtol", [(30, 0.06), (100, 0.015)])
def test_van_der_pol_relaxation_period_video_39(mu, rtol):
    r = dr.limit_cycle_period(["x' = mu*(y - (x**3/3 - x))", "y' = -x/mu"], [2, 0], params={"mu": mu},
                              T_guess=1.614 * mu + 8)
    assert r["period"] == pytest.approx((3 - 2 * np.log(2)) * mu, rel=rtol)
    assert r["period"] == pytest.approx(dr.van_der_pol_period_asymptotic(mu), rel=0.005)


def test_hopf_normal_form_cycle_video_42():
    mu, om, b = 0.25, 1.0, 0.5
    eqs = [f"x' = {mu}*x - (om + b*(x**2+y**2))*y - x*(x**2+y**2)", f"y' = {mu}*y + (om + b*(x**2+y**2))*x - y*(x**2+y**2)"]
    r = dr.limit_cycle_period(eqs, [0.1, 0], params={"om": om, "b": b}, T_guess=6)
    assert r["period"] == pytest.approx(2 * np.pi / (om + b * mu), rel=1e-6)
