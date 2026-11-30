"""delay: DDE solver and characteristic roots (course videos 53-55)."""
import numpy as np
import pytest

from chaoskit import delay as dl


def test_method_of_steps_exact_piecewise_polynomial():
    # x' = -x(t-1), x = 1 on [-1, 0]: x = 1-t on [0,1]; 1-t+(t-1)^2/2 on [1,2]; x(3) = -1/6
    t, X = dl.solve_dde(lambda t, x, xd: -xd[0], 1.0, [1.0], (0, 3), h=0.1)
    assert X[np.argmin(abs(t - 2))][0] == pytest.approx(-0.5, abs=1e-12)
    assert X[-1][0] == pytest.approx(-1 / 6, abs=1e-12)


def test_fourth_order_convergence_with_smooth_history():
    f = lambda t, x, xd: -xd[0]
    ref = dl.solve_dde(f, np.cos, [1.0], (0, 10), h=1e-3)[1][-1, 0]
    e1 = abs(dl.solve_dde(f, np.cos, [1.0], (0, 10), h=0.2)[1][-1, 0] - ref)
    e2 = abs(dl.solve_dde(f, np.cos, [1.0], (0, 10), h=0.1)[1][-1, 0] - ref)
    assert e1 / e2 > 10          # order ~4 -> ratio ~16


def test_decay_rate_r1_tau02_video_54():
    lam = dl.scalar_roots(0.0, -1.0, 0.2)[0]
    assert lam.imag == 0 and -lam.real == pytest.approx(1.2959, abs=1e-4)
    t, X = dl.solve_dde(lambda t, x, xd: -xd[0], 1.0, [0.2], (0, 20), h=0.01)
    sel = (t > 5) & (t < 15)
    assert -np.polyfit(t[sel], np.log(X[sel, 0]), 1)[0] == pytest.approx(1.29586, abs=1e-4)


def test_critical_delay_rate_e_times_r():
    for r in (1.0, 2.5):
        reg = dl.linear_delay_regime(r, 1 / (np.e * r))
        assert reg["decay_rate"] == pytest.approx(np.e * r, rel=1e-6)
        assert reg["regime"].startswith("critical")


@pytest.mark.parametrize("rtau,regime", [(0.2, "monotone decay"), (0.36, "monotone decay"), (0.38, "damped oscillation"),
                                         (1.5, "damped oscillation"), (1.6, "growing oscillation (unstable)")])
def test_regimes_thresholds_1_over_e_and_pi_over_2(rtau, regime):
    assert dl.linear_delay_regime(1.0, rtau)["regime"] == regime


def test_monotone_vs_overshoot_in_simulation():
    f = lambda t, x, xd: -xd[0]
    _, Xa = dl.solve_dde(f, 1.0, [0.3], (0, 30), h=0.01)     # r tau = 0.3 < 1/e
    _, Xb = dl.solve_dde(f, 1.0, [0.5], (0, 30), h=0.01)     # r tau = 0.5 > 1/e
    assert np.all(Xa[:, 0] > 0) and np.any(Xb[:, 0] < 0)


def test_neutral_oscillation_period_4tau_video_55():
    for r in (1.0, 2.0):
        tau = np.pi / (2 * r)
        reg = dl.linear_delay_regime(r, tau)
        assert reg["rightmost_root"].real == pytest.approx(0, abs=1e-12)
        assert reg["period"] == pytest.approx(4 * tau, rel=1e-10)
        t, X = dl.solve_dde(lambda t, x, xd: -r * xd[0], 1.0, [tau], (0, 60 * tau), h=tau / 150)
        assert dl.oscillation_period(t, X[:, 0]) == pytest.approx(4 * tau, rel=1e-4)
        late = np.abs(X[len(X) // 2:, 0]).max()
        assert 0.5 < late < 2.0      # neither decays nor grows


def test_spectral_roots_match_lambert_w():
    for tau in (0.2, 1.0, np.pi / 2, 2.0):
        lw = dl.scalar_roots(0.0, -1.0, tau)[:4]
        sp_ = dl.characteristic_roots([[0.0]], [[[-1.0]]], [tau], n_roots=4)
        assert np.allclose(sorted(lw, key=lambda z: (round(z.real, 6), z.imag)),
                           sorted(sp_, key=lambda z: (round(z.real, 6), z.imag)), atol=1e-8)


def test_hutchinson_from_string_stable_iff_rtau_below_pi_over_2():
    for tau, stable in [(1.4, True), (1.5, True), (1.65, False), (2.0, False)]:
        H = dl.DDESystem(["N' = r*N*(1 - N(t - tau)/K)"], {"r": 1, "tau": tau, "K": 100})
        eq = [x[0] for x in H.equilibria(box=[(-10, 200)])]
        assert eq == pytest.approx([0, 100])
        assert H.stability([100])["stable"] is stable
    H = dl.DDESystem(["N' = r*N*(1 - N(t - tau)/K)"], {"r": 1, "tau": 1.7, "K": 100})
    t, X = H.solve(50.0, 300, h=0.02)
    assert np.ptp(X[-3000:, 0]) > 100           # limit cycle beyond r tau = pi/2
    H = dl.DDESystem(["N' = r*N*(1 - N(t - tau)/K)"], {"r": 1, "tau": 1.4, "K": 100})
    t, X = H.solve(50.0, 300, h=0.02)
    assert abs(X[-1, 0] - 100) < 0.01


def test_two_delays_and_system():
    S = dl.DDESystem(["x' = -x(t-1) - 0.5*x(t-2)"])
    assert S.delays == [1.0, 2.0]
    lam = S.stability([0])["roots"][0]
    assert abs(lam + np.exp(-lam) + 0.5 * np.exp(-2 * lam)) < 1e-10
    # delayed SIR-like 2-D system parses, solves and linearises
    S2 = dl.DDESystem(["S' = -b*S*I + m*(1 - S)", "I' = b*S(t - T)*I(t - T) - g*I"],
                      {"b": 3, "g": 1, "m": 0.05, "T": 0.5})
    t, X = S2.solve([0.99, 0.01], 50, h=0.01)
    assert np.all(np.isfinite(X)) and X.shape[1] == 2
    st = S2.stability([1.0, 0.0])
    assert not st["stable"]        # disease-free state unstable when b/g = 3 > 1
