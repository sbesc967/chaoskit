import numpy as np

from chaoskit import flows


def test_bradley_sho_first_step():
    x0 = np.array([1.0, 0.0])
    assert np.allclose(flows.euler_step(flows.sho, 0, x0, 0.1), [1.0, -0.1])
    assert np.allclose(flows.bradley_backward_euler_step(flows.sho, 0, x0, 0.1), [0.99, -0.1])


def test_sho_euler_energy_grows_rk4_conserves():
    x0 = [1.0, 0.0]
    E0 = 0.5
    _, Xe = flows.integrate(flows.sho, x0, 0.1, 1000, method="euler")
    _, Xr = flows.integrate(flows.sho, x0, 0.1, 1000, method="rk4")
    _, Xr2 = flows.integrate(flows.sho, x0, 0.01, 10_000, method="rk4")
    Ee, Er, Er2 = flows.sho_energy(Xe), flows.sho_energy(Xr), flows.sho_energy(Xr2)
    assert np.all(np.diff(Ee) > 0) and Ee[-1] > 100 * E0      # (1+h^2)^n growth: numerical negative damping
    assert abs(Er[-1] - E0) / E0 < 1e-4                        # RK4, h=0.1, T=100
    assert abs(Er2[-1] - E0) / E0 < 1e-9                       # RK4, h=0.01, T=100


def test_backward_euler_variants_damp():
    x0 = [1.0, 0.0]
    for m in ("bradley_backward_euler", "backward_euler"):
        _, X = flows.integrate(flows.sho, x0, 0.1, 500, method=m)
        E = flows.sho_energy(X)
        assert E[-1] < 0.5 * E[0], m      # numerical positive damping: spirals in


def test_rk4_fourth_order():
    errs = []
    for h in (0.1, 0.05):
        n = int(round(10 / h))
        _, X = flows.integrate(flows.sho, [1.0, 0.0], h, n, method="rk4")
        errs.append(abs(X[-1, 0] - np.cos(10.0)))
    order = np.log2(errs[0] / errs[1])
    assert 3.7 < order < 4.3, order


def test_trapezoid_second_order():
    errs = []
    for h in (0.02, 0.01):
        n = int(round(10 / h))
        _, X = flows.integrate(flows.sho, [1.0, 0.0], h, n, method="trapezoid")
        errs.append(abs(X[-1, 0] - np.cos(10.0)))
    assert 1.8 < np.log2(errs[0] / errs[1]) < 2.2


def test_adaptive_step_doubling_accuracy():
    t, X, hs = flows.adaptive_step_doubling(flows.sho, [1.0, 0.0], 10.0, h0=0.5, tol=1e-9)
    assert abs(t[-1] - 10.0) < 1e-12
    assert np.max(np.abs(X[:, 0] - np.cos(t))) < 1e-6
    assert hs.min() < 0.5    # it actually adapted


def test_velocity_verlet_bounded_energy():
    t, Q, V = flows.velocity_verlet(lambda q: -q, [1.0], [0.0], 0.1, 100_000)
    E = 0.5 * V[:, 0] ** 2 + 0.5 * Q[:, 0] ** 2
    assert np.max(np.abs(E - 0.5)) < 0.5 * 0.1 ** 2      # O(h^2) oscillation, no secular drift


def test_lorenz_and_rossler_bounded():
    X = flows.lorenz_series(2000, 0.01)
    assert np.all(np.abs(X[:, :2]) < 30) and np.all((X[:, 2] > 0) & (X[:, 2] < 60))
    R = flows.rossler_series(2000, 0.05)
    assert np.all(np.isfinite(R)) and np.max(np.abs(R[:, 0])) < 20


def test_solver_due_diligence_harness():
    inv = lambda t, X: float(X[-1, 0])
    rows = flows.solver_due_diligence(flows.sho, [1.0, 0.0], 5.0, 0.1, inv, methods=("rk4", "euler"), refinements=2)
    rk = [r["invariant"] for r in rows if r["method"] == "rk4"]
    assert abs(rk[-1] - np.cos(5)) < 1e-7 and len(rows) == 6
