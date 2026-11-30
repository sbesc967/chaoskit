import numpy as np

from chaoskit import maps


def test_logistic_r4_lyapunov_is_ln2():
    lam = maps.lyapunov_1d(maps.logistic, maps.logistic_deriv, x0=0.3, n=100_000)
    assert abs(lam - np.log(2)) < 0.02, lam


def test_logistic_lyapunov_vectorised_sign():
    lam = maps.logistic_lyapunov([2.8, 3.5, 3.83, 4.0], n=20_000)
    assert lam[0] < 0 and lam[1] < 0          # fixed point, period 4
    assert lam[2] < 0                          # period-3 window
    assert abs(lam[3] - np.log(2)) < 0.02


def test_feigenbaum_delta():
    delta, deltas, R = maps.feigenbaum_delta(n_max=10)
    assert abs(delta - 4.669) < 0.01, deltas
    assert abs(R[1] - (1 + np.sqrt(5))) < 1e-12
    assert np.all(np.diff(R) > 0)


def test_bifurcation_diagram_periods():
    R, X = maps.bifurcation_diagram(maps.logistic, [2.8, 3.2, 3.5], n_transient=3000, n_keep=64)
    for r, period in [(2.8, 1), (3.2, 2), (3.5, 4)]:
        vals = np.unique(np.round(X[R == r], 6))
        assert len(vals) == period, (r, vals)


def test_cobweb_path_and_fixed_point_stability():
    p = maps.cobweb(lambda x: maps.logistic(x, 2.8), 0.2, 200)
    assert p.shape == (401, 2)
    x_star = 1 - 1 / 2.8
    assert abs(p[-1, 0] - x_star) < 1e-6
    st = maps.fixed_point_stability_1d(lambda x: maps.logistic_deriv(x, 2.8), x_star)
    assert st["stable"] and st["oscillatory"]   # f'(x*) = 2 - r = -0.8


def test_henon_inverse_and_standard_map_area():
    s = np.array([[0.3, 0.1], [-0.7, 0.2]])
    assert np.allclose(maps.henon_inverse(maps.henon(s)), s)
    J = maps.henon_jacobian(s[0])
    assert abs(np.linalg.det(J) + 0.3) < 1e-12     # det = -b
    # standard map is area preserving: numerical Jacobian determinant 1
    x0, h = np.array([1.0, 2.0]), 1e-6
    Js = np.column_stack([(maps.standard_map(x0 + e) - maps.standard_map(x0 - e)) / (2 * h)
                          for e in (np.array([h, 0]), np.array([0, h]))])
    assert abs(np.linalg.det(Js) - 1) < 1e-6
