import numpy as np
import pytest

from chaoskit.embed import embed
from chaoskit.invariants import (box_counting_dimension, cantor_set_points, correlation_dimension,
                                 kantz_lyapunov, wolf_lyapunov)
from conftest import HENON_D2, HENON_DCAP, HENON_LAMBDA1, LORENZ_D2, LORENZ_LAMBDA1


def test_cantor_box_dimension():
    r = box_counting_dimension(cantor_set_points(100_000))
    assert abs(r["dim"] - np.log(2) / np.log(3)) < 0.03, r["dim"]


def test_unit_square_box_dimension():
    rng = np.random.default_rng(0)
    r = box_counting_dimension(rng.uniform(size=(100_000, 2)))
    assert abs(r["dim"] - 2.0) < 0.1


def test_henon_dimensions(henon):
    d2 = correlation_dimension(henon)["dim"]
    assert abs(d2 - HENON_D2) < 0.1, d2              # "Henon d ~ 1.2"
    from chaoskit.flows import henon_series
    dcap = box_counting_dimension(henon_series(100_000))["dim"]
    assert abs(dcap - HENON_DCAP) < 0.1, dcap
    assert d2 <= dcap + 0.02                          # d_corr <= d_cap


def test_lorenz_correlation_dimension_state_space(lorenz):
    d = correlation_dimension(lorenz, theiler=50)["dim"]
    assert abs(d - LORENZ_D2) < 0.2, d


def test_lorenz_correlation_dimension_from_x_embedding(lorenz, lorenz_long):
    for X in (lorenz, lorenz_long):
        for m in (3, 4):
            d = correlation_dimension(embed(X[:, 0], m, 16), theiler=48, n_ref=3000)["dim"]
            assert abs(d - LORENZ_D2) < 0.2, (len(X), m, d)


def test_theiler_window_matters_for_oversampled_flow(lorenz):
    Y = embed(lorenz[:, 0], 3, 16)
    eps = np.array([0.05])
    from chaoskit.invariants import correlation_sum
    c0, _ = correlation_sum(Y, eps, theiler=0)
    c1, _ = correlation_sum(Y, eps, theiler=48)
    assert c1[0] < c0[0]   # temporal neighbours inflate C at small eps


def test_kantz_lorenz_from_x(lorenz, lorenz_long):
    for X in (lorenz, lorenz_long):
        r = kantz_lyapunov(X[:, 0], 3, 16, 0.01)
        assert abs(r["lambda1"] - LORENZ_LAMBDA1) / LORENZ_LAMBDA1 < 0.25, r["lambdas"]


def test_kantz_henon(henon):
    r = kantz_lyapunov(henon[:5000, 0], 2, 1, 1.0)
    assert abs(r["lambda1"] - HENON_LAMBDA1) < 0.05, r["lambdas"]


def test_wolf_lorenz(lorenz):
    r = wolf_lyapunov(embed(lorenz[:, 0], 3, 16), 0.01, evolve=16)
    assert abs(r["lambda1"] - LORENZ_LAMBDA1) / LORENZ_LAMBDA1 < 0.25, r
    assert r["replacements"] > 10
