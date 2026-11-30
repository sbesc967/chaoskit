import numpy as np

from chaoskit.embed import choose_m, choose_tau, embed, false_nearest_neighbors, mutual_information


def test_embed_shape_and_values():
    x = np.arange(10.0)
    Y = embed(x, 3, 2)
    assert Y.shape == (6, 3)
    assert np.array_equal(Y[0], [0, 2, 4]) and np.array_equal(Y[-1], [5, 7, 9])


def test_mi_tau_for_lorenz(lorenz):
    tau, info = choose_tau(lorenz[:, 0])
    assert info["rule"] == "first MI minimum"
    assert 10 <= tau <= 25, tau        # ~0.16 time units at dt=0.01
    I = mutual_information(lorenz[:, 0], 5)
    assert np.all(np.diff(I) < 0)


def test_fnn_lorenz_m_at_most_4(lorenz):
    m, info = choose_m(lorenz[:, 0], 16)
    assert m <= 4, info
    assert m == 3       # refined rule; the plain 10% rule gives 2 (FNN(2) ~ 5%)
    m_plain, _ = choose_m(lorenz[:, 0], 16, refine=False)
    assert m_plain in (2, 3)
    assert not info["plateau_warning"]


def test_fnn_plateau_on_noise():
    rng = np.random.default_rng(0)
    m, info = choose_m(rng.standard_normal(5000), 1)
    assert info["plateau_warning"]
    assert np.min(info["fnn"]) > 0.1


def test_tau_for_maps_and_noise(henon):
    from chaoskit import maps
    lg = maps.orbit(lambda x: maps.logistic(x, 4.0), 0.3, 5000)[100:]
    assert choose_tau(lg)[0] == 1          # MI minimum at ~8 is estimator jitter, not a real dip
    assert choose_tau(henon[:, 0])[0] == 1
    assert choose_tau(np.random.default_rng(0).standard_normal(5000))[0] == 1
