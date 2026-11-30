import numpy as np

from chaoskit import control, denoise, maps, predict, surrogates
from chaoskit.embed import embed


def test_knn_skill_lorenz_and_decay(lorenz):
    r = predict.skill_vs_horizon(lorenz[:, 0], 3, 16, horizons=[1, 16, 100, 300])
    assert r["skill"][0] > 0.99
    assert r["nrmse"][0] < r["nrmse"][1] < r["nrmse"][3]      # predictability decays with horizon


def test_local_linear_beats_or_matches_knn(henon):
    x = henon[:5000, 0]
    knn = predict.skill_vs_horizon(x, 2, 1, horizons=[1], k=4)["nrmse"][0]
    ll = predict.skill_vs_horizon(x, 2, 1, horizons=[1], method="local_linear")["nrmse"][0]
    assert ll < knn and ll < 0.01


def test_iterated_prediction_henon(henon):
    x = henon[:, 0]
    model = predict.AnaloguePredictor(k=1, max_horizon=5).fit(x[:15000], 2, 1)
    fc = model.predict_iterated(x[:15000], 3)
    assert np.max(np.abs(fc - x[15000:15003])) < 0.1


def test_knn_no_skill_on_noise():
    x = np.random.default_rng(1).standard_normal(5000)
    r = predict.skill_vs_horizon(x, 3, 1, horizons=[1])
    assert r["skill"][0] < 0.05


def test_geometric_noise_reduction_henon(henon):
    rng = np.random.default_rng(0)
    clean = henon[:2000]
    noisy = clean + 0.003 * rng.standard_normal(clean.shape)
    f = lambda s: maps.henon(s)
    finv = lambda s: maps.henon_inverse(s)
    err0 = np.sqrt(np.mean((noisy - clean)[1:-1] ** 2))
    jac = lambda y: maps.henon_jacobian(y)
    out = denoise.geometric_noise_reduction(noisy, f, finv, jac=jac, sweeps=3)
    out_mean = denoise.geometric_noise_reduction(noisy, f, finv, sweeps=3, weighting="mean")
    err1 = np.sqrt(np.mean((out - clean)[5:-5] ** 2))
    err2 = np.sqrt(np.mean((out_mean - clean)[5:-5] ** 2))
    assert err1 < err0 / 3, (err0, err1)
    assert err1 < err2


def test_simple_nonlinear_noise_reduction(lorenz):
    rng = np.random.default_rng(0)
    x = lorenz[:5000, 0]
    noisy = x + 0.5 * rng.standard_normal(len(x))
    out = denoise.simple_nonlinear_noise_reduction(noisy, m=7, tau=2)
    e0 = np.sqrt(np.mean((noisy - x)[20:-20] ** 2))
    e1 = np.sqrt(np.mean((out - x)[20:-20] ** 2))
    assert e1 < 0.7 * e0, (e0, e1)


def test_ogy_logistic():
    r = control.ogy_logistic(r0=3.9, x0=0.3, n=3000, window=0.01, dr_max=0.05)
    assert r["capture_step"] is not None
    assert r["final_error"] < 1e-10
    assert r["max_kick"] <= 0.05 + 1e-15
    # without control the orbit stays chaotic
    free = control.ogy_logistic(r0=3.9, x0=0.3, n=3000, window=0.0)
    assert np.std(free["x"][-500:]) > 0.1


def test_surrogates_preserve_what_they_should(lorenz):
    x = lorenz[:4096, 0]
    p = surrogates.phase_randomized(x, seed=0)
    assert np.allclose(np.abs(np.fft.rfft(p - p.mean())), np.abs(np.fft.rfft(x - x.mean())), rtol=1e-8, atol=1e-6)
    assert not np.allclose(p, x)
    s = surrogates.shuffle(x, seed=0)
    assert np.array_equal(np.sort(s), np.sort(x))
    i = surrogates.iaaft(x, seed=0)
    assert np.array_equal(np.sort(i), np.sort(x))
    a0, a1 = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(i))
    assert np.linalg.norm(a1 - a0) / np.linalg.norm(a0) < 0.05
    a = surrogates.aaft(x, seed=0)
    assert np.array_equal(np.sort(a), np.sort(x))
