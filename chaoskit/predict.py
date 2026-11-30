"""Prediction by the method of analogues / k-NN and local linear maps (B19)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .embed import embed


class AnaloguePredictor:
    """Delay-space analogue forecaster (B19).

    fit(x, m, tau) stores the training series and a KD-tree over delay vectors
    whose future values exist. ``predict(Y_query, h)`` forecasts h samples ahead
    of each query vector's last coordinate, directly (neighbours' h-step images):
      method="knn"          mean (or distance-weighted mean) of neighbours' images;
                            k=1 is Lorenz's original method of analogues;
      method="local_linear" affine least-squares fit on the neighbours (Sauer-style patch).
    """

    def __init__(self, k=4, method="knn", weighted=False, max_horizon=200):
        self.k, self.method, self.weighted, self.max_horizon = k, method, weighted, max_horizon

    def fit(self, x, m, tau):
        self.x = np.asarray(x, float).ravel()
        self.m, self.tau = int(m), int(tau)
        Y = embed(self.x, m, tau)
        # last-coordinate index of row i is i + (m-1)tau; keep rows with max_horizon of future
        n_ok = len(Y) - self.max_horizon
        if n_ok < max(10, self.k + 1):
            raise ValueError("training series too short")
        self.Y = Y[:n_ok]
        self.last = np.arange(n_ok) + (m - 1) * tau
        self.tree = cKDTree(self.Y)
        return self

    def predict(self, Yq, h=1):
        Yq = np.atleast_2d(np.asarray(Yq, float))
        h = int(h)
        if h > self.max_horizon:
            raise ValueError("h exceeds max_horizon given at construction")
        k = self.k if self.method == "knn" else max(self.k, 2 * self.m + 2)
        d, idx = self.tree.query(Yq, k=k)
        d = d.reshape(len(Yq), -1)
        idx = idx.reshape(len(Yq), -1)
        targets = self.x[self.last[idx] + h]
        if self.method == "knn":
            if self.weighted:
                w = 1.0 / (d + 1e-12)
                return np.sum(w * targets, axis=1) / np.sum(w, axis=1)
            return targets.mean(axis=1)
        # local linear: per-query affine fit  x_{t+h} ~ a . y + b
        out = np.empty(len(Yq))
        for i in range(len(Yq)):
            A = np.column_stack([self.Y[idx[i]], np.ones(idx.shape[1])])
            coef, *_ = np.linalg.lstsq(A, targets[i], rcond=1e-6)
            out[i] = np.r_[Yq[i], 1.0] @ coef
        return out

    def predict_iterated(self, history, steps):
        """Iterated one-step forecast: feed each prediction back into the delay vector."""
        buf = list(np.asarray(history, float)[-((self.m - 1) * self.tau + 1):])
        out = []
        for _ in range(steps):
            y = np.array([buf[len(buf) - 1 - (self.m - 1 - j) * self.tau] for j in range(self.m)])
            p = float(self.predict(y, 1)[0])
            out.append(p)
            buf.append(p)
        return np.array(out)


def skill_vs_horizon(x, m, tau, horizons=None, k=4, method="knn", train_frac=0.9,
                     n_test=1000, seed=0):
    """Out-of-sample forecast error vs horizon (B19).

    Trains on the first ``train_frac`` of x and scores direct h-step forecasts of
    up to ``n_test`` delay vectors from the held-out tail. Returns dict with
    horizons, nrmse (RMSE / std of the test targets) and skill = 1 - nrmse^2
    (1 = perfect, 0 = no better than the mean, negative = worse).
    """
    x = np.asarray(x, float).ravel()
    if horizons is None:
        horizons = np.unique(np.r_[1, np.round(np.geomspace(1, 10 * tau, 12)).astype(int)])
    horizons = np.asarray(horizons, int)
    hmax = int(horizons.max())
    n_train = int(train_frac * len(x))
    model = AnaloguePredictor(k=k, method=method, max_horizon=hmax).fit(x[:n_train], m, tau)
    test = x[n_train - (m - 1) * tau:]  # allow the first test vector to use training history
    Yt = embed(test, m, tau)
    n_q = len(Yt) - hmax
    if n_q < 20:
        raise ValueError("test segment too short for these horizons")
    rng = np.random.default_rng(seed)
    q = np.arange(n_q) if n_q <= n_test else np.sort(rng.choice(n_q, n_test, replace=False))
    last = q + (m - 1) * tau
    nrmse = np.empty(len(horizons))
    for i, h in enumerate(horizons):
        pred = model.predict(Yt[q], h)
        truth = test[last + h]
        nrmse[i] = np.sqrt(np.mean((pred - truth) ** 2)) / (np.std(truth) + 1e-300)
    return {"horizons": horizons, "nrmse": nrmse, "skill": 1 - nrmse ** 2}


def persistence_skill(x, horizons, train_frac=0.9):
    """Baseline: predict x_{t+h} = x_t on the held-out tail."""
    x = np.asarray(x, float)
    test = x[int(train_frac * len(x)):]
    out = []
    for h in horizons:
        e = test[h:] - test[:-h]
        out.append(np.sqrt(np.mean(e ** 2)) / np.std(test[h:]))
    return np.array(out)
