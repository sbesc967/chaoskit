"""Geometric noise reduction (B20).

``geometric_noise_reduction`` is the simplified Farmer-Sidorowich scheme with a
known model map M: each point is pulled toward its forward image M(y_{n-1}) and
its backward image M^{-1}(y_{n+1}). With ``weighting="jacobian"`` [added] the
three estimates are combined by inverse error covariance from the local
Jacobians, so the forward image is trusted along the stable direction and the
backward image along the unstable one (the stretching/squeezing argument of L49).

``simple_nonlinear_noise_reduction`` [added] is Schreiber's model-free local
averaging in delay space, for when no model is known.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .embed import embed


def _num_jac(M, y, h=1e-6):
    d = len(y)
    J = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = h
        J[:, j] = (M(y + e) - M(y - e)) / (2 * h)
    return J


def geometric_noise_reduction(Y, M, M_inv, jac=None, sweeps=3, weighting="jacobian"):
    """Clean a noisy orbit Y (shape (N, d)) of a known invertible map M.

    weighting="mean": y_n <- mean(y_n, M(y_{n-1}), M^{-1}(y_{n+1})).
    weighting="jacobian": inverse-covariance combination, with Cov[M(y_{n-1})] ~ J J^T
    and Cov[M^{-1}(y_{n+1})] ~ J_n^{-1} J_n^{-T} (unit noise on each observation).
    Endpoints are left unchanged. Returns the cleaned copy.
    """
    Y = np.asarray(Y, float).copy()
    d = Y.shape[1]
    I = np.eye(d)
    jac = jac or (lambda y: _num_jac(M, y))
    for _ in range(sweeps):
        a = M(Y[:-2])          # forward images of y_{n-1}
        b = M_inv(Y[2:])       # backward images of y_{n+1}
        mid = Y[1:-1]
        if weighting == "mean":
            Y[1:-1] = (mid + a + b) / 3.0
            continue
        new = np.empty_like(mid)
        for i in range(len(mid)):
            Jf = jac(Y[i])            # Jacobian at y_{n-1}
            Jn = jac(mid[i])          # Jacobian at y_n
            Wa = np.linalg.inv(Jf @ Jf.T + 1e-12 * I)
            Wb = Jn.T @ Jn            # inverse of (Jn^{-1} Jn^{-T})
            W = I + Wa + Wb
            new[i] = np.linalg.solve(W, mid[i] + Wa @ a[i] + Wb @ b[i])
        Y[1:-1] = new
    return Y


def simple_nonlinear_noise_reduction(x, m=5, tau=1, eps=None, iterations=2, theiler=0):
    """Schreiber (1993) simple nonlinear noise reduction for a scalar series.

    Replace the middle coordinate of each delay vector by its mean over the
    eps-neighbourhood in delay space. ``eps`` defaults to 2x the median nearest-
    neighbour distance. Returns the cleaned series (same length; edges untouched).
    """
    x = np.asarray(x, float).copy()
    c = (m // 2) * tau
    for _ in range(iterations):
        Y = embed(x, m, tau)
        tree = cKDTree(Y)
        if eps is None:
            d, _ = tree.query(Y[:: max(1, len(Y) // 500)], k=2)
            e = 2.0 * np.median(d[:, 1])
        else:
            e = eps
        nb = tree.query_ball_point(Y, e)
        new = x.copy()
        for i, ks in enumerate(nb):
            ks = np.asarray(ks)
            if theiler:
                ks = ks[(np.abs(ks - i) > theiler) | (ks == i)]
            new[i + c] = np.mean(x[ks + c])
        x = new
    return x
