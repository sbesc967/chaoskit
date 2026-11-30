"""Surrogate data for null-hypothesis tests.

shuffle          - destroys all temporal structure (null: i.i.d. noise).
phase_randomized - keeps the power spectrum (hence autocorrelation), randomises
                   Fourier phases; output is Gaussian (null: linear Gaussian process).
aaft / iaaft     - [added] also keep the amplitude distribution (null: a linear
                   Gaussian process seen through a static monotone transform).
                   ``analyze`` uses IAAFT by default so a non-Gaussian histogram
                   alone cannot masquerade as nonlinearity.
"""
from __future__ import annotations

import numpy as np


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def shuffle(x, seed=None):
    x = np.asarray(x, float).copy()
    _rng(seed).shuffle(x)
    return x


def phase_randomized(x, seed=None):
    """Fourier-transform surrogate: same amplitude spectrum, uniform random phases."""
    x = np.asarray(x, float)
    rng = _rng(seed)
    n = len(x)
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0  # Nyquist bin must stay real
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), n) + x.mean()


def aaft(x, seed=None):
    """Amplitude-adjusted Fourier transform surrogate (Theiler et al. 1992)."""
    x = np.asarray(x, float)
    rng = _rng(seed)
    n = len(x)
    ranks = np.argsort(np.argsort(x))
    g = np.sort(rng.standard_normal(n))[ranks]
    s = phase_randomized(g, rng)
    return np.sort(x)[np.argsort(np.argsort(s))]


def iaaft(x, n_iter=100, seed=None, tol=1e-8):
    """Iterative AAFT (Schreiber & Schmitz 1996): matches spectrum and distribution."""
    x = np.asarray(x, float)
    rng = _rng(seed)
    amp = np.abs(np.fft.rfft(x))
    xs = np.sort(x)
    s = rng.permutation(x)
    prev = None
    for _ in range(n_iter):
        S = np.fft.rfft(s)
        s = np.fft.irfft(amp * np.exp(1j * np.angle(S)), len(x))
        ranks = np.argsort(np.argsort(s))
        s = xs[ranks]
        if prev is not None and np.array_equal(ranks, prev):
            break
        prev = ranks
    return s


SURROGATES = {"shuffle": shuffle, "phase": phase_randomized, "aaft": aaft, "iaaft": iaaft}


def make_surrogates(x, n=19, kind="iaaft", seed=0):
    rng = np.random.default_rng(seed)
    f = SURROGATES[kind]
    return [f(x, seed=rng) for _ in range(n)]
