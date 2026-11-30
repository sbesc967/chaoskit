import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chaoskit.flows import lorenz_series, henon_series  # noqa: E402

LORENZ_LAMBDA1 = 0.9056   # Sprott (2003), sigma=10, rho=28, beta=8/3
LORENZ_D2 = 2.05          # Grassberger & Procaccia (1983): 2.05 +- 0.01
HENON_D2 = 1.21           # Grassberger & Procaccia (1983): 1.21 +- 0.01
HENON_DCAP = 1.26         # capacity dimension of the Henon attractor
HENON_LAMBDA1 = 0.419


@pytest.fixture(scope="session")
def lorenz():
    """10,000 Lorenz samples at dt = 0.01 after a 20 time-unit transient (RK4)."""
    return lorenz_series(10_000, dt=0.01)


@pytest.fixture(scope="session")
def lorenz_long():
    return lorenz_series(20_000, dt=0.01, x0=(-3.0, 2.0, 20.0))


@pytest.fixture(scope="session")
def henon():
    return henon_series(20_000)
