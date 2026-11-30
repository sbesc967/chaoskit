"""OGY control of chaos on the logistic map (B21)."""
from __future__ import annotations

import numpy as np


def ogy_logistic(r0=3.9, x0=0.3, n=2000, window=0.01, dr_max=0.05, control_on=0):
    """Stabilise the period-1 UPO x* = 1 - 1/r0 of the chaotic logistic map with tiny kicks.

    Waits for the chaotic orbit to wander within ``window`` of x* (denseness),
    then each step chooses dr = -a (x_n - x*) / g, with a = f'(x*) = r0 (1 - 2x*)
    and g = df/dr at x* = x*(1 - x*), clipped to |dr| <= dr_max, so the next iterate
    lands (to first order) on x*. Control is active from step ``control_on``.

    Returns dict(x, dr, x_star, capture_step (first step control fired or None),
    max_kick, final_error).
    """
    x_star = 1.0 - 1.0 / r0
    a = r0 * (1 - 2 * x_star)
    g = x_star * (1 - x_star)
    x = np.empty(n + 1)
    dr = np.zeros(n)
    x[0] = x0
    capture = None
    for i in range(n):
        d = 0.0
        if i >= control_on and abs(x[i] - x_star) < window:
            d = float(np.clip(-a * (x[i] - x_star) / g, -dr_max, dr_max))
            if capture is None:
                capture = i
        dr[i] = d
        x[i + 1] = (r0 + d) * x[i] * (1 - x[i])
    return {"x": x, "dr": dr, "x_star": x_star, "capture_step": capture,
            "max_kick": float(np.max(np.abs(dr))), "final_error": float(abs(x[-1] - x_star))}
