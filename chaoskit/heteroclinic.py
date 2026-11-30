"""Detect heteroclinic-cycle dynamics in a trajectory (SFI "Visual Approach", Unit 4).

A trajectory attracted to a heteroclinic cycle visits a sequence of saddles in a fixed
order, lingering longer at each visit: dwell times grow geometrically, so switching
times are evenly spaced in log t. It is neither periodic nor chaotic, and a standard
period / Lyapunov / spectrum analysis misreads it (as a slowing oscillation or as
drift). This module

* finds the saddles a trajectory lingers near (or takes them from you),
* segments the series into dwell episodes and their visiting order,
* fits the dwell-time growth ratio ρ (ln D_n vs n), the log-time spacing, and
  predicts the next switch,
* predicts ρ from the saddles' eigenvalues (product of contracting/expanding rates
  round the cycle, Krupa-Melbourne), so data and model can be checked against each
  other,
* integrates positive (Kolmogorov-form) systems in log variables, which is necessary
  near a heteroclinic cycle: populations fall to 1e-100 and below, and a naive
  integration underflows to 0 and locks onto a spurious orbit.

Works on any (N, d) array with times - simulated or measured (CSV via the CLI).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .symbolic import ODESystem

__all__ = ["may_leonard", "integrate_log", "find_saddles", "dwell_episodes", "analyze_dwell",
           "predicted_dwell_ratio", "plot_dwell"]


def may_leonard(alpha, beta):
    """May-Leonard 3-species cyclic competition (1975) as an ODESystem."""
    eqs = ["N1' = N1*(1 - N1 - al*N2 - be*N3)",
           "N2' = N2*(1 - N2 - al*N3 - be*N1)",
           "N3' = N3*(1 - N3 - al*N1 - be*N2)"]
    return ODESystem(eqs, {"al": alpha, "be": beta})


def integrate_log(sys, x0, T, n_out=20000, rtol=1e-10, atol=1e-12, max_step=0.5, log_time=False):
    """Integrate a positive system x_i' = F_i(x) in u_i = ln x_i (u' = F(e^u)/e^u).

    Returns (t, U) with U = ln x (shape (n_out, d)); exp(U) may underflow, U never does.
    ``log_time=True`` spaces the output geometrically in t (good for slowing dynamics).
    """
    sys = sys if isinstance(sys, ODESystem) else ODESystem(sys)

    def g(t, u):
        x = np.exp(u)
        return sys.F(x) / x

    if log_time:
        t_eval = np.concatenate([[0.0], np.geomspace(1e-2, T, n_out - 1)])
    else:
        t_eval = np.linspace(0, T, n_out)
    sol = solve_ivp(g, [0, T], np.log(np.asarray(x0, float)), t_eval=t_eval, rtol=rtol, atol=atol,
                    max_step=max_step, method="DOP853")
    return sol.t, sol.y.T


def find_saddles(t, X, speed_frac=0.02, radius=None, min_time_frac=0.01):
    """Locations where the trajectory is slow for a substantial time (candidate saddles).

    Points with speed |dX/dt| below ``speed_frac`` x the 99th-percentile speed are greedily
    clustered (``radius`` default 10% of the data spread); clusters holding at least
    ``min_time_frac`` of the total time are returned as an array (k, d).
    """
    t, X = np.asarray(t, float), np.asarray(X, float)
    V = np.gradient(X, t, axis=0)
    s = np.linalg.norm(V, axis=1)
    spread = float(np.max(np.ptp(X, axis=0)))
    radius = radius or 0.1 * spread
    slow = s < speed_frac * np.percentile(s, 99)
    dt = np.gradient(t)
    centers, weights = [], []
    for i in np.nonzero(slow)[0]:
        for j, c in enumerate(centers):
            if np.linalg.norm(X[i] - c) < radius:
                weights[j] += dt[i]
                break
        else:
            centers.append(X[i].copy())
            weights.append(dt[i])
    keep = [c for c, w in zip(centers, weights) if w >= min_time_frac * (t[-1] - t[0])]
    # refine each to the median of the slow points around it
    out = []
    for c in keep:
        sel = slow & (np.linalg.norm(X - c, axis=1) < radius)
        out.append(np.median(X[sel], axis=0))
    return np.array(out)


def dwell_episodes(t, X, saddles, radius=None):
    """Contiguous intervals spent within ``radius`` of each saddle.

    Returns a list of dicts (saddle, start, end, duration), in time order. Gaps (transits)
    are not episodes. The first and last episodes may be truncated by the data window and are
    flagged ``complete=False``.
    """
    t, X, S = np.asarray(t, float), np.asarray(X, float), np.atleast_2d(np.asarray(saddles, float))
    spread = float(np.max(np.ptp(X, axis=0)))
    radius = radius or 0.1 * spread
    d = np.linalg.norm(X[:, None, :] - S[None, :, :], axis=2)
    lab = np.where(d.min(1) < radius, d.argmin(1), -1)
    eps = []
    i = 0
    n = len(t)
    while i < n:
        if lab[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and lab[j + 1] == lab[i]:
            j += 1
        eps.append({"saddle": int(lab[i]), "start": float(t[i]), "end": float(t[j]),
                    "duration": float(t[j] - t[i]), "complete": i > 0 and j < n - 1})
        i = j + 1
    # merge consecutive episodes at the same saddle (brief excursions beyond the radius)
    merged = []
    for e in eps:
        if merged and merged[-1]["saddle"] == e["saddle"]:
            merged[-1]["end"] = e["end"]
            merged[-1]["duration"] = merged[-1]["end"] - merged[-1]["start"]
            merged[-1]["complete"] = e["complete"]
        else:
            merged.append(dict(e))
    return merged


def _cycle_pattern(labels):
    for k in range(1, len(labels) // 2 + 1):
        pat = labels[:k]
        if all(labels[i] == pat[i % k] for i in range(len(labels))):
            return pat
    return None


def analyze_dwell(t, X, saddles=None, radius=None, skip=2, last=8):
    """Full heteroclinic-cycle diagnosis of a trajectory.

    skip : number of initial episodes treated as transient.
    last : number of most recent ratios used for the "current" ratio estimate.
    Returns dict(saddles, episodes, order, cycle, durations, ratios, rho_fit, r2, rho_recent,
    log_time_spacing (mean, std of the last 3 Δ ln t_switch; tends to ln ρ as t grows),
    log_time_spacing_all, verdict, next_switch_estimate).
    """
    t, X = np.asarray(t, float), np.asarray(X, float)
    if saddles is None:
        saddles = find_saddles(t, X, radius=radius)
    if len(saddles) == 0:
        return {"saddles": np.zeros((0, X.shape[1])), "episodes": [], "order": [], "cycle": None,
                "durations": np.array([]), "rho_fit": None,
                "verdict": "no slow (saddle-like) dwell regions found: not heteroclinic switching"}
    eps = dwell_episodes(t, X, saddles, radius)
    full = [e for e in eps if e["complete"]]
    order = [e["saddle"] for e in eps]
    cyc = _cycle_pattern(order[1:]) if len(order) > 4 else None
    D = np.array([e["duration"] for e in full])[skip:]
    starts = np.array([e["start"] for e in full])[skip:]
    out = {"saddles": np.asarray(saddles), "episodes": eps, "order": order, "cycle": cyc, "durations": D}
    if len(D) < 4 or np.any(D <= 0):
        out.update(verdict="too few dwell episodes to judge", rho_fit=None)
        return out
    n = np.arange(len(D))
    k, b = np.polyfit(n, np.log(D), 1)
    resid = np.log(D) - (k * n + b)
    r2 = 1 - resid.var() / np.log(D).var() if np.log(D).var() > 0 else 0.0
    ratios = D[1:] / D[:-1]
    rho_recent = float(np.exp(np.mean(np.log(ratios[-last:]))))
    st_all = np.array([e["start"] for e in eps if e["start"] > 0])
    lt = np.diff(np.log(st_all))[-3:] if len(st_all) > 3 else np.array([])
    lt_all = np.diff(np.log(st_all)) if len(st_all) > 1 else np.array([])
    rho = float(np.exp(k))
    if rho > 1.05 and r2 > 0.8 and cyc is not None and len(cyc) >= 2:
        verdict = (f"heteroclinic cycle: saddles visited in repeating order {cyc}, dwell times grow "
                   f"geometrically (ratio {rho:.3g} per visit, recent {rho_recent:.3g}); switches evenly spaced in log t")
    elif abs(rho - 1) <= 0.05 and cyc is not None:
        verdict = f"periodic switching among saddles {cyc} (dwell times constant, ratio {rho:.3g})"
    elif rho < 0.95:
        verdict = f"dwell times shrinking (ratio {rho:.3g}): moving away from the saddles"
    else:
        verdict = f"irregular switching (ratio {rho:.3g}, fit R² {r2:.2f})"
    out.update(ratios=ratios, rho_fit=rho, r2=float(r2), rho_recent=rho_recent,
               log_time_spacing=(float(np.mean(lt)), float(np.std(lt))) if len(lt) else None,
               log_time_spacing_all=lt_all,
               next_switch_estimate=float(full[-1]["end"] + D[-1] * rho_recent) if full else None,
               verdict=verdict)
    return out


def predicted_dwell_ratio(sys, saddles, order):
    """Dwell-time growth ratio predicted from linearisation at the saddles of a cycle.

    For each saddle in ``order``: e = its (single) unstable eigenvalue (exit), c = -(stable
    eigenvalue whose eigenvector best aligns with the arrival direction from the previous
    saddle). Per-cycle ratio Π c/e; per-visit ratio its k-th root. Cycle attracting iff Π c > Π e.
    """
    sys = sys if isinstance(sys, ODESystem) else ODESystem(sys)
    S = [np.asarray(saddles[i], float) for i in order]
    k = len(S)
    prod, per = 1.0, []
    for i in range(k):
        x, prev = S[i], S[i - 1]
        ev, V = np.linalg.eig(sys.J(x))
        ev, V = ev.real, V.real
        e = ev[ev > 1e-9]
        if len(e) != 1:
            raise ValueError(f"saddle {x} has {len(e)} unstable directions; need exactly one")
        arr = prev - x
        stab = np.nonzero(ev < -1e-9)[0]
        j = stab[np.argmax([abs(V[:, s] @ arr) / np.linalg.norm(V[:, s]) for s in stab])]
        c = -ev[j]
        per.append((c, float(e[0])))
        prod *= c / e[0]
    return {"per_saddle": per, "cycle_ratio": prod, "per_visit_ratio": prod ** (1.0 / k), "attracting": prod > 1}


def plot_dwell(t, X, res, path=None, names=None, title=None):
    """Two panels: x_i vs log t (switches evenly spaced) and dwell time vs visit (log axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = names or [f"x{i + 1}" for i in range(X.shape[1])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    sel = t > 0
    for i in range(X.shape[1]):
        a1.plot(t[sel], X[sel, i], lw=1.2, label=names[i])
    a1.set_xscale("log")
    a1.set_xlabel("t (log scale)")
    a1.set_ylabel("population")
    a1.legend(loc="center left", fontsize=8)
    a1.set_title("switches evenly spaced in log t")
    D = res["durations"]
    n = np.arange(len(D))
    a2.semilogy(n, D, "o", color="k", label="measured dwell")
    if res.get("rho_fit"):
        k, b = np.polyfit(n, np.log(D), 1)
        a2.semilogy(n, np.exp(k * n + b), "-", color="tab:red", label=f"fit ratio {res['rho_fit']:.3f}")
    a2.set_xlabel("visit number")
    a2.set_ylabel("dwell time near saddle")
    a2.legend(fontsize=8)
    a2.set_title("geometric growth of dwell times")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
    plt.close(fig)
    return fig
