"""Demo figure for the v0.3 chance-or-chaos tools.

(a) complexity-entropy plane: where chaos, noise, periodic and real data sit, coloured by the
    classifier's verdict;  (b) the cost of prediction: horizon vs measurement precision, theory
    ln(tol/delta0)/lambda against two-orbit experiments;  (c) measured Feigenbaum deltas, their
    weighted mean and the tension with 4.669.

    python examples/demo_chance.py [out.png]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from chaoskit import complexity as cx, feigenbaum as fb, maps  # noqa: E402
from chaoskit.chance import chance_or_chaos  # noqa: E402
from chaoskit.flows import henon_series, lorenz_series  # noqa: E402
from chaoskit.predictability import twin_horizon, lyapunov_spectrum_map  # noqa: E402
from chaoskit.series import load_series  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/workspace/work/pl5/demo/chance_or_chaos_demo.png"
SUNSPOTS = "/workspace/web/downloads/SN_m_tot_V2.0.csv"


def logistic(r, n, x0=0.3, skip=500):
    x, out = x0, np.empty(n)
    for i in range(n + skip):
        x = r * x * (1 - x)
        if i >= skip:
            out[i - skip] = x
    return out


rng = np.random.default_rng(7)
ar = np.zeros(8000)
e = rng.standard_normal(8000)
for i in range(1, 8000):
    ar[i] = 0.9 * ar[i - 1] + e[i]
t = np.arange(8000)
series = [
    ("logistic r=4", logistic(4.0, 8000), 1.0, "years"),
    ("Hénon x", henon_series(8000)[:, 0], 1.0, None),
    ("Lorenz x", lorenz_series(10000, 0.01)[:, 0], 0.01, "time units"),
    ("logistic r=3.5", logistic(3.5, 8000), 1.0, None),
    ("logistic r=4 + 5% noise", logistic(4.0, 8000) + 0.05 * rng.standard_normal(8000), 1.0, None),
    ("AR(1) red noise", ar, 1.0, None),
    ("white noise", rng.standard_normal(8000), 1.0, None),
    ("sine + noise", np.sin(2 * np.pi * t / 50) + 0.3 * rng.standard_normal(8000), 1.0, None),
]
if os.path.exists(SUNSPOTS):
    x, _ = load_series(SUNSPOTS, column=3, missing=[-1])
    series.append(("sunspots (monthly)", x, 1 / 12, "years"))

COL = {"chaos": "#d62728", "chaos+noise": "#ff7f0e", "periodic": "#1f77b4", "periodic+noise": "#17becf",
       "white noise": "#7f7f7f", "linear noise": "#2ca02c", "nonlinear, not chaotic": "#9467bd",
       "chaos+periodic": "#8c564b", "undetermined": "k"}

D = 5
fig = plt.figure(figsize=(17, 5.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 0.85], wspace=0.28)

# (a) complexity-entropy plane
ax = fig.add_subplot(gs[0])
b = cx.complexity_entropy_bounds(D)
ax.plot(b["H_min_curve"], b["C_min"], color="0.6", lw=1)
ax.plot(b["H_max_curve"], b["C_max"], color="0.6", lw=1)
ax.fill_between(b["H_max_curve"], np.interp(b["H_max_curve"], b["H_min_curve"], b["C_min"]),
                np.nan_to_num(b["C_max"]), color="0.93")
label_at = {"Hénon x": (0.10, 0.50), "logistic r=4": (0.40, 0.535), "Lorenz x": (0.80, 0.50),
            "sine + noise": (0.30, 0.37), "logistic r=4 + 5% noise": (0.28, 0.27),
            "sunspots (monthly)": (0.42, 0.17), "AR(1) red noise": (0.55, 0.075), "white noise": (0.62, 0.015),
            "logistic r=3.5": (0.20, 0.06)}
for name, x, dt, unit in series:
    r = chance_or_chaos(x, dt=dt, name=name, dimension=False)
    tau = r["tau"] if r.get("tau") else 1
    H, C = cx.statistical_complexity(x, D, tau)
    ax.scatter(H, C, s=90, color=COL[r["verdict"]], edgecolor="k", zorder=3)
    ax.annotate(f"{name}\n→ {r['verdict']} ({r['confidence']:.2f})", (H, C), xytext=label_at.get(name, (H, C)),
                fontsize=7.5, arrowprops=dict(arrowstyle="-", color="0.55", lw=0.7))
    print(f"{name:28s} {r['verdict']:24s} conf {r['confidence']:.2f}  H={H:.3f} C={C:.3f}")
ax.set_xlim(-0.02, 1.05)
ax.set_ylim(-0.01, 0.6)
ax.set_xlabel(f"normalised permutation entropy H (order {D})")
ax.set_ylabel("statistical complexity C$_{JS}$")
ax.set_title("(a) Chance or chaos? complexity–entropy plane\ncolour = classifier verdict (confidence)", fontsize=10)

# (b) cost of prediction
ax = fig.add_subplot(gs[1])
d0 = np.logspace(-12, -1, 60)
tol = 0.5
lam_h = lyapunov_spectrum_map(maps.henon, maps.henon_jacobian, [0.1, 0.1], n=50_000)[0]
cases = [("logistic r=4", np.log(2), lambda X: 4 * X * (1 - X), logistic(4.0, 400)[:, None], "#d62728"),
         ("Hénon", lam_h, maps.henon, henon_series(400, x0=(0.1, 0.1)), "#1f77b4")]
for name, lam, F, X0, c in cases:
    ax.plot(d0, np.log(tol / d0) / lam, color=c, lw=2, label=f"{name}: ln(Δ/δ₀)/λ, λ={lam:.3f}")
    pts = np.logspace(-11, -2, 10)
    ax.plot(pts, [twin_horizon(F, X0, p, tol)["mean"] for p in pts], "o", color=c, mfc="white", mew=1.5,
            label=f"{name}: two-orbit experiment (400 seeds)")
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("initial measurement error δ₀  (→ better)")
ax.set_ylabel(f"steps until the error exceeds Δ = {tol}")
g = np.log(100) / lam_h
ax.annotate(f"Hénon: 100× better precision\nbuys only ln(100)/λ = {g:.1f} steps", xy=(1e-6, np.log(tol / 1e-6) / lam_h),
            xytext=(1e-3, 52), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"))
ax.annotate("logistic: a million-fold better\nmeasurement buys 19.9 steps", xy=(1e-8, np.log(tol / 1e-8) / np.log(2)),
            xytext=(1e-5, 8), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.3"))
ax.legend(fontsize=7.5, loc="upper left")
ax.set_title("(b) The exponential cost of prediction", fontsize=10)

# (c) Feigenbaum delta from experiments
ax = fig.add_subplot(gs[2])
labels = ["water conv.\n(Giglio)", "helium conv.\n(Libchaber)", "mercury conv.\n(Libchaber)", "diode\n(Linsay)",
          "diode\n(Testa)"]
vals, sig = np.array([4.3, 3.5, 4.4, 4.5, 4.3]), np.array([0.8, 1.5, 0.1, 0.6, 0.1])
res = fb.combine(vals, sig)
y = np.arange(len(vals))[::-1] + 2
ax.errorbar(vals, y, xerr=sig, fmt="o", color="k", capsize=3)
ax.errorbar([res["mean"]], [0.6], xerr=[res["sigma"]], fmt="D", color="#d62728", capsize=3, ms=7)
ax.axvline(fb.DELTA, color="#1f77b4", lw=1.5)
r = fb.estimate_deltas([3, 3.4494897, 3.5440904, 3.5644073])["deltas"]
ax.plot(r, [-0.6, -0.6], "s", color="#1f77b4", ms=6)
ax.text(4.9, -0.6, "logistic δ₁, δ₂\n(4.751, 4.656)", fontsize=7.5, va="center")
ax.text(4.74, 6.4, "δ = 4.6692…", color="#1f77b4", fontsize=8.5)
ax.set_yticks(list(y) + [0.6])
ax.set_yticklabels(labels + [f"weighted mean\n{res['mean']:.3f} ± {res['sigma']:.3f}"], fontsize=7.5)
ax.set_xlim(1.7, 5.6)
ax.set_ylim(-1.3, 7)
ax.set_xlabel("Feigenbaum δ")
ax.set_title(f"(c) Measured δ: {res['tension_sigma']:.1f}σ below 4.669\n(χ²/dof = {res['chi2_per_dof']:.2f}: "
             f"consistent with each other)", fontsize=10)

fig.suptitle("chaoskit 0.3 — chance or chaos, how predictable, and how universal", fontsize=13, y=1.01)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=130, bbox_inches="tight")
print("saved", OUT)
