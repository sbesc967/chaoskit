"""Demo figure: driven-pendulum stroboscopic bifurcation diagram + May-Leonard heteroclinic dwell times."""
import sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from chaoskit import driven as dr, heteroclinic as hc

t0 = time.time()
G = np.linspace(1.03, 1.14, 700)
res = dr.bifurcation_sweep(dr.PENDULUM_EQS, "g", G, [-np.pi / 2, 0], 1.0, params=dr.PENDULUM_TAYLOR,
                           n_transient=500, n_keep=64, steps_per_period=100, angle_dims=[0])
# fine sweep for thresholds
Gf = np.linspace(1.060, 1.0835, 941)
rf = dr.bifurcation_sweep(dr.PENDULUM_EQS, "g", Gf, [-np.pi / 2, 0], 1.0, params=dr.PENDULUM_TAYLOR,
                          n_transient=1200, n_keep=40, steps_per_period=100, angle_dims=[0])
per = rf["periods"]
thr = {}
for k in (2, 4, 8):
    idx = [i for i, p in enumerate(per) if p == k]
    if idx:
        thr[k] = Gf[idx[0]]
print("thresholds (first gamma showing period k):", {k: round(v, 5) for k, v in thr.items()})
print("sweep time", round(time.time() - t0, 1))

s = hc.may_leonard(0.8, 1.3)
t, U = hc.integrate_log(s, [0.3, 0.3, 0.35], 6000, n_out=300000)
X = np.exp(U)
d = hc.analyze_dwell(t, X)
pred = hc.predicted_dwell_ratio(s, d["saddles"], d["cycle"])
print(d["verdict"]); print("ratios", np.round(d["ratios"], 3)); print("pred", pred["per_visit_ratio"])

fig = plt.figure(figsize=(14, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
a = fig.add_subplot(gs[0, :])
phi = np.mod(res["points"][:, :, 0] + np.pi, 2 * np.pi) - np.pi
a.plot(np.repeat(G, phi.shape[1]), phi.ravel(), ",", color="k", alpha=0.7)
for (k, v), dx, ha in zip(thr.items(), [0, -0.0004, 0.0004], ["center", "right", "left"]):
    a.axvline(v, color="tab:red", lw=0.6, ls="--")
    a.text(v + dx, 3.25, f"P{k} from\nγ={v:.4f}", color="tab:red", fontsize=8, ha=ha, va="bottom")
a.text(1.125, 1.45, "period-3 window (γ=1.13 → φ ≈ 0.326, 0.961, 1.145)", fontsize=9, ha="center")
a.text(1.0975, 0.05, "chaos (γ=1.105)", fontsize=9, ha="left", va="bottom")
a.text(1.031, -1.75, "other attractor\n(IC-dependent)", fontsize=8, ha="left")
a.set_xlim(G[0], G[-1]); a.set_ylim(-np.pi, np.pi + 0.9)
a.set_xlabel("drive strength γ"); a.set_ylabel("φ at t = n (mod 2π)")
a.set_title("Driven damped pendulum (Taylor: ω=2π, ω0=1.5ω, β=ω0/4, φ0=−π/2): 700 drive strengths integrated at once")
b = fig.add_subplot(gs[1, 0])
sel = t > 0.5
for i, c in enumerate(["tab:blue", "tab:orange", "tab:green"]):
    b.plot(t[sel], X[sel, i], color=c, lw=1, label=f"N{i+1}")
b.set_xscale("log"); b.set_xlabel("t (log scale)"); b.set_ylabel("population")
b.set_title("May–Leonard α=0.8, β=1.3: switches evenly spaced in log t"); b.legend(fontsize=8, loc="center left")
c = fig.add_subplot(gs[1, 1])
D = d["durations"]; n = np.arange(len(D))
c.semilogy(n, D, "ko", label="measured dwell near each saddle")
c.semilogy(n, D[-1] * pred["per_visit_ratio"] ** (n - n[-1]), "-", color="tab:red",
           label=f"eigenvalue prediction: ratio (β−1)/(1−α) = {pred['per_visit_ratio']:.2f}")
c.set_xlabel("visit number"); c.set_ylabel("dwell time"); c.legend(fontsize=8)
c.set_title(f"dwell ratios {d['ratios'][0]:.2f} → {d['ratios'][-1]:.3f} (→ 1.5)")
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "chaoskit_dynamics_demo.png"
fig.savefig(out, dpi=140)
print("wrote", out, round(time.time() - t0, 1), "s")
