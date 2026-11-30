"""Plots for the analyze() pipeline (light theme, PNG)."""
from __future__ import annotations

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1d1d1f"
BG = "#e8e8ea"
COLORS = ["#b1bcd2", "#607868", "#dbb691", "#a79fb8", "#d9c489", "#7e9c9b", "#c9a3a8"]
DARK = ["#3f4f73", "#607868", "#a9743f", "#6f6489", "#9c8a3c", "#4f7473", "#9c635e"]
ACCENT = "#ff4d00"


def _style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": (0.11, 0.11, 0.12, 0.5), "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": (0.11, 0.11, 0.12, 0.6), "ytick.color": (0.11, 0.11, 0.12, 0.6),
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.grid": True, "grid.color": (0.11, 0.11, 0.12, 0.07), "grid.linewidth": 0.8,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "legend.frameon": False,
    })


def _save(fig, out_dir, fname):
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_embedding(res, x, out_dir, name):
    _style()
    tau, m, dt = res["tau"], res["m"], res["dt"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    n_show = min(len(x), 40 * max(tau, 5))
    t = dt * np.arange(n_show)
    ax[0, 0].plot(t, x[:n_show], color=INK, lw=0.9)
    ax[0, 0].set_title(f"{name}: first {n_show} samples (standardised)")
    ax[0, 0].set_xlabel("time")
    mi = res["mi_curve"]
    ax[0, 1].plot(np.arange(len(mi)) * dt, mi, color=INK)
    ax[0, 1].axvline(tau * dt, color=ACCENT, ls="--", lw=1)
    ax[0, 1].set_title(f"Mutual information: tau = {tau} samples ({tau * dt:.3g} time units)")
    ax[0, 1].set_xlabel("delay (time units)")
    ax[0, 1].set_ylabel("I(tau), nats")
    ms, f = res["fnn"]["ms"], res["fnn"]["fnn"]
    ax[1, 0].plot(ms, 100 * np.asarray(f), "o-", color=INK)
    ax[1, 0].axhline(100 * res["fnn"]["threshold"], color=(0.11, 0.11, 0.12, 0.3), ls="--", lw=1)
    ax[1, 0].axvline(m, color=ACCENT, ls="--", lw=1)
    ax[1, 0].set_title(f"False nearest neighbours: m = {m}" + ("  (plateau: suspect noise)" if res["fnn"]["plateau_warning"] else ""))
    ax[1, 0].set_xlabel("embedding dimension m")
    ax[1, 0].set_ylabel("false neighbours, %")
    n2 = min(len(x) - tau, 5000)
    ax[1, 1].plot(x[:n2], x[tau:tau + n2], ",", color=INK, alpha=0.5)
    ax[1, 1].set_title("Reconstruction x(t) vs x(t + tau)")
    ax[1, 1].set_xlabel("x(t)")
    ax[1, 1].set_ylabel("x(t + tau)")
    fig.tight_layout()
    return _save(fig, out_dir, f"{name}_embedding.png")


def plot_dimension(res, out_dir, name):
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, (mm, d) in enumerate(sorted(res["dimension_by_m"].items())):
        c = DARK[i % len(DARK)]
        eps, C = np.asarray(d["eps"]), np.asarray(d["C"])
        ok = C > 0
        ax[0].loglog(eps[ok], C[ok], color=c, label=f"m={mm}")
        ax[1].semilogx(eps, d["slopes"], color=c, label=f"m={mm}: D2={d['dim']:.2f}")
        if d["region"]:
            i0, i1 = d["region"]
            ax[1].semilogx(eps[i0:i1 + 1], np.asarray(d["slopes"])[i0:i1 + 1], color=c, lw=4, alpha=0.5)
    ax[0].set_title("Correlation sum C(eps)")
    ax[0].set_xlabel("eps")
    ax[0].set_ylabel("C(eps)")
    ax[0].legend()
    ax[1].set_title("Local slopes d log C / d log eps (thick = fitted region)")
    ax[1].set_xlabel("eps")
    ax[1].set_ylim(0, max(res["m"] + 3, 4))
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, f"{name}_dimension.png")


def plot_lyapunov(res, out_dir, name):
    _style()
    k = res["kantz"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    dt = k["dt"]
    for i, (S, reg, lam, eps) in enumerate(zip(k["curves"], k["regions"], k["lambdas"], k["eps"])):
        S = np.asarray(S)
        t = dt * np.arange(len(S))
        c = DARK[i % len(DARK)]
        ax.plot(t, S, color=c, label=f"eps={eps:.3g}: slope {lam:.3g}")
        if reg:
            i0, i1 = reg
            p = np.polyfit(t[i0:i1 + 1], S[i0:i1 + 1], 1)
            ax.plot(t[i0:i1 + 1], np.polyval(p, t[i0:i1 + 1]), color=ACCENT if i == 1 else c, ls="--", lw=1)
    ax.axhline(k["s_inf"], color=(0.11, 0.11, 0.12, 0.3), ls="--", lw=1)
    ax.set_title(f"Kantz stretching S(Delta): lambda1 = {k['lambda1']:.3g} per time unit")
    ax.set_xlabel("Delta (time units)")
    ax.set_ylabel("S(Delta)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, f"{name}_lyapunov.png")


def plot_prediction(res, out_dir, name):
    _style()
    p = res["prediction"]
    dt = res["dt"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    h = np.asarray(p["horizons"]) * dt
    S = np.asarray(p["surrogate_nrmse"])
    if len(S):
        ax.fill_between(h, S.min(0), S.max(0), color=COLORS[0], alpha=0.6, label=f"{len(S)} {p['surrogate_kind']} surrogates (range)")
    ax.plot(h, p["nrmse"], "o-", color=INK, ms=3, label="data")
    ax.axvline(p["test_horizon"] * dt, color=(0.11, 0.11, 0.12, 0.3), ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_title("k-NN forecast error vs horizon")
    ax.set_xlabel("horizon (time units)")
    ax.set_ylabel("NRMSE (1 = no skill)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, f"{name}_prediction.png")


def plot_diligence(res, out_dir, name):
    _style()
    rows = res["due_diligence"]["variants"]
    labels = [r["variant"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for j, key in enumerate(["D2", "lambda1"]):
        vals = [r[key] if r[key] is not None else np.nan for r in rows]
        y = np.arange(len(labels))
        ax[j].barh(y, vals, color=[INK if i == 0 else COLORS[0] for i in range(len(rows))])
        ax[j].set_yticks(y)
        ax[j].set_yticklabels(labels if j == 0 else [""] * len(labels))
        base = vals[0]
        if np.isfinite(base):
            ax[j].axvline(base, color=(0.11, 0.11, 0.12, 0.3), ls="--", lw=1)
        ax[j].set_title("Correlation dimension" if key == "D2" else "Kantz lambda1 (per time unit)")
        ax[j].invert_yaxis()
        ax[j].grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, out_dir, f"{name}_diligence.png")
