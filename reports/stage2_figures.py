"""Stage 2 figures: JAX SAC (MJX, 256 envs) vs SB3 SAC (CPU, 1 env), same hyperparameters.

Writes PNGs to reports/figures/stage2_*.png from whatever runs exist (re-run as runs finish).
Run with the report venv:  .venv-report/Scripts/python.exe reports/stage2_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "text": "#191919", "text2": "#666666",
     "grid": "#e5e5e5", "gray": "#9c9c9c", "green": "#008a17"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": C["gray"], "axes.labelcolor": C["text"],
    "xtick.color": C["text2"], "ytick.color": C["text2"], "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 1.6, "savefig.dpi": 200,
})

# identity: implementation -> hue; seed -> line style
JAX = [f"sac_jax_hum_base_s{s}" for s in range(3)]
SB3 = ["sac_nominal_s0_3m", "sac_nominal_s1_3m"]
STY = ["-", "--", ":"]


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def jax_evals(run):
    p = REPO / "runs" / run / "evals.csv"
    if not p.exists():
        return None
    r = rows(p)
    return {"x": np.array([float(a["env_steps"]) for a in r]), "wall": np.array([float(a["wall_s"]) for a in r]),
            "ret": np.array([float(a["return_mean"]) for a in r]),
            "surv": np.array([float(a["survival_rate"]) for a in r]) * 100,
            "speed": np.array([float(a["speed_mean"]) for a in r])}


def sb3_evals(run):
    r = rows(REPO / "runs" / run / "evals.csv")
    return {"x": np.array([float(a["step"]) for a in r]), "wall": np.array([float(a["wall_time_s"]) for a in r]),
            "ret": np.array([float(a["return_mean"]) for a in r]),
            "surv": np.array([float(a["survival_rate"]) for a in r]) * 100,
            "speed": np.array([float(a["x_speed_mean"]) for a in r])}


def series():
    out = []
    for i, run in enumerate(JAX):
        e = jax_evals(run)
        if e is not None and len(e["x"]):
            out.append((f"JAX SAC, MJX, seed {i}", C["blue"], STY[i], e))
    for i, run in enumerate(SB3):
        out.append((f"SB3 SAC, CPU, seed {i}", C["orange"], STY[i], sb3_evals(run)))
    return out


def fig_curves():
    S = series()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for lab, col, ls, e in S:
        axes[0].plot(e["x"] / 1e6, e["ret"], ls, color=col, label=lab)
        axes[1].plot(e["x"] / 1e6, e["surv"], ls, color=col)
        axes[2].plot(e["x"] / 1e6, e["speed"], ls, color=col)
    axes[0].set_title("Eval return (10 episodes)")
    axes[1].set_title("Eval survival, % of 1,000-step episodes")
    axes[2].set_title("Eval forward speed (m/s)")
    axes[2].axhline(1.0, color=C["green"], lw=1, ls=":")
    axes[2].text(0.05, 1.03, "Phase 1 bar: 1 m/s", color=C["text2"], fontsize=7.5)
    for ax in axes:
        ax.set_xlabel("environment steps (millions)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "stage2_curves_vs_steps.png")
    plt.close(fig)


def fig_wall():
    S = series()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for lab, col, ls, e in S:
        ax.plot(e["wall"] / 3600, e["ret"], ls, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("wall-clock hours (log scale, includes in-training evals)")
    ax.set_title("Eval return vs wall-clock time")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "stage2_return_vs_wallclock.png")
    plt.close(fig)


def fig_late_checkpoints():
    """Per-checkpoint Phase 1 status on the CPU simulator, last 10 checkpoints."""
    runs = []
    for i, run in enumerate(JAX):
        p = REPO / "results" / "stage2" / f"summary_cpu_{run}.json"
        if p.exists():
            s = json.load(open(p))
            runs.append((f"JAX seed {i}", [(c["survival"] * 100, c["speed_mps"]) for c in s["checkpoints"]], C["blue"]))
    for i, run in enumerate(SB3):  # SB3: last 10 in-training evals (same dev seeds, CPU)
        e = sb3_evals(run)
        runs.append((f"SB3 seed {i}", list(zip(e["surv"][-10:], e["speed"][-10:])), C["orange"]))
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.axvspan(1.0, 2.0, ymin=0, ymax=1, color=C["green"], alpha=0.06, lw=0)
    ax.axhline(100, color=C["green"], lw=1, ls=":")
    ax.axvline(1.0, color=C["green"], lw=1, ls=":")
    for lab, pts, col in runs:
        pts = np.array(pts)
        n = int(((pts[:, 0] >= 100) & (pts[:, 1] >= 1.0)).sum())
        mk = "o" if col == C["blue"] else "s"
        ax.scatter(pts[:, 1], pts[:, 0], s=36, color=col, marker=mk, edgecolor="white", linewidth=1.5,
                   label=f"{lab}: {n}/{len(pts)} pass", alpha=0.85)
    ax.set_xlabel("forward speed (m/s)")
    ax.set_ylabel("survival (%)")
    ax.set_title("Last 10 checkpoints, CPU simulator, seeds 1000-1009")
    ax.text(1.02, 3, "pass zone: 100% and >= 1 m/s", color=C["text2"], fontsize=7.5)
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 0.12))
    fig.tight_layout()
    fig.savefig(FIG / "stage2_late_checkpoints.png")
    plt.close(fig)


def fig_envcount():
    """E014: 32 envs vs 256 envs (same settings), eval survival and speed vs env steps, up to 1.5M."""
    e32 = jax_evals("sac_jax_hum_env32_s0")
    if e32 is None or not len(e32["x"]):
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    for i, run in enumerate(JAX):
        e = jax_evals(run)
        if e is None:
            continue
        m = e["x"] <= 1.55e6
        axes[0].plot(e["x"][m] / 1e6, e["surv"][m], STY[i], color=C["blue"], lw=1.1, alpha=0.8,
                     label=f"256 envs, seed {i}")
        axes[1].plot(e["x"][m] / 1e6, e["speed"][m], STY[i], color=C["blue"], lw=1.1, alpha=0.8)
    for i, run in enumerate(SB3):
        e = sb3_evals(run)
        m = e["x"] <= 1.55e6
        axes[0].plot(e["x"][m] / 1e6, e["surv"][m], STY[i], color=C["orange"], lw=1.1, alpha=0.8,
                     label=f"SB3 (1 env), seed {i}")
        axes[1].plot(e["x"][m] / 1e6, e["speed"][m], STY[i], color=C["orange"], lw=1.1, alpha=0.8)
    axes[0].plot(e32["x"] / 1e6, e32["surv"], "-", color=C["aqua"], lw=2.2, label="32 envs, seed 0 (E014)")
    axes[1].plot(e32["x"] / 1e6, e32["speed"], "-", color=C["aqua"], lw=2.2)
    axes[0].set_title("Eval survival (%)")
    axes[1].set_title("Eval forward speed (m/s)")
    for ax in axes:
        ax.set_xlabel("environment steps (millions)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(FIG / "stage2_envcount_ab.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_envcount()
    fig_curves()
    fig_wall()
    fig_late_checkpoints()
    print("wrote", sorted(p.name for p in FIG.glob("stage2_*.png")))
