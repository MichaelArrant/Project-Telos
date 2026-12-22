"""Overnight setup checks (D005) in one figure: eval survival and speed vs env steps, smoothed.

Lines: 256 MJX envs (baseline, mean of 3 seeds), SB3 (1 CPU env, mean of 2 seeds), 32 MJX envs (E014),
our SAC on 1 CPU env (E017), and the exploration cap (E019, mean of finished seeds). Smoothing: rolling
mean over 5 consecutive evals (~250k steps), stated on the figure. Writes reports/figures/stage2_setup_checks.png.
Run: .venv-report/Scripts/python.exe reports/setup_checks_figure.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "figures"
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "purple": "#7a5ccf", "green": "#008a17",
     "text": "#191919", "text2": "#666666", "grid": "#e5e5e5", "gray": "#9c9c9c"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": C["gray"], "axes.labelcolor": C["text"], "xtick.color": C["text2"],
    "ytick.color": C["text2"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 2.0, "savefig.dpi": 200})
GRID = np.arange(50_000, 3_000_001, 50_000)


def load(run):
    p = REPO / "runs" / run / "evals.csv"
    if not p.exists():
        return None
    r = list(csv.DictReader(open(p)))
    step = "env_steps" if "env_steps" in r[0] else "step"
    speed = "speed_mean" if "speed_mean" in r[0] else "x_speed_mean"
    x = np.array([float(a[step]) for a in r])
    return x, np.array([float(a["survival_rate"]) for a in r]) * 100, np.array([float(a[speed]) for a in r])


def group(runs):
    """Interpolate each run to a common grid (up to its last step), average across runs, smooth over 5 evals."""
    cols = []
    for run in runs:
        d = load(run)
        if d is None:
            continue
        x, s, v = d
        g = GRID[GRID <= x.max()]
        cols.append((g, np.interp(g, x, s), np.interp(g, x, v)))
    if not cols:
        return None
    n = min(len(c[0]) for c in cols)
    g = cols[0][0][:n]
    s = np.mean([c[1][:n] for c in cols], 0)
    v = np.mean([c[2][:n] for c in cols], 0)
    k = np.ones(5) / 5
    sm = lambda a: np.convolve(np.pad(a, (2, 2), mode="edge"), k, mode="valid")  # noqa: E731
    return g, sm(s), sm(v), len(cols)


def main():
    lines = [("256 MJX envs (baseline, {n} seeds)", [f"sac_jax_hum_base_s{s}" for s in range(3)], C["blue"]),
             ("SB3, 1 CPU env ({n} seeds)", ["sac_nominal_s0_3m", "sac_nominal_s1_3m"], C["orange"]),
             ("32 MJX envs (E014, {n} seed)", ["sac_jax_hum_env32_s0"], C["aqua"]),
             ("our SAC, 1 CPU env (E017, {n} seed)", ["sac_jax_cpu1env_s0"], C["purple"]),
             ("256 envs + std cap (E019, {n} seed{s})", ["sac_jax_hum_lsmax0_s0", "sac_jax_hum_lsmax0_s1"], C["green"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for label, runs, col in lines:
        g = group(runs)
        if g is None:
            continue
        x, s, v, n = g
        lab = label.format(n=n, s="s" if n > 1 else "")
        axes[0].plot(x / 1e6, s, color=col, label=lab)
        axes[1].plot(x / 1e6, v, color=col, label=lab)
    axes[0].set(title="Eval survival (%)", xlabel="environment steps (millions)", ylim=(0, 105))
    axes[1].set(title="Eval forward speed (m/s)", xlabel="environment steps (millions)")
    axes[1].axhline(1.0, color=C["gray"], lw=0.8, ls="--")
    axes[1].text(0.05, 1.02, "Phase 1 bar: 1 m/s", color=C["text2"], fontsize=8)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, 1.0, "in-training evals, 10 dev seeds; rolling mean over 5 evals (~250k steps); multi-seed lines are seed means",
             ha="center", va="bottom", fontsize=7.5, color=C["text2"])
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    out = FIG / "stage2_setup_checks.png"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
