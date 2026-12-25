"""E3 figure: every training seed's f_c50 and combined success, from results/followup/e3/summary.json.

    .venv/Scripts/python.exe experiments/followup/e3_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
P = json.loads((ROOT / "results/followup/e3/summary.json").read_text())["per_policy"]
METHODS = [("ideal motors", "ours_s"), ("random 3-30 Hz\n(no new seeds)", "p3_rand_s"),
           ("random 3-200 Hz", "p3_wide_s"), ("3-200 Hz\n+ 25% ideal", "p3_ideal_s")]
PANELS = [("f_c50_hz", 1, "f_c50 (Hz), lower is better\nbandwidth where survival falls to 50%"),
          ("combined_mean_4_to_8hz", 100, "Combined success at 4-8 Hz (%), higher is better\nsurvived 15 s and averaged 1 m/s"),
          ("survival_ideal_motor", 100, "Survival with ideal motors (%)\ndashed line: the 95% cost bar")]
BLUE, INK = "#2a6fbb", "#333333"

fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
for ax, (key, scale, title) in zip(axs, PANELS):
    for y, (_, pre) in enumerate(METHODS):
        for s in range(5):
            if f"{pre}{s}" not in P:
                continue
            x = P[f"{pre}{s}"][key] * scale
            off = (s - 2) * 0.13
            ax.plot(x, y + off, "o", ms=7, mec=BLUE, mew=1.6, mfc=BLUE if s < 3 else "white")
            ax.annotate(str(s), (x, y + off), textcoords="offset points", xytext=(7, -3), fontsize=7, color=INK)
    ax.set_title(title, fontsize=9, color=INK)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelsize=8.5)
axs[2].axvline(95, color="#888888", ls="--", lw=1)
axs[0].set_yticks(range(len(METHODS)), [m for m, _ in METHODS])
axs[0].invert_yaxis()
axs[0].set_xlim(0, 20)
axs[1].set_xlim(-4, 100)
axs[2].set_xlim(30, 106)
fig.text(0.5, 0.01, "Numbers are training seeds. Filled: seeds 0-2 (original). Open: seeds 3-4 (new, replication). "
         "100 new start states each.", ha="center", fontsize=8.5, color=INK)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "docs/phase3/figures/p3_followup_e3_seeds.png", dpi=160)
