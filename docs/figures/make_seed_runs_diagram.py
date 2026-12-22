"""Phase 1 diagram: the Stage 2 JAX SAC baseline = 3 independent runs (seeds 0, 1, 2), run one
after another on the GPU; in each run ONE policy is trained from 256 simulated humanoids at once.
Contrast: the SB3 runs on the CPU have one humanoid per policy.

    .venv-report/Scripts/python.exe docs/figures/make_seed_runs_diagram.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle  # noqa: E402

OUT = Path(__file__).resolve().parent / "phase1" / "seed_runs_256_humanoids.png"
C = {"blue": "#257de0", "orange": "#f47230", "text": "#191919", "text2": "#666666", "gray": "#9c9c9c"}


def box(ax, x, y, w, h, color, title, sub):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=color + "18", ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=C["text"])
    ax.text(x + w / 2, y + h - 0.68, sub, ha="center", va="center", fontsize=7.5, color=C["text2"])


def run_block(ax, x, label, state):
    box(ax, x, 1.0, 3.0, 3.3, C["blue"], label, state)
    # the one policy
    ax.add_patch(FancyBboxPatch((x + 0.45, 2.85), 2.1, 0.55, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="white", ec=C["blue"], lw=1.3))
    ax.text(x + 1.5, 3.12, "1 policy (actor + critics)", ha="center", va="center", fontsize=7, color=C["text"])
    # 256 humanoids as a grid of dots (16 x 4 drawn, standing in for 256)
    for i in range(16):
        for j in range(4):
            ax.add_patch(Circle((x + 0.3 + i * 0.16, 1.35 + j * 0.2), 0.05, color=C["blue"], alpha=0.75, lw=0))
    ax.text(x + 1.5, 2.12, "256 humanoids, stepped together\n(64 dots shown)", ha="center", fontsize=7.0, color=C["text2"])
    ax.add_patch(FancyArrowPatch((x + 1.2, 2.55), (x + 1.2, 2.83), arrowstyle="-|>", mutation_scale=8,
                                 color=C["gray"], lw=1))
    ax.add_patch(FancyArrowPatch((x + 1.8, 2.83), (x + 1.8, 2.55), arrowstyle="-|>", mutation_scale=8,
                                 color=C["gray"], lw=1))
    ax.text(x + 0.55, 2.66, "data", fontsize=6.5, color=C["text2"], ha="center")
    ax.text(x + 2.45, 2.66, "actions", fontsize=6.5, color=C["text2"], ha="center")


fig, ax = plt.subplots(figsize=(10, 5.2))
ax.set_xlim(0, 13.4)
ax.set_ylim(-1.7, 5.2)
ax.axis("off")
ax.set_title("Stage 2 baseline: 3 separate JAX SAC runs on the GPU, one at a time",
             loc="left", fontsize=11, fontweight="bold", color=C["text"])
for k, (lab, st) in enumerate([("Run 1: seed 0", "3M env steps"),
                               ("Run 2: seed 1", "3M env steps"),
                               ("Run 3: seed 2", "3M env steps")]):
    run_block(ax, 0.3 + k * 4.4, lab, st)
    if k < 2:
        ax.add_patch(FancyArrowPatch((3.35 + k * 4.4, 2.65), (4.65 + k * 4.4, 2.65), arrowstyle="-|>",
                                     mutation_scale=12, color=C["gray"], lw=1.4))
        ax.text(4.0 + k * 4.4, 2.85, "then", ha="center", fontsize=7.5, color=C["text2"])
ax.text(0.3, 0.55, "Each run trains its own policy from scratch. Different seeds = different random starts, "
        "to check the result is reproducible.", fontsize=8, color=C["text"])
# SB3 contrast row
box(ax, 0.3, -1.55, 12.8, 1.6, C["orange"], "For comparison: SB3 SAC on the CPU (E004, E005)",
    "2 runs (seeds 0, 1), each = 1 policy trained from 1 humanoid; 3M steps took 13.4 h per run")
for k in range(2):
    ax.add_patch(Circle((3.6 + k * 4.0, -1.1), 0.07, color=C["orange"], lw=0))
    ax.text(3.6 + k * 4.0 + 0.15, -1.1, f"seed {k}: 1 policy, 1 humanoid", va="center", fontsize=7,
            color=C["text2"])
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("wrote", OUT)
