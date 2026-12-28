"""Build a simplified homepage figure from the saved Phase 3 E3 results.
No training or simulation is performed. Original technical figures are retained.
Run from the repository root using the existing project Python environment.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[3]
data = json.loads((root / "results/followup/e3/summary.json").read_text())["per_policy"]
frequencies = ["4", "5", "6", "8"]
methods = [
    ("ours_s", "Trained with ideal actuators", "#64748b"),
    ("p3_wide_s", "Trained with randomized bandwidth", "#0f766e"),
]
fig, ax = plt.subplots(figsize=(10.6, 5.3), facecolor="white")
ax.set_facecolor("white")
x = np.arange(len(frequencies))
width = 0.34
for i, (prefix, label, color) in enumerate(methods):
    values = [100 * np.mean([data[f"{prefix}{seed}"]["combined_by_fc"][f]
                            for seed in range(5)]) for f in frequencies]
    bars = ax.bar(x + (i - 0.5) * width, values, width=width,
                  label=label, color=color, zorder=3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.8,
                f"{val:g}%" if val == 0 else f"{val:.1f}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold",
                color=color)
ax.set_xticks(x, [f"{f} Hz" for f in frequencies], fontsize=12)
ax.set_xlabel("Test actuator bandwidth", fontsize=12, labelpad=9)
ax.set_ylabel("Walking success (%)", fontsize=12)
ax.set_ylim(0, 100)
ax.set_yticks(np.arange(0, 101, 20))
ax.grid(axis="y", color="#dce2e7", linewidth=0.75, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#b5bdc5")
ax.tick_params(axis="y", colors="#384657")
fig.suptitle("Can training with slow motors improve walking?", fontsize=19,
             fontweight="bold", x=0.12, ha="left", y=0.98, color="#17263a")
fig.text(0.12, 0.90, "Success = stays upright for 15 seconds AND averages at least 1 m/s",
         fontsize=11, color="#384657")
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.135), frameon=False, ncol=2,
          fontsize=10, borderaxespad=0)
fig.text(0.12, 0.026,
         "Each bar averages five independently trained controllers, 100 test starts each.",
         fontsize=10, color="#384657")
fig.subplots_adjust(left=0.12, right=0.97, top=0.77, bottom=0.17)
fig.savefig(root / "docs/assets/readme/phase3_walking_success.png", dpi=160)
plt.close(fig)
