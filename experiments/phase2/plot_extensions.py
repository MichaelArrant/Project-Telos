"""Figures for the deferred delay sweep and joint-group sensitivity (results/phase2/extensions)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "results/phase2/extensions/extensions.json").read_text())
eps = R["episodes"]; pols = list(dict.fromkeys(e["policy"] for e in eps))
col = {"ours_s0": "#1f5fbf", "ours_s1": "#4f8fe6", "ours_s2": "#8bb8f2", "sb3_s0": "#c9611f", "sb3_s1": "#eba36c", "base_s0": "#666666"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for p in pols:
    y = [100 * np.mean([e["survived"] for e in eps if e["policy"] == p and e["experiment"] == "delay_ms" and e["level"] == d]) for d in R["delays_ms"]]
    ax[0].plot(R["delays_ms"], y, marker="o", ms=3, color=col[p], label=p, ls="--" if p == "base_s0" else "-")
ax[0].set_xlabel("pure command delay (ms), ideal motors"); ax[0].set_ylabel("survival, 15 s (%)"); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("Delay: command arrives late (no filtering)", fontsize=9)
groups = list(R["groups"]); x = np.arange(len(groups)); w = 0.13
for i, p in enumerate(pols):
    y = [100 * np.mean([e["survived"] for e in eps if e["policy"] == p and e["experiment"] == "group_" + g and e["level"] == 6.0]) for g in groups]
    ax[1].bar(x + (i - 2.5) * w, y, w, color=col[p], label=p)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{g}\n({len(R['groups'][g])} motors)" for g in groups])
ax[1].set_ylabel("survival, 15 s (%)"); ax[1].set_title("Only one joint group slowed to 6 Hz, others ideal", fontsize=9)
fig.tight_layout(); fig.savefig(ROOT / "docs/phase2/figures/p2_delay_and_groups.png", dpi=160)
print("ok")
