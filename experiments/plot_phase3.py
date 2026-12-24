"""Final Phase 3 figure, from the one-time fresh-seed validation (100 seeds): survival and survivor speed by test
bandwidth. Thick lines: mean over the three training seeds; thin lines: single seeds."""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
E = json.loads((ROOT / "results/phase3/validation/validation_p3.json").read_text())["episodes"]
GROUPS = [("ideal motors (Phase 1)", "#666666", "ours"), ("random 3-30 Hz", "#8a3ab9", "p3_rand"),
          ("random 3-200 Hz", "#1f5fbf", "p3_wide"), ("random 3-200 Hz + 25% ideal", "#c9611f", "p3_ideal")]
FCS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, math.inf]
x = [80 if math.isinf(f) else f for f in FCS]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for lab, col, pre in GROUPS:
    sv, sp = [], []
    for s in range(3):
        cells = [[e for e in E if e["policy"] == f"{pre}_s{s}" and float(e["fc"]) == f] for f in FCS]
        sv.append([100 * np.mean([e["survived"] for e in c]) for c in cells])
        # speed only where at least 10 of 100 episodes survived
        sp.append([np.mean([e["speed"] for e in c if e["survived"]]) if sum(e["survived"] for e in c) >= 10 else np.nan for c in cells])
    sv, sp = np.array(sv), np.array(sp)
    for i in range(3):
        ax[0].plot(x, sv[i], color=col, lw=0.7, alpha=0.35)
        ax[1].plot(x, sp[i], color=col, lw=0.7, alpha=0.35)
    ax[0].plot(x, sv.mean(0), color=col, lw=2, marker="o", ms=3, label=lab)
    n = (~np.isnan(sp)).sum(0)
    ax[1].plot(x, np.where(n == 3, np.nansum(sp, 0) / 3, np.nan), color=col, lw=2, marker="o", ms=3)
for a in ax:
    a.set_xscale("log"); a.set_xticks([2, 3, 4, 6, 10, 20, 40, 80]); a.set_xticklabels(["2", "3", "4", "6", "10", "20", "40", "ideal"])
    a.minorticks_off(); a.set_xlabel("motor bandwidth at test (Hz)")
ax[0].set_ylabel("survival, 15 s (%)"); ax[1].set_ylabel("speed of survivors (m/s)"); ax[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "docs/phase3/figures/p3_final_curves.png", dpi=160)
print("ok")
