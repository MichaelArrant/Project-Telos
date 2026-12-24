"""Figure for Phase 3 rounds 1-2: survival and survivor speed by test bandwidth, training seeds drawn separately."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results/phase3/sweep/summary.json").read_text())
GROUPS = [("ideal motors (Phase 1), 3 seeds", "#666666", ["ours_s0", "ours_s1", "ours_s2"]),
          ("random 3-30 Hz, 3 seeds", "#8a3ab9", ["p3_rand_s0", "p3_rand_s1", "p3_rand_s2"]),
          ("random 3-200 Hz, 3 seeds", "#1f5fbf", ["p3_wide_s0", "p3_wide_s1", "p3_wide_s2"]),
          ("fixed 6 Hz, 2 seeds", "#c9611f", ["p3_fc6_s0", "p3_fc6_s1"])]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for lab, col, pols in GROUPS:
    keys = list(S[pols[0]]["cells"]); x = [80 if k == "inf" else float(k) for k in keys]
    sv = np.array([[100 * S[p]["cells"][k]["survival"] for k in keys] for p in pols])
    sp = np.array([[S[p]["cells"][k]["speed_survivors"] or np.nan for k in keys] for p in pols], float)
    for i in range(len(pols)):
        ax[0].plot(x, sv[i], color=col, lw=0.7, alpha=0.35)
    ax[0].plot(x, sv.mean(0), color=col, lw=2, marker="o", ms=3, label=lab)
    n = (~np.isnan(sp)).sum(0)
    mean = np.where(n > 0, np.nansum(sp, 0) / np.maximum(n, 1), np.nan)
    ax[1].plot(x, mean, color=col, lw=2, marker="o", ms=3)
for a in ax:
    a.set_xscale("log"); a.set_xticks([2, 3, 4, 6, 10, 20, 40, 80]); a.set_xticklabels(["2", "3", "4", "6", "10", "20", "40", "ideal"])
    a.minorticks_off(); a.set_xlabel("motor bandwidth at test (Hz)")
ax[0].set_ylabel("survival, 15 s (%)"); ax[1].set_ylabel("speed of survivors (m/s)"); ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(ROOT / "docs/phase3/figures/p3_round2_curves.png", dpi=160)
print("ok")
