"""Reproduce the Phase 0 educational soft-max illustration, not simulation output.
Run from the project environment: python docs/phase0/build_sac_math_figure.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

q = np.array([10., 9., 5., 1.])
temperatures = [1., 3.]
probs = [np.exp((q - q.max()) / a) for a in temperatures]
probs = [p / p.sum() for p in probs]
assert all(np.isclose(p.sum(), 1) for p in probs)
assert probs[1][0] < probs[0][0]
ink, muted, teal, blue, neutral = "#17263a", "#52667c", "#0f766e", "#3e7db9", "#bdcbd9"
fig, (ax_q, ax_p) = plt.subplots(1, 2, figsize=(11.8, 6.6), dpi=142, facecolor="white", gridspec_kw={"width_ratios": [1, 1.24]})
fig.subplots_adjust(left=.08, right=.965, top=.63, bottom=.19, wspace=.34)
fig.text(.08, .96, "Why Soft Actor-Critic is soft", fontsize=25, weight="bold", color=ink, va="top")
fig.text(.08, .887, "Reward high-value actions, but also reward a policy's entropy.", fontsize=14.5, color=muted, va="top")
fig.text(.08, .79, r"$\max_{\pi}\ \mathbb{E}_{a\sim\pi(\cdot|s)}\left[Q(s,a)-\alpha\log\pi(a|s)\right]$", color=ink, fontsize=23, va="center")
fig.text(.08, .728, r"At a fixed state $s$, $\alpha$ controls the weight of entropy relative to action value.", fontsize=12, color=muted, va="center")
x = np.arange(4)
labels = ["A", "B", "C", "D"]
for ax in (ax_q, ax_p):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#b4c1cc")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Illustrative action", fontsize=12, color=ink, labelpad=7)
    ax.tick_params(labelsize=11, colors=muted)
    ax.grid(axis="y", alpha=.20)
    ax.set_axisbelow(True)
ax_q.set_title("Critic: how valuable is each action?", loc="left", weight="bold", fontsize=14, color=ink, pad=10)
ax_q.set_ylabel("Action value Q(s, a)", color=ink, fontsize=12)
ax_q.set_ylim(0, 12.5)
bars = ax_q.bar(x, q, color=[teal, neutral, neutral, neutral], width=.57)
ax_q.bar_label(bars, labels=[str(int(v)) for v in q], padding=5, fontsize=13, weight="bold", color=ink)
ax_p.set_title("Policy: value and entropy together", loc="left", weight="bold", fontsize=14, color=ink, pad=10)
ax_p.set_ylabel("Optimal action probability (%)", color=ink, fontsize=12)
ax_p.set_ylim(0, 100)
for i, (alpha, p, color) in enumerate(zip(temperatures, probs, [teal, blue])):
    bars = ax_p.bar(x+(-.18 if i==0 else .18), p*100, width=.34, color=color, label=rf"$\alpha={alpha:g}$")
    vals=[f"{v*100:.1f}%" if v*100>=.05 else "<0.1%" for v in p]
    ax_p.bar_label(bars, labels=vals, padding=3, fontsize=9.5, color=color, weight="bold")
ax_p.legend(loc="upper right", frameon=False, ncol=2, fontsize=11)
fig.text(.08, .073, "Four-action worked example: the higher temperature spreads probability across more actions.", fontsize=11.5, weight="bold", color=ink)
fig.text(.08, .038, "Educational discrete-action illustration. Telos learns a continuous Gaussian-based policy; it does not select from four actions.", fontsize=10.1, color=muted)
out=Path(__file__).with_name("sac_math_foundations.png")
fig.savefig(out, facecolor="white")
print(out)
print("Probabilities (%), alpha 1 and 3:", [np.round(p*100,4).tolist() for p in probs])
