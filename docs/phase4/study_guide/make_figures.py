"""The one new figure of the Phase 4 study guide (formulas only). Result figures come from docs/phase4/figures.

Run from the repo root:  python docs/phase4/study_guide/make_figures.py
"""
import importlib.util
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
spec = importlib.util.spec_from_file_location("base", REPO / "docs/phase1/study_guide/make_figures.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.FIG = HERE / "figures"
plt, np = base.plt, base.np


def delay():
    """One command pulse through a 15 ms delay and through a 10 Hz lag."""
    t = np.arange(0, 120, .1)
    u = ((t >= 15) & (t < 45)).astype(float)
    late = np.interp(t - 15, t, u, left=0)
    a, lag = 0., []
    for x in u:
        a += (x - a) * (1 - math.exp(-.1e-3 * 2 * math.pi * 10)); lag.append(a)
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.4), sharex=True)
    for ax, y, c, name in ((axs[0], late, base.ORANGE, "pure delay, 15 ms"), (axs[1], lag, base.BLUE, "lag, 10 Hz (τ = 16 ms)")):
        ax.plot(t, u, color=base.MUT, lw=1.6, ls="--", label="command"); ax.plot(t, y, color=c, lw=3, label=name)
        ax.set_ylim(-.05, 1.35); ax.legend(loc="upper right", fontsize=11); ax.set_ylabel("torque / limit")
    axs[1].set_xlabel("time (ms)")
    base.save(fig, "p_delay")


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    delay()
