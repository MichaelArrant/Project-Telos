"""Figures for the Phase 5 study guide. Formulas only; result figures come from docs/phase5/figures.

Run from the repo root:  python docs/phase5/study_guide/make_figures.py
"""
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments/phase5"))
import model as M  # noqa: E402

spec = importlib.util.spec_from_file_location("base", REPO / "docs/phase1/study_guide/make_figures.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.FIG = HERE / "figures"
plt, np, save, note = base.plt, base.np, base.save, base.note
INK, MUT, BLUE, ORANGE, AQUA, RED = base.INK, base.MUT, base.BLUE, base.ORANGE, base.AQUA, base.RED


def crank():
    """Side view to scale at two angles. The robot faces right; the shin swings back (left) as the knee bends."""
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 6.2))
    for ax, deg in zip(axs, (5, 70)):
        t = math.radians(deg)
        P = np.array([0, M.D_PIVOT])
        a = M.PHI0 + t                                        # angle between the thigh line and the crank
        Q = M.B_CRANK * np.array([math.sin(a), math.cos(a)])
        foot = .17 * np.array([-math.sin(t), -math.cos(t)])
        ax.plot([0, 0], [0, .33], color="#c9d2dc", lw=22, solid_capstyle="round", zorder=1)
        ax.plot([0, foot[0]], [0, foot[1]], color="#dfe5ec", lw=20, solid_capstyle="round", zorder=1)
        ax.plot([0, Q[0]], [0, Q[1]], color=ORANGE, lw=5, zorder=3); ax.plot(*zip(P, Q), color=BLUE, lw=5, zorder=2)
        u = (P - Q) / np.linalg.norm(P - Q); near = Q + u * np.dot(-Q, u)
        ax.plot([0, near[0]], [0, near[1]], color=RED, lw=2.2, ls="--", zorder=4)
        for q in ((0, 0), P, Q):
            ax.plot(*q, "o", ms=10, color="white", mec=INK, mew=2, zorder=5)
        ax.text(.05, .20, f"rod\nL = {1000 * M.length(t):.0f} mm", color=INK, fontsize=12, va="center")
        ax.text(max(near[0], Q[0]) + .02, -.005, f"r = {1000 * M.arm_raw(t):.0f} mm", color=INK, fontsize=12, va="top")
        ax.text(-.035, .012, "knee", color=INK, fontsize=12, ha="right"); ax.text(-.035, .28, "thigh", color=MUT, fontsize=12, ha="right")
        ax.set_title(f"flexion {deg}°", fontsize=13); ax.set_xlim(-.2, .17); ax.set_ylim(-.19, .34); ax.set_aspect("equal"); ax.axis("off")
    fig.text(.5, .06, "orange: crank, 47 mm    blue: rod    red dashes: lever arm r (shortest distance from knee to rod)", ha="center", fontsize=10.5, color=MUT)
    save(fig, "d_crank")


def arm():
    th = np.radians(np.linspace(-2, 125, 400)); r = 1000 * M.arm_raw(th)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(np.degrees(th), r, color=BLUE, lw=3); ax.axhline(47, color=MUT, lw=1.2, ls=":")
    ax.set(xlabel="knee flexion (degrees)", ylabel="lever arm r (mm)", ylim=(0, 54))
    note(ax, 1, (.7, 25.9), (16, 14)); note(ax, 2, (52.5, 47), (52.5, 34))
    ax.text(23, 13, "nearly straight leg:\n25.9 mm", fontsize=12, va="center"); ax.text(52.5, 29.5, "best angle: 47 mm", fontsize=12, va="center", ha="center")
    save(fig, "p_arm")


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    crank(); arm()
