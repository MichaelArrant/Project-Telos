"""Figures for the Phase 3 study guide. Formulas and saved results only; nothing is trained or simulated.

Run from the repo root:  .venv-report/Scripts/python.exe docs/phase3/study_guide/make_figures.py
"""
import csv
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
save, note, diagram = base.save, base.note, base.diagram
INK, MUT, BLUE, ORANGE, AQUA, RED, VIOLET, YELLOW = (base.INK, base.MUT, base.BLUE, base.ORANGE, base.AQUA,
                                                    base.RED, base.VIOLET, base.YELLOW)
GROUPS = [("ideal motors (reference)", "ours_s", MUT), ("random 3–30 Hz", "p3_rand_s", VIOLET),
          ("random 3–200 Hz", "p3_wide_s", BLUE), ("3–200 Hz + 25% ideal", "p3_ideal_s", ORANGE)]


def rows(path):
    with open(REPO / path, newline="") as f:
        return list(csv.DictReader(f))


def diagrams():
    diagram("d_train", 11, 3.8, {
        "d": (2, 22, 21, 11, "new episode:\ndraw f_c\nfor this robot", RED),
        "e": (32, 22, 25, 11, "humanoid with\nlagged motors\n(256 in parallel)", AQUA),
        "b": (66, 22, 18, 11, "replay buffer\n(f_c not stored\nas an input)", YELLOW),
        "l": (66, 4, 18, 11, "SAC update\n(unchanged)", BLUE),
        "p": (32, 4, 25, 11, "one policy\nsees 348 numbers\nno f_c", VIOLET)},
        [((23, 27.5), (32, 27.5), None), ((57, 27.5), (66, 27.5), None), ((75, 22), (75, 15), None),
         ((66, 9.5), (57, 9.5), None), ((44.5, 15), (44.5, 22), ("commands", 50.5, 18.5))])
    diagram("d_stages", 11, 3.0, {
        "a": (2, 9, 23, 14, "Round 1\nfixed 10, 6, 3 Hz\nand random 3–30\n1 seed each", ORANGE),
        "b": (30, 9, 23, 14, "Round 2\nrandom 3–200 Hz\nplus more seeds", BLUE),
        "c": (58, 9, 23, 14, "Round 3\n3–200 Hz\nwith 25% ideal", VIOLET),
        "d": (86, 9, 22, 14, "One-time test\n100 fresh starts\nprotocol fixed first", AQUA)},
        [((25, 16), (30, 16), None), ((53, 16), (58, 16), None), ((81, 16), (86, 16), None)],
        [(55, 3.5, "each arrow is a decision made after looking at the previous results", 12)])


def teaching():
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.6))
    for ax, hi, title in ((axs[0], 30, "random 3–30 Hz"), (axs[1], 200, "random 3–200 Hz")):
        edges = [3, 6, 10, 30, 100, 200] if hi == 200 else [3, 6, 10, 20, 30]
        for a, b in zip(edges, edges[1:]):
            share = math.log(b / a) / math.log(hi / 3)
            ax.barh(0, math.log(b / a), left=math.log(a), color=BLUE, edgecolor="white", lw=2)
            ax.text((math.log(a) + math.log(b)) / 2, 0, f"{a}–{b}\n{share:.0%}", ha="center", va="center",
                    color="white", fontsize=11, fontweight="bold")
        ax.set_xlim(math.log(3), math.log(200))
        ax.set_yticks([])
        ax.set_xticks([math.log(v) for v in (3, 6, 10, 20, 30, 100, 200)], [3, 6, 10, 20, 30, 100, 200])
        ax.set_title(f"{title}: share of episodes in each band", fontsize=12)
        ax.grid(False)
    axs[1].set_xlabel("bandwidth (Hz), logarithmic axis")
    fig.tight_layout()
    save(fig, "p_loguniform")


def results():
    ep = rows("docs/phase3/raw_data/validation_episodes.csv")
    fcs = sorted({float(e["fc"]) for e in ep})
    x_of = lambda f: 70 if math.isinf(f) else f
    cell = {}
    for e in ep:
        cell.setdefault((e["policy"], float(e["fc"])), []).append(e["survived"] in ("True", "1"))

    def axis(ax):
        ax.set_xscale("log")
        ax.set_xticks([2, 3, 4, 6, 10, 20, 40, 70], ["2", "3", "4", "6", "10", "20", "40", "ideal"])
        ax.minorticks_off()
        ax.set_xlabel("motor bandwidth at test (Hz): slower ← → faster")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for label, prefix, col in GROUPS:
        ys = np.array([[np.mean(cell[(f"{prefix}{s}", f)]) * 100 for f in fcs] for s in range(3)])
        xs = [x_of(f) for f in fcs]
        for y in ys:
            ax.plot(xs, y, color=col, lw=0.9, alpha=0.4)
        ax.plot(xs, ys.mean(0), color=col, lw=2.8, marker="o", ms=4, label=label)
    axis(ax)
    ax.set_ylabel("survival over 15 s (%), fresh starts")
    note(ax, 1, (8.5, 12), (15, 24))
    note(ax, 2, (4.1, 76), (2.5, 70))
    note(ax, 3, (70, 62), (38, 55))
    note(ax, 4, (2, 2), (2.3, 30))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10)
    save(fig, "e_final")

    s = rows("docs/phase3/raw_data/validation_summary.csv")
    d = {r["policy"]: r for r in s}
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for i, (label, prefix, col) in enumerate(GROUPS[::-1]):
        for k in range(3):
            r = d[f"{prefix}{k}"]
            v = float(r["f_c50_hz"])
            y = i + (k - 1) * 0.2
            ax.errorbar([v], [y], xerr=[[v - float(r["boot95_lo"])], [float(r["boot95_hi"]) - v]], fmt="o",
                        color=col, capsize=4, ms=7)
            ax.text(float(r["boot95_hi"]) + 0.2, y, f"seed {k}: {v:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(4), [g[0] for g in GROUPS[::-1]])
    ax.set_xlabel(r"$f_{c50}$ (Hz): further LEFT = tolerates slower motors")
    ax.set_xlim(1.5, 18.5)
    save(fig, "e_fc50")

    # the price: ideal-motor survival and speed per policy
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(95, 101, ymin=(1.0 - 0.4) / 1.3, color=AQUA, alpha=0.12)
    ax.axvline(95, color=MUT, lw=1.2, ls="--")
    ax.axhline(1.0, color=MUT, lw=1.2, ls="--")
    marks = {0: "o", 1: "s", 2: "^"}
    for label, prefix, col in GROUPS:
        for k in range(3):
            r = d[f"{prefix}{k}"]
            ax.plot(float(r["ideal_survival"]) * 100, float(r["ideal_speed"]), marks[k], color=col, ms=10,
                    mec="white", label=label if k == 0 else None)
    ax.set(xlim=(35, 101.5), ylim=(0.4, 1.7), xlabel="survival with ideal motors (%)",
           ylabel="speed with ideal motors (m/s)")
    ax.text(96, 1.66, "passes\nA3", fontsize=10, color=INK, va="top")
    ax.legend(loc="lower left", fontsize=10)
    save(fig, "e_cost")


if __name__ == "__main__":
    diagrams()
    teaching()
    results()
    print("figures written to", base.FIG)
