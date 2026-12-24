"""Figures for the Phase 2 study guide. Formulas and saved results only; nothing is trained or simulated.

Run from the repo root:  .venv-report/Scripts/python.exe docs/phase2/study_guide/make_figures.py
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
H = 0.003


def rows(path):
    with open(REPO / path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    return float("inf") if v in ("inf", "nominal") else float(v)


def tau(fc):
    return 1 / (2 * math.pi * fc)


def diagrams():
    diagram("d_chain", 11, 2.7, {
        "p": (2, 8, 19, 11, "policy\nevery 15 ms", BLUE),
        "f": (30, 8, 24, 11, "NEW: motor lag\n" + r"$\tau\,\dot a = u - a$", RED),
        "g": (63, 8, 18, 11, "gear\n× 25 to 300", YELLOW),
        "b": (90, 8, 18, 11, "joint torque\nmoves the body", AQUA)},
        [((21, 13.5), (30, 13.5), ("command u", 25.5, 16)), ((54, 13.5), (63, 13.5), ("activation a", 58.5, 16)),
         ((81, 13.5), (90, 13.5), None)],
        [(55, 4, "nominal Humanoid-v5 is the same chain with a = u (the red box does nothing)", 12)])
    diagram("d_loop5", 11, 3.6, {
        "u": (2, 18, 18, 11, "command u\nfixed for 15 ms", BLUE),
        "v": (28, 24, 30, 9, "value to apply now\n" + r"$u+(a-u)\,g$", ORANGE),
        "s": (28, 6, 30, 9, "new filter state\n" + r"$a \leftarrow a+\alpha\,(u-a)$", RED),
        "m": (68, 18, 20, 11, "one MuJoCo\nphysics step\n3 ms", AQUA),
        "r": (93, 18, 16, 11, "after 5 steps:\nput u back\nfor reward", VIOLET)},
        [((20, 25), (28, 28), None), ((20, 21), (28, 11), None), ((58, 28), (68, 25), None),
         ((88, 23.5), (93, 23.5), None), ((58, 10), (73, 18), ("repeat 5 times", 71, 11), 0.2)])
    diagram("d_sweep", 11, 3.2, {
        "p": (2, 10, 22, 14, "6 frozen policies\nno learning", VIOLET),
        "c": (31, 10, 22, 14, "13 bandwidths\nideal down to 2 Hz", RED),
        "s": (60, 10, 22, 14, "same start states\nfor every cell", YELLOW),
        "o": (89, 10, 20, 14, "per episode:\nfell? speed?\nsaturation?", AQUA)},
        [((24, 17), (31, 17), None), ((53, 17), (60, 17), None), ((82, 17), (89, 17), None)],
        [(55, 4, "one 'cell' = one policy at one bandwidth: 50 episodes, 100 near the breaking point", 12)])


def teaching():
    # step response with the tau marker
    fc, t = 6.0, np.linspace(0, 0.15, 600)
    T = tau(fc)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t * 1000, np.ones_like(t), color=MUT, lw=1.6, ls="--", label="command u (jumps to 1 at t = 0)")
    ax.plot(t * 1000, 1 - np.exp(-t / T), color=RED, lw=2.6, label="activation a (6 Hz motor)")
    for k in (1, 2, 3):
        y = 1 - math.exp(-k)
        ax.plot([k * T * 1000], [y], "o", color=INK)
        ax.text(k * T * 1000 + 2, y - 0.07, f"{k}τ = {k * T * 1000:.0f} ms: {y:.0%}", fontsize=11)
    ax.set(xlabel="time after the command changes (ms)", ylabel="fraction of the command reached", ylim=(0, 1.12))
    ax.legend(loc="lower right")
    save(fig, "p_step")
    # several bandwidths
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for f, col in ((30, AQUA), (10, BLUE), (6, ORANGE), (3, RED)):
        ax.plot(t * 1000, 1 - np.exp(-t / tau(f)), color=col, lw=2.4, label=f"{f} Hz  (τ = {tau(f) * 1000:.1f} ms)")
    for k in range(1, 11):
        ax.axvline(15 * k, color=base.GRID, lw=1)
    ax.axvline(15, color=INK, lw=1.4)
    ax.text(16.5, 0.06, "next decision\nat 15 ms", fontsize=10.5)
    ax.set(xlabel="time after the command changes (ms)", ylabel="fraction reached", ylim=(0, 1.05))
    ax.legend(loc="lower right")
    save(fig, "p_taus")
    # sine responses
    fig, axs = plt.subplots(3, 1, figsize=(8, 5.4), sharex=True)
    ts = np.linspace(0, 0.5, 800)
    for ax, f in zip(axs, (2, 6, 18)):
        g, ph = 1 / math.sqrt(1 + (f / 6) ** 2), math.atan(f / 6)
        ax.plot(ts, np.sin(2 * math.pi * f * ts), color=MUT, lw=1.3, ls="--")
        ax.plot(ts, g * np.sin(2 * math.pi * f * ts - ph), color=RED, lw=2.2)
        ax.set_title(f"command wiggling at {f} Hz: motor delivers {g:.0%} of the size, "
                     f"{math.degrees(ph):.0f}° late", fontsize=11.5)
        ax.set_yticks([-1, 0, 1])
    axs[-1].set_xlabel("time (s); dashed = command, red = 6 Hz motor")
    fig.tight_layout()
    save(fig, "p_sine")
    # alternating command, formula only
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
    pattern = [1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1]
    for ax, f in zip(axs, (20, 3)):
        T, a, tt, aa, uu = tau(f), 0.0, [], [], []
        for k, u in enumerate(pattern):
            for x in np.linspace(0, 0.015, 30):
                tt.append((k * 0.015 + x) * 1000)
                aa.append(u + (a - u) * math.exp(-x / T))
                uu.append(u)
            a = u + (a - u) * math.exp(-0.015 / T)
        ax.plot(tt, uu, color=MUT, lw=1.3, label="command")
        ax.plot(tt, aa, color=RED, lw=2.3, label="what the motor does")
        ax.set_title(f"{f} Hz motor", fontsize=12)
        ax.set_ylim(-1.2, 1.2)
    axs[0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=9)
    axs[1].set_xlabel("time (ms): a made-up bang-bang command changing every 15 ms")
    fig.tight_layout()
    save(fig, "p_bang")
    # which value to use inside one physics step
    fc = 20.0
    T = tau(fc)
    x = np.linspace(0, H, 200)
    y = 1 - np.exp(-x / T)
    mean = 1 - (T / H) * (1 - math.exp(-H / T))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(x * 1000, y, color=INK, lw=2.6, label="true continuous activation")
    ax.axhline(y[-1], color=ORANGE, lw=2, ls="--", label=f"'end' value {y[-1]:.3f}: too early")
    ax.axhline(0, color=VIOLET, lw=2, ls="--", label="'start' value 0.000: too late")
    ax.axhline(mean, color=RED, lw=2.4, label=f"interval mean {mean:.3f}: same push")
    ax.fill_between(x * 1000, y, mean, color=RED, alpha=0.12)
    ax.set(xlabel="time inside one 3 ms physics step (ms)", ylabel="activation (20 Hz motor, step from 0 to 1)")
    ax.set_ylim(-0.03, 0.55)
    ax.legend(loc="upper left", fontsize=10.5)
    save(fig, "p_mean")


def results():
    data = rows("docs/phase2/raw_data/degradation_by_cell.csv")
    names = {"ours_s0": ("ours seed 0 (reference)", BLUE, "-"), "ours_s1": ("ours seed 1", BLUE, "--"),
             "ours_s2": ("ours seed 2", BLUE, ":"), "sb3_s0": ("SB3 seed 0", ORANGE, "-"),
             "sb3_s1": ("SB3 seed 1", ORANGE, "--"), "base_s0": ("ours without the fixes", MUT, "-")}
    x_of = lambda fc: 70 if math.isinf(fc) else fc

    def axis(ax):
        ax.set_xscale("log")
        ax.set_xticks([2, 3, 4, 6, 10, 20, 40, 70], ["2", "3", "4", "6", "10", "20", "40", "ideal"])
        ax.minorticks_off()
        ax.set_xlabel("motor bandwidth (Hz): slower ← → faster")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for p, (label, col, ls) in names.items():
        r = [(x_of(num(d["fc_hz"])), float(d["survival"]) * 100) for d in data if d["policy"] == p]
        ax.plot(*zip(*sorted(r)), color=col, ls=ls, lw=2.2, marker="o", ms=4, label=label)
    axis(ax)
    ax.set_ylabel("survival over 15 s (%)")
    ax.axhline(50, color=RED, lw=1, alpha=0.5)
    note(ax, 1, (60, 99), (55, 75))
    note(ax, 2, (10.4, 50), (22, 42))
    note(ax, 3, (4, 1), (2.6, 24))
    note(ax, 4, (70, 55), (38, 22))
    ax.legend(loc="center left", fontsize=10, bbox_to_anchor=(1.0, 0.5))
    save(fig, "e_degradation")
    # one policy, how f_c50 is read
    r = sorted((num(d["fc_hz"]), float(d["survival"]) * 100, float(d["wilson95_lo"]) * 100,
                float(d["wilson95_hi"]) * 100, int(d["n"])) for d in data if d["policy"] == "ours_s0")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = [x_of(a[0]) for a in r]
    ax.errorbar(xs, [a[1] for a in r], yerr=[[max(0, a[1] - a[2]) for a in r], [max(0, a[3] - a[1]) for a in r]],
                color=BLUE, lw=2.2, marker="o", capsize=3)
    axis(ax)
    ax.set_ylabel("survival (%), bars = 95% Wilson interval")
    ax.axhline(50, color=RED, lw=1.4, ls="--")
    ax.axvline(10.41, color=RED, lw=1.4, ls="--")
    ax.text(11, 8, r"$f_{c50}$ = 10.4 Hz", color=RED, fontsize=12)
    save(fig, "e_fc50_read")
    # thresholds
    th = rows("docs/phase2/raw_data/thresholds.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, d in enumerate(th[::-1]):
        label, col, _ = names[d["policy"]]
        v, lo, hi = float(d["f_c50_hz"]), float(d["f_c50_boot95_lo"]), float(d["f_c50_boot95_hi"])
        ax.errorbar([v], [i], xerr=[[v - lo], [hi - v]], fmt="o", color=col, capsize=5, ms=8, lw=2)
        ax.text(v, i + 0.22, f"{v:.1f} Hz", ha="center", fontsize=10.5)
    ax.set_yticks(range(len(th)), [names[d["policy"]][0] for d in th[::-1]])
    ax.set_xlabel(r"$f_{c50}$ (Hz): further LEFT = tolerates slower motors")
    ax.set_xlim(5, 19)
    save(fig, "e_thresholds")


if __name__ == "__main__":
    diagrams()
    teaching()
    results()
    print("figures written to", base.FIG)
