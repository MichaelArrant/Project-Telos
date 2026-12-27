"""Report figures for Phase 4 and Phase 5, drawn from the raw per-condition files.

    python experiments/phase5/figures.py phase4 | 5a | 5b | 5c | timestep | model
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cells
import model as M
import policies
from analyze import EV, FAM, Study, shapley

INK, MUT, GRID = "#191919", "#666666", "#e5e5e5"
COL = {"ideal": "#666666", "wide": "#1f5fbf", "wide+ideal": "#c9611f"}
NAME = {"ideal": "trained with ideal motors", "wide": "random 3–200 Hz", "wide+ideal": "3–200 Hz + 25% ideal"}
MARK = {"ideal": "o", "wide": "s", "wide+ideal": "^"}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUT, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})
FIG = {"4": M.ROOT / "docs/phase4/figures", "5": M.ROOT / "docs/phase5/figures"}


def save(fig, phase, name):
    FIG[phase].mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG[phase] / f"{name}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print(name)


def seed_lines(ax, x, y, fam, label=None):
    """y: [condition][seed 0-4]. Thin: every seed. Thick: mean of the seeds a verdict counts."""
    y = np.array(y)
    for s in range(5):
        ax.plot(x, y[:, s], color=COL[fam], lw=.8, alpha=.4, ls="-" if s in EV[fam] else ":")
    ax.plot(x, y[:, EV[fam]].mean(1), color=COL[fam], lw=2.2, marker=MARK[fam], ms=5, label=label)


def seed_dots(ax, pos, vals, fam):
    vals = np.asarray(vals)
    for s in range(5):
        ax.plot(pos + (s - 2) * .035, vals[s], MARK[fam], ms=4.5, color=COL[fam] if s in EV[fam] else "white", mec=COL[fam], mew=1, alpha=.85)
    m = vals[EV[fam]].mean()
    ax.plot([pos - .11, pos + .11], [m, m], color=COL[fam], lw=2.4)


def phase4():
    st = Study("phase4", cells.study_phase4())
    ds = [0, 3, 6, 9, 12, 15, 18, 21]
    names = ["ideal"] + [f"delay_{d}ms" for d in ds[1:]]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for f in FAM:
        seed_lines(ax[0], ds, [st.success(c, f) for c in names], f, NAME[f])
        seed_lines(ax[1], ds, [[100 * v for v in st.metric(c, "survived", f)] for c in names], f)
    ax[0].axvspan(8.5, 15.5, color="#f1f1f1", zorder=0); ax[0].text(12, 103, "judged: 9, 12, 15 ms", ha="center", fontsize=8, color=MUT)
    ax[0].set_ylabel("walking success (%)"); ax[1].set_ylabel("survival only (%)")
    for a in ax[:2]:
        a.set_xlabel("pure delay of the motor command (ms)"); a.set_xticks(ds); a.set_ylim(-3, 109)
    for i, g in enumerate(["none"] + cells.GROUPS):
        for k, f in enumerate(FAM):
            seed_dots(ax[2], i + (k - 1) * .27, st.success("ideal" if g == "none" else f"{g}@6Hz", f), f)
    ax[2].set_xticks(range(5), ["none"] + cells.GROUPS); ax[2].set_xlabel("joint group slowed to 6 Hz"); ax[2].set_ylabel("walking success (%)"); ax[2].set_ylim(-3, 109)
    ax[2].grid(axis="x", visible=False)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.07))
    fig.tight_layout(); save(fig, "4", "p4_held_out")


def study_5a():
    st, G = Study("5a", cells.study_5a()), cells.GROUPS
    rows = ["ideal"] + [cells.slow(c, 10.).name for n in (1, 2, 3, 4) for c in cells.combinations(G, n)]
    # heat map: every combination x every policy, at 10 and 6 Hz
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)
    for ax, fc in zip(axs, (10, 6)):
        z = np.array([st.success(r.replace("@10Hz", f"@{fc}Hz")) for r in rows])
        ax.imshow(z, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(z):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 60 else INK)
        ax.set_xticks(range(15), [str(i) for i in range(5)] * 3); ax.grid(False)
        ax.set_yticks(range(16), [r.split("@")[0].replace("+", " + ").replace("ideal", "none") for r in rows])
        for k, f in enumerate(FAM):
            ax.text(5 * k + 2, 16.6, NAME[f].replace("trained with ", ""), ha="center", fontsize=8.5, color=INK)
            if k: ax.axvline(5 * k - .5, color="white", lw=4)
        ax.set_title(f"slowed groups at {fc} Hz: walking success (%), by training seed", fontsize=9.5, loc="left")
    fig.tight_layout(); save(fig, "5", "p5a_combinations")
    # Shapley points
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, fc in zip(axs, (10., 6.)):
        sh, _ = shapley(st, fc)
        for i, g in enumerate(G):
            for k, f in enumerate(FAM):
                seed_dots(ax, i + (k - 1) * .27, sh[g][FAM.index(f) * 5:][:5], f)
        ax.axhline(0, color=MUT, lw=.8); ax.set_xticks(range(4), G); ax.grid(axis="x", visible=False); ax.set_title(f"slowed to {fc:g} Hz", fontsize=9.5, loc="left")
    axs[0].set_ylabel("points of walking success lost,\ncredited to each group")
    for f in FAM: axs[0].plot([], [], MARK[f], color=COL[f], label=NAME[f])
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.08)); fig.tight_layout(); save(fig, "5", "p5a_shares")
    # one group slow / one group fast / all, over four bandwidths
    fc = [4, 6, 10, 20]
    fig, axs = plt.subplots(2, 5, figsize=(12, 5), sharex=True, sharey=True)
    for r in range(2):
        for i, g in enumerate(G + ["all"]):
            ax = axs[r, i]
            if g == "all" and r == 1: ax.axis("off"); continue
            grp = (g,) if r == 0 and g != "all" else tuple(G) if g == "all" else tuple(x for x in G if x != g)
            for f in FAM: seed_lines(ax, range(5), [st.success(cells.slow(grp, float(v)).name, f) for v in fc] + [st.success("ideal", f)], f, NAME[f] if r == i == 0 else None)
            ax.set_title("all slow" if g == "all" else f"only {g} slow" if r == 0 else f"only {g} fast", fontsize=9.5, loc="left")
            ax.set_xticks(range(5), ["4", "6", "10", "20", "ideal"])
        axs[r, 0].set_ylabel("walking success (%)")
    for ax in list(axs[1, :4]) + [axs[0, 4]]: ax.set_xlabel("bandwidth of slow joints (Hz)")
    axs[0, 4].tick_params(labelbottom=True)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.05)); fig.tight_layout(); save(fig, "5", "p5a_one_group")
    fig, axs = plt.subplots(1, 6, figsize=(12, 2.9), sharey=True)
    for ax, a in zip(axs, M.AXES):
        for f in FAM: seed_lines(ax, range(5), [st.success(f"{a}@{v}Hz", f) for v in fc] + [st.success("ideal", f)], f)
        ax.set_title(a.replace("_", " ") + " slow", fontsize=9.5, loc="left"); ax.set_xticks(range(5), ["4", "6", "10", "20", "ideal"]); ax.set_xlabel("Hz")
    axs[0].set_ylabel("walking success (%)"); fig.tight_layout(); save(fig, "5", "p5a_axes")


GEO = {"rotary": ("#191919", "o", "rotary"), "peak": ("#b3372f", "v", "linear, peak-matched"), "walking": ("#0f7a55", "D", "linear, walking-matched")}


def study_5b():
    st = Study("5b", cells.study_5b())
    sp = [10., 15., 20., 25., 30., M.INF]
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 7.6), sharex=True, sharey=True)
    for r, f in enumerate(FAM):
        for c, s in enumerate((1., .75, .5)):
            ax = axs[r, c]
            for g, (col, mk, lab) in GEO.items():
                y = np.array([st.success(cells.knee(g, s, o).name, f) for o in sp])
                for k in EV[f]: ax.plot(range(6), y[:, k], color=col, lw=.8, alpha=.35)
                ax.plot(range(6), y[:, EV[f]].mean(1), color=col, marker=mk, ms=4.5, lw=2.1, label=lab if r == c == 0 else None)
            if r == 0: ax.set_title(f"{s * 100:g}% torque", fontsize=9.5, loc="left")
            if c == 0: ax.set_ylabel(f"{NAME[f]}\nwalking success (%)")
            if r == 2: ax.set_xlabel("no-load knee speed (rad/s)")
            ax.set_xticks(range(6), ["10", "15", "20", "25", "30", "none"]); ax.set_ylim(-3, 103)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.035)); fig.tight_layout(); save(fig, "5", "p5b_knees")
    mechanics()


def mechanics():
    """The model itself: lever arm, torque available at two angles."""
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
    th = np.radians(np.linspace(0, 120, 400)); w = np.linspace(-30, 45, 500)
    for g, (col, mk, lab) in GEO.items():
        k = M.Knee(g, 1., 25.)
        lw = 4.5 if g == "rotary" else 2.1
        ax[0].plot(np.degrees(th), k.f_max * np.abs(k.jac(-th)[0]), color=col, lw=lw, label=lab)
        for a, t in ((ax[1], M.THETA_WALK), (ax[2], math.radians(52.5))):
            a.plot(w, k.torque_bounds(np.full(w.shape, -t), w)[1], color=col, lw=lw, ls="--" if g == "walking" else "-")
    ax[0].axhline(80, color=MUT, lw=.8, ls=":"); ax[0].set_xlabel("knee flexion (degrees)"); ax[0].set_ylabel("torque limit at low speed (Nm)"); ax[0].set_ylim(0, 160)
    ax[0].text(56, 85, "largest command: 80 Nm", ha="center", fontsize=8, color=MUT)
    ax[1].set_title("nearly straight, 0.7°", fontsize=9.5, loc="left"); ax[2].set_title("bent, 52.5°", fontsize=9.5, loc="left")
    for a in ax[1:]:
        a.set_xlabel("knee extension speed (rad/s)"); a.set_ylabel("extension torque limit (Nm)"); a.set_ylim(0, 160); a.axvline(0, color=MUT, lw=.8)
        a.text(-2, 150, "braking", ha="right", fontsize=8, color=MUT); a.text(2, 150, "driving", fontsize=8, color=MUT)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.09)); fig.tight_layout(); save(fig, "5", "p5b_model")


def study_5c():
    """The one-time test: motor bandwidth, the three knees alone, and the combined systems."""
    import final_test
    conds, _ = final_test.conditions()
    st = Study("5c", conds)
    names = [c.name for c in conds]
    knee = [n.split("_")[0] for n in final_test.KNEES]
    panels = [(names[:6], [n.replace("@", "\n").replace("+", " +\n").replace("Hz", " Hz") for n in names[:6]], "slow joint groups"),
              (["ideal"] + final_test.KNEES, ["ideal"] + knee, "knee drive only (100% torque, 25 rad/s)"),
              (["ideal"] + final_test.COMBINED, ["ideal"] + knee, "same knees, all other joints finite too")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, gridspec_kw={"width_ratios": [6, 4, 4]})
    for ax, (cs, lab, title) in zip(axs, panels):
        for i, c in enumerate(cs):
            for k, f in enumerate(FAM):
                seed_dots(ax, i + (k - 1) * .27, st.success(c, f), f)
        ax.set_xticks(range(len(cs)), lab, fontsize=8.5); ax.grid(axis="x", visible=False); ax.set_title(title, fontsize=9.5, loc="left"); ax.set_ylim(-3, 103)
    axs[0].set_ylabel("walking success (%)")
    for f in FAM: axs[0].plot([], [], MARK[f], color=COL[f], label=NAME[f])
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.08)); fig.tight_layout(); save(fig, "5", "p5c_final")


def timestep():
    """Protocol Amendment 3: change of the degradation when physics runs at 0.3 ms instead of 3 ms."""
    import json
    r = json.loads((M.ROOT / "results/phase5/timestep_check/summary.json").read_text())["bar 1.0 m/s"]["conditions"]
    n = list(r)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    y = np.arange(len(n))[::-1]
    for off, key, col, lab in ((.12, "degradation 3 ms", MUT, "3 ms"), (-.12, "degradation 0.3 ms", COL["wide"], "0.3 ms")):
        v = np.array([r[c][key] for c in n])
        ax[0].errorbar(v[:, 0], y + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=col, ms=5, label=lab)
    ax[0].set_yticks(y, n); ax[0].set_xlabel("walking success lost against the reference (points)"); ax[0].legend(frameon=False)
    ax[1].axvspan(-5, 5, color="#efefef", zorder=0); ax[1].axvline(0, color=MUT, lw=.8)
    for k, f in enumerate(FAM):
        v = np.array([r[c]["families"][f]["D"][0] for c in n])
        ax[1].plot(v, y + .22 - .14 * k, MARK[f], color=COL[f], ms=4.5, label=NAME[f])
    v = np.array([r[c]["D"] for c in n])
    ax[1].errorbar(v[:, 0], y - .22, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="D", color=INK, ms=5, label="all 13 policies, 95% interval")
    ax[1].set_xlabel("change of that loss, 0.3 ms minus 3 ms (points)\ngrey: 5-point tolerance"); ax[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    for a in ax: a.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "5", "p5_timestep")


if __name__ == "__main__":
    {"phase4": phase4, "5a": study_5a, "5b": study_5b, "5c": study_5c, "timestep": timestep, "model": mechanics}[sys.argv[1]]()
