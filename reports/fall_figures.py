"""Figures for E026 (falls and gait quality). Reads data/e026/*.npz and results/stage2/falls/e026_summary.json.

Writes to reports/figures/ and copies into docs/figures/phase1/:
  e026_fall_examples.png     commands / joint angles / joint velocities / foot contacts / torso around one fall (ours vs SB3)
  e026_saturation_aligned.png  saturation aligned to instability onset, all falls, vs time-matched survivors
  e026_gait_quality.png      gait-quality metrics per policy
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"; PH1 = ROOT / "docs/figures/phase1"
S = json.loads((ROOT / "results/stage2/falls/e026_summary.json").read_text())
DT, ACT, JN = S["dt"], S["actuators"], S["joints"]
SAT = 0.95 * 0.4
BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#257de0", "#f47230", "#008a17", "#1f1f1f", "#6b6b6b", "#e6e6e6"
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
GROUP = {"jax_base": (BLUE, "ours, 256 envs"), "jax_capreg": ("#7a5ccf", "ours, 256 envs + cap + pre-tanh penalty"),
         "jax_cap32": ("#00b894", "ours, 32 envs + cap"), "jax_cap": (GREEN, "ours, 256 envs + std cap"), "sb3": (ORANGE, "SB3, 1 env")}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})


def load(name):
    d = np.load(ROOT / f"data/e026/{name}.npz")
    n = len(d["fell"])
    return [{k: d[f"{k}_{i}"] for k in ("a", "q", "v", "c", "z", "tilt", "vx")} | {"fell": bool(d["fell"][i])}
            for i in range(n)]


def group_of(name):
    return next(g for g in GROUP if name.startswith(g))


def save(fig, fname):
    OUT.mkdir(parents=True, exist_ok=True); PH1.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / fname, dpi=200, bbox_inches="tight"); shutil.copy(OUT / fname, PH1 / fname)
    plt.close(fig); print("wrote", OUT / fname)


def fig_examples():
    picks = []
    for name in ("jax_base_s0", "sb3_s0"):
        eps, fw = load(name), S["policies"][name]["falls"]
        falls = [e for e in eps if e["fell"]]
        # the fall with the longest stable lead-in (onset >= 2 s), first such
        k = next((i for i, f in enumerate(fw["falls"]) if f["onset"] * DT >= 2.0), 0)
        picks.append((name, falls[k], fw["falls"][k]))
    ki = [JN.index("right_knee"), JN.index("left_knee")]
    hi = [JN.index("right_hip_y"), JN.index("left_hip_y")]
    fig, ax = plt.subplots(5, 2, figsize=(11, 10), sharex="col",
                           gridspec_kw={"height_ratios": [2.2, 1, 1, 0.6, 1]})
    for c, (name, e, f) in enumerate(picks):
        T = len(e["z"]); t = (np.arange(T) - (T - 1)) * DT  # seconds before termination
        lo = max(0, T - int(3 / DT)); sl = slice(lo, T); tt = t[sl]; onset_t = (f["onset"] - (T - 1)) * DT
        im = ax[0, c].imshow((e["a"][sl] / 0.4).T, aspect="auto", cmap=DIV, vmin=-1, vmax=1, interpolation="nearest",
                             extent=[tt[0] - DT / 2, tt[-1] + DT / 2, len(ACT) - 0.5, -0.5])
        ax[0, c].set_yticks(range(len(ACT))); ax[0, c].set_yticklabels(ACT, fontsize=6.5); ax[0, c].grid(False)
        ax[0, c].set_title(f"{GROUP[group_of(name)][1]} ({name[-2:]}), dev seed, one fall", fontsize=10, color=INK, loc="left")
        for r, (idx, lab) in enumerate(((ki, "joint angle (deg)"), (hi, None))):
            pass
        for j, col in zip(ki + hi, (BLUE, BLUE, ORANGE, ORANGE)):
            ls = "-" if j in (ki[0], hi[0]) else "--"
            ax[1, c].plot(tt, np.degrees(e["q"][sl, j]), color=col, lw=1.4, ls=ls, label=JN[j])
            ax[2, c].plot(tt, e["v"][sl, j], color=col, lw=1.0, ls=ls)
        ax[1, c].set_ylabel("joint angle (deg)"); ax[2, c].set_ylabel("joint vel (rad/s)")
        ax[3, c].fill_between(tt, 1.05, 1.95, where=e["c"][sl, 0] > 0, color=BLUE, step="mid", lw=0, label="right foot")
        ax[3, c].fill_between(tt, 0.05, 0.95, where=e["c"][sl, 1] > 0, color=ORANGE, step="mid", lw=0, label="left foot")
        ax[3, c].set_yticks([0.5, 1.5]); ax[3, c].set_yticklabels(["L", "R"]); ax[3, c].set_ylim(0, 2); ax[3, c].set_ylabel("foot on floor")
        ax[4, c].plot(tt, e["z"][sl], color=INK, lw=1.4); ax[4, c].set_ylabel("torso height (m)")
        ax[4, c].axhline(1.0, color=MUTED, lw=0.8, ls=":"); ax[4, c].text(tt[0], 1.01, "termination height 1.0 m", color=MUTED, fontsize=7, va="bottom")
        ax[4, c].set_xlabel("seconds before the episode ended (fall)")
        for r in range(5):
            ax[r, c].axvline(onset_t, color=INK, lw=0.9, ls="--")
        ax[0, c].text(onset_t, 0.2, " onset", color=INK, fontsize=7.5, va="top", backgroundcolor="white")
        satline = (np.abs(e["a"][sl]) > SAT).mean(1)
        ax[0, c].text(tt[0], len(ACT) + 0.4, f"saturated: {satline[: max(1, len(satline) - int((T - f['onset']) ) - int(1/DT))].mean():.0%} before, "
                      f"{satline[-(T - f['onset']):].mean():.0%} after onset", fontsize=7.5, color=MUTED, va="top")
    ax[1, 0].legend(fontsize=7, ncol=2, frameon=False, loc="lower left")
    ax[3, 0].legend(fontsize=7, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.35))
    cb = fig.colorbar(im, ax=ax[0, :], fraction=0.02, pad=0.01); cb.set_label("command / limit", fontsize=8)
    fig.suptitle("Around a fall: commands (17 actuators, red/blue = at +/- limit), leg joints, feet, torso height",
                 fontsize=11, color=INK, x=0.06, ha="left", y=0.93)
    save(fig, "e026_fall_examples.png")


def fig_aligned():
    pre, post = int(2 / DT), int(1 / DT)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for c, grp in enumerate(("jax", "sb3")):
        names = [n for n in S["policies"] if n.startswith(grp) and n in ("jax_base_s0", "jax_base_s1", "jax_base_s2",
                 "jax_cap_s0", "jax_cap_s1", "sb3_s0", "sb3_s1")]  # E026 set; later runs in the gait figure only
        curves, base = [], []
        for n in names:
            eps, fw = load(n), S["policies"][n]["falls"]
            falls = [e for e in eps if e["fell"]]; surv = [e for e in eps if not e["fell"]]
            for e, f in zip(falls, fw["falls"]):
                s = (np.abs(e["a"]) > SAT).mean(1); o = f["onset"]
                row = np.full(pre + post, np.nan)
                seg = s[max(0, o - pre): o + post]; row[pre - (o - max(0, o - pre)): pre - (o - max(0, o - pre)) + len(seg)] = seg
                curves.append(row)
                for sv in surv:
                    ss = (np.abs(sv["a"]) > SAT).mean(1); r2 = np.full(pre + post, np.nan)
                    seg2 = ss[max(0, o - pre): o + post]; st = pre - (o - max(0, o - pre)); r2[st: st + len(seg2)] = seg2
                    base.append(r2)
        C, B = np.array(curves), np.array(base); t = (np.arange(pre + post) - pre) * DT
        keep = slice(4, -4)  # drop smoothing edge artefacts
        k = 7  # ~0.1 s smoothing
        sm = lambda y: np.convolve(np.nan_to_num(y, nan=np.nanmean(y)), np.ones(k) / k, mode="same")
        m = sm(np.nanmean(C, 0)); cnt = np.sum(~np.isnan(C), 0)
        se = sm(np.nanstd(C, 0)) / np.sqrt(np.maximum(cnt, 1))
        col = BLUE if grp == "jax" else ORANGE
        bm = sm(np.nanmean(B, 0))
        ax[c].fill_between(t[keep], (m - 1.96 * se)[keep], (m + 1.96 * se)[keep], color=col, alpha=0.18, lw=0)
        ax[c].plot(t[keep], m[keep], color=col, lw=2, label=f"falls (n={len(C)})")
        ax[c].plot(t[keep], bm[keep], color=MUTED, lw=1.6, ls="--", label="survivors, same time window")
        ax[c].axvline(0, color=INK, lw=0.9, ls="--"); ax[c].set_xlabel("seconds from instability onset")
        ax[c].set_title(("ours (5 policies)" if grp == "jax" else "SB3 (2 policies)") + ", dev seeds 2000-2049",
                        loc="left", fontsize=10, color=INK)
        ax[c].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_ylabel("fraction of actuators at limit"); ax[0].set_ylim(0, 1)
    fig.text(0.06, -0.04, "Onset = last moment torso height and tilt were inside the band of that policy's surviving episodes. "
             "Shaded: 95% CI of the mean. SB3 has only 2 falls, so its curve is anecdotal.", fontsize=7.5, color=MUTED)
    save(fig, "e026_saturation_aligned.png")


def fig_gait():
    names = list(S["policies"])
    metrics = [("knee_flex_mean_deg", "mean knee bend (deg)\n(0 = locked straight)"),
               ("knee_range_deg", "knee range of motion (deg)"),
               ("action_hf_power_frac", "share of command energy\nabove 5 Hz (vibration)"),
               ("action_big_jump_rate", "commands jumping >half range\nin one step (per actuator-step)"),
               ("raw_contact_toggles_per_s", "foot contact on/off\nchanges per second (chatter)"),
               ("sat_frac", "actions at limit"),
               ("mech_cost_of_transport", "mechanical cost of transport"),
               ("speed", "speed (m/s)")]
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.2))
    for a, (k, lab) in zip(ax.flat, metrics):
        vals = [S["policies"][n]["gait"][k] for n in names]
        cols = [GROUP[group_of(n)][0] for n in names]
        a.bar(range(len(names)), vals, color=cols, width=0.7)
        a.set_xticks(range(len(names))); a.set_xticklabels([n.replace("jax_", "").replace("_", " ") for n in names], rotation=60, fontsize=7)
        a.set_title(lab, fontsize=8.5, color=INK, loc="left"); a.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in GROUP.values()]
    fig.legend(handles, [l for _, l in GROUP.values()], ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Gait quality, final checkpoints, 50 dev seeds (surviving episodes)", fontsize=11, color=INK, x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    save(fig, "e026_gait_quality.png")


if __name__ == "__main__":
    fig_examples(); fig_aligned(); fig_gait()
