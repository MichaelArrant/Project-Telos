"""Figures for the Phase 1 study guide. Reads only files already in the repo (and examples.json).

Run from the repo root:  .venv-report/Scripts/python.exe docs/phase1/study_guide/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIG = HERE / "figures"
EX = json.loads((HERE / "examples.json").read_text())

INK, MUT, GRID = "#17263a", "#566679", "#e3e8ee"
BLUE, ORANGE, AQUA, RED, VIOLET, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#4a3aa7", "#eda100"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUT, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200, "mathtext.fontset": "cm"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table(path):
    with open(REPO / path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", None) and k != "evaluated_at" else np.nan for r in rows])
            for k in rows[0]}


def smooth(y, k=5):
    """Trailing mean over k points (stated on every plot that uses it)."""
    return np.array([np.nanmean(y[max(0, i - k + 1):i + 1]) for i in range(len(y))])


def note(ax, n, xy, xytext):
    """Numbered callout; the slide text explains each number."""
    ax.annotate(str(n), xy=xy, xytext=xytext, textcoords="data", ha="center", va="center", fontsize=13,
                fontweight="bold", color="white", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.28", fc=INK, ec="white"),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.4, shrinkB=3))


# ------------------------------------------------------------------ block diagrams
def diagram(name, w, h, boxes, arrows, texts=()):
    """boxes: key -> (x, y, width, height, label, colour). Units are arbitrary; y grows upward."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    for x, y, bw, bh, label, col in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=1.2", fc=col + "1c",
                                    ec=col, lw=1.8))
        ax.text(x + bw / 2, y + bh / 2, label, ha="center", va="center", fontsize=12, linespacing=1.35)
    for p, q, label, *rad in arrows:
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, color=MUT, lw=1.6,
                                     connectionstyle=f"arc3,rad={rad[0] if rad else 0}"))
        if label:
            x, y = label[1], label[2]
            ax.text(x, y, label[0], ha="center", va="center", fontsize=10.5, color=INK,
                    bbox=dict(fc="white", ec="none", pad=1))
    for x, y, s, size in texts:
        ax.text(x, y, s, ha="center", va="center", fontsize=size, color=MUT)
    save(fig, name)


def diagrams():
    diagram("d_loop", 9, 3.9, {
        "env": (5, 8, 28, 20, "ENVIRONMENT\nMuJoCo humanoid\n(physics + reward rule)", AQUA),
        "pol": (57, 8, 28, 20, "AGENT\npolicy network\n" + r"$\pi_\theta(a\,|\,s)$", BLUE)},
        [((19, 28), (71, 28), ("state $s_t$ (348 numbers) and reward $r_t$", 45, 35.5), -0.3),
         ((71, 8), (19, 8), ("action $a_t$ (17 numbers)", 45, 1.5), -0.3)])
    diagram("d_big", 11, 3.4, {
        "a": (1, 12, 19, 13, "1. Simulator\nhumanoid body,\ngravity, contacts", AQUA),
        "b": (24, 12, 19, 13, "2. Experience\n$(s, a, r, s')$\nsaved in a buffer", YELLOW),
        "c": (47, 12, 19, 13, "3. SAC learner\nimproves actor\nand critics", BLUE),
        "d": (70, 12, 19, 13, "4. Policy\nstate in,\n17 commands out", VIOLET),
        "e": (93, 12, 16, 13, "5. Evaluate\nfixed seeds,\nfalls, speed", ORANGE)},
        [((20, 18.5), (24, 18.5), None), ((43, 18.5), (47, 18.5), None), ((66, 18.5), (70, 18.5), None),
         ((89, 18.5), (93, 18.5), None),
         ((79, 25), (10, 25), ("the new policy collects the next experience", 45, 32.3), 0.16)])
    diagram("d_timing", 11, 2.4, {
        **{f"p{i}": (10 + i * 18, 8, 17, 8, f"physics step {i + 1}\n3 ms", AQUA) for i in range(5)}},
        [((10, 19), (100, 19), ("one policy action is held for one control step = 15 ms", 55, 21.8))],
        [(55, 3.5, "1 episode = at most 1,000 control steps = 15 s of simulated walking", 12)])
    diagram("d_actor", 10, 4.2, {
        "o": (2, 12, 16, 18, "observation\n$s$\n348 numbers", AQUA),
        "h1": (26, 8, 14, 26, "layer 1\n256 units\n+ ReLU", BLUE),
        "h2": (48, 8, 14, 26, "layer 2\n256 units\n+ ReLU", BLUE),
        "mu": (72, 24, 24, 11, "mean head\n" + r"$\mu$: 17 numbers", VIOLET),
        "ls": (72, 7, 24, 11, "log-std head\n" + r"$\log\sigma$: 17 numbers", VIOLET)},
        [((18, 21), (26, 21), None), ((40, 21), (48, 21), None), ((62, 24), (72, 29), None),
         ((62, 18), (72, 12.5), None)],
        [(50, 2.5, r"then: $z=\mu+\sigma\epsilon$,  $a=\tanh(z)$,  motor command $u=0.4\,a$", 13)])
    diagram("d_critic", 10, 3.6, {
        "s": (2, 19, 18, 10, "state $s$\n348", AQUA), "a": (2, 6, 18, 10, "action $a$\n17", VIOLET),
        "c": (26, 11, 12, 13, "join\n365", YELLOW),
        "q1": (48, 20, 32, 11, "critic 1\n365 → 256 → 256 → 1", BLUE),
        "q2": (48, 4, 32, 11, "critic 2\n365 → 256 → 256 → 1", BLUE),
        "o1": (87, 20, 11, 11, "$Q_1$", ORANGE), "o2": (87, 4, 11, 11, "$Q_2$", ORANGE)},
        [((20, 24), (26, 20), None), ((20, 11), (26, 15), None), ((38, 20), (48, 25.5), None),
         ((38, 15), (48, 9.5), None), ((80, 25.5), (87, 25.5), None), ((80, 9.5), (87, 9.5), None)])
    diagram("d_update", 11, 4.6, {
        "buf": (2, 17, 19, 13, "replay buffer\n1,000,000\ntransitions", YELLOW),
        "bat": (28, 17, 17, 13, "random batch\nof 256", YELLOW),
        "tgt": (54, 32, 27, 11, "1. target $y$\nfrom target critics", ORANGE),
        "cr": (54, 18, 27, 11, "2. critics move\ntoward $y$", BLUE),
        "ac": (54, 4, 27, 11, "3. actor moves toward\nhigh $Q$ + entropy", VIOLET),
        "al": (88, 4, 20, 11, r"4. temperature $\alpha$" + "\nadjusts", RED),
        "pol": (88, 32, 20, 11, "5. target critics\ncreep toward\ncritics", ORANGE)},
        [((21, 23.5), (28, 23.5), None), ((45, 27), (54, 36), None), ((45, 23.5), (54, 23.5), None),
         ((45, 20), (54, 11), None), ((67.5, 32), (67.5, 29), None), ((67.5, 18), (67.5, 15), None),
         ((81, 9.5), (88, 9.5), None), ((81, 25), (90, 32), None)])
    diagram("d_parallel", 11, 3.8, {
        "e": (2, 9, 24, 22, "256 humanoids\nstepping together\non the GPU\n(one shared policy)", AQUA),
        "b": (42, 9, 24, 22, "replay buffer\n+256 transitions\nper vector step", YELLOW),
        "l": (82, 9, 26, 22, "learner\n256 updates,\neach on its own\nrandom batch of 256", BLUE)},
        [((26, 20), (42, 20), ("store 256", 34, 23)), ((66, 20), (82, 20), ("sample", 74, 23)),
         ((95, 31), (14, 31), ("updated policy acts on the next vector step", 55, 36.2), 0.13)],
        [(55, 3, "one vector step:  256 new transitions  →  256 updates  →  ratio of 1 update per transition", 12)])
    diagram("d_stack", 11, 4.6, {
        "g": (2, 33, 30, 9, "Gymnasium\nHumanoid-v5 (the task rules)", AQUA),
        "m": (2, 18, 30, 9, "MuJoCo\nphysics engine, runs on CPU", AQUA),
        "s": (2, 3, 30, 9, "Stable-Baselines3 + PyTorch\nreference SAC", ORANGE),
        "e": (68, 33, 40, 9, "our Telos environment\ncopy of the Humanoid-v5 rules in JAX", VIOLET),
        "x": (68, 18, 40, 9, "MJX\nMuJoCo physics rewritten in JAX, runs on GPU", VIOLET),
        "j": (68, 3, 40, 9, "our SAC + JAX\narrays, gradients, compiler", BLUE)},
        [((17, 27), (17, 33), None), ((17, 12), (17, 18), None), ((88, 27), (88, 33), None),
         ((88, 12), (88, 18), None), ((32, 22.5), (68, 22.5), ("same model file\nand same task rules", 50, 27))],
        [(17, 45, "CPU path (reference)", 13), (88, 45, "GPU path (ours)", 13)])


# ------------------------------------------------------------------ teaching plots
def teaching():
    # observation layout
    names = ["qpos\njoint positions", "qvel\nvelocities", "cinert\nmass and inertia", "cvel\nbody velocities",
             "qfrc_actuator\nmotor forces", "cfrc_ext\ncontact forces"]
    ns = [22, 23, 130, 78, 17, 78]
    fig, ax = plt.subplots(figsize=(11, 2.7))
    x = 0
    for n, lab, c, up in zip(ns, names, [BLUE, AQUA, YELLOW, VIOLET, ORANGE, RED], [1, 0, 1, 1, 0, 1]):
        ax.add_patch(plt.Rectangle((x, 0), n - 1.5, 1, fc=c, ec="none", alpha=0.85))
        ax.text(x + n / 2, 0.5, str(n), ha="center", va="center", color="white", fontweight="bold", fontsize=13)
        ax.text(x + n / 2, 1.15 if up else -0.15, lab, ha="center", va="bottom" if up else "top", fontsize=11)
        x += n
    ax.set_xlim(0, 348)
    ax.set_ylim(-0.95, 2.0)
    ax.axis("off")
    save(fig, "p_obs_layout")
    # spread per group
    st = EX["obs_stats"]
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(6)
    vals = [s["max_abs"] for s in st]
    ax.barh(y, vals, color=BLUE, height=0.55)
    ax.set_xscale("log")
    ax.set_yticks(y, [s["name"] for s in st])
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v * 1.15, i, f"{v:,.1f}", va="center", fontsize=11)
    ax.set_xlim(0.5, 20000)
    ax.set_xlabel("largest absolute value seen in one walking episode (log scale)")
    save(fig, "p_obs_scale")
    # tanh
    u = np.linspace(-6, 6, 500)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhspan(0.95, 1.0, color=RED, alpha=0.15)
    ax.axhspan(-1.0, -0.95, color=RED, alpha=0.15)
    ax.plot(u, np.tanh(u), color=BLUE, lw=2.5)
    ax.plot(u, 1 - np.tanh(u) ** 2, color=ORANGE, lw=2, ls="--")
    ax.text(3.0, 0.82, "action a = tanh(z)", color=BLUE)
    ax.text(1.4, 0.3, "slope 1 − a²", color=ORANGE)
    ax.text(-5.8, -0.86, "saturated zone |a| > 0.95", color=RED, fontsize=11)
    ax.set_xlabel("z (raw value before squashing)")
    save(fig, "p_tanh")
    # exact vs SB3 correction
    a_u = np.linspace(0, 10, 500)
    exact = 2 * (np.log(2) - a_u - np.log1p(np.exp(-2 * a_u)))
    sb3 = np.log(1 - np.tanh(a_u) ** 2 + 1e-6)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(a_u, -exact, color=ORANGE, lw=2.5, label="exact form")
    ax.plot(a_u, -sb3, color=BLUE, lw=2.5, label="SB3 form, with +0.000001 (ours)")
    ax.set_xlabel("|z|")
    ax.set_ylabel("added to log-probability\nper action dimension")
    ax.legend()
    save(fig, "p_logp")
    # discounting
    k = np.arange(0, 500)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(k, 0.99 ** k, color=BLUE, lw=2.5)
    for kk in (69, 100, 300):
        ax.plot(kk, 0.99 ** kk, "o", color=INK)
        ax.text(kk + 9, 0.99 ** kk + 0.02, f"{kk} steps ({kk * 0.015:.1f} s): {0.99 ** kk:.2f}", fontsize=11)
    ax.set_xlabel("steps into the future k")
    ax.set_ylabel("weight γ^k  (γ = 0.99)")
    save(fig, "p_gamma")
    # reward along the reference episode
    tr = EX["trace"]
    t = np.arange(len(tr)) * 0.015
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, lab, c in (("reward_survive", "upright bonus", BLUE), ("reward_forward", "forward", AQUA),
                        ("reward_ctrl", "control cost", ORANGE), ("reward_contact", "contact cost", RED)):
        ax.plot(t, [r[key] for r in tr], color=c, lw=1.6, label=lab)
    ax.set_xlabel("time in the episode (s)")
    ax.set_ylabel("reward per step")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    save(fig, "p_reward")


# ------------------------------------------------------------------ experimental plots
def ours(run, key="survival_rate", file="evals.csv"):
    d = table(f"runs/{run}/{file}")
    return d["env_steps"] / 1e6, d[key]


def sb3(seed, key="survival_rate"):
    d = table(f"runs/sac_nominal_s{seed}_3m/evals.csv")
    return d["step"] / 1e6, d[key]


def finish(ax, ylab, pct=True, legend=True):
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel(ylab)
    if pct:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylim(-0.03, 1.08)
    if legend:
        ax.legend(loc="lower right", fontsize=11)


def experiments():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for s, c in ((0, BLUE), (1, AQUA)):
        x, y = sb3(s)
        axs[0].plot(x, y, color=c, lw=1.6, label=f"SB3 seed {s}")
        x, v = sb3(s, "x_speed_mean")
        axs[1].plot(x, v, color=c, lw=1.6, label=f"SB3 seed {s}")
    x, y = sb3(0)
    i = int(np.argmin(np.where(x > 2.0, y, 9)))
    note(axs[0], 1, (x[i], y[i]), (x[i] - 0.55, 0.25))
    axs[1].axhline(1.0, color=MUT, ls=":", lw=1.4)
    note(axs[1], 2, (1.0, 0.63), (0.45, 1.35))
    note(axs[1], 3, (1.65, 1.0), (2.2, 0.35))
    finish(axs[0], "survival over 10 episodes")
    finish(axs[1], "mean forward speed (m/s)", pct=False)
    fig.tight_layout()
    save(fig, "e_sb3")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for s, c in ((0, ORANGE), (1, "#f3a27c")):
        x, y = sb3(s)
        ax.plot(x, smooth(y), color=c, lw=2.2, label=f"SB3 seed {s}")
    for s, c in ((0, BLUE), (1, AQUA), (2, VIOLET)):
        x, y = ours(f"sac_jax_hum_base_s{s}")
        ax.plot(x, smooth(y), color=c, lw=1.8, label=f"ours seed {s} (256 envs)")
    ax.axvspan(1.5, 3.0, color=MUT, alpha=0.07)
    note(ax, 1, (0.45, 0.2), (0.2, 0.75))
    note(ax, 2, (2.55, 0.55), (2.95, 0.4))
    finish(ax, "survival, mean of last 5 checkpoints")
    save(fig, "e_e013")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for run, lab, c in (("sac_jax_hum_base_s0", "256 envs, burst of 256", BLUE),
                        ("sac_jax_hum_env32_s0", "32 envs, burst of 32 (E014)", AQUA),
                        ("sac_jax_hum_env32_burst256_s0", "32 envs, burst of 256 (E027)", VIOLET)):
        x, y = ours(run)
        ax.plot(x[x <= 1.55], smooth(y)[x <= 1.55], color=c, lw=2.2, label=lab)
    ax.axvspan(1.0, 1.5, color=MUT, alpha=0.07)
    ax.text(1.25, 1.03, "rule window", ha="center", fontsize=11, color=MUT)
    ax.set_xlim(0, 1.55)
    finish(ax, "survival, mean of last 5 checkpoints")
    save(fig, "e_envs")

    runs = (("sac_jax_hum_base_s0", "baseline", BLUE), ("sac_jax_hum_lsmax0_s0", "+ noise cap", AQUA),
            ("sac_jax_hum_lsmax0_mreg_s0", "+ cap + penalty", VIOLET))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    for run, lab, c in runs:
        x, y = ours(run)
        axs[0].plot(x, smooth(y), color=c, lw=2, label=lab)
        d = table(f"runs/{run}/progress.csv")
        axs[1].plot(d["env_steps"] / 1e6, smooth(d["action_sat_frac"], 9), color=c, lw=2, label=lab)
    note(axs[0], 1, (0.75, 0.82), (0.3, 0.95))
    finish(axs[0], "survival, mean of last 5 checkpoints")
    finish(axs[1], "share of training actions with |a| > 0.99", pct=False)
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    save(fig, "e_fixes")

    runs = (("sac_jax_hum_lsmax0_mreg_s0", "E025 (reference)", BLUE),
            ("sac_jax_hum_pilot_p1_obsnorm_s0", "P1: observation normalisation", ORANGE),
            ("sac_jax_hum_pilot_p2_explore_s0", "P2: entropy target 0", RED))
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for run, lab, c in runs:
        for ax, key in zip(axs, ("survival_rate", "speed_mean", "alpha")):
            x, y = ours(run, key)
            m = x <= 1.05
            ax.plot(x[m], smooth(y, 3)[m], color=c, lw=2, label=lab)
    finish(axs[0], "survival (mean of last 3)", legend=False)
    finish(axs[1], "speed (m/s)", pct=False, legend=False)
    finish(axs[2], "temperature α (log scale)", pct=False, legend=False)
    axs[2].set_yscale("log")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "e_pilots")

    d = table("runs/sac_jax_hum_lsmax0_mreg_s0/progress.csv")
    x = d["env_steps"] / 1e6
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for ax, key, lab in zip(axs, ("critic_loss", "alpha", "entropy"),
                            ("critic loss", "temperature α", "policy entropy")):
        ax.plot(x, d[key], color=BLUE, lw=1.6)
        finish(ax, lab, pct=False, legend=False)
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[2].axhline(-17, color=RED, ls=":", lw=1.6)
    axs[2].set_ylim(-22, 12)
    note(axs[2], 1, (2.0, -17), (2.2, -5))
    fig.tight_layout()
    save(fig, "e_training")

    d = table("runs/sac_jax_hum_lsmax0_mreg_s0/evals.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(d["env_steps"] / 1e6, d["q0_mean"], color=BLUE, lw=2, label="critic's prediction Q(s₀, a₀)")
    ax.plot(d["env_steps"] / 1e6, d["mc0_mean"], color=ORANGE, lw=2, label="discounted reward actually collected")
    finish(ax, "value of the start state", pct=False)
    save(fig, "e_critic")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for s, c in ((0, BLUE), (1, AQUA), (2, VIOLET)):
        for ax, key in zip(axs, ("survival_rate", "speed_mean")):
            x, y = ours(f"sac_jax_hum_lsmax0_mreg_s{s}", key, "evals_cpu.csv")
            ax.plot(x, smooth(y), color=c, lw=2, label=f"ours seed {s}")
    for s, c in ((0, ORANGE), (1, "#f3a27c")):
        for ax, key in zip(axs, ("survival_rate", "x_speed_mean")):
            x, y = sb3(s, key)
            ax.plot(x, smooth(y), color=c, lw=1.6, ls="--", label=f"SB3 seed {s}")
    finish(axs[0], "survival, mean of last 5 checkpoints")
    finish(axs[1], "speed (m/s), mean of last 5", pct=False, legend=False)
    fig.tight_layout()
    save(fig, "e_final")

    rows = list(csv.DictReader(open(REPO / "docs/phase1/raw_data/final_validation_e030.csv")))
    cpu = [r for r in rows if r["simulator"] == "cpu"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, r in enumerate(cpu):
        p, n, z = float(r["survival"]), 100, 1.96
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        col = BLUE if r["policy"].startswith("ours") else ORANGE
        ax.plot([c - h, c + h], [i, i], color=col, lw=3)
        ax.plot(p, i, "o", color=col, ms=10)
        ax.text(1.008, i, f"{p:.0%}", va="center", fontsize=11)
    ax.set_yticks(range(len(cpu)), [r["policy"].replace(" (cpu)", "").replace("_", " ") for r in cpu])
    ax.invert_yaxis()
    ax.set_xlim(0.84, 1.03)
    ax.set_xticks([0.85, 0.90, 0.95, 1.00])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("survival on 100 reserved seeds (dot) with 95% Wilson interval (bar)")
    save(fig, "e_validation")

    rows = list(csv.DictReader(open(REPO / "docs/phase1/raw_data/bandwidth_e028.csv")))
    fig, ax = plt.subplots(figsize=(8, 4))
    order = ["inf", "20.0", "10.0", "6.0", "4.0", "3.0", "2.0", "1.0"]
    for pol, c in zip(sorted({r["policy"] for r in rows}), (BLUE, AQUA, VIOLET, ORANGE, "#f3a27c", YELLOW)):
        d = {r["cutoff_hz"]: float(r["survival"]) for r in rows if r["policy"] == pol}
        ax.plot(range(len(order)), [d[k] for k in order], "-o", color=c, lw=1.8, label=pol.replace("_", " "))
    ax.set_xticks(range(len(order)), ["ideal"] + [f"{float(k):g} Hz" for k in order[1:]])
    ax.set_xlabel("actuator bandwidth (slower to the right)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("survival, 20 seeds")
    ax.legend(fontsize=10)
    save(fig, "e_bandwidth")


def robot():
    im = np.array(Image.open(FIG / "robot_front.png"))
    j = EX["joints_px"]
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.imshow(im)
    h, w = im.shape[:2]
    ax.axis("off")
    # camera faces the robot, so the robot's right side is on the left of the picture
    labels = [("abdomen (3 motors)", "abdomen_y", -1, 0.06), ("right hip (3)", "right_hip_y", -1, 0),
              ("right knee (1)", "right_knee", -1, 0), ("right shoulder (2)", "right_shoulder1", -1, 0),
              ("right elbow (1)", "right_elbow", -1, 0.0), ("left hip (3)", "left_hip_y", 1, 0),
              ("left knee (1)", "left_knee", 1, 0), ("left shoulder (2)", "left_shoulder1", 1, 0),
              ("left elbow (1)", "left_elbow", 1, 0.02)]
    for text, name, side, dy in labels:
        x, y = j[name][0] * w, j[name][1] * h
        tx = w * (-0.02 if side < 0 else 1.02)
        ax.annotate(text, xy=(x, y), xytext=(tx, y + dy * h), ha="right" if side < 0 else "left", va="center",
                    fontsize=12, arrowprops=dict(arrowstyle="-", color=INK, lw=1))
        ax.plot(x, y, "o", color=ORANGE, ms=8, mec="white")
    save(fig, "p_robot")




# ------------------------------------------------------------------ gait lesson
# Approximate textbook curves for HUMAN walking (illustrative only, not measured by us).
PCT = [0, 12, 30, 50, 62, 73, 87, 100]
HUMAN_HIP = [30, 25, 5, -10, 0, 20, 32, 30]      # degrees, + = thigh forward
HUMAN_KNEE = [5, 18, 5, 8, 38, 60, 25, 5]        # degrees of bend


def stick_leg(ax, x, hip_y, hip, knee, colour, lw):
    th = np.radians(hip)
    kx, ky = x + 0.45 * np.sin(th), hip_y - 0.45 * np.cos(th)
    sh = np.radians(hip - knee)
    fx, fy = kx + 0.45 * np.sin(sh), ky - 0.45 * np.cos(sh)
    ax.plot([x, kx, fx], [hip_y, ky, fy], color=colour, lw=lw, solid_capstyle="round")
    ax.plot([fx, fx + 0.14], [fy, fy], color=colour, lw=lw, solid_capstyle="round")


def gait_schematic():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    names = ["right heel\nlands", "weight\naccepted", "mid-stance", "left heel\nlands", "right toe\nleaves",
             "early swing", "late swing", "right heel\nlands again"]
    interp = lambda curve, p: float(np.interp(p % 100, PCT, curve))
    for i, p in enumerate(PCT):
        x = i * 1.25
        stick_leg(ax, x, 1.0, interp(HUMAN_HIP, p + 50), interp(HUMAN_KNEE, p + 50), ORANGE, 3)
        stick_leg(ax, x, 1.0, HUMAN_HIP[i], HUMAN_KNEE[i], BLUE, 4)
        ax.plot([x, x], [1.0, 1.55], color=INK, lw=4)
        ax.add_patch(plt.Circle((x, 1.68), 0.11, color=INK))
        ax.text(x, -0.02, f"{p}%", ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(x, -0.17, names[i], ha="center", va="top", fontsize=10)
    ax.plot([-0.5, 9.3], [0.07, 0.07], color=MUT, lw=1)
    for a, b, label, c in ((0, 62, "right STANCE: foot down, about 60%", BLUE),
                           (62, 100, "right SWING: about 40%", AQUA)):
        xa, xb = np.interp(a, PCT, np.arange(8) * 1.25), np.interp(b, PCT, np.arange(8) * 1.25)
        ax.add_patch(plt.Rectangle((xa, 1.95), xb - xa - 0.05, 0.22, color=c, alpha=0.85))
        ax.text((xa + xb) / 2, 2.06, label, ha="center", va="center", color="white", fontsize=10.5,
                fontweight="bold")
    ax.set_xlim(-1.35, 9.4)
    ax.set_ylim(-0.6, 2.25)
    ax.text(-1.3, 1.65, "blue = right\norange = left", fontsize=10, color=MUT, va="top")
    save(fig, "g_cycle")


def footfall_bars(ax, contact, t):
    for row, (k, c) in enumerate(((0, BLUE), (1, ORANGE))):
        on = contact[:, k].astype(bool)
        ax.fill_between(t, row - 0.35, row + 0.35, where=on, step="post", color=c, lw=0)
    ax.set_yticks([0, 1], ["right foot", "left foot"])
    ax.set_ylim(1.6, -0.6)
    ax.grid(False)


def gait_data():
    g = json.loads((HERE / "gait.json").read_text())
    c, knee, hip = np.array(g["contact"]), np.array(g["knee"]), np.array(g["hip"])
    a, b = 300, 500
    t = (np.arange(a, b) - a) * 0.015
    fig, axs = plt.subplots(2, 1, figsize=(11, 3.7), sharex=True)
    ht = np.arange(0, 3.0, 0.005)
    ph = (ht / 1.1) % 1.0
    footfall_bars(axs[0], np.stack([ph < 0.6, ((ph + 0.5) % 1.0) < 0.6], 1), ht)
    axs[0].set_title("textbook human walking (illustrative): long stance, always at least one foot down", fontsize=12)
    footfall_bars(axs[1], c[a:b], t)
    axs[1].set_title("our reference policy, seed 1000, measured: short rapid touches, gaps with no foot down",
                     fontsize=12)
    axs[1].set_xlabel("seconds")
    fig.tight_layout()
    save(fig, "g_footfall")

    fig, axs = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    for ax, d, lab in ((axs[0], knee, "knee angle (°)\nnegative = bent"), (axs[1], hip, "hip angle (°)\nabove 0 = thigh back")):
        ax.plot(t, d[a:b, 0], color=BLUE, lw=1.8, label="right")
        ax.plot(t, d[a:b, 1], color=ORANGE, lw=1.8, label="left")
        ax.set_ylabel(lab, fontsize=11)
    axs[0].legend(ncol=2, fontsize=10, loc="lower right")
    axs[1].set_xlabel("seconds")
    fig.tight_layout()
    save(fig, "g_angles")

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    s = slice(200, len(c))
    for ax, vals, title, fmt in (
            (axs[0], c[s].mean(0) * 100, "time on the ground (%)", "{:.0f}"),
            (axs[1], np.percentile(knee[s], 95, axis=0) - np.percentile(knee[s], 5, axis=0),
             "knee movement range (°)", "{:.0f}"),
            (axs[2], hip[s].mean(0), "average hip angle (°)", "{:.0f}")):
        ax.bar(["right", "left"], vals, color=[BLUE, ORANGE], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(min(0, vals.min()) * 1.2, max(vals) * 1.25 + 1)
    fig.tight_layout()
    save(fig, "g_symmetry")

    # robot frames with the measured foot contacts written under each
    fig, axs = plt.subplots(1, 8, figsize=(11, 2.9))
    for i, ax in enumerate(axs):
        im = np.array(Image.open(FIG / f"gait_{i}.png"))
        ax.imshow(im[60:660, 40:380])
        ax.axis("off")
        r, l = c[g["frames"][i]]
        state = {(1, 1): "both down", (1, 0): "right down", (0, 1): "left down", (0, 0): "both up"}[(r, l)]
        ax.set_title(f"{(g['frames'][i] - g['frames'][0]) * 0.015:.2f} s\n{state}", fontsize=10)
    fig.subplots_adjust(wspace=0.03)
    save(fig, "g_frames")

    # what a joint angle means
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.axis("off")
    ax.set_aspect("equal")
    for x, hipd, kneed, title in ((0, 0, 0, "straight knee: 0°"), (1.3, 30, 60, "bent knee: 60° of bend")):
        stick_leg(ax, x, 1.0, hipd, kneed, BLUE, 7)
        th = np.radians(hipd)
        kx, ky = x + 0.45 * np.sin(th), 1.0 - 0.45 * np.cos(th)
        ax.plot(x, 1.0, "o", color=ORANGE, ms=12)
        ax.plot(kx, ky, "o", color=ORANGE, ms=12)
        ax.text(x, -0.05, title, ha="center", va="top", fontsize=12)
        ax.text(x - 0.12, 1.02, "hip", ha="right", fontsize=11)
        ax.text(kx + 0.09, ky + 0.02, "knee", fontsize=11)
        if kneed:
            ax.plot([kx, kx + 0.42 * np.sin(th)], [ky, ky - 0.42 * np.cos(th)], ls="--", color=MUT)
            ax.text(kx + 0.02, ky - 0.33, "bend", color=MUT, fontsize=11)
    ax.set_xlim(-0.5, 2.1)
    ax.set_ylim(-0.25, 1.2)
    save(fig, "g_joint")


def saturation_final():
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["256 envs\nbaseline", "+ noise\ncap", "+ cap +\npenalty", "32 envs\n+ cap", "SB3\nseed 0", "SB3\nseed 1"]
    vals = [47, 46, 20, 24, 13, 16]   # EXPERIMENT_LOG, E023 and E025 tables (seed 0 final checkpoints), E026
    ax.bar(names, vals, color=[BLUE, AQUA, VIOLET, YELLOW, ORANGE, ORANGE], width=0.65)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v}%", ha="center", fontsize=12)
    ax.set_ylabel("commands at the limit, final checkpoint (%)")
    ax.tick_params(axis="x", labelsize=10)
    save(fig, "e_saturation")


if __name__ == "__main__":
    diagrams()
    teaching()
    experiments()
    robot()
    gait_schematic()
    gait_data()
    saturation_final()
    print("figures written to", FIG)
