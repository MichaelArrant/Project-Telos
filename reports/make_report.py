"""Build the Telos progress report PDF from the logged results.

Re-runnable: it reads whatever results exist (in-progress runs show partial curves
and are marked pending), so it can be regenerated after runs finish.

Usage (reporting venv, kept separate from the training venv):
    .venv-report/Scripts/python.exe reports/make_report.py
"""
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "figures"
OUT = REPO / "reports" / "Telos_progress_report.pdf"
FIG.mkdir(parents=True, exist_ok=True)

# reference palette (light), text inks
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647",
     "text": "#191919", "text2": "#666666", "grid": "#e5e5e5", "gray": "#9c9c9c"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": C["gray"], "axes.labelcolor": C["text"],
    "xtick.color": C["text2"], "ytick.color": C["text2"], "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 200,
})


def jload(p):
    p = REPO / p
    return json.loads(p.read_text()) if p.exists() else None


def evals_csv(run):
    p = REPO / "runs" / run / "evals.csv"
    if not p.exists():
        return []
    return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(p.open())]


def run_done(run):
    return (REPO / "runs" / run / "run_summary.json").exists() or (REPO / "runs" / run / "final_model.zip").exists()


# ---------------------------------------------------------------- figures
def fig_parallel():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax in axes:
        ax.set_xlim(0, 10), ax.set_ylim(0, 10), ax.axis("off")

    def box(ax, x, y, w, h, text, color, sub=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc=color + "22", ec=color, lw=1.6))
        ax.text(x + w / 2, y + h / 2 + (0.25 if sub else 0), text, ha="center", va="center",
                fontsize=9, fontweight="bold", color=C["text"])
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.4, sub, ha="center", va="center", fontsize=7.5, color=C["text2"])

    def arrow(ax, a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=C["gray"], lw=1.1))

    ax = axes[0]
    ax.set_title("A. One learner, many bodies  (tonight's MJX run)", loc="left", color=C["text"])
    box(ax, 3, 7.2, 4, 1.6, "1 PPO learner", C["blue"], "one policy network, one seed")
    xs = [0.2, 2.2, 4.2, 7.6]
    for i, x in enumerate(xs):
        label = "body 2048" if i == 3 else f"body {i + 1}"
        box(ax, x, 3.6, 1.9 if i < 3 else 2.2, 1.1, label, C["aqua"])
        arrow(ax, (x + 1.0, 4.75), (5, 7.15))
    ax.text(6.9, 4.15, "...", ha="center", va="center", fontsize=14, color=C["text2"])
    ax.text(0.2, 2.6, "All 2,048 simulated humanoids run the SAME policy and pool\ntheir experience into ONE learner.",
            fontsize=8, color=C["text"], va="top")
    ax.text(0.2, 1.2, "Result: 1 trained policy, fast (~54,000 steps/s).\nPurpose: SPEED.",
            fontsize=8.5, color=C["text"], va="top", fontweight="bold")

    ax = axes[1]
    ax.set_title("B. Many independent runs  (seeds / settings)", loc="left", color=C["text"])
    names = [("Run 1", "seed 0"), ("Run 2", "seed 1"), ("Run 3", "slow actuator")]
    for i, (n, s) in enumerate(names):
        x = 0.2 + i * 3.3
        box(ax, x, 7.2, 3.0, 1.6, n, C["violet"], s + ", own learner")
        box(ax, x + 0.3, 3.6, 2.4, 1.1, "its own bodies", C["aqua"])
        arrow(ax, (x + 1.5, 4.75), (x + 1.5, 7.15))
    ax.text(0.2, 2.6, "Each run has its own learner, seed or setting, and bodies.\nNothing is shared between runs.",
            fontsize=8, color=C["text"], va="top")
    ax.text(0.2, 1.2, "Result: several policies to COMPARE.\nPurpose: EVIDENCE (seeds, actuator settings).",
            fontsize=8.5, color=C["text"], va="top", fontweight="bold")
    fig.text(0.5, 0.01, "Telos needs both: B made of A's (each independent run uses many GPU bodies). "
             "Tonight's SAC runs were B with 1 body each.", ha="center", fontsize=8, color=C["text2"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p = FIG / "parallel_diagram.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10), ax.set_ylim(0, 3), ax.axis("off")
    steps = [("Phase 1\nNominal baseline", C["blue"], "in progress"),
             ("Phase 2\nActuator bandwidth model", C["gray"], "not started"),
             ("Phase 3\nRobust training", C["gray"], "not started"),
             ("Phase 4\nEvaluate trade-offs", C["gray"], "not started")]
    for i, (t, col, st) in enumerate(steps):
        x = 0.1 + i * 2.5
        ax.add_patch(FancyBboxPatch((x, 0.9), 2.1, 1.5, boxstyle="round,pad=0.02,rounding_size=0.2",
                                    fc=col + "22", ec=col, lw=1.6))
        ax.text(x + 1.05, 1.75, t, ha="center", va="center", fontsize=9, fontweight="bold", color=C["text"])
        ax.text(x + 1.05, 0.55, st, ha="center", va="center", fontsize=8, color=C["text2"])
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + 2.15, 1.65), (x + 2.45, 1.65), arrowstyle="-|>",
                                         mutation_scale=10, color=C["gray"]))
    fig.tight_layout()
    p = FIG / "phases.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_sac_curves():
    runs = [("sac_nominal_s0", "E003 seed 0, 1M", C["gray"]),
            ("sac_nominal_s0_3m", "E004 seed 0, 3M", C["blue"]),
            ("sac_nominal_s1_3m", "E005 seed 1, 3M", C["orange"])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for run, label, col in runs:
        rows = evals_csv(run)
        if not rows:
            continue
        x = [r["step"] / 1e6 for r in rows]
        lab = label + ("" if run_done(run) else " (running)")
        ls = "--" if run == "sac_nominal_s0" else "-"
        axes[0].plot(x, [r["return_mean"] for r in rows], ls, color=col, label=lab)
        axes[1].plot(x, [r["survival_rate"] * 100 for r in rows], ls, color=col, label=lab)
        axes[2].plot(x, [r["x_speed_mean"] for r in rows], ls, color=col, label=lab)
    axes[0].axhline(8122, color=C["green"], lw=1, ls=":")
    axes[0].text(0.02, 8122, "pretrained ref 8,122", color=C["text2"], fontsize=7, va="bottom")
    axes[2].axhline(1.0, color=C["red"], lw=1, ls=":")
    axes[2].text(0.02, 1.0, "proposed bar 1 m/s", color=C["text2"], fontsize=7, va="bottom")
    axes[2].axhline(2.86, color=C["green"], lw=1, ls=":")
    axes[2].text(0.02, 2.86, "pretrained ref 2.86 m/s", color=C["text2"], fontsize=7, va="bottom")
    axes[0].set_title("Eval return (10 fixed seeds)")
    axes[1].set_title("Survival rate (%)")
    axes[2].set_title("Mean forward speed (m/s)")
    for ax in axes:
        ax.set_xlabel("env steps (millions)")
    axes[1].set_ylim(-5, 105)
    axes[2].set_ylim(0, 3.2)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].text(0.98, 0.03, "seed-0 runs overlap exactly\n(bit-for-bit reproducible)", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=7, color=C["text2"])
    fig.tight_layout()
    p = FIG / "sac_curves.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_reward_components():
    e3 = jload("runs/sac_nominal_s0/evals/step_1000000.json")
    ref = jload("results/sanity/eval_pretrained_ref.json")
    keys = [("reward_survive", "stay upright (5/step)", C["blue"]),
            ("reward_forward", "forward progress", C["aqua"]),
            ("reward_ctrl", "control cost", C["orange"]),
            ("reward_contact", "contact cost", C["violet"])]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    names = ["SAC seed 0 @ 1M (E003)", "pretrained reference"]
    for i, d in enumerate([e3, ref]):
        if d is None:
            continue
        pos, neg = 0, 0
        for k, lab, col in keys:
            v = d["summary"][k]["mean"]
            if v >= 0:
                ax.barh(i, v, left=pos, color=col, height=0.55, edgecolor="white", lw=1.5,
                        label=lab if i == 0 else None)
                if v > 400:
                    ax.text(pos + v / 2, i, f"{v:,.0f}", ha="center", va="center", fontsize=8, color="white")
                pos += v
            else:
                ax.barh(i, v, left=neg, color=col, height=0.55, edgecolor="white", lw=1.5,
                        label=lab if i == 0 else None)
                neg += v
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("reward per episode (sum over 1,000 steps)")
    ax.set_title("Where the return comes from: the gap is all forward progress")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    p = FIG / "reward_components.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_throughput():
    items = [("SB3 SAC training\n(1 run, CPU sim)", 79, C["gray"]),
             ("SB3 SAC training\n(2 runs, combined)", 132, C["gray"]),
             ("CPU MuJoCo raw stepping\n(1 core, no learning)", 2900, C["orange"]),
             ("MJX physics, stock model\n(8,192 copies)", 18404, C["aqua"]),
             ("MJX + Brax PPO training\n(2,048 copies, steady state)", 55000, C["blue"])]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = range(len(items))
    ax.barh(list(y), [v for _, v, _ in items], color=[c for *_, c in items], height=0.55)
    ax.set_xscale("log")
    ax.set_yticks(list(y), [n for n, _, _ in items], fontsize=7.5)
    for i, (_, v, _) in enumerate(items):
        ax.text(v * 1.12, i, f"{v:,}", va="center", fontsize=8, color=C["text"])
    ax.set_xlim(30, 300000)
    ax.set_xlabel("humanoid env steps per second (log scale)")
    ax.set_title("Throughput on this PC (RTX 2080 SUPER, i7-9700K)")
    fig.tight_layout()
    p = FIG / "throughput.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_mjx_scaling():
    d = jload("results/mjx/bench_physics_iter4.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0))
    if d:
        b = [r["batch"] for r in d["results"]]
        axes[0].plot(b, [r["env_steps_per_s"] for r in d["results"]], "-o", color=C["aqua"], ms=5)
        for x, r in zip(b, d["results"]):
            axes[0].annotate(f"{r['env_steps_per_s']:,}", (x, r["env_steps_per_s"]), textcoords="offset points",
                             xytext=(0, 7), ha="center", fontsize=7, color=C["text"])
        axes[0].set_xscale("log", base=2)
        axes[0].set_xlabel("humanoid copies simulated at once")
        axes[0].set_ylabel("env steps / s")
        axes[0].set_title("MJX physics scaling (stock Humanoid-v5 model)")
        axes[0].set_ylim(0, 22000)
    # NaN failure: solver iterations (E006)
    labels = ["1 iteration\n256 copies", "1 iteration\n4,096 copies", "4 iterations\n256 copies",
              "4 iterations\n8,192 copies"]
    vals = [100 / 256 * 100, 1420 / 4096 * 100, 0, 0]
    axes[1].bar(range(4), vals, color=[C["red"], C["red"], C["green"], C["green"]], width=0.55)
    for i, v in enumerate(vals):
        axes[1].text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8, color=C["text"])
    axes[1].set_xticks(range(4), labels, fontsize=7.5)
    axes[1].set_ylabel("copies with NaN state (%)")
    axes[1].set_title("E006 failure: solver iterations vs blow-ups")
    axes[1].set_ylim(0, 50)
    fig.tight_layout()
    p = FIG / "mjx_scaling.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_time_to_quality():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    ppo = jload("runs/mjx_ppo_brax_50m_s0/progress.json")
    if ppo:
        t = [r["wall_s"] / 3600 for r in ppo]
        sp = [r.get("episode_x_velocity", 0) / max(r["eval_len"], 1) for r in ppo]
        axes[0].plot(t, sp, "-o", ms=3, color=C["blue"], label="MJX + PPO (Brax humanoid)")
        ppo_pos = [r for r in ppo if r["step"] > 0]  # log axis: drop step 0
        axes[1].plot([r["step"] / 1e6 for r in ppo_pos], [r["eval_len"] for r in ppo_pos], "-o", ms=3,
                     color=C["blue"], label="MJX + PPO (Brax humanoid)")
    for run, lab, col in [("sac_nominal_s0_3m", "SB3 SAC seed 0", C["orange"]),
                          ("sac_nominal_s1_3m", "SB3 SAC seed 1", C["violet"])]:
        rows = evals_csv(run)
        if rows:
            axes[0].plot([r["wall_time_s"] / 3600 for r in rows], [r["x_speed_mean"] for r in rows], "-",
                         color=col, label=lab + ("" if run_done(run) else " (running)"))
            axes[1].plot([r["step"] / 1e6 for r in rows], [r["length_mean"] for r in rows], "-", color=col,
                         label=lab)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("wall-clock hours (log scale)")
    axes[0].set_ylabel("mean forward speed (m/s)")
    axes[0].set_title("Speed vs wall-clock time")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("env steps (millions, log scale)")
    axes[1].set_ylabel("episode length (max 1000)")
    axes[1].set_title("Survival vs env steps")
    fig.text(0.5, 0.005, "Caveat: PPO used Brax's own humanoid model and random resets; SAC used Gymnasium "
             "Humanoid-v5 with 10 fixed seeds. Shapes are comparable, absolute values are not.",
             ha="center", fontsize=7, color=C["text2"])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    p = FIG / "time_to_quality.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_crosssim():
    cpu = jload("results/sanity/eval_pretrained_ref.json")
    mjx = jload("results/mjx/eval_mjx_pretrained_ref.json")
    v = jload("results/mjx/validate_env_rk4.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0))
    if cpu and mjx:
        seeds = [e["seed"] for e in cpu["episodes"]]
        import numpy as np
        x = np.arange(len(seeds))
        axes[0].bar(x - 0.18, [e["mean_x_speed_mps"] for e in cpu["episodes"]], 0.34, color=C["orange"],
                    label="CPU MuJoCo (Gymnasium)")
        axes[0].bar(x + 0.18, [e["mean_x_speed_mps"] for e in mjx["episodes"]], 0.34, color=C["blue"],
                    label="MJX (our GPU env)")
        axes[0].set_xticks(x, [str(s) for s in seeds], fontsize=7)
        axes[0].set_xlabel("eval seed (identical start states)")
        axes[0].set_ylabel("forward speed (m/s)")
        axes[0].set_ylim(0, 3.5)
        axes[0].set_title("Pretrained policy: CPU vs GPU, per seed")
        axes[0].legend(fontsize=7, loc="lower right")
    if v:
        rows = v["rows"]
        t = [r["t"] for r in rows]
        for key, lab, col in [("qpos_maxdiff", "joint positions", C["blue"]),
                              ("qvel_reldiff", "joint velocities", C["orange"]),
                              ("reward_forward_diff", "forward reward", C["aqua"])]:
            axes[1].plot(t, [max(r[key], 1e-9) for r in rows], "-o", ms=3, color=col, label=lab)
        axes[1].set_yscale("log")
        axes[1].set_ylim(1e-9, 1e-2)
        axes[1].set_xlabel("env step (same random actions)")
        axes[1].set_ylabel("max difference")
        axes[1].set_title("Step-by-step: MJX env vs Gymnasium")
        axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    p = FIG / "cross_sim.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_gait():
    gif = REPO / "results/videos/E008_brax_ppo_50m_seed1000.gif"
    if not gif.exists():
        return None
    im = Image.open(gif)
    frames = []
    for i in [200, 202, 204, 206, 208, 210]:
        im.seek(i)
        f = im.convert("RGB")
        w, h = f.size
        frames.append(f.crop((165, 80, 315, 245)))
    W = sum(f.size[0] for f in frames)
    strip = Image.new("RGB", (W, frames[0].size[1]), "white")
    x = 0
    for f in frames:
        strip.paste(f, (x, 0))
        x += f.size[0]
    p = FIG / "gait_strip.png"
    strip.save(p)
    return p


# ---------------------------------------------------------------- document
def build():
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceAfter=6, textColor=colors.HexColor(C["text"]))
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4,
                        textColor=colors.HexColor(C["text"]))
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.2, leading=12.5)
    S = ParagraphStyle("S", parent=B, fontSize=7.8, leading=10, textColor=colors.HexColor(C["text2"]))
    T = ParagraphStyle("T", parent=ss["Title"], fontSize=22, textColor=colors.HexColor(C["text"]))
    CEN = ParagraphStyle("C", parent=B, alignment=TA_CENTER, textColor=colors.HexColor(C["text2"]))

    def P(t, s=B):
        return Paragraph(t, s)

    def img(p, width=7.0):
        if p is None:
            return Spacer(1, 1)
        w, h = Image.open(p).size
        return RLImage(str(p), width=width * inch, height=width * inch * h / w)

    def table(rows, widths, header=True):
        t = Table([[P(str(c), S if i else ParagraphStyle("th", parent=S, textColor=colors.HexColor(C["text"]),
                                                       fontName="Helvetica-Bold"))
                    for c in r] for i, r in enumerate(rows)], colWidths=[w * inch for w in widths])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(C["gray"])),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(C["grid"])),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        return t

    # status of the SAC runs
    def last(run):
        r = evals_csv(run)
        return r[-1] if r else None
    s0, s1 = last("sac_nominal_s0_3m"), last("sac_nominal_s1_3m")
    d0, d1 = run_done("sac_nominal_s0_3m"), run_done("sac_nominal_s1_3m")

    def sac_line(name, r, done):
        if r is None:
            return f"{name}: no data yet."
        state = "finished" if done else f"<b>still running</b> (latest checkpoint {r['step'] / 1e6:.2f}M of 3M)"
        return (f"{name}: {state}; latest eval survival {r['survival_rate']:.0%}, return {r['return_mean']:,.0f}, "
                f"speed {r['x_speed_mean']:.2f} m/s.")

    def key_num(r):
        if r is None:
            return "-"
        return (f"at {r['step'] / 1e6:.2f}M: {r['survival_rate']:.0%} survival, {r['x_speed_mean']:.2f} m/s")

    figs = {"parallel": fig_parallel(), "phases": fig_pipeline(), "sac": fig_sac_curves(),
            "rew": fig_reward_components(), "thr": fig_throughput(), "scale": fig_mjx_scaling(),
            "ttq": fig_time_to_quality(), "xsim": fig_crosssim(), "gait": fig_gait()}

    st = []
    st += [Spacer(1, 1.2 * inch), P("Project Telos", T),
           P("Progress report: Phase 1 baseline work and the move to GPU simulation", CEN), Spacer(1, 10),
           P(f"Generated {time.strftime('%Y-%m-%d %H:%M')} (local) from the logged results in the repository. "
             "Sources: docs/EXPERIMENT_LOG.md (entries E001-E009, decision D001), docs/COMPUTE_LOG.md, "
             "runs/ and results/.", CEN), Spacer(1, 0.4 * inch)]
    st += [P("Summary", H2)]
    bullets = [
        "<b>Question.</b> How does finite actuator bandwidth affect RL humanoid locomotion, and does training "
        "under it improve robustness without losing nominal performance? We are in <b>Phase 1</b>: a reproducible "
        "nominal (ideal-actuator) baseline. No actuator limits have been added.",
        "<b>Evaluation protocol built and verified.</b> 10 fixed start seeds (1000-1009), deterministic, survival, "
        "distance, speed and reward components. Repeat runs are identical.",
        "<b>Stock SB3 SAC (CPU) learns slowly.</b> After 1M steps (3.5 h) it stays upright but shuffles at "
        "0.6 m/s. That matches published stock-SAC curves (~6,200 return at 2M steps). Two 3M-step runs "
        "(seeds 0 and 1) are in progress.",
        "<b>Decision D001: move training to MuJoCo MJX on the GPU.</b> PPO on MJX trained a humanoid to a fast, "
        "stable run (~4.6 m/s, no falls on 5 seeds) in <b>15 minutes</b>, at ~55,000 env steps/s, "
        "about 700x the SB3 SAC training rate.",
        "<b>A faithful GPU copy of Humanoid-v5 now exists</b> and is validated two ways: step-by-step against "
        "Gymnasium (differences ~1e-6) and by running the CPU-trained pretrained policy on it (2.88 vs 2.86 m/s, "
        "100% survival on both).",
        "<b>Pending:</b> SAC 3M results (expected around midday); the real Phase 1 baseline (PPO, 3 seeds, on "
        "our MJX Humanoid-v5); Michael's OK on the acceptance bar.",
    ]
    for b in bullets:
        st.append(P("&bull; " + b))
    st.append(PageBreak())

    st += [P("1. Where the project stands", H1), img(figs["phases"], 7.0),
           P("Phase gates from the outline: the actuator model (Phase 2) is only added once a competent nominal "
             "policy is trained and validated. Everything below is Phase 1 work.", S), Spacer(1, 8),
           P("Status of each line of work", H2),
           table([["Item", "Status", "Key number"],
                  ["Fixed-seed evaluation (CPU)", "done, verified deterministic", "pretrained ref: 100%, 2.86 m/s"],
                  ["SB3 SAC seed 0, 1M steps (E003)", "done, below bar", "90% survival, 0.63 m/s"],
                  ["SB3 SAC seed 0, 3M steps (E004)", "finished" if d0 else "running", key_num(s0)],
                  ["SB3 SAC seed 1, 3M steps (E005)", "finished" if d1 else "running", key_num(s1)],
                  ["MJX install + physics benchmark (E006)", "done", "18,404 steps/s at 8,192 copies"],
                  ["Brax PPO on MJX, 50M steps (E008)", "done", "15 min, ~4.6 m/s, Brax model"],
                  ["Our MJX Humanoid-v5 env + validation (E009)", "done", "matches Gymnasium to ~1e-6"],
                  ["Phase 1 baseline on MJX (PPO, 3 seeds)", "not started, needs OK", "-"]],
                 [2.4, 1.5, 3.1]),
           PageBreak()]

    st += [P("2. Two kinds of \"parallel\"", H1),
           P("\"Running things in parallel\" means two different things. In <b>A</b>, one learner controls "
             "thousands of simulated bodies at once; this makes a single training run fast. In <b>B</b>, several "
             "completely independent training runs (different seeds or actuator settings) produce several "
             "policies to compare; this is what the research needs for evidence. Telos will use B made of A's."),
           Spacer(1, 6), img(figs["parallel"], 7.2), Spacer(1, 10),
           table([["", "A: one learner, many bodies", "B: many independent runs"],
                  ["Policies produced", "1", "one per run"],
                  ["What is shared", "everything (one network)", "nothing"],
                  ["What it buys", "speed", "evidence: seed variance, actuator comparisons"],
                  ["Tonight's example", "MJX PPO run: 1 learner, 2,048 bodies", "SAC seed 0 + seed 1 (1 body each)"],
                  ["Limit on this PC", "GPU memory (8 GB): thousands of bodies", "GPU/CPU share; ~2-3 MJX runs at once (estimate)"]],
                 [1.5, 2.7, 2.8]),
           PageBreak()]

    st += [P("3. SB3 SAC baseline on CPU (E003-E005)", H1),
           P("Stock Stable-Baselines3 SAC (default hyperparameters, learning_starts 10k) on Gymnasium Humanoid-v5, "
             "evaluated every 50k steps on the 10 fixed seeds. The 1M-step run (dashed) is the original baseline; "
             "the 3M-step runs extend the budget after the failure analysis."),
           img(figs["sac"], 7.2),
           P(sac_line("Seed 0 (3M)", s0, d0) + " " + sac_line("Seed 1 (3M)", s1, d1), S),
           P("Same-seed reproducibility: seed 0's 3M run reproduces the 1M run's evaluations exactly "
             "(e.g. 5,239.27 at 600k in both), so SB3 SAC on this GPU is bit-for-bit repeatable.", S),
           Spacer(1, 6), img(figs["rew"], 6.2),
           P("Failure analysis (E003): the policy collects the full 'stay upright' bonus but almost none of the "
             "forward-progress reward. Pipeline bugs were ruled out (the same eval scores the pretrained policy "
             "correctly). The likely cause is an insufficient budget: forward reward was still rising, and "
             "published stock SAC needs ~2M steps to reach ~1.2 m/s.", S),
           PageBreak()]

    st += [P("4. GPU simulation (MJX): speed", H1), img(figs["thr"], 6.6),
           P("Throughput on this PC. The SB3 numbers are training rates; MJX physics is raw simulation; the PPO "
             "number is the full training loop (simulation plus learning) at steady state, after ~2-4 minutes of "
             "one-time compilation.", S), Spacer(1, 6), img(figs["scale"], 7.2),
           P("Left: more simultaneous copies give more throughput, with diminishing returns past ~4k. Right: the "
             "E006 failure. With MJX's solver at 1 iteration, 35-39% of copies blew up (NaN). Re-normalising the "
             "quaternion did not help; raising the solver to 4 iterations removed every NaN. Cause: the stock "
             "model has dense self-contacts and was tuned for a 50-iteration PGS solver.", S),
           PageBreak()]

    st += [P("5. GPU training: speed to a working gait (E007-E008)", H1), img(figs["ttq"], 7.2),
           P("PPO on MJX (Brax's humanoid) reached a stable run in about 15 minutes of wall-clock time. SB3 SAC "
             "takes hours to reach ~0.6 m/s. Read the left plot as an order-of-magnitude comparison only (see "
             "caveat under the figure).", S), Spacer(1, 6),
           img(figs["gait"], 7.2),
           P("Frames from the 15-minute policy (seed 1000, ~0.1 s apart): upright torso, crouched skipping run, "
             "one leg leading, arms raised. Measured independently: 4.56-4.66 m/s over 5 seeds, torso height "
             "1.12-1.41 m, no falls. Video: results/videos/E008_brax_ppo_50m_seed1000.gif.", S),
           PageBreak()]

    st += [P("6. Validating our MJX Humanoid-v5 (E009)", H1),
           P("Brax's built-in humanoid is unmaintained and differs from Gymnasium's, so we built our own MJX "
             "environment from Gymnasium's exact model file, with the same observation (348 values), reward, "
             "termination and reset. Unavoidable differences: Newton solver instead of PGS, quaternion "
             "re-normalised at reset."),
           img(figs["xsim"], 7.2),
           table([["Policy", "Simulator", "Survival", "Return", "Speed"],
                  ["zero actions", "CPU", "0%", "197.1 +/- 3.0", "0.00 m/s"],
                  ["zero actions", "MJX", "0%", "197.1 +/- 3.0", "0.00 m/s"],
                  ["pretrained SAC", "CPU", "100%", "8,121.6 +/- 44.4", "2.86 m/s"],
                  ["pretrained SAC", "MJX", "100%", "8,135.7 +/- 48.5", "2.88 m/s"]],
                 [1.6, 1.0, 1.0, 1.7, 1.2]),
           P("A policy trained on the CPU simulator works on our GPU environment with no measurable loss, so GPU "
             "and CPU results can be compared on one protocol. Open issue: MJX evaluation is dominated by "
             "~7-9 minutes of compilation (fix: persistent compile cache).", S),
           PageBreak()]

    st += [P("7. Failures and odd results", H1),
           table([["ID", "Symptom", "Cause / status", "Fix"],
                  ["E003", "SAC 1M stands but shuffles (0.63 m/s)", "Budget too short (likely); seed luck untested",
                   "3M runs E004/E005 (running)"],
                  ["Rebase", "Push rejected; commit hashes changed", "Michael edited README on GitHub", "Rebased, mapped hashes in log"],
                  ["E006", "35-39% NaN copies in MJX benchmark", "Solver under-iterated (1 iter)", "4 iterations: 0 NaN"],
                  ["E007a", "Tiny PPO run stalled before first eval", "Unexplained; superseded", "Watch for recurrence"],
                  ["E008", "PPO speed 4.4 m/s looked too high", "Real: fast skipping run on Brax model", "Verified by rollout + video"],
                  ["Render", "Runner appeared to leave the floor", "Planes drawn at finite size", "Enlarge plane visually"],
                  ["E009", "MJX eval takes ~8 min", "One-time JAX compile (RK4 x 5 x Newton)", "Compile cache (todo)"]],
                 [0.6, 2.0, 2.4, 2.0]),
           Spacer(1, 10), P("8. Compute used", H1),
           table([["Job", "Wall time"],
                  ["Device benchmark (est.)", "~7.5 min"],
                  ["Sanity evals + smoke tests (E001-E002, E004a)", "~1 min"],
                  ["SB3 SAC seed 0, 1M (E003)", "3.53 h"],
                  ["SB3 SAC seeds 0 + 1, 3M (E004, E005)", "running, ~12-14 h each (parallel)"],
                  ["MJX install / benchmarks (E006)", "~30 min install, ~10 min GPU"],
                  ["Brax PPO smoke + 50M run (E007, E008)", "~9 + 5.4 + 15.4 min"],
                  ["MJX env validation + evals (E009)", "~25 min"]],
                 [4.2, 2.8]),
           Spacer(1, 10), P("9. Next steps and decisions needed", H1)]
    for b in ["<b>Decision: acceptance bar</b> for a baseline: proposed 100% survival on the 10 eval seeds and mean "
              "speed of at least 1 m/s.",
              "<b>Decision: algorithm on MJX.</b> Recommended: PPO (what GPU-batched training is built for). "
              "SAC on MJX is possible but slower and less mature.",
              "Add action scaling and a compile cache to the MJX env, then train the <b>Phase 1 baseline: PPO, "
              "3 seeds, on our MJX Humanoid-v5</b>, evaluated with the fixed-seed protocol on both simulators.",
              "Log the SB3 SAC 3M results when they finish and compare CPU vs GPU training (cost, quality, "
              "cross-simulator transfer).",
              "Only after the baseline passes: Phase 2, the first-order actuator filter (validated against its "
              "analytical step response)."]:
        st.append(P("&bull; " + b))
    st += [Spacer(1, 10), P("Glossary", H2)]
    for g in ["<b>SAC / PPO</b>: two reinforcement-learning algorithms. SAC reuses stored experience; PPO learns from "
              "large fresh batches, which suits thousands of parallel simulations.",
              "<b>MJX</b>: MuJoCo running on the GPU via JAX, many copies at once. Runs in WSL (Linux) on this PC.",
              "<b>Seed</b>: the random starting point of a run. Different seeds test whether a result is luck.",
              "<b>Gait</b>: the movement pattern used to get around (walk, run, skip, shuffle).",
              "<b>Nominal</b>: ideal, instant actuators. <b>Actuator bandwidth</b>: how fast an actuator can follow "
              "a changing command (Phase 2).",
              "<b>Env step</b>: one 15 ms control step (5 physics steps of 3 ms)."]:
        st.append(P("&bull; " + g, S))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor(C["text2"]))
        canvas.drawString(0.75 * inch, 0.5 * inch, "Project Telos - progress report")
        canvas.drawRightString(7.75 * inch, 0.5 * inch, f"page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.8 * inch, title="Project Telos progress report",
                            author="Michael Arrant")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
