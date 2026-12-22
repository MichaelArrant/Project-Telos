"""D008 report (PDF): the three scheduled runs (E022, E023, E025), the parallelism test (E027) and the five
D008 investigations. Everything is read from runs/*/evals.csv, results/stage2/d007_summary.json and existing
figures in reports/figures.

    .venv-report/Scripts/python.exe reports/d008_report.py
"""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "figures"
PH1 = REPO / "docs" / "figures" / "phase1"
OUT = REPO / "reports" / "Telos_D008_report.pdf"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, GREEN, TEAL, PURPLE, ORANGE, GRAY = "#257de0", "#008a17", "#00b894", "#7a5ccf", "#f47230", "#9c9c9c"


def evals(run):
    return list(csv.DictReader(open(REPO / "runs" / run / "evals.csv")))


def window(run, lo, hi, key="survival_rate"):
    v = [float(r[key]) for r in evals(run) if lo <= float(r["env_steps"]) <= hi]
    return float(np.mean(v))


def smooth(y, k=5):
    y = np.asarray(y, float)
    out = np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_curves():
    runs = [("sac_jax_hum_base_s0", BLUE, "256 envs (baseline)"),
            ("sac_jax_hum_lsmax0_s0", GREEN, "256 + std cap (E019)"),
            ("sac_jax_hum_lsmax0_mreg_s0", PURPLE, "256 + cap + penalty (E025)"),
            ("sac_jax_hum_env32_lsmax0_s0", TEAL, "32 envs + cap (E023)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200)
    for run, c, lab in runs:
        r = evals(run)
        x = [float(a["env_steps"]) / 1e6 for a in r]
        ax.plot(x, 100 * smooth([float(a["survival_rate"]) for a in r]), color=c, lw=1.8, label=lab)
    for run, c in (("sac_nominal_s0_3m", ORANGE), ("sac_nominal_s1_3m", ORANGE)):
        pass  # SB3 curves come from a different logger; shown as a band below
    ax.axhspan(94, 96, color=ORANGE, alpha=0.18, lw=0)
    ax.text(0.05, 95, "SB3 late survival, 94–96%", color=TXT2, fontsize=7.5, va="center")
    ax.axvspan(1.5, 3.0, color=GRID, alpha=0.5, lw=0)
    ax.text(2.25, 3, "decision window 1.5–3M", color=TXT2, fontsize=7.5, ha="center")
    ax.set_ylim(0, 102); ax.set_xlim(0, 3.05)
    ax.set_xlabel("env steps (millions)", color=TXT2, fontsize=8)
    ax.set_ylabel("survival, 10 dev seeds (%)\n5-eval rolling mean", color=TXT2, fontsize=8)
    style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    ax.set_title("Seed 0: survival during training", loc="left", fontsize=10, color=TXT)
    fig.tight_layout(); p = FIG / "d008_survival_curves.png"; fig.savefig(p); plt.close(fig)
    return p


def fig_parallel():
    vals = [("256 envs\nupdates in bursts of 256", window("sac_jax_hum_base_s0", 1.0e6, 1.55e6), BLUE),
            ("32 envs\nbursts of 256 (E027)", window("sac_jax_hum_env32_burst256_s0", 1.0e6, 1.55e6), PURPLE),
            ("32 envs\nbursts of 32 (E014)", window("sac_jax_hum_env32_s0", 1.0e6, 1.55e6), TEAL)]
    fig, ax = plt.subplots(figsize=(6.0, 2.7), dpi=200)
    xs = np.arange(len(vals))
    ax.bar(xs + 0.15, [100 * v for _, v, _ in vals], color=[c for *_, c in vals], width=0.5)
    for x, (_, v, _) in zip(xs, vals):
        ax.text(x + 0.15, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=9, color=TXT)
    ax.axhline(65, color=TXT2, lw=0.8, ls="--"); ax.text(-0.68, 66.5, "≥65%: env count matters", fontsize=7, color=TXT2, ha="left")
    ax.axhline(59, color=TXT2, lw=0.8, ls=":"); ax.text(-0.68, 55, "≤59%: burst size matters", fontsize=7, color=TXT2, ha="left")
    ax.set_xticks(xs + 0.15, [l for l, *_ in vals], fontsize=8); ax.set_ylim(0, 100); ax.set_xlim(-0.75, 2.5)
    ax.set_ylabel("survival 1.0–1.5M (%)", color=TXT2, fontsize=8)
    style(ax)
    ax.set_title("Parallelism test (seed 0), with the rule set beforehand", loc="left", fontsize=10, color=TXT)
    fig.tight_layout(); p = FIG / "d008_parallelism.png"; fig.savefig(p); plt.close(fig)
    return p


def build():
    figs = [fig_curves(), fig_parallel()]
    for f in figs:
        shutil.copy(f, PH1 / f.name)
    d = json.load(open(REPO / "results/stage2/d007_summary.json"))

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceAfter=6, textColor=colors.HexColor(TXT))
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor(TXT))
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.2, leading=12.5)
    S = ParagraphStyle("S", parent=B, fontSize=7.8, leading=10, textColor=colors.HexColor(TXT2))
    TH = ParagraphStyle("th", parent=S, textColor=colors.HexColor(TXT), fontName="Helvetica-Bold")

    def table(rows, widths, bold_row=None):
        data = [[Paragraph(c, TH) for c in rows[0]]] + [[Paragraph(c, S) for c in r] for r in rows[1:]]
        t = Table(data, colWidths=[w * inch for w in widths])
        st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(GRAY)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID))]
        if bold_row is not None:
            st.append(("BACKGROUND", (0, bold_row), (-1, bold_row), colors.HexColor("#f1edfb")))
        t.setStyle(TableStyle(st))
        return t

    def img(p, w=7.0):
        from PIL import Image
        W, H = Image.open(p).size
        return RLImage(str(p), width=w * inch, height=w * inch * H / W)

    sv = lambda r: f"{100 * window(r, 1.5e6, 3.1e6):.0f}%"
    sp = lambda r: f"{window(r, 1.5e6, 3.1e6, 'speed_mean'):.2f}"
    st = []
    st += [Paragraph("Project Telos: Phase 1 baseline, D008 results", H1),
           Paragraph("Dec 22, 2026, 3:30 PM CT. Four GPU runs plus Michael's five investigations. "
                     "Status: <b>on hold</b>, no new experiments until Michael has aligned with his other advisor.", S),
           Spacer(1, 8),
           Paragraph("Summary", H2),
           Paragraph("• <b>Best candidate:</b> 256 envs + std cap + pre-tanh penalty (E025). 89% late survival, "
                     "6/10 late checkpoints pass, 20% joint saturation, 1.7 GPU-h per run. One seed.", B),
           Paragraph("• <b>Still short of SB3:</b> SB3 has 94–96% late survival and 8–9/10 passes. "
                     "No JAX setup has yet passed the pre-set SB3 bar (≥94% survival and ≥1.19 m/s).", B),
           Paragraph("• <b>Parallelism:</b> the drop comes from the number of envs, not from updating in bursts of 256 "
                     "(E027 67% vs the 65% cutoff; narrow, one seed).", B),
           Paragraph("• <b>Saturation:</b> it is both a cause and a consequence of falls. It is high in every fall "
                     "(recovery). In mid-walk falls it rises about 1 s before the fall, and lowering it by "
                     "intervention (E025) cut falls.", B),
           Paragraph("• <b>Gait quality:</b> stiff knees and high-frequency jitter in every policy, including SB3. "
                     "None of the changes affected it.", B),
           Paragraph("• <b>Unsuccessful:</b> E022 (cap, seed 2) failed its rule. E023 missed the SB3 bar narrowly. "
                     "E027's first launch crashed (GPU out of memory in new code). It was fixed, memory-tested and "
                     "relaunched, and a logging bug that had hidden the crash was fixed too.", B),
           Spacer(1, 6),
           Paragraph("Runs (all rules written before the runs)", H2)]
    rows = [["Run", "Config", "Seed", "Survival 1.5–3M", "Speed (m/s)", "Late passes", "Final sat.", "GPU-h", "Verdict"],
            ["baseline", "256 envs", "0", sv("sac_jax_hum_base_s0"), sp("sac_jax_hum_base_s0"), "2/10", "47%", "1.6", "–"],
            ["E019", "256 + std cap", "0", sv("sac_jax_hum_lsmax0_s0"), sp("sac_jax_hum_lsmax0_s0"), "3/10", "46%", "1.6", "survival up"],
            ["E022", "256 + std cap", "2", sv("sac_jax_hum_lsmax0_s2"), sp("sac_jax_hum_lsmax0_s2"), "3/10 (base 4)", "20%", "1.58", "does not help"],
            ["E023", "32 envs + std cap", "0", sv("sac_jax_hum_env32_lsmax0_s0"), sp("sac_jax_hum_env32_lsmax0_s0"), "6/10", "24%", "2.70", "misses SB3 bar"],
            ["E025", "256 + cap + penalty 1e-3", "0", sv("sac_jax_hum_lsmax0_mreg_s0"), sp("sac_jax_hum_lsmax0_mreg_s0"), "6/10", "20%", "1.67", "<b>helps</b>"],
            ["SB3", "1 env, CPU", "0 / 1", "96 / 94%", "1.19 / 1.27", "8, 9/10", "13 / 16%", "13.4 CPU", "reference"]]
    st += [table(rows, [0.62, 1.45, 0.45, 0.72, 0.72, 0.85, 0.62, 0.62, 0.95], bold_row=5),
           Paragraph("Survival and speed: in-training MJX evals on dev seeds 1000–1009. Late passes: last 10 checkpoints, "
                     "CPU MuJoCo, 100% survival and ≥1 m/s. Final saturation: share of actions beyond 95% of the limit, final "
                     "checkpoint, CPU.", S),
           Spacer(1, 8), img(figs[0], 6.8), PageBreak()]

    st += [Paragraph("1. Parallelism", H2),
           Paragraph("Going from 1 to 256 envs changes several things at once: the burst of updates per collect step, "
                     "data per policy version, state diversity, and how the buffer fills. E027 kept 32 envs but "
                     "collected 8 vector steps with a fixed policy and then did 256 updates, the same burst as the "
                     "256-env runs. Survival stayed near the 32-env level, so the burst/update schedule is not the "
                     "main cause. What remains is tied to the env count itself. Per the rule, the next test would be "
                     "256 envs with a 32-env-like update schedule (not launched).", B),
           img(figs[1], 5.6), Spacer(1, 6),
           Paragraph("2. Actuator saturation around falls", H2),
           Paragraph("50 dev seeds per policy, with raw trajectories saved. Saturation is 63–95% during every fall, "
                     "in SB3 too, which is recovery behaviour. In mid-walk falls it climbs before the fall: 0.44 vs 0.38 "
                     "two seconds earlier, rising to ~0.75 at onset. Start-up falls show no lead. E025 lowered "
                     "saturation and falls together, which supports a causal role (one seed).", B),
           img(FIG / "e026_saturation_aligned.png", 6.6), PageBreak(),
           img(FIG / "e026_fall_examples.png", 7.0), Spacer(1, 4),
           Paragraph("Example falls: actuator commands, joint positions, joint velocities and foot contacts around "
                     "failure onset.", S),
           Paragraph("3. The penalty (regularization)", H2),
           Paragraph("Added to the SAC actor loss only: L<sub>π</sub> + λ·½·(mean(μ²) + mean((log σ)²)), with "
                     "λ = 10<super>−3</super>. μ and log σ are the pre-tanh Gaussian outputs, averaged over the batch "
                     "and the 17 action dimensions. This is the regularizer in the original SAC code (haarnoja/sac, "
                     "reg = 1e-3), which SB3 omits. Why it should help: it stops μ drifting far past the tanh knee "
                     "(|μ| reached 9–28), where actions stick at the limits and the gradient through tanh vanishes. "
                     "Measured: final |μ| fell from 2.02 to 1.28 and saturation from 46% to 20%. Full write-up: "
                     "docs/notes/2026-12-22_mean_reg_penalty.md.", B),
           Paragraph("4. Evaluation seeds", H2),
           Paragraph("100 new seeds were drawn and reserved untouched for final validation (docs/VALIDATION_SEEDS.md, "
                     "rng 20261222). The former held-out seeds 5000–5049 are now dev seeds, since they influenced "
                     "decisions.", B),
           PageBreak(),
           Paragraph("5. Gait quality", H2),
           Paragraph("The stiff, vibrating look is real and is quantified below: knees bend only 2–8°, 70–92% of "
                     "command energy is above 5 Hz, and contacts toggle 22–36 times per second. SB3 policies show "
                     "the same, so it comes from the Humanoid-v5 reward plus SAC, not from our code. The only "
                     "metric that separates us from SB3 is saturation. Smoothness methods (e.g. CAPS) are flagged "
                     "for the Phase 2 discussion, not applied.", B),
           img(FIG / "e026_gait_quality.png", 7.2), Spacer(1, 8),
           Paragraph("Options for the review", H2),
           Paragraph("1. Confirm the best candidate (256 + cap + penalty) on 2 more seeds (~3.4 GPU-h). If it holds, "
                     "freeze it and validate on the 100 reserved seeds.", B),
           Paragraph("2. Also try the other FastSAC changes (LayerNorm, critic averaging, etc.), still within Phase 1.", B),
           Paragraph("3. Accept SB3, or the current best JAX setup, as the baseline with its variance documented.", B),
           Paragraph("Compute today: E022 1.58 h, E023 2.70 h, E025 1.67 h, E027 1.24 h (+0.1 h failed launch); "
                     "CPU analyses ~10 min. All in docs/COMPUTE_LOG.md; details in docs/EXPERIMENT_LOG.md.", S)]

    SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                      topMargin=0.55 * inch, bottomMargin=0.55 * inch,
                      title="Telos Phase 1: D008 results").build(st)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
