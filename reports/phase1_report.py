"""Phase 1 close-out report (PDF): frozen nominal baseline, 3 seeds, one-time validation on the 100 reserved
seeds (E030), comparison with SB3, everything tried, and the remaining limitations.

    .venv-report/Scripts/python.exe reports/phase1_report.py
"""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "figures"
PH1 = REPO / "docs" / "figures" / "phase1"
OUT = REPO / "reports" / "Telos_Phase1_report.pdf"
VAL = REPO / "results" / "stage2" / "validation"
TXT, TXT2, GRID, GRAY = "#191919", "#666666", "#e5e5e5", "#9c9c9c"
PURPLE, ORANGE = "#7a5ccf", "#f47230"
SEEDS = [0, 1, 2]
JRUN = "sac_jax_hum_lsmax0_mreg_s{}"
SRUN = "sac_nominal_s{}_3m"


def rows(p):
    return list(csv.DictReader(open(p)))


def cpu_curve(s):
    r = rows(REPO / "runs" / JRUN.format(s) / "evals_cpu.csv")
    r.sort(key=lambda a: int(a["env_steps"]))
    return (np.array([int(a["env_steps"]) for a in r]), np.array([float(a["survival_rate"]) for a in r]),
            np.array([float(a["speed_mean"]) for a in r]), np.array([float(a["sat_frac"]) for a in r]))


def sb3_curve(s):
    r = rows(REPO / "runs" / SRUN.format(s) / "evals.csv")
    return (np.array([int(a["step"]) for a in r]), np.array([float(a["survival_rate"]) for a in r]),
            np.array([float(a["x_speed_mean"]) for a in r]))


def late(x, y, lo=1.5e6):
    return float(np.mean(y[x >= lo]))


def passes_last10(surv, speed):
    return int(sum((s >= 1.0) and (v >= 1.0) for s, v in zip(surv[-10:], speed[-10:])))


def smooth(y, k=5):
    return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_curves():
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    for i, s in enumerate(SEEDS):
        x, y, _, _ = cpu_curve(s)
        ax.plot(x / 1e6, 100 * smooth(y), color=PURPLE, lw=1.6, alpha=[1, 0.7, 0.45][i],
                label=f"ours s{s}")
    for i, s in enumerate((0, 1)):
        x, y, _ = sb3_curve(s)
        ax.plot(x / 1e6, 100 * smooth(y), color=ORANGE, lw=1.6, alpha=[1, 0.6][i], label=f"SB3 s{s}")
    ax.axvspan(1.5, 3.0, color=GRID, alpha=0.5, lw=0)
    ax.set_xlim(0, 3.15); ax.set_ylim(0, 102)
    ax.set_xlabel("env steps (millions)", color=TXT2, fontsize=8)
    ax.set_ylabel("survival, dev seeds 1000-1009 (%)\nCPU MuJoCo, 5-eval rolling mean", color=TXT2, fontsize=8)
    style(ax); ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    ax.set_title("Survival during training: frozen baseline (3 seeds) vs SB3 (2 seeds)", loc="left", fontsize=10, color=TXT)
    fig.tight_layout(); p = FIG / "phase1_survival_seeds.png"; fig.savefig(p); plt.close(fig)
    return p


def fig_bandwidth():
    d = json.load(open(REPO / "results/stage2/bandwidth/e028_bandwidth.json"))
    fcs = [f for f in d["fcs"]]
    names = [("jax_capreg_s0", PURPLE, "ours, frozen config s0"), ("jax_cap32_s0", "#00b894", "ours, 32 envs + cap s0"),
             ("jax_base_s0", "#257de0", "ours, original s0"), ("sb3_s0", ORANGE, "SB3 s0"), ("sb3_s1", "#c4511b", "SB3 s1")]
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    xs = np.arange(len(fcs))
    for n, c, lab in names:
        ax.plot(xs, [100 * d["summary"][n][str(f)]["survival"] for f in fcs], color=c, lw=1.8, marker="o", ms=4, label=lab)
    ax.set_xticks(xs, ["none" if not np.isfinite(f) else f"{f:g}" for f in fcs])
    ax.set_xlabel("actuator bandwidth: first-order low-pass cutoff (Hz)", color=TXT2, fontsize=8)
    ax.set_ylabel("survival (%), 20 dev seeds", color=TXT2, fontsize=8); ax.set_ylim(-3, 103)
    style(ax); ax.legend(frameon=False, fontsize=7, ncol=1, loc="upper right")
    ax.text(2.25, 50, "32 envs + cap s0 overlaps SB3 s1", fontsize=6.5, color=TXT2)
    ax.set_title("Preliminary (E028): nominal policies under limited actuator bandwidth, zero-shot", loc="left",
                 fontsize=10, color=TXT)
    fig.tight_layout(); p = FIG / "phase1_bandwidth.png"; fig.savefig(p); plt.close(fig)
    return p


def val(kind, name):
    p = VAL / f"{kind}_{name}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    s = d["summary"]
    ep = d["episodes"]
    sp = [e.get("mean_x_speed_mps", e.get("x_speed_mps")) for e in ep]
    sp = [v for v in sp if v is not None]
    surv_eps = [e for e in ep if not e.get("terminated", False)]
    return {"surv": s["survival_rate"], "speed": s["mean_x_speed_mps"]["mean"], "n": s["n_episodes"],
            "ret": s["return"]["mean"]}


def build():
    figs = [fig_curves(), fig_bandwidth()]
    for f in figs:
        shutil.copy(f, PH1 / f.name)

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceAfter=6, textColor=colors.HexColor(TXT))
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor(TXT))
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.2, leading=12.5)
    S = ParagraphStyle("S", parent=B, fontSize=7.8, leading=10, textColor=colors.HexColor(TXT2))
    TH = ParagraphStyle("th", parent=S, textColor=colors.HexColor(TXT), fontName="Helvetica-Bold")

    def table(data, widths, shade=()):
        t = Table([[Paragraph(c, TH) for c in data[0]]] + [[Paragraph(str(c), S) for c in r] for r in data[1:]],
                  colWidths=[w * inch for w in widths])
        st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(GRAY)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID))]
        for r in shade:
            st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f1edfb")))
        t.setStyle(TableStyle(st))
        return t

    def img(p, w=7.0):
        W, H = Image.open(p).size
        return RLImage(str(p), width=w * inch, height=w * inch * H / W)

    # dev-seed training metrics
    dev = []
    for s in SEEDS:
        x, y, v, sat = cpu_curve(s)
        dev.append((f"ours s{s}", late(x, y), late(x, v), f"{passes_last10(y, v)}/10", y[-1], v[-1], sat[-1]))
    for s in (0, 1):
        x, y, v = sb3_curve(s)
        dev.append((f"SB3 s{s}", late(x, y), late(x, v), f"{passes_last10(y, v)}/10", y[-1], v[-1], None))
    j_late = np.mean([d[1] for d in dev[:3]]); s_late = np.mean([d[1] for d in dev[3:]])

    # validation
    vrows, jv = [], {"cpu": [], "mjx": []}
    for s in SEEDS:
        c, m = val("cpu", f"jax_capreg_s{s}"), val("mjx", f"jax_capreg_s{s}")
        vrows.append([f"ours s{s}"] + [f"{d['surv']:.0%}" if d else "–" for d in (c, m)]
                     + [f"{d['speed']:.2f}" if d else "–" for d in (c, m)])
        if c: jv["cpu"].append(c["surv"])
        if m: jv["mjx"].append(m["surv"])
    sv = {"cpu": [], "mjx": []}
    for s in (0, 1):
        c, m = val("cpu", f"sb3_s{s}"), val("mjx", f"sb3_s{s}")
        vrows.append([f"SB3 s{s}"] + [f"{d['surv']:.0%}" if d else "–" for d in (c, m)]
                     + [f"{d['speed']:.2f}" if d else "–" for d in (c, m)])
        if c: sv["cpu"].append(c["surv"])
        if m: sv["mjx"].append(m["surv"])
    mean = lambda a: f"{100 * np.mean(a):.0f}%" if a else "–"  # noqa: E731

    st = [Paragraph("Project Telos: Phase 1 close-out, nominal SAC baseline", H1),
          Paragraph("Dec 22, 2026. Frozen configuration, 3 training seeds, one-time validation on the 100 reserved "
                    "seeds, against SB3 SAC as the reference.", S), Spacer(1, 6),
          Paragraph("Result", H2),
          Paragraph(f"• <b>Frozen baseline:</b> our JAX SAC on MJX with 256 parallel humanoids and SB3-default "
                    f"hyperparameters, plus two fixes: a cap on the pre-tanh exploration std (σ ≤ 1, from FastSAC) "
                    f"and the original-SAC pre-tanh penalty (λ = 1e-3). 3M steps, about 1 GPU-hour per seed.", B),
          Paragraph(f"• <b>Reserved-seed validation (100 seeds, final checkpoints, run once):</b> ours {mean(jv['cpu'])} "
                    f"survival on CPU MuJoCo and {mean(jv['mjx'])} on MJX; SB3 {mean(sv['cpu'])} and {mean(sv['mjx'])}.", B),
          Paragraph(f"• <b>Late training (1.5–3M, dev seeds, CPU):</b> ours {100 * j_late:.0f}% average survival "
                    f"across 3 seeds; SB3 {100 * s_late:.0f}% across 2.", B),
          Spacer(1, 4), Paragraph("Final validation: 100 reserved seeds", H2),
          table([["Policy (final checkpoint)", "Survival, CPU", "Survival, MJX", "Speed CPU (m/s)", "Speed MJX (m/s)"]] + vrows,
                [1.7, 1.15, 1.15, 1.25, 1.25], shade=(1, 2, 3)),
          Paragraph("Deterministic policy. Seeds from docs/VALIDATION_SEEDS.md (rng 20261222), never used before this "
                    "run. Candidates and checkpoints fixed in advance (E030).", S),
          Spacer(1, 6), Paragraph("Training seeds on the dev set", H2),
          table([["Run", "Survival 1.5–3M", "Speed 1.5–3M", "Last-10 passes", "Final ckpt survival", "Final speed",
                  "Final saturation"]]
                + [[n, f"{a:.0%}", f"{b:.2f}", c, f"{d:.0%}", f"{e:.2f}", "–" if f is None else f"{f:.0%}"]
                   for n, a, b, c, d, e, f in dev],
                [0.8, 1.0, 0.95, 0.95, 1.1, 0.85, 1.0], shade=(1, 2, 3)),
          Paragraph("CPU Gymnasium Humanoid-v5, dev seeds 1000–1009, every 50k steps. A pass is 100% survival at ≥1 m/s. "
                    "Saturation is the share of actions beyond 95% of the torque limit.", S),
          Spacer(1, 4), img(figs[0], 6.6), PageBreak()]

    st += [Paragraph("What was tried (Stage 2, Dec 21–22)", H2),
           table([["Exp.", "Change", "Verdict (rule set beforehand)"],
                  ["E013", "Own JAX SAC, 256 envs, SB3 defaults", "walks on every seed; less reliable late than SB3"],
                  ["E014/E027", "32 envs; 32 envs with 256-update bursts", "env count, not update bursts, drives the drop"],
                  ["E017", "Our SAC fed like SB3 (1 CPU env)", "matches SB3: no implementation bug"],
                  ["E019/E022", "Pre-tanh std cap σ ≤ 1 (FastSAC)", "+9 to +14 pts survival on 3 seeds; kept"],
                  ["E023", "Cap + 32 envs", "89%, just short of the SB3 bar; 2.7 h per run"],
                  ["E025", "Cap + pre-tanh penalty 1e-3 (original SAC)", "helps: saturation 46% → 20%; kept"],
                  ["P2", "Entropy target 0 + α<sub>0</sub> 1e-3 (FastSAC)", "fails: 36% vs 82% early survival"],
                  ["P1", "Observation normalization (FastSAC, ETH)", "fails: 35%; faster but unstable"],
                  ["E021", "MJX vs CPU MuJoCo", "agree within 0.03 m/s"]],
                 [0.75, 2.9, 3.4]),
           Paragraph("Already correct and checked against the literature: timeout bootstrapping from the true "
                     "pre-reset observation; action bounds equal the real torque limits.", S),
           Paragraph("Limitations of the baseline (documented, not fixed)", H2),
           Paragraph("1. <b>Less steady during training than SB3.</b> At the final checkpoints the two are level on the "
                     "reserved seeds, but between checkpoints our policies get worse and recover more often: late-training "
                     "survival on the dev seeds averages about 85% vs 95% for SB3, and only 2–6 of the last 10 checkpoints "
                     "pass vs 8–9. A run stopped at an arbitrary point is less likely to give a good policy. Seed 1 also "
                     "walks slowly (0.8 m/s). The literature (FastSAC, ETH 2026, Raffin) attributes this to vanilla SAC "
                     "with many parallel envs. The remaining published fixes (LayerNorm critics, mean-of-Q targets, C51, "
                     "large batches, n-step) were not tried, to avoid open-ended tuning.", B),
           Paragraph("2. <b>Gait quality.</b> Every policy, SB3 included, walks stiff-legged with high-frequency command "
                     "jitter: 70–92% of command energy above 5 Hz, knees bent 2–8°. This comes from the Humanoid-v5 "
                     "reward and SAC, not our code.", B),
           Paragraph("3. <b>Actuator bandwidth brittleness.</b> All nominal policies fall once actuators are slower than "
                     "about 10 Hz (below). This is the starting point for Phase 2, not a baseline defect.", B),
           Paragraph("4. <b>Seeds.</b> 3 training seeds for ours, 2 for SB3 (13 h per CPU run).", B),
           Spacer(1, 2), img(figs[1], 5.4),
           Paragraph("Phase 1 acceptance bar", H2),
           Paragraph("<b>Bar:</b> 100% survival and at least 1 m/s on the 10 dev seeds at the final checkpoint; walking "
                     "visible; reproducible across seeds; comparable on both simulators.", B),
           Paragraph("<b>Status:</b> seed 0 meets the dev-seed bar. Seed 1 survives but walks at 0.8 m/s; seed 2 walks "
                     "at 1.2 m/s but survives 70% on the dev seeds (96–97% on the reserved seeds). All 3 seeds walk; "
                     "CPU and MJX agree within 1 point and 0.01 m/s. Over 100 reserved seeds the 3 seeds average 99% "
                     "survival on both simulators, level with SB3 (97–98%). Recommendation: accept this as the Phase 1 "
                     "nominal baseline with limitations 1–4, and use seed 0 as the reference policy.", B),
           Paragraph("Compute and records: docs/COMPUTE_LOG.md, docs/EXPERIMENT_LOG.md, configs in runs/*/config.json, "
                     "raw evaluations in results/stage2/. Checkpoints are on the local disk.", S)]

    SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                      topMargin=0.55 * inch, bottomMargin=0.55 * inch, title="Telos Phase 1 close-out").build(st)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
