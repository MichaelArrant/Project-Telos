"""Stage 2 report (PDF): our JAX SAC on MJX Humanoid-v5 vs SB3 SAC. For Michael's review before Stage 3.

Everything is read from the repository: runs/*/run_summary.json, results/stage2/*.json, and the pictures
in docs/figures/phase1/ (copied there from reports/figures by reports/stage2_figures.py runs).

    .venv-report/Scripts/python.exe reports/stage2_figures.py
    .venv-report/Scripts/python.exe reports/make_stage2_report.py
"""
import csv
import json
import shutil
import time
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

REPO = Path(__file__).resolve().parents[1]
FIGS = REPO / "docs" / "figures" / "phase1"
OUT = REPO / "reports" / "Telos_stage2_report.pdf"
C = {"text": "#191919", "text2": "#666666", "grid": "#e5e5e5", "gray": "#9c9c9c"}
JAX = [f"sac_jax_hum_base_s{s}" for s in range(3)]
SB3 = ["sac_nominal_s0_3m", "sac_nominal_s1_3m"]


def jl(p):
    p = REPO / p
    return json.load(open(p)) if p.exists() else None


def heldout(run):
    s = jl(f"results/stage2/heldout/cpu_{run}.json")
    return None if s is None else s["summary"]


def late(run):
    s = jl(f"results/stage2/summary_cpu_{run}.json")
    if s is not None:
        return s["n_pass"], s["n"]
    rows = list(csv.DictReader(open(REPO / "runs" / run / "evals.csv")))[-10:]  # SB3: same dev seeds, CPU
    n = sum(float(r["survival_rate"]) >= 1.0 and float(r["x_speed_mean"]) >= 1.0 for r in rows)
    return n, len(rows)


def wall_h(run):
    s = jl(f"runs/{run}/run_summary.json")
    if s and "wall_time_s" in s:
        return s["wall_time_s"] / 3600
    rows = list(csv.DictReader(open(REPO / "runs" / run / "progress.csv")))
    return float(rows[-1]["time/time_elapsed"]) / 3600


def gait_strip():
    gif = REPO / "results/videos/E013_jax_sac_s0_2.96M_seed1000.gif"
    out = FIGS / "stage2_jax_gait_strip.png"
    if not gif.exists():
        return None
    im = Image.open(gif)
    frames = []
    for i in range(200, 212, 2):
        im.seek(i)
        frames.append(im.convert("RGB").crop((180, 15, 300, 300)))
    strip = Image.new("RGB", (sum(f.size[0] for f in frames), frames[0].size[1]), "white")
    x = 0
    for f in frames:
        strip.paste(f, (x, 0))
        x += f.size[0]
    strip.save(out)
    return out


def build():
    for f in ["stage2_curves_vs_steps", "stage2_late_checkpoints", "stage2_return_vs_wallclock", "stage2_envcount_ab"]:
        src = REPO / "reports" / "figures" / f"{f}.png"
        if src.exists():
            shutil.copy(src, FIGS / f"{f}.png")
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceAfter=6, textColor=colors.HexColor(C["text"]))
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4,
                        textColor=colors.HexColor(C["text"]))
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.2, leading=12.5)
    S = ParagraphStyle("S", parent=B, fontSize=7.8, leading=10, textColor=colors.HexColor(C["text2"]))
    T = ParagraphStyle("T", parent=ss["Title"], fontSize=22, textColor=colors.HexColor(C["text"]))
    CEN = ParagraphStyle("C", parent=B, alignment=TA_CENTER, textColor=colors.HexColor(C["text2"]))
    TH = ParagraphStyle("th", parent=S, textColor=colors.HexColor(C["text"]), fontName="Helvetica-Bold")

    def P(t, s=B):
        return Paragraph(t, s)

    def img(name, width=7.0):
        p = FIGS / name if isinstance(name, str) else name
        if p is None or not Path(p).exists():
            return P(f"[figure missing: {name}]", S)
        w, h = Image.open(p).size
        return RLImage(str(p), width=width * inch, height=width * inch * h / w)

    def table(rows, widths):
        t = Table([[P(str(c), TH if i == 0 else S) for c in r] for i, r in enumerate(rows)],
                  colWidths=[w * inch for w in widths])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(C["gray"])),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(C["grid"])),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        return t

    runs = [(f"JAX s{i}", r) for i, r in enumerate(JAX)] + [(f"SB3 s{i}", r) for i, r in enumerate(SB3)]
    res = []
    for lab, r in runs:
        h = heldout(r)
        n, m = late(r)
        res.append([lab, f"{wall_h(r):.1f} h", f"{n}/{m}",
                    "-" if h is None else f"{h['survival_rate']:.0%}",
                    "-" if h is None else f"{h['mean_x_speed_mps']['mean']:.2f}",
                    "-" if h is None else f"{h['return']['mean']:,.0f} &plusmn; {h['return']['std']:,.0f}"])

    e14 = REPO / "runs" / "sac_jax_hum_env32_s0" / "run_summary.json"
    e14_done = e14.exists()
    e14_txt = jl("results/stage2/e014_summary.json")

    st = [Spacer(1, 1.0 * inch), P("Project Telos", T),
          P("Stage 2 report: our JAX SAC on MJX Humanoid-v5, compared with SB3 SAC", CEN), Spacer(1, 8),
          P(f"Generated {time.strftime('%Y-%m-%d %H:%M')} (local) from logged results. Sources: "
            "docs/EXPERIMENT_LOG.md (E010-E021), docs/COMPUTE_LOG.md, runs/, results/stage2/.", CEN),
          Spacer(1, 0.3 * inch), P("Summary", H2)]
    for b in [
        "<b>What Stage 2 is.</b> A reproducible baseline of our own SAC implementation (plain JAX, validated "
        "against SB3 maths in Stage 1) on our MJX copy of Gymnasium Humanoid-v5, using SB3's default "
        "hyperparameters. No FastSAC changes: those are Stage 3 and wait for your review.",
        "<b>It learns to walk on every seed</b>, about <b>8x faster in wall-clock time</b> than SB3 (1.6-1.7 h vs "
        "13.4 h per 3M-step run), because 256 humanoids are simulated at once on the GPU.",
        "<b>It is less reliable late in training than SB3, and walks slower.</b> On 50 fresh start seeds, its late "
        "checkpoints average 78% survival vs about 95% for SB3, at 1.0-1.1 vs 1.3-1.5 m/s (E020: not evaluation noise).",
        "<b>Overnight setup checks (one change each, rules fixed in advance):</b> our SAC code fed like SB3 (1 CPU env) "
        "matches SB3, so there is no sign of a code bug (E017). Fewer parallel envs help (E014, 32 envs: halfway to "
        "SB3). Capping exploration noise (std at most 1, the FastSAC paper's fix) raised late survival by 11-14 "
        "points on both seeds tested (E019), but did not fix the slower gait.",
        "<b>Where that leaves the gap:</b> partly the parallel data regime, partly exploration noise at scale; "
        "the slower gait is still unexplained. Each fix closes part of it; none closes all of it.",
        "<b>Decision for you</b> (section 7): which setup changes to adopt for the baseline, and whether to test "
        "them together, before any Stage 3 (FastSAC) work.",
    ]:
        st.append(P("&bull; " + b))
    st.append(PageBreak())

    st += [P("1. What ran", H1), img("seed_runs_256_humanoids.png", 6.6),
           P("Three independent JAX SAC runs (seeds 0, 1, 2), run one after another on the GPU. In each run one "
             "policy learns from 256 simulated humanoids at once. The SB3 comparison runs (E004, E005) each "
             "trained one policy from one humanoid on the CPU.", S), Spacer(1, 6),
           img("parallel_two_kinds.png", 6.6),
           P("The two kinds of \"parallel\": A (one learner, many bodies) is what makes each run fast; B (many "
             "independent runs) is what gives evidence across seeds. Stage 2 is B made of A's.", S),
           PageBreak()]

    st += [P("2. Settings, validation and compute", H1),
           table([["Item", "Value"],
                  ["Algorithm", "SAC, twin critics, auto temperature (start 1.0, target entropy -17), tanh-Gaussian actor"],
                  ["Networks", "256-256 ReLU MLPs, PyTorch-default init (as SB3)"],
                  ["Optimiser", "Adam, lr 3e-4 for actor, critics and temperature"],
                  ["Batch / gamma / tau", "256 / 0.99 / 0.005"],
                  ["Replay / warm-up", "1M transitions on the GPU / 10k random steps"],
                  ["Parallel envs / UTD", "256 envs; 256 gradient updates per 256 transitions (UTD 1, as SB3)"],
                  ["Steps per run", "3M env steps, ~3M gradient updates"],
                  ["Evaluation", "deterministic, dev seeds 1000-1009; held-out 5000-5049 for final validation"]],
                 [1.7, 5.3]), Spacer(1, 8),
           P("Maths validation (Stage 1, E010)", H2),
           P("20 unit tests (tanh-Gaussian log-probability and its gradient, Bellman target, temperature update, "
             "Polyak averaging, replay wrap-around, truncation handling, determinism) and a one-update parity test "
             "against a real SB3 SAC from identical weights and noise: all pass. The parity test found one "
             "deliberate SB3 detail (an epsilon in the tanh correction) that we now mirror."),
           P("Compute (per 3M-step run)", H2),
           table([["", "JAX SAC (MJX, GPU)", "SB3 SAC (CPU sim, GPU nets)"],
                  ["Wall-clock", "1.6-1.7 h (44% of it in-training evals)", "13.4 h"],
                  ["Training throughput", "~950-1,030 env steps/s", "62 env steps/s"],
                  ["GPU use", "92-95%, 4.8 of 8 GB, ~140-150 W, <= 66 C", "low"],
                  ["Compile", "188 s first run, 38 s with the compile cache", "-"],
                  ["GPU-hours used in Stage 2", "~16 incl. failed launches and overnight checks (cap 25)", "-"]],
                 [1.6, 2.8, 2.6]),
           P("Getting the first run going took three failed launches, all GPU-memory problems with the 1M-step "
             "replay buffer being copied (E012). The fixes do not change results (Pendulum reproduces exactly).", S),
           PageBreak()]

    st += [P("3. Results", H1), img("stage2_curves_vs_steps.png", 7.2),
           P("Blue: our JAX SAC (3 seeds). Orange: SB3 SAC (2 seeds). Same hyperparameters. The curves overlap up to "
             "about 1M steps; after that the JAX runs walk more slowly and their survival swings more.", S),
           Spacer(1, 6),
           table([["Run", "Wall time", "Late ckpts passing (dev)", "Held-out survival", "Held-out speed (m/s)",
                   "Held-out return"]] + res, [0.8, 0.8, 1.3, 1.2, 1.3, 1.6]),
           P("Late checkpoints: the last 10 checkpoints (every ~50k steps), CPU simulator, dev seeds. Held-out: "
             "final checkpoint, 50 reserved seeds. Phase 1 bar: 100% survival and at least 1 m/s.", S),
           Spacer(1, 6), img("stage2_late_checkpoints.png", 5.6), PageBreak()]

    st += [P("4. Walking and wall-clock", H1), img(gait_strip(), 7.0),
           P("JAX seed 0 at 2.96M steps, start seed 1000, frames ~0.09 s apart: upright forward walk, "
             "1.15 m/s, survives all 1,000 steps. Video: results/videos/E013_jax_sac_s0_2.96M_seed1000.gif "
             "(SB3 for comparison: results/videos/E004_sb3_sac_s0_3M_seed1000.gif).", S), Spacer(1, 8),
           img("stage2_return_vs_wallclock.png", 6.0),
           P("Same data against wall-clock hours (log scale). The 3x speed-up target from the plan is exceeded "
             "(~8x), but as agreed, speed is not evidence of correctness.", S),
           P("Acceptance criteria (D003) for the JAX baseline", H2),
           table([["Criterion", "Status"],
                  ["100% survival on the 10 fixed seeds", "met by some checkpoints of every seed; not reliably by final ones"],
                  ["Mean forward speed >= 1 m/s", "met by final checkpoints of seeds 1 and 2 (1.13, 1.19 m/s held-out)"],
                  ["Forward locomotion in video", "yes"],
                  ["Reproducible across seeds", "all 3 seeds walk at ~1 m/s; stability varies (2-5 of 10)"],
                  ["Comparable across simulators", "met: held-out on both sims agrees (speed within 0.03 m/s; E021)"]],
                 [2.6, 4.4]),
           PageBreak()]

    st += [P("5. Investigating the difference from SB3", H1),
           table([["Hypothesis", "Test", "Result"],
                  ["Implementation bug in the maths", "unit tests + SB3 one-update parity (E010)", "ruled out for a single update"],
                  ["Simulator difference (MJX vs CPU)", "same checkpoints on both (E013)", "ruled out: they agree"],
                  ["Learning dynamics diverge early", "temperature, critic loss, Q at matched steps (E013 corr.)",
                   "track SB3 to ~1.5M; value estimate then lags (~555 vs ~590)"],
                  ["Deterministic play is brittle", "stochastic vs deterministic play (E016)", "ruled out"],
                  ["Seed luck", "3 JAX seeds vs 2 SB3 seeds", "partly: seed 1 is much better than seed 0, but all 3 sit below SB3"],
                  ["Parallel-env data regime", "32 vs 256 envs, 1.5M steps (E014)",
                   "partial: survival halfway to SB3 (one seed)" if e14_done else "running"]],
                 [1.9, 2.4, 2.7]), Spacer(1, 6),
           img("stage2_envcount_ab.png", 7.0),
           P("Thick green: 32 envs (E014). Verdict and numbers in section 6." if e14_txt else
             "E014 (32 envs, seed 0) result pending at the time this report was generated.", S),
           PageBreak()]

    ov = jl("results/stage2/overnight_summary.json") or {}
    ov_txt = [v["text"] for k, v in sorted(ov.items()) if isinstance(v, dict) and v.get("text")]
    st += [P("6. Overnight setup checks (D005)", H1),
           P("You asked to fix and verify the setup before any tuning or FastSAC work. Overnight, one change per "
             "run, each with a decision rule written before launch (docs/notes/2026-12-22_overnight_plan.md):"),
           table([["Run", "One change vs the 256-env baseline", "What it tells us"],
                  ["E014", "32 envs instead of 256 (seed 0, 1.5M)", "is the parallel data regime the cause?"],
                  ["E017", "our exact SAC code fed like SB3: 1 CPU env, 1M", "is the gap in our code or in the setup?"],
                  ["E019", "exploration cap: pre-tanh std <= 1 instead of e^2 (seeds 0-1, 3M)",
                   "the instability cause the FastSAC paper names"],
                  ["E020", "no training: late checkpoints re-evaluated on 50 new start seeds",
                   "is the gap just evaluation noise?"]],
                 [0.7, 3.2, 3.1]), Spacer(1, 6)]
    e20 = jl("results/stage2/eval50/e020_result.json")
    e20_txt = ([f"E020 (evaluation noise), last 10 checkpoints x 50 new start seeds: JAX runs average "
                f"{e20['jax_mean_surv']:.0%} survival, SB3 {e20['sb3_mean_surv']:.0%} (gap "
                f"{e20['gap_points']:.0f} points). Verdict: the gap is real, not noise. JAX seed 2 (93%) matches SB3 "
                "seed 0 (92%) on survival, but every JAX run walks slower (1.0-1.1 vs 1.3-1.5 m/s). With 50 "
                "episodes the strict pass counts fall for everyone (SB3: 4 and 5 of 10), so 10-episode pass counts "
                "overstate reliability."] if e20 else [])
    if (REPO / "reports" / "figures" / "stage2_setup_checks.png").exists():
        st += [img("stage2_setup_checks.png", 7.0),
               P("All setup checks against the 256-env baseline and SB3 (same hyperparameters everywhere).", S)]
    for t in ([e14_txt["text"]] if e14_txt else []) + ov_txt + e20_txt:
        st.append(P("&bull; " + t, S))
    if not ov_txt:
        st.append(P("E017 and E019 results pending when this report was generated.", S))
    st += [P("What others have found (literature check)", H2),
           P("The problem is known: plain SAC is widely reported as unstable or hard to scale with massively "
             "parallel simulation, and published fixes are specific design changes. FastSAC (arXiv:2512.01996) "
             "reports that a straightforward version was unstable and names the e^2 std bound with a large "
             "initial temperature as a cause of excessive exploration; its main stabilisers are normalisation "
             "layers and averaging the twin critics. Parallel Q-Learning (ICML 2023) found SAC worse than DDPG at "
             "scale and links it to how parallel envs change the replay buffer. Full notes with links: "
             "docs/notes/2026-12-21_literature_parallel_sac.md.", S),
           PageBreak(),
           P("7. Remaining setup differences from SB3, ranked", H1),
           table([["#", "Difference", "Status", "Cost to check"],
                  ["1", "Parallel data regime: 256 transitions per policy version, updates in bursts of 256",
                   "E014: partial (one seed), E017 agrees", "2 more 32-env seeds: ~2.8 GPU-h"],
                  ["2", "Exploration bound (std up to e^2) with start temperature 1.0 (SB3 defaults)",
                   "E019: helps survival (+11-14 pts, 2 seeds), not speed", "done (3.3 GPU-h)"],
                  ["3", "Our learner vs SB3's (any remaining code difference)",
                   "E017: matches SB3 to 1M in SB3's regime", "beyond 1M: 3M in 1-env regime, ~5.7 h"],
                  ["4", "Evaluation noise: 10 episodes per checkpoint", "E020: gap is real",
                   "done (CPU, 31 min)"],
                  ["5", "Physics: MJX solver settings vs CPU MuJoCo", "E021: held-out agrees; SB3 policies walk "
                   "as well on MJX", "low priority now"],
                  ["6", "Vectorised reset / truncation bookkeeping", "unit-tested (E010)", "code review, minutes"]],
                 [0.3, 2.9, 1.8, 2.0]), Spacer(1, 6),
           P("<b>Proposed next step (your call).</b> Adopt the std cap (it helped on both seeds and costs no "
             "wall-clock time). Then two runs, about 4.5 GPU-hours, which fits in the ~9 remaining: (a) the cap on "
             "seed 2 at 256 envs, to complete 3 seeds (~1.6 h); (b) the cap together with 32 envs, one seed, 3M "
             "steps (~2.8 h; 32 envs is ~3x slower per step). If (b) reaches SB3's late survival, it becomes the "
             "nominal baseline for the actuator work. The slower gait would then be the next thing to explain, "
             "and the simulator is now ruled out as its cause (E021)."),
           P("<b>Decision for you:</b> approve those two runs, pick a different setup change, or stop here and "
             "accept the baseline as is. FastSAC-specific changes (LayerNorm, critic averaging, C51, larger batch) "
             "stay parked until you decide. GPU-hours used: about 16 of the 25-hour cap.")]

    SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                      topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                      title="Telos Stage 2 report").build(st)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
