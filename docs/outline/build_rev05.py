"""Build outline Rev 0.5 from the untouched Rev 0.3 file.

    python docs/outline/build_rev05.py      # needs pymupdf and reportlab

Pages 1-8 are the original pages: only the revision label and page count change, plus a Phase 5 row and Gate 5 on the
roadmap page. Pages 9-12 are new. The Rev 0.3 PDF is read, never written.
"""
import io
from pathlib import Path

import pymupdf
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE.parent / "Project_Telos_Outline_Rev_0.3.pdf", HERE.parent / "Project_Telos_Outline_Rev_0.5.pdf"
TEAL, NAVY, GREY, BODY, LINE, TINT, BOX = "#007f85", "#172f45", "#526674", "#243644", "#dbe4e8", "#f1f6f7", "#e9f2f3"
for w in ("Regular", "Bold"):
    pdfmetrics.registerFont(TTFont(f"Lato-{w}", HERE / f"fonts/Lato-{w}.ttf"))
pdfmetrics.registerFontFamily("Lato-Regular", normal="Lato-Regular", bold="Lato-Bold", italic="Lato-Regular", boldItalic="Lato-Bold")
N, W, L, R = 12, 612, 48, 564


def st(size=10.8, lead=None, color=BODY, bold=False, **k):
    return ParagraphStyle("s", fontName="Lato-Bold" if bold else "Lato-Regular", fontSize=size, leading=lead or size * 1.34, textColor=HexColor(color), **k)


class Page:
    def __init__(self, c, no, title, sub):
        self.c = c
        c.setFillColor(HexColor(TEAL)); c.rect(0, 785, W, 7, stroke=0, fill=1)
        c.setFont("Lato-Bold", 10); c.drawString(L, 757, "Project Telos")
        c.setFillColor(HexColor(GREY)); c.drawRightString(R, 757, "PRELIMINARY OUTLINE  /  REV 0.5")
        c.setFillColor(HexColor(NAVY)); c.setFont("Lato-Bold", 28); c.drawString(L, 706.5, title)
        c.setFillColor(HexColor(GREY)); c.setFont("Lato-Regular", 11); c.drawString(L, 683, sub)
        c.setStrokeColor(HexColor(LINE)); c.setLineWidth(1); c.line(L, 52, R, 52)
        c.setFont("Lato-Regular", 9); c.drawString(L, 32, "Michael Arrant  •  December 2026")
        c.setFillColor(HexColor(TEAL)); c.setFont("Lato-Bold", 9); c.drawRightString(R, 32, f"{no:02d} / {N}")
        self.y = 654

    def put(self, f, x=L, width=R - L, after=6):
        _, h = f.wrap(width, 700)
        assert self.y - h > 54, ("page overflow", self.y, h)
        f.drawOn(self.c, x, self.y - h); self.y -= h + after

    def h(self, t):
        self.y -= 5; self.put(Paragraph(t, st(14, 17, NAVY, True)), after=5)

    def p(self, t, size=10.8, after=8):
        self.put(Paragraph(t, st(size)), after=after)

    def bullets(self, items, size=10.6, after=5):
        for t in items:
            y = self.y
            self.put(Paragraph(t, st(size)), L + 18, R - L - 18, after)
            self.c.setFillColor(HexColor(TEAL)); self.c.circle(L + 3.4, y - 7.6, 2.4, stroke=0, fill=1)

    def box(self, head, text):
        p = Paragraph(text, st(14, 19, NAVY, True)); _, h = p.wrap(R - L - 28, 400)
        self.c.setFillColor(HexColor(BOX)); self.c.roundRect(L, self.y - h - 44, R - L, h + 44, 7, stroke=0, fill=1)
        self.c.setFillColor(HexColor(TEAL)); self.c.setFont("Lato-Bold", 10); self.c.drawString(L + 14, self.y - 22, head)
        p.drawOn(self.c, L + 14, self.y - h - 32); self.y -= h + 58

    def table(self, rows, widths, size=9.6):
        d = [[Paragraph(x, st(size, bold=i == 0, color="#ffffff" if i == 0 else BODY)) for x in r] for i, r in enumerate(rows)]
        t = Table(d, colWidths=[(R - L) * w for w in widths])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HexColor(NAVY)), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor(TINT), white]),
                               ("LINEBELOW", (0, 1), (-1, -1), .6, HexColor(LINE)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        self.put(t, after=10)


def new_pages():
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=(612, 792))
    p = Page(c, 9, "Phase 5: Mixed actuators", "Final experimental phase. Different joints, different actuators, mechanical limits at the knees.")
    p.box("PHASE 5 RESEARCH QUESTION", "Do SAC policies trained under simplified actuator dynamics remain robust when joints have different "
          "bandwidths and the knees have force, speed and lever-arm limits drawn from published humanoid hardware?")
    p.h("Objectives")
    p.bullets(["<b>O5A — Heterogeneous bandwidth.</b> Slow hips, knees, abdomen and arms separately and together; find which matter.",
               "<b>O5B — Mechanical constraints.</b> Compare a rotary knee with a linear actuator on a crank linkage: force limit, "
               "force-speed limit and a lever arm that changes with the knee angle.",
               "<b>O5C — Generalization.</b> Test the existing policies once, on untouched start states, in combined systems."])
    p.h("Scope boundaries")
    p.p("Humanoid-v5, our SAC, the original reward and the CPU evaluation method stay unchanged. Mechanical limits apply to the knees only. "
        "The knee is a generic model <b>inspired by</b> published hardware, not a reproduction of Tesla Optimus or any other robot. Linear "
        "actuators are not assumed to be slower than rotary ones. No new algorithms, robots, ankles, friction, backlash or thermal models.")
    p.h("Methodology")
    p.bullets(["Reuse 15 frozen policies: five training seeds each of ideal motors, random 3–200 Hz, and 3–200 Hz with 25% ideal episodes.",
               "Freeze the protocol before writing code. Check the model with ten mathematical and implementation tests before any sweep.",
               "Run 5A and 5B on development start states; commit the chosen conditions; then open the reserved start states once for 5C."])
    c.showPage()

    p = Page(c, 10, "Phase 5: Ablation studies", "One factor at a time first, then combined systems.")
    p.table([["Study", "Conditions", "Size"],
             ["5A Bandwidth by joint group", "All 16 fast/slow combinations of hips, knees, abdomen and arms at 10 and 6 Hz; one group slow, one group fast "
              "and all slow at 20 and 4 Hz; single hip and abdomen axes at 20, 10, 6 and 4 Hz", "73 conditions, 54,750 episodes"],
             ["5B Knee limits", "Three knees x torque 100, 75, 50% x no-load speed unlimited, 30, 25, 20, 15, 10 rad/s; with bandwidth 20 and 10 Hz; "
              "reflected inertia; controller without linkage knowledge", "80 conditions, 60,000 episodes"],
             ["5C Final test", "Reference conditions, the most damaging mismatches from 5A, each knee at 25 rad/s, and three combined systems",
              "12 conditions, up to 19,000 episodes"]], [.22, .54, .24])
    p.h("The three knees")
    p.table([["Knee", "What changes", "What stays constant"],
             ["Rotary", "Constant 47 mm lever arm (reference)", "80 Nm limit, power, bandwidth, body, policy"],
             ["Linear, peak-matched", "Lever arm varies with the angle, 26 mm near straight to 47 mm at 52 degrees", "Same actuator force and speed as the rotary knee"],
             ["Linear, walking-matched", "Same linkage, finer gearing: more force, less speed", "Same actuator power; equals the rotary knee at 0.7 degrees"]], [.24, .42, .34])
    p.h("Measures")
    p.bullets(["<b>Primary:</b> combined walking success. The episode survives 15 s <b>and</b> averages at least 1.0 m/s.",
               "<b>Diagnostics:</b> survival, speed, saturation, tracking error, torque lost to the knee limits. A preset check repeats every verdict at 0.75 m/s.",
               "The training seed is the unit of evidence. Findings about each policy's worst joint group stay exploratory until the fresh start states confirm them."])
    c.showPage()

    p = Page(c, 11, "Phase 5: Acceptance & compute", "Pass marks fixed before the runs. Negative and inconclusive results are acceptable.")
    p.h("Hypotheses and acceptance criteria")
    p.table([["Hypothesis", "Supported if"],
             ["H5.1 The hips matter most for ideal-motor policies", "Largest share of the 10 Hz loss in all 4 seeds that can be judged"],
             ["H5.2 One slow group can be worse than all joints slow, for 3–200 Hz policies", "At least 20 points worse at 10 Hz in at least 4 of 5 seeds, on fresh start states"],
             ["H5.3 Knee geometry costs little when matched at the walking angle, much when matched at peak", "Peak-matched loses at least 20 points and walking-matched less than 10, in all 4 seeds"],
             ["H5.4 Bandwidth training carries over to combined systems", "3–200 Hz beats ideal-motor training in all 4 seed pairs and by at least 20 points on average, in at least 2 of 3 systems"]], [.44, .56])
    p.p("<b>Robust</b> means losing at most 10 points of walking success; <b>not robust</b> means losing at least 20; anything between is inconclusive.", 10.4)
    p.h("Conditional retraining")
    p.p("At most five runs, and only if the 3–200 Hz policies lose at least 20 points in at least 4 of 5 seeds in a combined, mixed or worst-group "
        "condition. Meeting that trigger allows a request; it never starts training. Retrained policies would be judged on a second reserved set.", 10.4)
    p.h("Compute estimate")
    p.table([["Work", "Estimate"], ["Model checks", "Minutes of CPU"], ["5A, 5B and 5C (about 134,000 episodes of 15 s)", "3 to 7 CPU-hours on a 4 to 8 core machine"],
             ["Engineering, analysis and writing", "Counted separately from compute"], ["Retraining, only if approved", "8 to 10 GPU-hours plus 0.5 CPU-hour"]], [.56, .44])
    p.h("Definition of done")
    p.p("Every hypothesis has a verdict, failed checks and unexpected results are documented, and all raw data, configurations, scripts and figures are in the repository.", 10.4)
    c.showPage()

    p = Page(c, 12, "Revision history", "The original objectives, hypotheses and phases on pages 2 to 8 are unchanged.")
    p.table([["Revision", "Date", "Changes"],
             ["0.2", "December 2026", "Earliest label found: research question, objectives O1–O4, hypotheses H1–H3, Phases 0–4, Gates 1–4."],
             ["0.3", "December 2026", "The file in the repository. Its name says 0.3 while its cover and page headers still say 0.2."],
             ["0.4", "–", "No file with this number was found in the repository."],
             ["0.5", "December 27, 2026", "Built from the 0.3 file. Added Phase 5 (pages 9 to 11), a Phase 5 row and Gate 5 on the roadmap, and this page. Labels and page "
              "numbers updated. The 0.3 file is kept."]], [.12, .22, .66])
    p.h("Why Phase 5 was introduced")
    p.p("Phases 1 to 3 gave every joint the same simplified actuator: a pure first-order lag. The results raised questions that this model cannot answer.")
    p.bullets(["<b>Joints are not alike.</b> Phase 2 found that slowing only the hips reproduced most failures. Real humanoids use different actuators at different joints.",
               "<b>Bandwidth is not the only limit.</b> Real actuators also run out of force and speed, and linear actuators act through a lever arm that changes with the joint angle.",
               "<b>Robustness was mostly tested on what was trained.</b> The randomized policies practised with equal bandwidth at every joint. Whether that carries over to mixed systems was unknown.",
               "<b>Inspiration.</b> Public material on Tesla Optimus describes a mix of rotary and linear actuators. It motivated the question; none of its circulated force or torque figures are used."])
    p.h("Relation to the original plan")
    p.p("Joint-specific sensitivity was already listed on page 3 as an optional extension once the core study was complete. An audit on December 26 found the Phase 4 "
        "core comparison done, with a fully held-out test and the publication deliverables still open; Phase 4 completes these. "
        "Phase 5 is the final experimental phase. Michael Arrant approved it on December 26, 2026, after an outside review of the proposal.")
    c.showPage(); c.save()
    return buf.getvalue()


def main():
    d = pymupdf.open(SRC)
    F = {"r": str(HERE / "fonts/Lato-Regular.ttf"), "b": str(HERE / "fonts/Lato-Bold.ttf")}
    fonts = {k: pymupdf.Font(fontfile=v) for k, v in F.items()}
    rgb = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))

    def write(page, x, base, text, size, color, f="r", right=False):
        if right:
            x -= fonts[f].text_length(text, size)
        page.insert_text((x, base), text, fontsize=size, fontname=f"Lato{f}", fontfile=F[f], color=rgb(color))

    for i in range(1, 8):
        p = d[i]
        for old in ("PRELIMINARY OUTLINE  /  REV 0.2", f"{i + 1:02d} / 08"):
            hit = p.search_for(old); assert len(hit) == 1, (i, old, hit)
            p.add_redact_annot(hit[0], fill=(1, 1, 1))
        if i == 6:                                       # roadmap: rows and gates are re-spaced to make room
            p.add_redact_annot((40, 158, 572, 350), fill=(1, 1, 1)); p.add_redact_annot((40, 386, 572, 491), fill=(1, 1, 1))
        p.apply_redactions(graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED if i == 6 else pymupdf.PDF_REDACT_LINE_ART_NONE)
        write(p, R, 35, "PRELIMINARY OUTLINE  /  REV 0.5", 10, GREY, "b", True)
        write(p, R, 760, f"{i + 1:02d} / {N}", 9, TEAL, "b", True)
    p = d[6]
    rows = [("0", "Literature and SAC mathematics", "30 h  ·  Week 1", 30), ("1", "Baseline development", "40 h  ·  Weeks 1–2", 40),
            ("2", "Physical modeling and diagnostics", "40 h  ·  Weeks 2–3", 40), ("3", "Robust training methodology", "45 h  ·  Weeks 3–5", 45),
            ("4", "Evaluation and publication", "45 h  ·  Weeks 5–6", 45), ("5", "Mixed actuators and mechanical limits", "added in Rev 0.5  ·  outside the 200 h  ·  no hours set", 0)]
    for k, (n, t, h, hours) in enumerate(rows):
        y = 170.5 + 32.6 * k
        write(p, L, y, n, 11, TEAL, "b"); write(p, 73, y, t, 11, NAVY, "b"); write(p, R, y, h, 10, GREY, right=True)
        r = pymupdf.Rect(73, y + 5, R, y + 12)
        if hours:
            p.draw_rect(r, color=None, fill=rgb(LINE), radius=.5); r.x1 = 73 + 491 * hours / 45; p.draw_rect(r, color=None, fill=rgb(TEAL), radius=.5)
        else:
            p.draw_rect(r, color=rgb(TEAL), fill=None, width=.8, radius=.5)
    y = 397
    for g, t in (("Gate 1.", "Verify simulation and SAC throughput; set realistic compute cap and baseline acceptance|criteria."),
                 ("Gate 2.", "Validate filter against analytical step response and reproduce baseline evaluation."),
                 ("Gate 3.", "Select one robust training method only after observing baseline sensitivity."),
                 ("Gate 4.", "Complete matched comparisons and report negative or inconclusive results transparently."),
                 ("Gate 5.", "Verify the knee and bandwidth models before any Phase 5 sweep; no retraining without approval.")):
        p.draw_circle((51.4, y - 3.6), 2.4, color=None, fill=rgb(TEAL)); write(p, 66, y, g, 10.8, BODY, "b")
        a, _, b = t.partition("|")
        write(p, 66 + fonts["b"].text_length(g + " ", 10.8), y, a, 10.8, BODY)
        if b:
            y += 13.6; write(p, 66, y, b, 10.8, BODY)
        y += 18.4
    # cover: the page is one picture, so the last digit of "Revision 0.2" is painted over
    p = d[0]
    p.draw_rect(pymupdf.Rect(270.3, 206, 276.6, 217.5), color=None, fill=(.984, .984, .984))
    p.insert_text((270.4, 215.9), "5", fontsize=12, fontname="tiro", color=(.2, .2, .2))
    d.insert_pdf(pymupdf.open("pdf", new_pages()))
    d.set_metadata({**d.metadata, "title": "Project Telos Outline Rev 0.5"})
    d.save(OUT, garbage=4, deflate=True)
    print(OUT, len(d), "pages")


if __name__ == "__main__":
    main()
