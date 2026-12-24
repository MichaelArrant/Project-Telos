"""Build the Phase 1 study guide (16:9 PDF) from the lesson content below.

Run from the repo root, after extract_examples.py and make_figures.py:
    .venv-report/Scripts/python.exe docs/phase1/study_guide/build_guide.py

Layout engine only here; the words are in content.py.
"""
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from content import LESSONS, SLIDES

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIG = HERE / "figures"
OUT = HERE / "Telos_Phase1_Study_Guide.pdf"
PHASE = 1  # other phases reuse this engine and change PHASE, FIG and OUT
GITHUB = "https://github.com/MichaelArrant/Project-Telos/blob/main/"
W, H, M = 960, 540, 38

FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
for name, file in (("DV", "DejaVuSans"), ("DVB", "DejaVuSans-Bold"), ("DVI", "DejaVuSans-Oblique"),
                   ("DVM", "DejaVuSansMono")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{file}.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

INK, MUT, LINE = HexColor("#17263a"), HexColor("#566679"), HexColor("#d9e0e8")
KINDS = {  # label, colour
    "confirmed": ("CONFIRMED BY OUR DATA", "#0f7a55"),
    "hypothesis": ("HYPOTHESIS (not proven)", "#b06a00"),
    "notshown": ("NOT ESTABLISHED", "#b3372f"),
    "example": ("MADE-UP NUMBERS, to teach the method", "#566679"),
    "real": ("REAL NUMBERS from our files", "#1f5fae"),
    "why": ("WHY WE DID IT", "#4a3aa7"),
    "expected": ("WHAT WE EXPECTED", "#566679"),
    "got": ("WHAT HAPPENED", "#1f5fae"),
    "key": ("KEY IDEA", "#17263a"),
    "textbook": ("TYPICAL HUMAN VALUES, not our robot", "#566679"),
}


def equation(tex, scale):
    """Render a mathtext equation to a PNG once; return (path, width_pt, height_pt)."""
    d = FIG / "eq"
    d.mkdir(exist_ok=True)
    path = d / (hashlib.md5(tex.encode()).hexdigest()[:12] + ".png")
    if not path.exists():
        with plt.rc_context({"mathtext.fontset": "cm"}):
            fig = plt.figure(figsize=(0.1, 0.1))
            fig.text(0, 0, f"${tex}$", fontsize=15, color="#17263a")
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02, transparent=True)
            plt.close(fig)
    w, h = Image.open(path).size
    return path, w * 72 / 300 * scale, h * 72 / 300 * scale


class Flow:
    """Stack blocks downward in a column. With draw=False it only measures."""

    def __init__(self, c, x, y, width, scale, draw):
        self.c, self.x, self.y, self.w, self.s, self.draw = c, x, y, width, scale, draw

    def style(self, size, color=INK, font="DV"):
        size *= self.s
        return ParagraphStyle("p", fontName=font, fontSize=size, leading=size * 1.36, textColor=color)

    def para(self, text, size=13.5, indent=0, color=INK, font="DV", gap=7):
        p = Paragraph(text, self.style(size, color, font))
        _, h = p.wrap(self.w - indent, 1000)
        if self.draw:
            p.drawOn(self.c, self.x + indent, self.y - h)
        self.y -= h + gap * self.s

    def block(self, b):
        if isinstance(b, str):
            return self.para(b)
        kind = b[0]
        if kind == "ul":
            for item in b[1]:
                if self.draw:
                    self.c.setFillColor(MUT)
                    self.c.circle(self.x + 5, self.y - 9 * self.s, 2.2 * self.s, fill=1, stroke=0)
                self.para(item, indent=16, gap=4)
            self.y -= 3 * self.s
        elif kind == "ol":
            for n, item in enumerate(b[1], 1):
                if self.draw:
                    self.c.setFillColor(INK)
                    self.c.circle(self.x + 8, self.y - 9 * self.s, 8 * self.s, fill=1, stroke=0)
                    self.c.setFillColor(white)
                    self.c.setFont("DVB", 9.5 * self.s)
                    self.c.drawCentredString(self.x + 8, self.y - 12.3 * self.s, str(n))
                self.para(item, size=13, indent=23, gap=6)
        elif kind == "eq":
            path, w, h = equation(b[1], self.s)
            k = min(1.0, self.w / w)
            w, h = w * k, h * k
            if self.draw:
                self.c.drawImage(str(path), self.x + (self.w - w) / 2, self.y - h - 2, w, h, mask="auto")
            self.y -= h + 12 * self.s
        elif kind == "code":
            lines = b[1].strip("\n").split("\n")
            size = 10.2 * self.s
            widest = max(pdfmetrics.stringWidth(t, "DVM", size) for t in lines)
            size *= min(1.0, (self.w - 16) / widest)
            h = len(lines) * size * 1.4 + 12
            if self.draw:
                self.c.setFillColor(HexColor("#f2f5f9"))
                self.c.roundRect(self.x, self.y - h, self.w, h, 4, fill=1, stroke=0)
                self.c.setFillColor(INK)
                self.c.setFont("DVM", size)
                for i, t in enumerate(lines):
                    self.c.drawString(self.x + 8, self.y - 6 - size - i * size * 1.4, t)
            self.y -= h + 8 * self.s
        elif kind == "table":
            rows, widths = b[1], b[2]
            cells = [[Paragraph(str(v), self.style(10.6, white if i == 0 else INK, "DVB" if i == 0 else "DV"))
                      for v in r] for i, r in enumerate(rows)]
            t = Table(cells, colWidths=[self.w * f for f in widths])
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), INK),
                                   ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#f2f5f9")]),
                                   ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
            _, h = t.wrap(self.w, 1000)
            if self.draw:
                t.drawOn(self.c, self.x, self.y - h)
            self.y -= h + 10 * self.s
        elif kind in KINDS:
            label, colour = KINDS[kind]
            body = Paragraph(b[1], self.style(12.4))
            _, h = body.wrap(self.w - 24, 1000)
            total = h + 26 * self.s
            if self.draw:
                c = HexColor(colour)
                self.c.setFillColor(c, alpha=0.08)
                self.c.roundRect(self.x, self.y - total, self.w, total, 5, fill=1, stroke=0)
                self.c.setFillColor(c)
                self.c.rect(self.x, self.y - total, 3.5, total, fill=1, stroke=0)
                self.c.setFont("DVB", 8.6 * self.s)
                self.c.drawString(self.x + 13, self.y - 13 * self.s, label)
                body.drawOn(self.c, self.x + 13, self.y - total + 6 * self.s)
            self.y -= total + 8 * self.s
        else:
            raise ValueError(kind)


def fit_column(c, blocks, x, top, width, bottom, where):
    """Draw blocks at the largest scale that fits between top and bottom."""
    for scale in (1.08, 1.0, 0.95, 0.9, 0.85, 0.8):
        f = Flow(c, x, top, width, scale, False)
        for b in blocks:
            f.block(b)
        if f.y >= bottom - 2:
            f = Flow(c, x, top, width, scale, True)
            for b in blocks:
                f.block(b)
            return f.y
    raise SystemExit(f"text does not fit on slide: {where}")


def draw_image(c, path, x, y, w, h):
    """Fit an image inside the box (x, y bottom-left), centred."""
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    dw, dh = iw * k, ih * k
    c.drawImage(ImageReader(str(path)), x + (w - dw) / 2, y + (h - dh) / 2, dw, dh, mask="auto")


def figure_path(name):
    if name.startswith("repo:"):
        return REPO / name[5:]
    return FIG / f"{name}.png"


def chrome(c, lesson, title, number, total, sources):
    colour = HexColor(LESSONS[lesson][1])
    c.setFillColor(colour)
    c.rect(0, H - 7, W, 7, fill=1, stroke=0)
    c.setFont("DVB", 9.5)
    c.drawString(M, H - 28, f"LESSON {lesson}  ·  {LESSONS[lesson][0].upper()}")
    c.setFillColor(MUT)
    c.setFont("DV", 9)
    c.drawRightString(W - M, H - 28, f"Project Telos · Phase {PHASE} study guide")
    c.setFillColor(INK)
    size = 23
    while pdfmetrics.stringWidth(title, "DVB", size) > W - 2 * M:
        size -= 0.5
    c.setFont("DVB", size)
    c.drawString(M, H - 58, title)
    c.setStrokeColor(LINE)
    c.line(M, 34, W - M, 34)
    c.setFont("DV", 8.3)
    x = M
    if sources:
        c.setFillColor(MUT)
        c.drawString(x, 21, "Look it up:")
        x += 52
        for s in sources:
            label, target = s if isinstance(s, tuple) else (s, s)
            path = target.split("#")[0]
            if not (REPO / path).exists():
                raise SystemExit(f"missing source file: {path}")
            w = pdfmetrics.stringWidth(label, "DV", 8.3)
            c.setFillColor(HexColor("#1f5fae"))
            c.drawString(x, 21, label)
            c.linkURL(GITHUB + target, (x, 19, x + w, 30))
            x += w + 14
    c.setFillColor(MUT)
    c.drawRightString(W - M, 21, f"{number} / {total}")


def build():
    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    c.setTitle(f"Project Telos: Phase {PHASE} study guide")
    c.setAuthor("Michael Arrant (project lead); drafted by Claude")
    total = len(SLIDES)
    seen = set()
    for n, s in enumerate(SLIDES, 1):
        lesson, title = s["lesson"], s["title"]
        if lesson not in seen:
            seen.add(lesson)
            c.bookmarkPage(f"L{lesson}")
            c.addOutlineEntry(f"Lesson {lesson}: {LESSONS[lesson][0]}", f"L{lesson}", 0)
        key = f"s{n}"
        c.bookmarkPage(key)
        c.addOutlineEntry(f"{n}. {title}", key, 1, closed=True)
        chrome(c, lesson, title, n, total, s.get("src", []))
        body, fig, layout = s.get("body", []), s.get("fig"), s.get("layout", "right")
        top, bottom = H - 76, 42
        if fig is None:
            if "right_body" in s:
                fit_column(c, body, M, top, 428, bottom, title)
                fit_column(c, s["right_body"], 494, top, W - M - 494, bottom, title)
            else:
                fit_column(c, body, M, top, W - 2 * M if s.get("wide") else 760, bottom, title)
        elif layout == "right":
            split = s.get("split", 0.42)
            tw = (W - 2 * M) * split
            fit_column(c, body, M, top, tw, bottom, title)
            draw_image(c, figure_path(fig), M + tw + 18, bottom, W - 2 * M - tw - 18, top - bottom)
        elif layout == "top":  # figure on top, text underneath
            fh = s.get("fig_h", 250)
            draw_image(c, figure_path(fig), M, top - fh, W - 2 * M, fh)
            y = top - fh - 10
            if "right_body" in s:
                fit_column(c, body, M, y, 428, bottom, title)
                fit_column(c, s["right_body"], 494, y, W - M - 494, bottom, title)
            else:
                fit_column(c, body, M, y, W - 2 * M, bottom, title)
        c.showPage()
    c.save()
    print("wrote", OUT, total, "slides")


if __name__ == "__main__":
    build()
