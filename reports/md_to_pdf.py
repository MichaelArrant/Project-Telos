"""Render a simple Markdown report (headings, paragraphs, lists, tables, images, **bold**, `code`) to PDF.

    .venv-report/Scripts/python.exe reports/md_to_pdf.py docs/phase1/report/Phase1_Report.md docs/phase1/report/Phase1_Report.pdf
"""
import html
import re
import sys
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image as RLImage, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

TXT, TXT2, GRID, GRAY = "#191919", "#666666", "#e5e5e5", "#9c9c9c"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=18, leading=22, spaceAfter=6, textColor=colors.HexColor(TXT))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=13, leading=16, spaceBefore=10, spaceAfter=4,
                    textColor=colors.HexColor(TXT))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=4)
S = ParagraphStyle("S", parent=B, fontSize=8.2, leading=10.4, spaceAfter=0)
TH = ParagraphStyle("TH", parent=S, fontName="Helvetica-Bold")
CAP = ParagraphStyle("CAP", parent=S, textColor=colors.HexColor(TXT2), spaceBefore=2, spaceAfter=8)
SUBS = str.maketrans({"²": "<super>2</super>", "⁵": "<super>5</super>"})


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r'<font name="Courier" size="8.4">\1</font>', t)
    t = t.replace("10<super>5</super>", "10<super>5</super>")
    return t.translate(SUBS)


def table(rows, width):
    n = len(rows[0])
    lens = [max(len(r[i]) for r in rows) for i in range(n)]
    w = [max(8, min(l, 60)) for l in lens]
    tot = sum(w)
    cw = [width * x / tot for x in w]
    data = [[Paragraph(inline(c), TH if i == 0 else S) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=cw, repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(GRAY)),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def build(md_path, pdf_path):
    md = Path(md_path)
    lines = md.read_text(encoding="utf-8").splitlines()
    W = letter[0] - 1.3 * inch
    story, i = [], 0
    para = []

    def flush():
        if para:
            story.append(Paragraph(inline(" ".join(para)), B)); para.clear()

    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            flush(); i += 1; continue
        if ln.startswith("# "):
            flush(); story.append(Paragraph(inline(ln[2:]), H1)); i += 1; continue
        if ln.startswith("## "):
            flush(); story.append(Paragraph(inline(ln[3:]), H2)); i += 1; continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", ln.strip())
        if m:
            flush()
            p = (md.parent / m.group(2)).resolve()
            w0, h0 = Image.open(p).size
            w = W if w0 / h0 > 2.2 else min(W, 5.6 * inch)
            h = w * h0 / w0
            if h > 4.2 * inch:
                h = 4.2 * inch; w = h * w0 / h0
            story.append(KeepTogether([RLImage(str(p), width=w, height=h), Paragraph(inline(m.group(1)), CAP)]))
            i += 1; continue
        if ln.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            story += [table(rows, W), Spacer(1, 6)]; continue
        if re.match(r"\s*(-|\d+\.) ", ln):
            flush()
            numbered = bool(re.match(r"\d+\.", ln.strip()))
            items, sub = [], None
            while i < len(lines) and re.match(r"\s*(-|\d+\.) ", lines[i]):
                l2 = lines[i]
                text = re.sub(r"^\s*(-|\d+\.) ", "", l2)
                if l2.startswith("  "):
                    items[-1][1].append(text)
                else:
                    items.append((text, []))
                i += 1
            lf_items = []
            for text, subs in items:
                flow = [Paragraph(inline(text), B)]
                if subs:
                    flow.append(ListFlowable([ListItem(Paragraph(inline(s), B), leftIndent=12) for s in subs],
                                             bulletType="bullet", start="–", leftIndent=12, bulletFontSize=8))
                lf_items.append(ListItem(flow, leftIndent=14))
            story.append(ListFlowable(lf_items, bulletType="1" if numbered else "bullet",
                                      start=None if numbered else "•", leftIndent=14, bulletFontSize=8 if not numbered else 9))
            continue
        para.append(ln.strip()); i += 1
    flush()

    m = re.search(r"Phase (\d+)", lines[0]) if lines else None
    doc_title = f"Project Telos: Phase {m.group(1)} report" if m else "Project Telos report"

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor(TXT2))
        c.drawString(0.65 * inch, 0.45 * inch, doc_title)
        c.drawRightString(letter[0] - 0.65 * inch, 0.45 * inch, f"{d.page}")
        c.restoreState()

    SimpleDocTemplate(str(pdf_path), pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch,
                      topMargin=0.6 * inch, bottomMargin=0.7 * inch, title=doc_title).build(
        story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", pdf_path)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
