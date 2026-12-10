#!/usr/bin/env python3
"""Build the DRAFT paper "Geometric Memory and Non-Markovian Game Theory": a title page, a clickable
table of contents, Part I (the Rigorous Curiosity post) and Part II (the testing addendum), with sidebar
bookmarks and page labels (i, ii, then 1, 2, ...).

    ADDENDUM=1 python3 docs/explainer/make_explainer.py          # builds _addendum_pages.pdf
    python3 docs/explainer/combine_with_post.py POST.pdf         # writes the combined PDF

The post's pages are left as they are, apart from a small "DRAFT" mark in the top margin.
Headings are located in the merged file with pdftotext -bbox-layout (poppler-utils).
"""
import html
import io
import os
import re
import subprocess
import sys
import tempfile

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (ArrayObject, DictionaryObject, Fit, FloatObject, NameObject, NullObject,
                           NumberObject)
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
ADD = os.path.join(HERE, "_addendum_pages.pdf")
OUT = os.path.join(HERE, "Geometric_Memory_and_Non-Markovian_Game_Theory_DRAFT.pdf")
TITLE = "Geometric Memory and Non-Markovian Game Theory"
AUTHOR = "Sam Leizerman"
DATE = "Draft of 10 December 2026"

FONT, FONTB, FONTI = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
fd = os.environ.get("PAGELLA_TTF_DIR", "")
if os.path.exists(os.path.join(fd, "pagella-regular.ttf")):
    pdfmetrics.registerFont(TTFont("TOC-r", os.path.join(fd, "pagella-regular.ttf")))
    pdfmetrics.registerFont(TTFont("TOC-b", os.path.join(fd, "pagella-bold.ttf")))
    pdfmetrics.registerFont(TTFont("TOC-i", os.path.join(fd, "pagella-italic.ttf")))
    FONT, FONTB, FONTI = "TOC-r", "TOC-b", "TOC-i"

# (level, text shown in the contents, text of the heading as printed in the PDF)
POST = [
    (1, "An Unrepeatable Mission", "An Unrepeatable Mission"),
    (1, "Don't Thank Us for Our Service", "Don’t Thank Us for Our Service"),
    (1, "The Rebuttal Collapse Loop", "The Rebuttal Collapse Loop"),
    (1, "The poster: Field-Theoretic Self-Attention", "Look at the rebuttal collapse loop in the poster attached."),
    (1, "The Institutional Game", "The Institutional Game"),
    (1, "The Cost of Participation", "The Cost of Participation"),
    (1, "Asymmetric Costs", "Asymmetric Costs"),
    (1, "Asymmetric Information and Asymmetric Histories", "Asymmetric Information and Asymmetric Histories"),
    (1, "Ecological Evolutionary Game Theory", "Ecological Evolutionary Game Theory"),
    (1, "What Do We Owe Each Other?", "What Do We Owe Each Other?"),
    (1, "The Memory Kernel", "The Memory Kernel"),
]
ADDN = [
    (1, "1. The question", "1. The question"),
    (1, "2. The game: the stag hunt", "2. The game: the stag hunt"),
    (1, "3. The players", "3. The players"),
    (1, "4. Memory: the heart of the test", "4. Memory: the heart of the test"),
    (1, "5. Two ways of reading a feeling", "5. Two ways of reading a feeling"),
    (1, "6. Shocks: good and bad, then taken away", "6. Shocks: good and bad, then taken away"),
    (1, "7. What we found", "7. What we found"),
    (1, "8. What did not work, and the limits", "8. What did not work, and the limits"),
    (1, "9. Running it properly: the poster's actual algebra", "9. Running it properly: the poster’s actual algebra"),
    (2, "Model F, the full carrier", "Model F, the full carrier"),
    (2, "Model H, the quantum-style toy", "Model H, the quantum-style toy"),
    (1, "10. What the failures point to: the biquaternion kinematics", "10. What the failures point to: the biquaternion"),
    (1, "11. How we checked our own work", "11. How we checked our own work"),
    (1, "12. Words used", "12. Words used"),
    (1, "13. References", "13. References"),
    (2, "Cited in this addendum", "Cited in this addendum"),
    (2, "Further sources for claims in the post (pages 1-7)", "Further sources for claims in the post (pages 1-7)"),
]
PARTS = [("Part I. Rigorous Curiosity", "An Unrepeatable Mission", POST),
         ("Part II. What Happens When Players Remember?", "Part II. What Happens When Players", ADDN)]


def stamp(width, height):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))
    c.setFont(FONTB, 9)
    c.setFillColor(colors.HexColor("#b03a2e"))
    c.drawString(0.75 * inch, height - 0.5 * inch, "DRAFT")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower().replace("’", "'"))


def locate(pdf_path, wanted):
    """page index and top y (PDF coordinates) of the first line that starts each heading."""
    out = subprocess.run(["pdftotext", "-bbox-layout", pdf_path, "-"], capture_output=True, check=True).stdout
    xml = out.decode("utf-8", "replace")
    found = {}
    for pi, pg in enumerate(re.findall(r"<page (.*?)</page>", xml, re.S)):
        H = float(re.search(r'height="([\d.]+)"', pg).group(1))
        for ymin, inner in re.findall(r'<line xMin="[\d.]+" yMin="([\d.]+)"[^>]*>(.*?)</line>', pg, re.S):
            words = re.findall(r"<word[^>]*>(.*?)</word>", inner, re.S)
            txt = norm(html.unescape("".join(words)))
            if len(txt) < 6:
                continue
            for h in wanted:
                nh = norm(h)
                if h not in found and (txt.startswith(nh) or (len(txt) >= 12 and nh.startswith(txt))):
                    found[h] = (pi, H - float(ymin) + 6)
    return found


def title_page(part_pages):
    """Page i: title, author, date, what is in each part, two definitions."""
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph
    buf = io.BytesIO()
    W, H = letter
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont(FONTB, 9)
    c.setFillColor(colors.HexColor("#b03a2e"))
    c.drawString(0.75 * inch, H - 0.5 * inch, "DRAFT")
    c.drawCentredString(W / 2, H - 2.0 * inch, "DRAFT  \u00b7  NOT FOR CITATION")
    c.setFillColor(colors.black)
    c.setFont(FONTB, 30)
    c.drawCentredString(W / 2, H - 2.75 * inch, "Geometric Memory and")
    c.drawCentredString(W / 2, H - 3.25 * inch, "Non-Markovian Game Theory")
    c.setFont(FONTI, 13)
    c.setFillColor(colors.HexColor("#333333"))
    c.drawCentredString(W / 2, H - 3.75 * inch,
                        "The stag hunt, institutional costs, and what happens when players remember")
    c.setFillColor(colors.black)
    c.setFont(FONT, 14)
    c.drawCentredString(W / 2, H - 4.4 * inch, AUTHOR)
    c.setFont(FONT, 10.5)
    c.setFillColor(colors.HexColor("#555555"))
    c.drawCentredString(W / 2, H - 4.7 * inch, DATE)
    c.setStrokeColor(colors.HexColor("#b8b2a2"))
    c.setLineWidth(0.6)
    c.line(1.5 * inch, H - 5.05 * inch, W - 1.5 * inch, H - 5.05 * inch)
    body = ParagraphStyle("tb", fontName=FONT, fontSize=10.5, leading=14.5)
    box = ParagraphStyle("tx", parent=body, backColor=colors.HexColor("#f3f1ea"), borderPadding=7)
    small = ParagraphStyle("ts", parent=body, fontSize=9, leading=12, textColor=colors.HexColor("#444444"))
    (p1a, p1b), (p2a, p2b) = part_pages
    blocks = [
        (Paragraph(f"<font name='{FONTB}'>Part I. Rigorous Curiosity</font> (pp. {p1a}\u2013{p1b}). The post: the mission, "
                   "the rebuttal collapse loop, the poster <i>Field-Theoretic Self-Attention</i>, and the institutional "
                   "games: the stag hunt, the cost of participation, and asymmetric costs.", body), 8),
        (Paragraph(f"<font name='{FONTB}'>Part II. What Happens When Players Remember?</font> (pp. {p2a}\u2013{p2b}). "
                   "The four games run with fractional memory, good and bad shocks, and retraction, then rerun on the "
                   "poster's carrier algebra and on a quantum-style toy with Lie brackets. With references.", body), 14),
        (Paragraph(f"<font name='{FONTB}'>Non-Markovian</font>: the next move depends on the whole history, not only on the "
                   f"last round. <font name='{FONTB}'>Geometric memory</font>: history kept in the shape of the player's "
                   "state, so the order of events can matter, not only their total.", box), 16),
        (Paragraph("Part II was written so that a curious 15-year-old can follow every step. Its simulations are "
                   "end-state comparators, a picture of what a fuller model has to beat, not a test of the full "
                   "framework, which still needs equations of motion and connection choices. Part II's simulations "
                   "and text were drafted with Claude (Anthropic).", small), 0),
    ]
    y = H - 5.35 * inch
    for para, gap in blocks:
        w, h = para.wrap(W - 3.0 * inch, H)
        para.drawOn(c, 1.5 * inch, y - h)
        y -= h + gap
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def toc_page(rows):
    """rows: (level, text, printed page).  Returns (page, list of link rects)."""
    buf = io.BytesIO()
    W, H = letter
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont(FONTB, 9)
    c.setFillColor(colors.HexColor("#b03a2e"))
    c.drawString(0.75 * inch, H - 0.5 * inch, "DRAFT")
    c.setFillColor(colors.black)
    c.setFont(FONTB, 22)
    c.drawString(0.9 * inch, H - 1.15 * inch, "Contents")
    c.setFont(FONT, 9.5)
    c.setFillColor(colors.HexColor("#555555"))
    c.drawString(0.9 * inch, H - 1.42 * inch, "Draft. Every entry is a link; the same headings are in the bookmarks panel.")
    y = H - 1.85 * inch
    rects = []
    for lvl, text, pno in rows:
        if lvl == 0:
            y -= 8
            c.setFont(FONTB, 12.5)
            x, size = 0.9 * inch, 12.5
        else:
            c.setFont(FONT, 11 if lvl == 1 else 10)
            x, size = (1.2 if lvl == 1 else 1.5) * inch, (11 if lvl == 1 else 10)
        c.setFillColor(colors.black)
        c.drawString(x, y, text)
        tw = c.stringWidth(text, FONTB if lvl == 0 else FONT, size)
        right = W - 0.9 * inch
        c.drawRightString(right, y, str(pno))
        c.setFillColor(colors.HexColor("#999999"))
        dots_from, dots_to = x + tw + 6, right - c.stringWidth(str(pno), FONT, size) - 6
        if dots_to > dots_from:
            c.setFont(FONT, size)
            n = int((dots_to - dots_from) / c.stringWidth(". ", FONT, size))
            c.drawRightString(dots_to, y, ". " * n)
        rects.append((x - 2, y - 3, right + 2, y + size))
        y -= (21 if lvl == 0 else 16.5)
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0], rects


def main():
    post = PdfReader(sys.argv[1])
    add = PdfReader(ADD)
    n_post = len(post.pages)
    body = PdfWriter()
    for p in post.pages:
        p.merge_page(stamp(float(p.mediabox.width), float(p.mediabox.height)))
        body.add_page(p)
    body.append(add)                                  # keeps the addendum's internal reference links
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        body.write(tf)
        tmp = tf.name
    wanted = [h for _, start, items in PARTS for h in [start] + [x[2] for x in items]]
    pos = locate(tmp, wanted)
    missing = [h for h in wanted if h not in pos]
    if missing:
        sys.exit(f"headings not found: {missing}")

    rows, targets = [], []
    for title, start, items in PARTS:
        rows.append((0, title, pos[start][0] + 1)); targets.append(pos[start])
        for lvl, text, h in items:
            rows.append((lvl, text, pos[h][0] + 1)); targets.append(pos[h])

    toc, rects = toc_page(rows)
    n_all = len(PdfReader(tmp).pages)
    p2 = pos[PARTS[1][1]][0] + 1
    tpage = title_page([(1, p2 - 1), (p2, n_all)])
    out = PdfWriter(clone_from=tmp)
    out.insert_page(toc, 0)
    out.insert_page(tpage, 0)
    annots = ArrayObject()
    for (lvl, text, pno), rect, (pi, y) in zip(rows, rects, targets):
        link = DictionaryObject({
            NameObject("/Type"): NameObject("/Annot"), NameObject("/Subtype"): NameObject("/Link"),
            NameObject("/Rect"): ArrayObject([FloatObject(v) for v in rect]),
            NameObject("/Border"): ArrayObject([NumberObject(0)] * 3),
            NameObject("/Dest"): ArrayObject([out.pages[pi + 2].indirect_reference, NameObject("/XYZ"),
                                              NumberObject(0), FloatObject(y), NullObject()]),
        })
        annots.append(out._add_object(link))
    out.pages[1][NameObject("/Annots")] = annots
    parent = None
    for (lvl, text, pno), (pi, y) in zip(rows, targets):
        fit = Fit.xyz(left=0, top=y, zoom=None)
        if lvl == 0:
            parent = out.add_outline_item(text, pi + 2, fit=fit)
            sub = None
        elif lvl == 1:
            sub = out.add_outline_item(text, pi + 2, parent=parent, fit=fit)
        else:
            out.add_outline_item(text, pi + 2, parent=sub, fit=fit)
    out.set_page_label(0, 1, style="/r")
    out.set_page_label(2, len(out.pages) - 1, style="/D", start=1)
    out.page_mode = "/UseOutlines"
    out.add_metadata({"/Title": TITLE + " (DRAFT)", "/Author": AUTHOR})
    with open(OUT, "wb") as f:
        out.write(f)
    os.unlink(tmp)
    print(OUT, len(out.pages), "pages;", len(rows), "contents entries;", n_post, "post pages")


if __name__ == "__main__":
    main()
