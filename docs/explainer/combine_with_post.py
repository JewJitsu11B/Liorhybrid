#!/usr/bin/env python3
"""Combine the Rigorous Curiosity post with the testing addendum into one DRAFT PDF, with a
clickable table of contents, sidebar bookmarks and page labels (i, then 1, 2, ...).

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
OUT = os.path.join(HERE, "Rigorous_Curiosity_with_testing_DRAFT.pdf")

FONT, FONTB = "Helvetica", "Helvetica-Bold"
fd = os.environ.get("PAGELLA_TTF_DIR", "")
if os.path.exists(os.path.join(fd, "pagella-regular.ttf")):
    pdfmetrics.registerFont(TTFont("TOC-r", os.path.join(fd, "pagella-regular.ttf")))
    pdfmetrics.registerFont(TTFont("TOC-b", os.path.join(fd, "pagella-bold.ttf")))
    FONT, FONTB = "TOC-r", "TOC-b"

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
    (1, "10. How we checked our own work", "10. How we checked our own work"),
    (1, "11. Words used", "11. Words used"),
    (1, "12. References", "12. References"),
    (2, "Cited in this addendum", "Cited in this addendum"),
    (2, "Further sources for claims in the post (pages 1-7)", "Further sources for claims in the post (pages 1-7)"),
]
PARTS = [("Rigorous Curiosity (the post)", "An Unrepeatable Mission", POST),
         ("Addendum (draft): Geometric Memory and Non-Markovian Game Theory", "Geometric Memory and Non-Markovian", ADDN)]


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
    out = PdfWriter(clone_from=tmp)
    out.insert_page(toc, 0)
    annots = ArrayObject()
    for (lvl, text, pno), rect, (pi, y) in zip(rows, rects, targets):
        link = DictionaryObject({
            NameObject("/Type"): NameObject("/Annot"), NameObject("/Subtype"): NameObject("/Link"),
            NameObject("/Rect"): ArrayObject([FloatObject(v) for v in rect]),
            NameObject("/Border"): ArrayObject([NumberObject(0)] * 3),
            NameObject("/Dest"): ArrayObject([out.pages[pi + 1].indirect_reference, NameObject("/XYZ"),
                                              NumberObject(0), FloatObject(y), NullObject()]),
        })
        annots.append(out._add_object(link))
    out.pages[0][NameObject("/Annots")] = annots
    parent = None
    for (lvl, text, pno), (pi, y) in zip(rows, targets):
        fit = Fit.xyz(left=0, top=y, zoom=None)
        if lvl == 0:
            parent = out.add_outline_item(text, pi + 1, fit=fit)
            sub = None
        elif lvl == 1:
            sub = out.add_outline_item(text, pi + 1, parent=parent, fit=fit)
        else:
            out.add_outline_item(text, pi + 1, parent=sub, fit=fit)
    out.set_page_label(0, 0, style="/r")
    out.set_page_label(1, len(out.pages) - 1, style="/D", start=1)
    out.page_mode = "/UseOutlines"
    out.add_metadata({"/Title": "Rigorous Curiosity, with addendum: Geometric Memory and Non-Markovian Game Theory (DRAFT)"})
    with open(OUT, "wb") as f:
        out.write(f)
    os.unlink(tmp)
    print(OUT, len(out.pages), "pages;", len(rows), "contents entries;", n_post, "post pages")


if __name__ == "__main__":
    main()
