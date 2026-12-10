#!/usr/bin/env python3
"""Combine the Rigorous Curiosity post with the testing addendum into one DRAFT PDF.

    ADDENDUM=1 python3 docs/explainer/make_explainer.py          # builds _addendum_pages.pdf
    python3 docs/explainer/combine_with_post.py POST.pdf         # writes the combined PDF

The post's pages are left as they are, apart from a small "DRAFT" mark in the top margin.
"""
import io
import os
import sys

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
ADD = os.path.join(HERE, "_addendum_pages.pdf")
OUT = os.path.join(HERE, "Rigorous_Curiosity_with_testing_DRAFT.pdf")


def stamp(width, height):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))
    try:
        c.setFont("Body-bold", 9)
    except KeyError:
        c.setFont("Helvetica-Bold", 9)
    c.setFillColor(colors.HexColor("#b03a2e"))
    c.drawString(0.75 * inch, height - 0.5 * inch, "DRAFT")
    c.save()
    buf.seek(0)
    return PdfReader(buf).pages[0]


def main():
    post = PdfReader(sys.argv[1])
    w = PdfWriter()
    for p in post.pages:
        p.merge_page(stamp(float(p.mediabox.width), float(p.mediabox.height)))
        w.add_page(p)
    for p in PdfReader(ADD).pages:
        w.add_page(p)
    w.add_metadata({"/Title": "Rigorous Curiosity, with testing addendum (DRAFT)"})
    with open(OUT, "wb") as f:
        w.write(f)
    print(OUT, len(w.pages), "pages")


if __name__ == "__main__":
    # register the body font if the explainer's font setup is importable (same look as the addendum)
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        fd = os.environ.get("PAGELLA_TTF_DIR", "")
        f = os.path.join(fd, "pagella-bold.ttf")
        if os.path.exists(f):
            pdfmetrics.registerFont(TTFont("Body-bold", f))
    except Exception:
        pass
    main()
