"""Patch the one-sheet poster: JK^dagger -> JJ^dagger (eight -> four), and note the lift K^T -> J^dagger."""
import io
import sys

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

import os
D = os.environ.get("LM_TTF_DIR", "") + "/"  # Latin Modern converted to TTF (lmroman10-regular, -italic, lmroman7-regular)
pdfmetrics.registerFont(TTFont("R", D + "lmroman10-regular.ttf"))
pdfmetrics.registerFont(TTFont("I", D + "lmroman10-italic.ttf"))
pdfmetrics.registerFont(TTFont("S", D + "lmroman7-regular.ttf"))
SRC, OUT = sys.argv[1], sys.argv[2]
r = PdfReader(SRC)
page = r.pages[0]
W, H = float(page.mediabox.width), float(page.mediabox.height)
SZ = 6.2
BG = Color(245 / 255, 233 / 255, 210 / 255)


def runs_width(runs, size=SZ):
    w = 0
    for font, txt, *rest in runs:
        s = size * (0.7 if font == "S" else 1)
        w += pdfmetrics.stringWidth(txt, font, s)
    return w


def draw_runs(c, x, ybase, runs, size=SZ, spacing=0.0):
    for font, txt, *rest in runs:
        sup = bool(rest and rest[0])
        s = size * (0.7 if font == "S" else 1)
        y = ybase + (size * 0.42 if sup else 0)
        if sup:
            x += 0.45
        if spacing and font == "R" and " " in txt:
            for i, part in enumerate(txt.split(" ")):
                if i:
                    x += pdfmetrics.stringWidth(" ", font, s) + spacing
                c.setFont(font, s)
                c.drawString(x, y, part)
                x += pdfmetrics.stringWidth(part, font, s)
        else:
            c.setFont(font, s)
            c.drawString(x, y, txt)
            x += pdfmetrics.stringWidth(txt, font, s)
    return x


buf = io.BytesIO()
c = canvas.Canvas(buf, pagesize=(W, H))
c.setFillColor(Color(0, 0, 0))

# [1] line: "... keeps one of the eight real components of JK†, Re tr JK†,"  from "eight" (x 795.03) to the line end
y1 = H - 552.25
x0, x_end = 795.03, 907.4
c.setFillColor(BG)
c.rect(x0 - 0.3, y1 - 2.0, x_end - x0 + 1.4, 8.2, stroke=0, fill=1)
c.setFillColor(Color(0, 0, 0))
runs1 = [("R", "four real components of "), ("I", "JJ"), ("S", "†", 1), ("R", ", Re tr "), ("I", "JJ"),
         ("S", "†", 1), ("R", ",")]
nat = runs_width(runs1)
n_space = sum(t.count(" ") for f, t, *_ in runs1 if f == "R")
extra = max(0.0, (x_end - x0 - nat) / n_space)
draw_runs(c, x0, y1, runs1, spacing=extra)

# [2] after "weights real and convex." (ends x 998.97) on the line with baseline 295.5; right margin 1240.5
y3 = H - 295.5
runs2 = [("R", " "), ("I", "Q"), ("R", " and "), ("I", "K"), ("R", " are one type, as "), ("I", "J"), ("R", " and "),
         ("I", "J"), ("R", " are; the lift sends "), ("I", "Q"), ("R", " to "), ("I", "J"), ("R", " and "), ("I", "K"),
         ("S", "T", 1), ("R", " to "), ("I", "J"), ("S", "†", 1), ("R", ".")]
w2 = runs_width(runs2)
print("line-3 addition ends at", 998.97 + w2, "(margin 1240.5)")
draw_runs(c, 998.97, y3, runs2)
c.save()
buf.seek(0)
page.merge_page(PdfReader(buf).pages[0])
w = PdfWriter()
w.add_page(page)
w.add_metadata(r.metadata or {})
with open(OUT, "wb") as f:
    w.write(f)
