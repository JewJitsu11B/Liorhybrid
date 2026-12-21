"""Mask private persons in the exhibit screenshots. Solid fills only (no blur), so nothing can be recovered.

Usage: python3 redact.py <src_dir> <dst_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

GREY = (59, 59, 59)
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)

# G3: overlay lines 2-3 carry a family name and the groom's full name.
im = Image.open(src / "wedding_captions.png").convert("RGB")
d = ImageDraw.Draw(im)
d.rectangle((0, 224, im.width, 386), fill=GREY)
msg = "two overlay lines naming the family and the groom: redacted"
w = d.textlength(msg, font=font)
d.text(((im.width - w) / 2, 288), msg, fill=(225, 225, 225), font=font)
im.save(dst / "wedding_captions.png", optimize=True)

# G1: the speaker's face. White interface glyphs and the outlet watermark are kept, pixel for pixel.
im = Image.open(src / "imam.png").convert("RGB")
orig = im.copy()
d = ImageDraw.Draw(im)
d.ellipse((760, 5, 1175, 575), fill=GREY)
px, po = im.load(), orig.load()
for box in ((1015, 145, 1316, 262), (1078, 52, 1158, 132)):
    for x in range(box[0], box[2]):
        for y in range(box[1], box[3]):
            r, g, b = po[x, y]
            if min(r, g, b) >= 232:
                px[x, y] = (r, g, b)
im.save(dst / "imam.png", optimize=True)

# G2b: faces in the collage (identity asserted by the card, not verified).
im = Image.open(src / "cards.png").convert("RGB")
d = ImageDraw.Draw(im)
for box in ((232, 958, 306, 996), (404, 958, 472, 992), (553, 912, 618, 992),
            (238, 1092, 312, 1178), (440, 1108, 502, 1172), (556, 1102, 634, 1174)):
    d.rectangle(box, fill=GREY)
im.save(dst / "cards.png", optimize=True)

# G4-G7: the sliver of a commenter's avatar left below the name box.
for name in ("thread_ar.png", "thread_mt.png"):
    im = Image.open(src / name).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle((28, 726, 166, 792), fill=GREY)
    im.save(dst / name, optimize=True)
print("done")
