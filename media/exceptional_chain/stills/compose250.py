"""Stack the G2 still, the F4 still and the meme into one PNG tagged at 250 dpi."""
from PIL import Image

W, GAP, DPI = 1920, 28, 250
UP = "/root/.claude/uploads/1d4fe06b-748c-5069-8c62-cf94015bc3ff/42b5397b-image.png"
srcs = ["joke.png", "lenard.png", UP]

parts: list[Image.Image] = []
for p in srcs:
    im = Image.open(p).convert("RGB")
    if im.width != W:
        im = im.resize((W, round(im.height * W / im.width)), Image.Resampling.LANCZOS)
    parts.append(im)

H = sum(im.height for im in parts) + GAP * (len(parts) - 1)
out = Image.new("RGB", (W, H), (30, 30, 34))
y = 0
for im in parts:
    out.paste(im, (0, y))
    y += im.height + GAP
out.save("composite_250dpi.png", dpi=(DPI, DPI), optimize=True)
print(out.size, f"{W/DPI:.2f} x {H/DPI:.2f} in at {DPI} dpi")
