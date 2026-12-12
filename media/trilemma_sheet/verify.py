import sys, numpy as np, pymupdf
from PIL import Image
SRC, PDF = sys.argv[1], sys.argv[2]
src = np.asarray(Image.open(SRC).convert("RGB")).astype(int)
doc = pymupdf.open(PDF); p = doc[0]
print("pages", len(doc), "mediabox", p.mediabox, "get_images", p.get_images(full=True))
raw = b"".join(doc.xref_object(i).encode() for i in range(1, doc.xref_length()))
print("Image/XObject tokens in objects:", raw.count(b"/Image"), raw.count(b"/XObject"))
cs = p.read_contents(); print("inline image ops (BI/ID/EI) or Do:", sum(cs.split().count(t) for t in (b"BI", b"ID", b"EI", b"Do")))
pymupdf.TOOLS.set_aa_level(0)
pix = p.get_pixmap(matrix=pymupdf.Identity, alpha=False)
r = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(int)
d = np.abs(r - src); err = (d > 2).any(-1)
print("size", r.shape, "error_pixels", int(err.sum()), f"pct {100*err.sum()/err.size:.4f}%",
      "MAE per channel", d.reshape(-1, 3).mean(0).round(4).tolist(), "max diff", int(d.max()))
# seam check: AA on at 4x and at a non-integer scale; uniform regions must stay uniform
pymupdf.TOOLS.set_aa_level(8)
for s in (4, 3.37):
    pix = p.get_pixmap(matrix=pymupdf.Matrix(s, s), alpha=False)
    R = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(int)
    # for every source pixel whose 3x3 neighbourhood is one colour, its interior at scale s must equal that colour
    k = (src[..., 0] << 16) | (src[..., 1] << 8) | src[..., 2]
    uni = np.ones_like(k, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            uni[1:-1, 1:-1] &= k[1:-1, 1:-1] == k[1 + dy:k.shape[0] - 1 + dy, 1 + dx:k.shape[1] - 1 + dx]
    uni[0, :] = uni[-1, :] = uni[:, 0] = uni[:, -1] = False
    ys, xs = np.nonzero(uni)
    # all device pixels whose centre lies within source pixel [x, x+1]
    bad = 0; tot = 0; worst = 0
    for dy in np.arange(0.5, s, 1.0):
        for dx in np.arange(0.5, s, 1.0):
            Y = np.floor(ys * s + dy).astype(int); X = np.floor(xs * s + dx).astype(int)
            ok = (Y < R.shape[0]) & (X < R.shape[1])
            dd = np.abs(R[Y[ok], X[ok]] - src[ys[ok], xs[ok]]).max(-1)
            bad += int((dd > 2).sum()); tot += int(ok.sum()); worst = max(worst, int(dd.max()))
    print(f"scale {s}: uniform-region samples {tot}, deviating >2: {bad}, max dev {worst}")
