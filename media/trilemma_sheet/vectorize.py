"""Exact pixel vectorisation of a raster into a vector-only PDF (1 px = 1 pt)."""
import sys, zlib
import numpy as np
from PIL import Image

SRC = sys.argv[1]
OUT = sys.argv[2]
Q = int(sys.argv[3]) if len(sys.argv) > 3 else 5   # bucket width; center within +-2
OV = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0  # overlap each rect by OV pt

a = np.asarray(Image.open(SRC).convert("RGB")).astype(np.int32)
H, W, _ = a.shape
q = np.minimum((a // Q) * Q + Q // 2, 255) if Q > 1 else a
# exact representative: bucket center, clamped so error <= 2 always
key = (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]
vals, counts = np.unique(key, return_counts=True)
bg = int(vals[counts.argmax()])

# rectangles per colour: horizontal runs, merged vertically when (x0,x1,colour) repeats
rects: dict[int, list[tuple[int, int, int, int]]] = {}
open_runs: dict[tuple[int, int, int], int] = {}  # (col,x0,x1)->y_start
for y in range(H + 1):
    cur = set()
    if y < H:
        row = key[y]
        b = np.flatnonzero(np.diff(row)) + 1
        starts = np.concatenate(([0], b)); ends = np.concatenate((b, [W]))
        for s, e in zip(starts.tolist(), ends.tolist()):
            c = int(row[s])
            if c == bg:
                continue
            k = (c, s, e); cur.add(k)
            if k not in open_runs:
                open_runs[k] = y
    for k in [k for k in open_runs if k not in cur]:
        y0 = open_runs.pop(k)
        rects.setdefault(k[0], []).append((k[1], y0, k[2] - k[1], y - y0))

def col(c: int) -> str:
    return " ".join(f"{(v+0.25)/255:.5f}".rstrip("0").rstrip(".") or "0" for v in ((c >> 16) & 255, (c >> 8) & 255, c & 255))

def num(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"

parts = [f"1 0 0 -1 0 {H} cm", f"{col(bg)} rg 0 0 {W} {H} re f"]
n = 0
for c, rs in sorted(rects.items(), key=lambda kv: -len(kv[1])):
    ops = [f"{col(c)} rg"]
    for x, y, w, h in rs:
        if OV:
            ops.append(f"{num(x-OV)} {num(y-OV)} {num(w+2*OV)} {num(h+2*OV)} re")
        else:
            ops.append(f"{x} {y} {w} {h} re")
    ops.append("f")
    n += len(rs)
    parts.append("\n".join(ops))
content = zlib.compress("\n".join(parts).encode(), 9)

objs = [
    b"<< /Type /Catalog /Pages 2 0 R >>",
    b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] /Resources << >> /Contents 4 0 R >>".encode(),
    f"<< /Length {len(content)} /Filter /FlateDecode >>\nstream\n".encode() + content + b"\nendstream",
]
out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
offs = []
for i, o in enumerate(objs, 1):
    offs.append(len(out)); out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
xref = len(out)
out += f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode()
for off in offs:
    out += f"{off:010d} 00000 n \n".encode()
out += f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
open(OUT, "wb").write(out)
print(f"colours={len(vals)} source_colours=? rects={n} paths={len(rects)+1} bytes={len(out)}")
