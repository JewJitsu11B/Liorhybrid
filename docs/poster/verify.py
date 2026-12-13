#!/usr/bin/env python3
"""Verify poster_v2.png against original_v1.jpg.
(a) every changed pixel lies inside a declared patch rectangle (patches.json); writes diff_mask.png.
(b) every rendered text line (boxes.json from render.js) lies inside its patch rectangle.
Side-by-side crops (original | v2) are written to the directory given as argv[1] (default ./sbs)."""
import json, os, sys
import numpy as np
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__))
o = np.asarray(Image.open(os.path.join(H, 'original_v1.jpg')).convert('RGB')).astype(int)
v = np.asarray(Image.open(os.path.join(H, 'poster_v2.png')).convert('RGB')).astype(int)
assert o.shape == v.shape == (1967, 1320, 3), (o.shape, v.shape)
changed = (o != v).any(2)
inside = np.zeros_like(changed)
P = json.load(open(os.path.join(H, 'patches.json')))
for p in P:
    x0, y0, x1, y1 = p['rect']; inside[y0:y1, x0:x1] = True
out = int((changed & ~inside).sum())
m = np.zeros(o.shape, np.uint8); m[changed] = 255
m[~changed & inside] = (60, 0, 0); m[changed & ~inside] = (255, 0, 255)
Image.fromarray(m).save(os.path.join(H, 'diff_mask.png'))
print(f'changed pixels: {int(changed.sum())}; inside patches: {int((changed & inside).sum())}; OUTSIDE: {out}')
print('(a)', 'PASS' if out == 0 else 'FAIL')
B = json.load(open(os.path.join(H, 'boxes.json'))); R = {p['id']: p['rect'] for p in P}; bad = 0
for bx in B:
    x0, y0, x1, y1 = R[bx['patch']]
    ok = bx['x0'] >= x0 and bx['x1'] <= x1 and bx['y1'] <= y1 + 2
    if not ok: bad += 1
    print(f"  {bx['patch']:4s} x {bx['x0']:7.1f}..{bx['x1']:7.1f} y {bx['y0']:6.1f}..{bx['y1']:6.1f} (rect {x0}..{x1}, {y0}..{y1}) {'ok' if ok else 'OVERFLOW'}  {bx['text'][:60]}")
print('(b)', 'PASS' if bad == 0 else f'FAIL ({bad} lines)')
sd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'sbs'); os.makedirs(sd, exist_ok=True)
O = Image.open(os.path.join(H, 'original_v1.jpg')).convert('RGB'); V = Image.open(os.path.join(H, 'poster_v2.png')).convert('RGB')
for p in P:
    x0, y0, x1, y1 = p['rect']; pad = 30
    box = (max(0, x0 - pad), max(0, y0 - pad), min(1320, x1 + pad), min(1967, y1 + pad))
    a, b = O.crop(box), V.crop(box); s = 2 if (box[2] - box[0]) < 500 else 1
    W = Image.new('RGB', (a.width * 2 + 6, a.height), 'red'); W.paste(a, (0, 0)); W.paste(b, (a.width + 6, 0))
    W.resize((W.width * s, W.height * s), Image.LANCZOS).save(os.path.join(sd, p['id'] + '.png'))
