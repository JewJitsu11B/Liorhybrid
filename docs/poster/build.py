#!/usr/bin/env python3
"""Build poster_v2.html from original_v1.jpg and the patch table below.

For every patch with a fill, the background inside the rectangle is reconstructed from the
original pixels on its boundary: each side's boundary strip is median-smoothed along its length,
the interior is a Coons (bilinearly blended) surface between the four sides, and fine grain noise
with the local residual standard deviation is added so the patch edge is not visible.  The fills are
written to patches/<id>.png and placed under the new text in poster_v2.html.

Type: STIX Two Text (variable, 400-700; the closest match to the poster's Times-like serif), with
Libertinus Serif / Libertinus Math as per-glyph fallback for the math symbols STIX Two Text lacks
(subscript a/k/n, arrows, element-of, root, not-equal, subset, circled plus, midline ellipsis).
All fonts are Google-Fonts subsets stored in fonts/ so the page renders offline.

Run:  python3 build.py   (then: node render.js)
"""
import html
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "original_v1.jpg")

INK = "#1d1912"        # dark body text on parchment
CREAM = "#f3efe0"      # key-takeaway text on navy
GOLD = "#ecc97c"       # gold, sampled from the "KEY TAKEAWAY" heading
STROKE = 0.2       # slight emboldening of dark text, to match the heavier ink of the JPEG


def i(s):
    """Math italic."""
    return f"<i>{s}</i>"


def b(s):
    return f"<b>{s}</b>"


def J():
    """Italic J, always from STIX Two Text (Libertinus' italic J is a swash form)."""
    return '<i class="j">J</i>'


# Each patch: id, rect (x0, y0, x1, y1; x1/y1 exclusive), fill ("coons" or None), lines.
# A line: x (left edge, or centre when align == "center"), bl (baseline y), size (px), weight,
# style, sx (horizontal scale, matching the set width of the neighbouring original text), html.
P = []

# S1: two lines under the boxed J_n formula (orig: x-height 10.5 px -> 23.9 px; shrunk to fit).
P.append(dict(id="S1", rect=(58, 538, 704, 596), fill="coons", lines=[
    dict(x=63, bl=558, size=20.4, sx=0.9, html=
         f"where {i('e')}₀ = √(2/{i('n')}) {i('I')}ₙ and {i('e')}ₐ = {i('i')}λₐ (generalized Gell-Mann), "
         f"so tr {i('X')}ₙ = 2Σ|{i('Z')}ₐ|²."),
    dict(x=63, bl=585, size=20.4, sx=0.9, html=
         f"With {i('A')}ₐ ∈ [0,1] and {i('H')}ₐ ≥ 0, {i('Z')}ₐ fills exactly the closed unit disk."),
]))

# S2: panel 2D caption, italic, centred on x = 1126.
P.append(dict(id="S2", rect=(976, 871, 1279, 931), fill="coons", lines=[
    dict(x=1126, bl=889, size=18.4, style="italic", sx=0.95, align="center",
         html="Invariants of unitary conjugation"),
    dict(x=1126, bl=907, size=18.4, style="italic", sx=0.95, align="center",
         html=f"at fixed {i('n')}; embeddings need not"),
    dict(x=1126, bl=925, size=18.4, style="italic", sx=0.95, align="center",
         html="preserve det."),
]))

# S3: section 4 bold heading line.
P.append(dict(id="S3", rect=(530, 1260, 856, 1288), fill="coons", lines=[
    dict(x=535, bl=1279, size=18.4, weight=700, sx=0.88,
         html=f"su({i('n')}) as a vector space (real dimensions):"),
]))

# S4: n = 2 box.  Bullet 1 text (bullet glyph kept), the tail of the det formula line, and the
# last line of bullet 2.  The new last line is split: "= e₂(X₂);" continues the det formula on its
# own line (set in the formula's bold), the rest replaces "→ closed future light cone.".
P.append(dict(id="S4a", rect=(909, 1106, 1170, 1132), fill="coons", lines=[
    dict(x=914, bl=1124, size=18.3, sx=0.88, html="Closure space Herm(2): 4 real dim."),
]))
P.append(dict(id="S4b", rect=(1110, 1163, 1204, 1193), fill="coons", lines=[
    dict(x=1114, bl=1184, size=20.2, weight=700, sx=0.95, html=f"= {i('e')}₂({i('X')}₂);"),
]))
P.append(dict(id="S4c", rect=(914, 1195, 1179, 1222), fill="coons", lines=[
    dict(x=919, bl=1212, size=19.8, sx=0.91, html="Herm₊(2) = closed future cone."),
]))

# S5: n >= 3 box, four bullets beside the cube (cube left edge x = 1162..1165 for y 1332..1406).
def nw(s):
    """Keep a formula together when the S5 block wraps."""
    return f'<span style="white-space:nowrap">{s}</span>'


s5_items = [
    "Closure space Herm(" + i("n") + "): " + i("n") + "² real dim.",
    "Determinant is degree " + i("n") + ", and det ≠ " + i("e") + "₂.",
    nw(i("e") + "₂ = (" + i("n") + "−1)/(2" + i("n") + ")(tr " + i("X") + ")²") + " "
    + nw("+ κ(" + i("iX") + "₀, " + i("iX") + "₀)/(4" + i("n") + "),") + " "
    + nw(i("X") + "₀ = " + i("X") + " − (tr " + i("X") + "/" + i("n") + ")" + i("I") + "ₙ,")
    + " " + nw("κ the") + " Killing form: still Lorentzian, signature " + nw("(1, " + i("n") + "²−1)."),
    "Herm₊(" + i("n") + ") is a proper subcone of the future cone of " + i("e") + "₂; spectra "
    + nw("{λ₁,…,λₙ}."),
]
# Two rectangles: the top one reaches further right (over the end of the old bullet 1, above the
# cube's top vertex at (1215, 1306)); the lower one stops left of the cube (x = 1162).
P.append(dict(id="S5a", rect=(884, 1277, 1199, 1310), fill="coons", lines=[]))
P.append(dict(id="S5b", rect=(884, 1310, 1159, 1424), fill="coons", lines=[], blocks=[
    dict(x=896, bl=1293, width=258, size=14.4, sx=0.93, lh=17.0, indent=14, items=s5_items),
]))

# S6: panel 6B caption, italic, centred on x = 411.
P.append(dict(id="S6", rect=(286, 1752, 533, 1827), fill="coons", lines=[
    dict(x=411, bl=1771, size=19.0, style="italic", sx=0.9, align="center",
         html="Product carriers: unentangled"),
    dict(x=411, bl=1795, size=19.0, style="italic", sx=0.9, align="center",
         html=f"across {i('n')} | {i('m')}. Entangled carriers"),
    dict(x=411, bl=1819, size=19.0, style="italic", sx=0.9, align="center",
         html="are the non-products."),
]))

# S10: section 7 "Identify what is preserved" second line.
P.append(dict(id="S10", rect=(617, 1609, 982, 1638), fill="coons", lines=[
    dict(x=622, bl=1627, size=20.2, sx=0.92,
         html=f"e.g., U({i('n')}) gauge; tr and {i('e')}₂ under {J()} ↦ {J()} ⊕ 0."),
]))

# S7: section 7 "Identify what is lost" second line (two smaller lines in one line's slot).
P.append(dict(id="S7", rect=(617, 1676, 982, 1706), fill="coons", lines=[
    dict(x=622, bl=1688, size=13.8, sx=0.95,
         html=f"e.g., det = {i('e')}₂ and Herm₊ = {i('e')}₂-cone at {i('n')} &gt; 2:"),
    dict(x=622, bl=1702, size=13.8, sx=0.95,
         html=f"SL({i('n')},ℂ) no longer acts by {i('e')}₂-isometries."),
]))

# S8: key-takeaway text (navy), boxed formula, and "non-unital" under the box.
kt = dict(size=21.9, style="italic", sx=0.93, align="center", color=CREAM)
P.append(dict(id="S8a", rect=(1008, 1527, 1300, 1672), fill="coons", lines=[
    dict(x=1154, bl=1547, html="The biquaternionic case", **kt),
    dict(x=1154, bl=1576, html=f"({i('n')} = 2) is distinguished by", **kt),
    dict(x=1154, bl=1605, html=f"det = {i('e')}₂: its Lorentzian cone", **kt),
    dict(x=1154, bl=1634, html="is the SL(2,ℂ) one. It sits", **kt),
    dict(x=1154, bl=1662, html="inside a broader family:", **kt),
]))
P.append(dict(id="S8b", rect=(1013, 1681, 1293, 1716), fill="coons", lines=[
    dict(x=1153, bl=1705, size=21.4, style="italic", sx=0.95, align="center", color=CREAM,
         html=f"{i('M')}ₙ(ℂ) ↪ {i('M')}ₙ₊ₖ(ℂ), {J()} ↦ {J()} ⊕ 0"),
]))
P.append(dict(id="S8c", rect=(1118, 1722, 1190, 1738), fill=None, lines=[
    dict(x=1153, bl=1733, size=12.0, style="italic", sx=1.0, align="center", color=CREAM,
         html="non-unital"),
]))

# S9: verification line in the navy band above the tagline (band rows 1889..1907).
P.append(dict(id="S9", rect=(330, 1889, 991, 1907), fill=None, lines=[
    dict(x=660, bl=1902, size=12.2, sx=1.0, align="center", color=GOLD, cls="s9",
         html="v2 · checked in Lean 4 + Mathlib (ClosureMn.lean, 41 theorems, no sorry) and sympy (67/67)"),
]))


def coons_fill(img, rect, seed):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    a = img.astype(float)
    k = 3  # thickness of the outer boundary strip
    strips = [a[y0 - k:y0, x0:x1], a[y1:y1 + k, x0:x1],
              np.transpose(a[y0:y1, x0 - k:x0], (1, 0, 2)), np.transpose(a[y0:y1, x1:x1 + k], (1, 0, 2))]
    allpx = np.concatenate([st.reshape(-1, 3) for st in strips])
    ref = np.median(allpx, axis=0)
    dist = np.abs(allpx - ref).sum(1)
    thr = max(24.0, 4.0 * np.median(dist))

    def side(arr):  # arr: (k, n, 3) -> robust, smoothed (n, 3)
        d = np.abs(arr - ref).sum(2)
        good = d < thr
        n = arr.shape[1]
        s = np.empty((n, 3))
        for j in range(n):
            col = arr[:, j][good[:, j]]
            s[j] = np.median(col, axis=0) if len(col) else np.nan
        ok = ~np.isnan(s[:, 0])
        if not ok.any():
            s[:] = ref
        else:
            for c in range(3):
                s[:, c] = np.interp(np.arange(n), np.where(ok)[0], s[ok, c])
        s = median_filter(s, size=(15, 1), mode="nearest")
        return gaussian_filter(s, sigma=(3, 0), mode="nearest")

    top, bot, lef, rig = (side(st) for st in strips)
    u = ((np.arange(w) + 0.5) / w)[None, :, None]
    v = ((np.arange(h) + 0.5) / h)[:, None, None]
    c00, c10 = (top[0] + lef[0]) / 2, (top[-1] + rig[0]) / 2
    c01, c11 = (bot[0] + lef[-1]) / 2, (bot[-1] + rig[-1]) / 2
    F = ((1 - v) * top[None] + v * bot[None] + (1 - u) * lef[:, None] + u * rig[:, None]
         - ((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + (1 - u) * v * c01 + u * v * c11))
    # grain: robust residual std of the clean boundary pixels around the patch
    ring = a[y0 - 8:y1 + 8, x0 - 8:x1 + 8]
    resid = ring - gaussian_filter(ring, sigma=(2, 2, 0))
    mask = np.ones(ring.shape[:2], bool)
    mask[8:-8, 8:-8] = False
    mask &= np.abs(ring - ref).sum(2) < thr
    sd = np.minimum(np.median(np.abs(resid[mask]), axis=0) * 1.4826, 4.0)
    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.normal(size=(h, w, 1)), sigma=(0.7, 0.7, 0))
    noise /= noise.std() + 1e-9
    F = F + noise * sd[None, None, :] * 0.8
    return np.clip(np.rint(F), 0, 255).astype(np.uint8)


def sub_fix(h):
    """Unicode sub/superscripts are kept verbatim.  STIX Two Text has no subscript a/k/n; those come
    from Libertinus Serif (k and n only in its 400 italic face, class sb4) and are set 15% larger so
    they match the STIX subscript digits.  The circled plus (from Libertinus) is set larger to match
    the size of the circled operators in the unchanged formulas."""
    out = []
    for ch in h:
        if ch in "ₙₖ":
            out.append(f'<span class="sb sb4">{ch}</span>')
        elif ch == "ₐ":
            out.append(f'<span class="sb">{ch}</span>')
        elif ch == "⊕":
            out.append(f'<span class="op">{ch}</span>')
        else:
            out.append(ch)
    return "".join(out)


def main():
    img = np.asarray(Image.open(ORIG).convert("RGB"))
    os.makedirs(os.path.join(HERE, "patches"), exist_ok=True)
    fonts = [("LibertinusSerif-400", 400, "normal"), ("LibertinusSerif-400i", 400, "italic"),
             ("LibertinusSerif-600", 600, "normal"), ("LibertinusSerif-600i", 600, "italic"),
             ("LibertinusSerif-700", 700, "normal")]
    css = [f"@font-face{{font-family:'Libertinus Serif';src:url('fonts/{f}.woff2') format('woff2');"
           f"font-weight:{w};font-style:{s};}}" for f, w, s in fonts]
    css += [f"@font-face{{font-family:'STIX Two Text';src:url('fonts/{f}.woff2') format('woff2');"
            f"font-weight:400 700;font-style:{st};}}"
            for f, st in (("STIXTwoText-VF", "normal"), ("STIXTwoText-Italic-VF", "italic"))]
    css.append("@font-face{font-family:'Libertinus Math';src:url('fonts/LibertinusMath-400.woff2') format('woff2');}")
    css.append("""html,body{margin:0;padding:0;}
body{width:1320px;height:1967px;position:relative;overflow:hidden;
  background:url('original_v1.jpg') 0 0/1320px 1967px no-repeat;}
.patch{position:absolute;background-size:100% 100%;}
.ln{position:absolute;white-space:nowrap;line-height:1;color:""" + INK + """;
  font-family:'STIX Two Text','Libertinus Serif','Libertinus Math',serif;font-weight:600;
  font-kerning:normal;font-variant-ligatures:common-ligatures;}
.ln i{font-style:italic;}
.ln b{font-weight:700;}
.bm{display:inline-block;width:0;height:0;}""")
    css.append(".sb{font-size:1.15em;line-height:0;}\n.op{font-size:1.3em;line-height:0;}\n.sb4{font-weight:400;font-style:italic;}\n.ln,.blk{font-synthesis:none;}")
    css.append(".ln i.j{font-family:'STIX Two Text',serif;}")
    css.append(".blk{position:absolute;color:" + INK + ";font-family:'STIX Two Text','Libertinus Serif','Libertinus Math',serif;"
               "font-weight:600;transform-origin:left 0;}\n.blk i{font-style:italic;}\n"
               ".blk .it{position:relative;}\n.blk .bu{position:absolute;left:0;top:0;}")
    body = []
    table = []
    for n, p in enumerate(P):
        x0, y0, x1, y1 = p["rect"]
        table.append(dict(id=p["id"], rect=[x0, y0, x1, y1], fill=p["fill"]))
        if p["fill"]:
            f = coons_fill(img, p["rect"], seed=1000 + n)
            Image.fromarray(f).save(os.path.join(HERE, "patches", p["id"] + ".png"))
            body.append(f'<div class="patch" id="{p["id"]}" style="left:{x0}px;top:{y0}px;'
                        f'width:{x1 - x0}px;height:{y1 - y0}px;'
                        f'background-image:url(\'patches/{p["id"]}.png\')"></div>')
        for B in p.get("blocks", []):
            inner = B["width"] / B["sx"]
            items = "".join(
                f'<div class="it" style="padding-left:{B["indent"] / B["sx"]:.2f}px">'
                f'<span class="bu">•</span>{("<span class=bm></span>" if k == 0 else "")}{t}</div>'
                for k, t in enumerate(map(sub_fix, B["items"])))
            body.append(f'<div class="blk" data-patch="{p["id"]}" data-x="{B["x"]}" data-bl="{B["bl"]}" '
                        f'style="width:{inner:.2f}px;font-size:{B["size"]}px;line-height:{B["lh"]}px;'
                        f'transform:scaleX({B["sx"]});-webkit-text-stroke:{STROKE}px {INK};">{items}</div>')
        for L in p["lines"]:
            align = L.get("align", "left")
            st = (f"font-size:{L['size']}px;font-weight:{L.get('weight', 600)};"
                  f"font-style:{L.get('style', 'normal')};color:{L.get('color', INK)};"
                  f"transform:scaleX({L.get('sx', 1.0)});"
                  f"-webkit-text-stroke:{L.get('stroke', STROKE if L.get('color', INK) == INK else 0)}px "
                  f"{L.get('color', INK)};"
                  f"transform-origin:{'center' if align == 'center' else 'left'} 0;")
            cls = "ln " + L.get("cls", "")
            body.append(f'<div class="{cls.strip()}" data-patch="{p["id"]}" data-x="{L["x"]}" '
                        f'data-bl="{L["bl"]}" data-align="{align}" style="{st}">'
                        f'{sub_fix(L["html"])}<span class="bm"></span></div>')
    js = """
document.fonts.ready.then(function(){
  document.querySelectorAll('.ln,.blk').forEach(function(el){
    var bm=el.querySelector('.bm');
    el.style.top='0px'; el.style.left='0px';
    var off=bm.getBoundingClientRect().top-el.getBoundingClientRect().top;
    el.style.top=(parseFloat(el.dataset.bl)-off)+'px';
    var x=parseFloat(el.dataset.x);
    el.style.left=(el.dataset.align==='center'?x-el.offsetWidth/2:x)+'px';
  });
  window.__ready=true;
});"""
    doc = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
           "<title>The Categorical Current Hypothesis (poster v2)</title>\n"
           "<!-- Generated by build.py: original_v1.jpg at 1:1 plus text patches S1-S10 (SPEC.md). -->\n"
           "<style>\n" + "\n".join(css) + "\n</style></head>\n<body>\n" + "\n".join(body)
           + "\n<script>" + js + "\n</script>\n</body></html>\n")
    with open(os.path.join(HERE, "poster_v2.html"), "w", encoding="utf-8") as fh:
        fh.write(doc)
    with open(os.path.join(HERE, "patches.json"), "w") as fh:
        json.dump(table, fh, indent=1)
    print("wrote poster_v2.html with", len(P), "patches")


if __name__ == "__main__":
    main()
