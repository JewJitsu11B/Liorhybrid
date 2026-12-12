"""One-sheet crash course: the One-State Trilemma, the source current in quaternions, and SU(3).

Builds a 24 x 36 inch vector PDF:
  1. a crash course in four columns (matplotlib text and mathtext, fonts embedded as outlines-capable Type 42);
  2. the phenomenon / mathematical-structure table, transposed (python), with a row locating each entry
     in the paper "Critical Infeasibility";
  3. the cascade diagram, placed from a vector PDF (diagram_vector.pdf, no raster images) with pypdf.
Every mathematical statement on the sheet is either cited to the paper by number or checked exactly in
canonicalization/python/check_trilemma_quaternion.py (T1-T21).

Usage: python make_sheet.py DIAGRAM_VECTOR_PDF OUT_PDF
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from pypdf import PdfReader, PdfWriter, Transformation  # noqa: E402

W, H = 24.0, 36.0                      # inches, portrait (double height)
F = 1.45                                # type scale relative to the 24 x 18 layout
DIAG_W_PX, DIAG_H_PX = 1536, 595       # the source diagram; the vector PDF uses 1 pt per source pixel
TEAL, INK, DIM, ROSE, GOLD = "#00b9a0", "#16161d", "#4a4a5a", "#c0392b", "#b8860b"
HEAD_BG, ROW_BG = "#dff5f1", "#f7f7fa"
DIAG_W = 23.0                          # inches; height follows the source aspect
DIAG_Y = 0.7                           # inches from the bottom edge
TF = 1.3                               # table type scale
LAB_W = 3.75
BAND = 2.45
MF = 1.5                               # equation scale
ROW_SHIFT = 0.45                       # inches moved from the first grid row to the second
SC_H = 5.3                             # height of the source-current panel, inches

matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "mathtext.fontset": "cm"})

SOURCE_TABLE = [
    ("Irreducible collective conflict", "Critical infeasibility"),
    ("Irreducible cooperation", "Critical collective feasibility"),
    ("Emergent frustration", "Global holonomy"),
    ("Hidden collective constraints", "Higher-order simplicial structure"),
    ("Structural intervention", "Transformation of achievable families"),
    ("Irreversibility", "Transformation monoids"),
    ("Intervention sequencing", "Reachability categories"),
    ("Observable information", "Invariants and symmetry quotients"),
    ("Endogenous complexity", "Dynamically expanding problem spaces"),
]
WHERE = ["Def. 2.2, Lemma\u00a02.5", "Def. C.1, Prop.\u00a0C.3", "Prop. 2.13 (ring,\u00a0Z/2)", "Prop. 2.12 (non-clique)",
         "Props. 2.8, 2.10", "Thm. 5.4 (units\u00a0=\u00a0S3)", "Thm. 6.3, Prop. 6.5", "Props. 3.3, 3.8, 3.12",
         "Prop. 2.8; open Q2"]


def transpose(rows: list[tuple[str, ...]]) -> list[list[str]]:
    """Columns become rows: the 9 x 2 source table becomes 2 x 9."""
    return [list(col) for col in zip(*rows)]


COLUMNS: list[tuple[str, list[tuple[str, str]]]] = [
    ("1 · The trilemma: a hollow triangle", [
        ("t", "Desiderata K = {S, D, H}: S self-determination and security, D democracy, "
              "H no crimes against humanity. The poster's premises are taken as given; the mathematics "
              "studies their form."),
        ("t", "Alternatives: minority rule ↦ {D, H},  non-democracy ↦ {S, H},  expulsion ↦ {S, D}."),
        ("t", "n-lemma (critical infeasibility): the whole fails, every coatom succeeds."),
        ("m", r"$K\notin\mathcal{F}_\sigma,\qquad K\setminus\{i\}\in\mathcal{F}_\sigma\ \ \forall i\in K$"),
        ("tri", r"$\Longleftrightarrow\qquad \mathcal{F}_\sigma=\partial\Delta^{K}$"),
        ("t", "Every face but the top: a hollow triangle. Its one harmonic mode is the circulation around it. "
              "'Two states', with σ = K, fills it in (Prop. 2.8)."),
        ("m", r"$v\in\{0,1\}^3,\quad N(v)=3-|v|:\qquad 1+3+3+1\ \ \mathrm{vertices}$"),
        ("t", "Inside the 48 cube symmetries B₃, only the 6 relabellings S₃ keep the rows (Prop. 3.3)."),
    ]),
    ("2 · Carrier, closure and SU(3)", [
        ("t", "Lift the yes/no table one level up, as in the Born rule: rows of a carrier are S, D, H."),
        ("m", r"$\Psi\in\mathbb{C}^{3\times\ell},\qquad G=\Psi\Psi^{\dagger}$"),
        ("m", r"$\omega=G/\mathrm{tr}\,G,\qquad \mathrm{diag}\,\omega\in\Delta^{2}$"),
        ("m", r"$h\in SU(3):\quad \Psi\mapsto h\Psi,\qquad G\mapsto hGh^{\dagger}$"),
        ("t", "SU(3) keeps the spectrum and tr G, the total deficit: it moves the deficit, never shrinks it. "
              "On the observable Born weights only monomial h act, so the group seen is the Weyl group "
              "S₃, the poster's own symmetry (Prop. 3.8). The only fixed state is I/3."),
        ("m", r"$G_v=\mathrm{diag}(1-v):\qquad \mathrm{rank}\,G_v=N(v)$"),
        ("t", "Sylvester: every invertible congruence hGh† keeps the rank, so no invertible move reaches "
              "the resolved closure G = 0 (Prop. 3.12). Qutrit states are not a ball (Prop. 3.9)."),
    ]),
    ("3 · The source current in quaternions", [
        ("m", r"$e_0=1,\quad e_j=-i\sigma_j:\qquad e_j^{2}=-1,\quad e_1e_2=e_3$"),
        ("m", r"$J(x)=\sum_{a=0}^{3} Z_a(x)\,e_a,\qquad Z_a\in\mathbb{C}$"),
        ("m", r"$J\in\mathbb{C}\otimes\mathbb{H}\cong M_2(\mathbb{C})\cong Cl(3,0)$"),
        ("t", "Every 2×2 complex matrix is such a J: four complex channels on a quaternion basis."),
        ("m", r"$JJ^{\dagger}=t+\mathbf{x}\cdot\boldsymbol{\sigma},\qquad t=\sum_a |Z_a|^{2}\ \ (\mathrm{Born})$"),
        ("m", r"$\det J=\sum_a Z_a^{2}\quad\Rightarrow$"),
        ("m", r"$t^{2}-|\mathbf{x}|^{2}=\left|\sum_a Z_a^{2}\right|^{2}\geq 0$"),
        ("t", "So every closure lies in the future light cone; at t = 1 it is the Bloch ball. Unit real "
              "quaternions are SU(2), the rotations of the ball; SL(2,ℂ) adds the boosts. For a dilemma "
              "the two rows are the poles, the both-missing state the centre, and the resolved state "
              "the apex, which has no state (Props. 3.13, 3.14)."),
    ]),
    ("4 · Embedding: three edges, one SU(3)", [
        ("t", "Each edge {i, j} of the hollow triangle is a dilemma. Rows i, j of a 3×2 carrier are a "
              "source current:"),
        ("m", r"$\Psi=E_{ij}\,J,\qquad G=E_{ij}\,(JJ^{\dagger})\,E_{ij}^{\top}$"),
        ("t", "Eᵢⱼ is the 3×2 inclusion of rows i, j: the closure is JJ† on that edge and zero in the "
              "third row and column."),
        ("t", "So the cone of Herm(3) carries three Lorentz cones, one per edge, as 4-dimensional faces; "
              "the whole cone is not Lorentz, its determinant is cubic (Prop. 3.15)."),
        ("t", "Three SU(2)s sit in SU(3), on {S, D}, {S, H}, {D, H} (I-, U- and V-spin); on {S, D} they are "
              "generated by λ₁, λ₂, λ₃, which obey the Pauli algebra. The Weyl group S₃ permutes the edges."),
        ("m", r"$\det G=|\det\Psi|^{2}$"),
        ("m", r"$=6\,\left|\langle\hat\varepsilon\,|\,\Psi_1\otimes\Psi_2\otimes\Psi_3\rangle\right|^{2}$"),
        ("t", "On diagonal carriers only v = (0, 0, 0) has a colour-singlet overlap (Prop. C.5). The dual "
              "notion, critical collective feasibility, is the baryon: the whole succeeds, every part fails "
              "(Prop. C.3)."),
    ]),
]


SOURCE_HEAD = "5 · The source current J(x): two branches per channel"
SOURCE_COLS: list[list[tuple[str, str]]] = [
    [
        ("t", "The carrier every other panel uses: four complex channels on the quaternion units $e_a$, each "
              "mixing a decay branch and a phase branch."),
        ("M", r"$J(x)=\sum_{a=0}^{3}Z_a(x)\,e_a$"),
        ("m", r"$Z_a=A_a\,e^{-H_a/\tau_E}+B_a\,e^{iS_a/\hbar_{\mathrm{eff}}},\qquad A_a+B_a=1$"),
        ("t", "$H_a$: cost of channel $a$;  $\\tau_E$: thermal width;  $S_a$: action;  $\\hbar_{\\mathrm{eff}}$: "
              "phase scale. At $\\alpha = 2$ the fractional phase $\\theta = \\alpha\\pi/2$ is a half turn, "
              "$e^{i\\pi} = -1$, and the phase branch flips sign:"),
        ("m", r"$Z_a=A_a\,e^{-H_a/\tau_E}-B_a\,e^{iS_a/\hbar_{\mathrm{eff}}}$"),
    ],
    [
        ("t", "Two readouts, the Born weight and the norm. Their ratio fixes the purity $v$, the radius in the "
              "Bloch ball:"),
        ("m", r"$t=\sum_a|Z_a|^2,\qquad \det J=\sum_a Z_a^2$"),
        ("M", r"$v^2=1-\dfrac{|\Sigma_a Z_a^2|^2}{(\Sigma_a|Z_a|^2)^2}"
              r"=\dfrac{4\,\Sigma_{a<b}(\mathrm{Im}\,Z_a\bar Z_b)^2}{(\Sigma_a|Z_a|^2)^2}$"),
        ("t", "Purity is phase alignment between the channels. Decay branch alone ($A_a = 1$, real $Z_a$): "
              "$v = 0$, maximally mixed, for every $H_a$. Phase branch alone ($\\tau_E \\to 0$): $v = 1$ exactly "
              "when $\\Sigma_a B_a^2 e^{2iS_a/\\hbar_{\\mathrm{eff}}} = 0$, a null $J$ on the light cone. On each edge "
              "of the trilemma $\\Psi = E_{ij}J$, so every dilemma's closure lives in this ball."),
    ],
]


FIT: list[tuple[Text, tuple[float, float, float, float]]] = []   # (text, box x0 x1 y0 y1 in inches)


def check_fit(fig: Figure) -> None:
    """Every crash-course and table text must lie inside its box; fail the build otherwise."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    r = FigureCanvasAgg(fig).get_renderer()
    bad = []
    for t, (x0, x1, y0, y1) in FIT:
        bb = t.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted())
        if bb.x0 < x0 or bb.x1 > x1 or bb.y0 < y0 or bb.y1 > y1:
            bad.append((t.get_text()[:40], round(bb.x0 - x0, 2), round(x1 - bb.x1, 2), round(bb.y0 - y0, 2), round(y1 - bb.y1, 2)))
    for b in bad:
        print("OVERFLOW", b)
    assert not bad, f"{len(bad)} texts overflow their boxes"


_T2P = TextToPath()


def text_w(text: str, size: float, bold: bool = False) -> float:
    """Width in inches of plain text set in the sheet's font."""
    fp = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
    return _T2P.get_text_width_height_descent(text, fp, ismath="$" in text)[0] / 72


def wrap(text: str, width: float, size: float, bold: bool = False) -> list[str]:
    """Greedy wrap to a measured width in inches."""
    out, cur = [], ""
    parts = text.split("$")                 # mathtext ignores spaces, so drop them inside $...$
    text = "$".join(p.replace(" ", "") if k % 2 else p for k, p in enumerate(parts))
    for w in text.split():
        if cur and text_w(cur + " " + w, size, bold) > width:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        out.append(cur)
    return out


TABLE = transpose(list(SOURCE_TABLE)) + [WHERE]
CW = (W - 1.0 - LAB_W) / len(SOURCE_TABLE)
TABLE_LINES = [[wrap(cell, CW - 0.22, (12 if r < 2 else 10.5) * TF, r == 0) for cell in row]
               for r, row in enumerate(TABLE)]
ROW_H = [0.22 * TF * max(len(c) for c in row) + 0.3 for row in TABLE_LINES]
TAB_TOP = DIAG_Y + DIAG_W * DIAG_H_PX / DIAG_W_PX + 0.3 + sum(ROW_H)
COL_BOT = TAB_TOP + 0.35


def draw(fig: Figure, diag_box: tuple[float, float, float, float]) -> None:
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # --- title band
    ax.add_patch(Rectangle((0, H - BAND), W, BAND, color=TEAL, lw=0))
    ax.text(0.5, H - 0.57, "Critical Infeasibility: the One-State Trilemma,",
            fontsize=34 * 1.45, weight="bold", color="white", va="center")
    ax.text(0.5, H - 1.3, "its source current, and SU(3)",
            fontsize=34 * 1.45, weight="bold", color="white", va="center")
    ax.text(0.5, H - 2.0, "A one-sheet crash course, with the cascade it sits under", fontsize=18 * 1.45,
            color="white", va="center", ha="left", style="italic")

    def items_at(x0: float, colw: float, y: float, items: list[tuple[str, str]],
                 cbox: tuple[float, float, float, float]) -> float:
        """Set a list of text / math items in a column from height y down; return the next free y."""
        for kind, s in items:
            if kind == "t":
                for line in wrap(s, colw - 0.45, 12.3 * F):
                    FIT.append((ax.text(x0 + 0.2, y, line, fontsize=12.3 * F, color=INK, va="center"), cbox))
                    y -= 0.215 * F
                y -= 0.07 * F
            elif kind == "m":
                FIT.append((ax.text(x0 + colw / 2, y - 0.04 * F, s, fontsize=15.5 * MF, color=INK, va="center",
                                    ha="center"), cbox))
                y -= 0.46 * F
            elif kind == "M":                        # a display line with limits or fractions
                y -= 0.22 * F
                FIT.append((ax.text(x0 + colw / 2, y - 0.04 * F, s, fontsize=15.5 * MF, color=INK, va="center",
                                    ha="center"), cbox))
                y -= 0.7 * F
            else:                                    # an equation with the hollow triangle beside it
                FIT.append((ax.text(x0 + colw * 0.36, y - 0.1 * F, s, fontsize=15.5 * MF, color=INK, va="center",
                                    ha="center"), cbox))
                cx, cy, r = x0 + colw - 0.95 * F, y - 0.2 * F, 0.27 * F
                pts = [(cx, cy + r), (cx - 0.87 * r, cy - 0.5 * r), (cx + 0.87 * r, cy - 0.5 * r)]
                ax.add_patch(Polygon(pts, closed=True, fill=False, ec=ROSE, lw=2.5))
                for (px, py), lab in zip(pts, "SDH"):
                    ax.plot(px, py, "o", color=ROSE, ms=7 * F)
                    ax.text(px + {"S": 0.0, "D": -0.17, "H": 0.17}[lab] * F, py + (0.17 if lab == "S" else -0.12) * F,
                            lab, fontsize=12 * F, weight="bold", color=ROSE, ha="center", va="center")
                ax.text(cx + 0.45 * F, cy, "hollow", fontsize=10.5 * F, color=DIM, ha="left", va="center")
                y -= 0.62 * F
        return y

    def panel(x0: float, top: float, w: float, h: float, head: str) -> tuple[float, float, float, float]:
        ax.add_patch(FancyBboxPatch((x0, top - h), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=ROW_BG, ec=TEAL, lw=2))
        cbox = (x0 + 0.08, x0 + w - 0.08, top - h + 0.08, top - 0.02)
        FIT.append((ax.text(x0 + 0.18, top - 0.32 * F, head, fontsize=16.5 * F * 0.92, weight="bold", color=TEAL,
                            va="center"), cbox))
        return cbox

    # --- crash course: a 2 x 2 grid, then the source current across the full width
    top0, gap = H - BAND - 0.35, 0.3
    colw = (W - 1.0 - gap) / 2
    sc_top = COL_BOT + SC_H
    hs = [(top0 - sc_top - 2 * gap) / 2 - ROW_SHIFT, (top0 - sc_top - 2 * gap) / 2 + ROW_SHIFT]
    for c, (head, items) in enumerate(COLUMNS):
        x0 = 0.5 + (c % 2) * (colw + gap)
        top = top0 - (c // 2) * (hs[0] + gap)
        boxh = hs[c // 2]
        cbox = panel(x0, top, colw, boxh, head)
        y = items_at(x0, colw, top - 0.82 * F, items, cbox)
        print(f"box {c + 1}: {y - (top - boxh):.2f} in spare")
    cbox = panel(0.5, sc_top, W - 1.0, SC_H, SOURCE_HEAD)
    for k, items in enumerate(SOURCE_COLS):
        y = items_at(0.5 + k * (colw + gap), colw, sc_top - 0.82 * F, items, cbox)
        print(f"box 5{'ab'[k]}: {y - COL_BOT:.2f} in spare")

    # --- transposed table, atop the diagram
    t = TABLE
    labels = ["Phenomenon", "Mathematical structure", "In the paper"]
    tx0, ty_top, lab_w = 0.5, TAB_TOP, LAB_W
    cw = CW
    row_h = ROW_H
    y = ty_top
    for r, (lab, row) in enumerate(zip(labels, t)):
        hgt = row_h[r]
        fc = TEAL if r == 0 else (HEAD_BG if r == 1 else "white")
        tc = "white" if r == 0 else INK
        ax.add_patch(Rectangle((tx0, y - hgt), lab_w, hgt, fc=TEAL, ec="white", lw=1.5))
        FIT.append((ax.text(tx0 + 0.12, y - hgt / 2, lab, fontsize=13.5 * TF, weight="bold", color="white", va="center"),
                    (tx0, tx0 + lab_w, y - hgt, y)))
        for k, cell in enumerate(row):
            x = tx0 + lab_w + k * cw
            ax.add_patch(Rectangle((x, y - hgt), cw, hgt, fc=fc, ec="#9fdcd2", lw=1.2))
            lines = TABLE_LINES[r][k]
            for li, line in enumerate(lines):
                FIT.append((ax.text(x + cw / 2, y - hgt / 2 + (len(lines) - 1) * 0.11 * TF - li * 0.22 * TF, line,
                        fontsize=(12 if r < 2 else 10.5) * TF, color=tc, ha="center", va="center",
                        weight="bold" if r == 0 else "normal", style="italic" if r == 2 else "normal"), (x + 0.04, x + cw - 0.04, y - hgt + 0.03, y - 0.03)))
        y -= hgt

    # --- frame for the diagram
    dx, dy, dw, dh = diag_box
    ax.add_patch(Rectangle((dx - 0.04, dy - 0.04), dw + 0.08, dh + 0.08, fill=False, ec=TEAL, lw=2))
    ax.text(W - 0.5, 0.33, "Exact checks: canonicalization/python/check_trilemma_quaternion.py (T1–T21); "
            "paper results cited by number.", fontsize=11 * 1.5, color=DIM, ha="right", va="center")


def main() -> None:
    diag, out = Path(sys.argv[1]), Path(sys.argv[2])
    dw = DIAG_W
    dh = dw * DIAG_H_PX / DIAG_W_PX
    px = dw * 72 / DIAG_W_PX                  # points per source pixel on the sheet
    dx = round((W - dw) / 2 * 72 / px) * px / 72   # whole source pixels from the page edge, so a
    dy = round(DIAG_Y * 72 / px) * px / 72            # render at 72/px dpi lands on the source grid
    fig = plt.figure(figsize=(W, H))
    draw(fig, (dx, dy, dw, dh))
    check_fit(fig)
    base = out.with_name(out.stem + "_base.pdf")
    fig.savefig(base)
    plt.close(fig)

    page = PdfReader(base).pages[0]
    dpage = PdfReader(diag).pages[0]
    box = dpage.mediabox
    s = dw * 72 / float(box.width)
    assert abs(float(box.height) * s - dh * 72) < 0.5, "diagram aspect differs from the slot"
    page.merge_transformed_page(dpage, Transformation().scale(s, s).translate(dx * 72, dy * 72))
    w = PdfWriter()
    w.add_page(page)
    w.compress_identical_objects()
    with open(out, "wb") as f:
        w.write(f)
    base.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main()
