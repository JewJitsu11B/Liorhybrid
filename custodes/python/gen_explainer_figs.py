"""Generate the explainer's torus figure (docs/explainer/fig_torus.tex) from the Lean data.

Everything drawn or printed is read from the Lean sources, not typed in:
  * vertices, edges and triangles of the 3x3 torus nerve (NonAbelianExamples.lean, `torus`);
  * the loops x, y (`torus_x`, `torus_y`) and the diagonal (`torus_xy`, NonAbelianLieExamples.lean);
  * the SU(2) transition matrices of the bundles `su2_g1`, `su2_g2` (exact Gaussian rationals),
    from which the Wilson loops tr(hol) around each loop are computed exactly, following
    `holQ`: step (b, true) uses g(a, b), step (b, false) uses g(b, a)^H; missing table entries are 1.
Vertex v sits at column v mod 3, row v div 3 (so x runs up a column, y along a row); the square's
opposite sides are identified. Usage: python3 gen_explainer_figs.py > ../docs/explainer/fig_torus.tex
check_explainer_figs.py regenerates the figure and fails if the committed file differs.
"""
import os
import re
from collections.abc import Iterable
from fractions import Fraction as F

ROOT = os.environ.get("CUSTODES_TARGET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
Q = r"⟨(-?\d+(?:/\d+)?), (-?\d+(?:/\d+)?)⟩"

C = tuple[F, F]                      # Gaussian rational re + i im
CMat = list[list[C]]
Pt = tuple[int, int]
Loop = list[tuple[int, bool]]


def read(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _search(pattern: str, text: str, flags: int = 0) -> re.Match[str]:
    m = re.search(pattern, text, flags)
    if m is None:
        raise ValueError(f"pattern not found in the Lean source: {pattern}")
    return m


def nerve() -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], dict[str, Loop]]:
    ex = read("lean/Custodes/Algebra/NonAbelianExamples.lean")
    m = _search(r"def torus : Nerve 9 := ⟨\[(.*?)\], \[(.*?)\]⟩", ex)
    edges = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", m.group(1))]
    tris = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"\((\d+), (\d+), (\d+)\)", m.group(2))]
    lie = read("lean/Custodes/Algebra/NonAbelianLieExamples.lean")
    loops: dict[str, Loop] = {}
    for name, src in (("torus_x", ex), ("torus_y", ex), ("torus_xy", lie)):
        body = _search(rf"def {name} : List \(Fin 9 × Bool\) := \[(.*?)\]", src).group(1)
        loops[name] = [(int(b), f == "true") for b, f in re.findall(r"\((\d+), (true|false)\)", body)]
    return edges, tris, loops


def table(name: str) -> dict[tuple[int, int], CMat]:
    lie = read("lean/Custodes/Algebra/NonAbelianLieExamples.lean")
    body = _search(rf"def {name}_tbl : .*?:=\n  \[(.*?)\]\n\n", lie, re.S).group(1)
    out: dict[tuple[int, int], CMat] = {}
    for u, w, b in re.findall(r"\(\((\d+), (\d+)\), !!\[(.*?)\]\)", body, re.S):
        out[(int(u), int(w))] = [[(F(a), F(c)) for a, c in re.findall(Q, row)] for row in str(b).split(";")]
    return out


def cmul(x: C, y: C) -> C:
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def cadd(x: C, y: C) -> C:
    return (x[0] + y[0], x[1] + y[1])


def mmul(A: CMat, B: CMat) -> CMat:
    n = len(A)
    return [[sum_c(cmul(A[i][k], B[k][j]) for k in range(n)) for j in range(n)] for i in range(n)]


def sum_c(it: Iterable[C]) -> C:
    r = (F(0), F(0))
    for v in it:
        r = cadd(r, v)
    return r


def eye(n: int) -> CMat:
    return [[(F(1), F(0)) if i == j else (F(0), F(0)) for j in range(n)] for i in range(n)]


def herm(A: CMat) -> CMat:
    n = len(A)
    return [[(A[j][i][0], -A[j][i][1]) for j in range(n)] for i in range(n)]


def wilson(tbl: dict[tuple[int, int], CMat], loop: Loop, n: int = 2) -> C:
    def g(a: int, b: int) -> CMat:
        return tbl.get((a, b), eye(n))  # Lean: lookup ... getD 1
    hol, a = eye(n), 0
    for b, f in loop:
        hol = mmul(hol, g(a, b) if f else herm(g(b, a)))
        a = b
    assert a == 0, "loop must close at vertex 0"
    return sum_c(hol[i][i] for i in range(n))


def fmt(z: C) -> str:
    re_, im_ = z
    assert im_ == 0, "SU(2) Wilson loops here are real"
    if re_.denominator == 1:
        return f"${re_.numerator}$"
    sign = "-" if re_ < 0 else ""
    return f"${sign}{abs(re_.numerator)}/{re_.denominator}$"


def pos(v: int) -> Pt:
    return (v % 3, v // 3)


def unwrap(tri: tuple[int, ...]) -> list[Pt]:
    """Place a triangle's vertices as a connected unit triangle inside the square [0,3]^2."""
    a = pos(tri[0])
    pts = [a]
    for v in tri[1:]:
        c, r = pos(v)
        best = min(((c + 3 * i, r + 3 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)),
                   key=lambda p: max(abs(p[0] - a[0]), abs(p[1] - a[1])))
        pts.append(best)
    for sx in (0, 3, -3):
        for sy in (0, 3, -3):
            sh = [(x + sx, y + sy) for x, y in pts]
            if all(0 <= x <= 3 and 0 <= y <= 3 for x, y in sh):
                return sh
    raise ValueError(f"cannot place triangle {tri}")


def loop_path(loop: Loop) -> list[Pt]:
    """Unwrapped polyline of a closed loop starting at vertex 0 = (0,0)."""
    p: Pt = (0, 0)
    pts: list[Pt] = [(0, 0)]
    for b, _ in loop:
        c, r = pos(b)
        p = min(((c + 3 * i, r + 3 * j) for i in (-1, 0, 1, 2) for j in (-1, 0, 1, 2)),
                key=lambda q: max(abs(q[0] - p[0]), abs(q[1] - p[1])))
        pts.append(p)
    return pts


def main() -> None:
    edges, tris, loops = nerve()
    g1, g2 = table("su2_g1"), table("su2_g2")
    rows = [(name, lab, wilson(g1, loops[name]), wilson(g2, loops[name]))
            for name, lab in (("torus_x", "$x$"), ("torus_y", "$y$"), ("torus_xy", "diagonal"))]
    seg: set[tuple[Pt, Pt]] = set()
    for t in tris:
        p = unwrap(t)
        for i in range(3):
            lo, hi = sorted((p[i], p[(i + 1) % 3]))
            seg.add((lo, hi))
    S = 1.0  # cm per lattice step
    out = ["% Generated by python/gen_explainer_figs.py from the Lean data; do not edit.",
           f"% nerve: 9 vertices, {len(edges)} edges, {len(tris)} triangles; loops and Wilson loops computed exactly.",
           r"\begin{tikzpicture}[x=%.1fcm,y=%.1fcm,font=\footnotesize]" % (S, S)]
    for (x1, y1), (x2, y2) in sorted(seg):
        out.append(rf"\draw[black!25] ({x1},{y1})--({x2},{y2});")
    out.append(r"\draw[black!60,dashed] (0,0) rectangle (3,3);")
    styles = {"torus_x": "blue!70!black", "torus_y": "red!70!black", "torus_xy": "green!45!black"}
    for name, colour in styles.items():
        pts = loop_path(loops[name])
        out.append(rf"\draw[{colour},line width=1.4pt,->] " + "--".join(f"({x},{y})" for x, y in pts) + ";")
    for v in range(9):
        c, r = pos(v)
        out.append(rf"\fill ({c},{r}) circle (1.6pt) node[below right=-1pt,black!70]{{\scriptsize {v}}};")
    out.append(r"\node[blue!70!black,left] at (0,1.5) {$x$};")
    out.append(r"\node[red!70!black,below] at (1.5,-0.25) {$y$};")
    out.append(r"\node[green!45!black,above left] at (3,3) {diagonal};")
    out.append(r"\node[right,align=left] at (3.6,1.5) {%")
    out.append(r"\begin{tabular}{@{}lcc@{}}")
    out.append(r"loop & $\mathrm{tr\,hol}(g_1)$ & $\mathrm{tr\,hol}(g_2)$\\\hline")
    for name, lab, w1, w2 in rows:
        out.append(rf"{lab} & {fmt(w1)} & {fmt(w2)}\\")
    out.append(r"\end{tabular}};")
    out.append(r"\end{tikzpicture}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
