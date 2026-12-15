"""Independent check of `lean/Custodes/Algebra/NonAbelianLieExamples.lean` (exact Fractions).

Reads every ℚ(i) matrix out of the Lean file and re-checks, in plain Fraction arithmetic (no sympy,
no code shared with the generator):
* every transition function, gauge value and conjugator is in SU(n): U U† = 1, det U = 1;
* flatness on all 18 torus triangles for g1, g2, g3;
* per-cycle conjugacy (x by 1, y by P) and the Wilson-loop values stated in `G_wilson`, which differ;
* g3 = h h† on every edge for the stated gauge; holonomies ≠ 1 where obstruction is claimed;
* trace invariance: tr(U X U†) = tr X for random products of the file's SU(n) matrices;
* planted bugs: a perturbed entry fails unitarity; a perturbed stated Wilson value is rejected.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import os
import random
import re
import sys
from collections.abc import Iterable
from fractions import Fraction as F
from pathlib import Path

_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
LEAN = _ROOT / "lean/Custodes/Algebra/NonAbelianLieExamples.lean"
BASE = _ROOT / "lean/Custodes/Algebra/NonAbelianExamples.lean"

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


# Gaussian rationals as (re, im) Fraction pairs
C = tuple[F, F]
Mat = list[list[C]]
Table = dict[tuple[int, int], Mat]
Loop = list[tuple[int, bool]]


def cm(a: C, b: C) -> C: return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def ca(a: C, b: C) -> C: return (a[0] + b[0], a[1] + b[1])
def cs(a: C, b: C) -> C: return (a[0] - b[0], a[1] - b[1])
def cj(a: C) -> C: return (a[0], -a[1])
Z, O = (F(0), F(0)), (F(1), F(0))


def found(m: re.Match[str] | None, what: str) -> re.Match[str]:
    if m is None:
        raise ValueError(f"{what} not found")
    return m


def mmul(A: Mat, B: Mat) -> Mat:
    n = len(A)
    return [[_sum(cm(A[i][k], B[k][j]) for k in range(n)) for j in range(n)] for i in range(n)]


def _sum(xs: Iterable[C]) -> C:
    s = Z
    for x in xs:
        s = ca(s, x)
    return s


def dag(A: Mat) -> Mat:
    n = len(A)
    return [[cj(A[j][i]) for j in range(n)] for i in range(n)]


def eye(n: int) -> Mat: return [[O if i == j else Z for j in range(n)] for i in range(n)]


def det(A: Mat) -> C:
    if len(A) == 2:
        return cs(cm(A[0][0], A[1][1]), cm(A[0][1], A[1][0]))
    a, b, c = A[0]
    return _sum([cm(a, cs(cm(A[1][1], A[2][2]), cm(A[1][2], A[2][1]))),
                 cm((-b[0], -b[1]), cs(cm(A[1][0], A[2][2]), cm(A[1][2], A[2][0]))),
                 cm(c, cs(cm(A[1][0], A[2][1]), cm(A[1][1], A[2][0])))])


def tr(A: Mat) -> C: return _sum(A[i][i] for i in range(len(A)))
def is_su(A: Mat) -> bool: return mmul(A, dag(A)) == eye(len(A)) and det(A) == O


QI = re.compile(r"⟨(-?\d+(?:/\d+)?), (-?\d+(?:/\d+)?)⟩")


def parse_mat(s: str) -> Mat:
    rows = s.split(";")
    return [[(F(a), F(b)) for a, b in QI.findall(r)] for r in rows]


src = LEAN.read_text(encoding="utf-8")
base = BASE.read_text(encoding="utf-8")


def table(name: str) -> Table:
    m = found(re.search(rf"def {name}_tbl : .*?:=\n  \[(.*?)\]\n\n", src, re.S), f"{name}_tbl")
    out: Table = {}
    for u, w, body in re.findall(r"\(\((\d+), (\d+)\), !!\[(.*?)\]\)", m.group(1), re.S):
        out[(int(u), int(w))] = parse_mat(body)
    return out


def loop(text: str, name: str) -> Loop:
    m = found(re.search(rf"def {name} : List \(Fin \d+ × Bool\) := \[(.*)\]$", text, re.M), name)
    return [(int(b), f == "true") for b, f in re.findall(r"\((\d+), (true|false)\)", m.group(1))]


def hol(g: Table, a: int, p: Loop, n: int) -> tuple[Mat, int]:
    out = eye(n)
    for b, f in p:
        out = mmul(out, g.get((a, b), eye(n)) if f else dag(g.get((b, a), eye(n))))
        a = b
    return out, a


def main() -> int:
    m = found(re.search(r"def torus : Nerve 9 := ⟨\[(.*?)\], \[(.*?)\]⟩", base), "torus nerve")
    E = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", m.group(1))]
    T = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"\((\d+), (\d+), (\d+)\)", m.group(2))]
    X, Y = loop(base, "torus_x"), loop(base, "torus_y")
    XY, C = loop(src, "torus_xy"), loop(base, "circle_loop")
    rng = random.Random(3)
    for name, n in (("su2", 2), ("su3", 3)):
        g1, g2, g3, gc = (table(f"{name}_{k}") for k in ("g1", "g2", "g3", "circle_g"))
        P = parse_mat(found(re.search(rf"def {name}_P : .*? := !!\[(.*?)\]", src), f"{name}_P").group(1))
        ok(f"{name}: tables cover all 27 edges", all(set(g) == set(E) for g in (g1, g2, g3)))
        allm = [M for g in (g1, g2, g3, gc) for M in g.values()] + [P]
        ok(f"{name}: all {len(allm)} matrices in SU({n})", all(is_su(M) for M in allm))
        for k, g in (("g1", g1), ("g2", g2), ("g3", g3)):
            ok(f"{name} {k} flat", all(mmul(g[(i, j)], g[(j, k_)]) == g[(i, k_)] for i, j, k_ in T))
        for p in (X, Y, XY):
            ok(f"{name}: loop closed", hol(g1, 0, p, n)[1] == 0)
        ok(f"{name}: x holonomies equal", hol(g1, 0, X, n)[0] == hol(g2, 0, X, n)[0])
        ok(f"{name}: y holonomies conjugate by P",
           mmul(P, hol(g1, 0, Y, n)[0]) == mmul(hol(g2, 0, Y, n)[0], P))
        ok(f"{name}: single-cycle Wilson loops agree",
           tr(hol(g1, 0, X, n)[0]) == tr(hol(g2, 0, X, n)[0]) and tr(hol(g1, 0, Y, n)[0]) == tr(hol(g2, 0, Y, n)[0]))
        w = found(re.search(rf"theorem {name}_wilson : \(holQ {name}_g1 0 torus_xy\)\.trace = (⟨.*?⟩) ∧\s*"
                            rf"\(holQ {name}_g2 0 torus_xy\)\.trace = (⟨.*?⟩)", src), f"{name}_wilson")
        t1, t2 = (parse_mat(w.group(k))[0][0] for k in (1, 2))
        ok(f"{name}: Wilson loop g1 = stated", tr(hol(g1, 0, XY, n)[0]) == t1)
        ok(f"{name}: Wilson loop g2 = stated", tr(hol(g2, 0, XY, n)[0]) == t2)
        ok(f"{name}: diagonal Wilson loops differ", t1 != t2)
        ok(f"{name}: g1 obstructed (x holonomy ≠ 1)", hol(g1, 0, X, n)[0] != eye(n))
        ok(f"{name}: circle holonomy ≠ 1", hol(gc, 0, C, n)[0] != eye(n) and hol(gc, 0, C, n)[1] == 0)
        hm = found(re.search(rf"theorem {name}_g3_trivial .*?\(hq := !\[(.*?)\]\)", src, re.S),
                   f"{name}_g3_trivial").group(1)
        hs = [parse_mat(b) for b in re.findall(r"!!\[(.*?)\]", hm)]
        ok(f"{name}: 9 gauge values in SU({n})", len(hs) == 9 and all(is_su(h) for h in hs))
        ok(f"{name}: g3 = h h† on every edge", all(g3[(i, j)] == mmul(hs[i], dag(hs[j])) for i, j in E))
        for _ in range(10):
            U = mmul(rng.choice(allm), rng.choice(allm))
            Xm = mmul(rng.choice(allm), rng.choice(allm))
            ok(f"{name}: tr(U X U†) = tr X", tr(mmul(mmul(U, Xm), dag(U))) == tr(Xm))
        bad = [row[:] for row in g1[E[3]]]
        bad[0][0] = ca(bad[0][0], (F(1, 7), F(0)))
        ok(f"{name}: planted perturbation not unitary", not is_su(bad))
        ok(f"{name}: planted wrong Wilson value rejected",
           tr(hol(g1, 0, XY, n)[0]) != ca(t1, (F(1, 1000), F(0))))
    print(f"PASS={npass} FAIL={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
