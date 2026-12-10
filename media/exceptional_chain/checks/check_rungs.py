"""Exact SymPy checks for the E-series extension of the exceptional-chain video.

R1      E8 root system: 240 roots, all of squared length 2, inner products in {-2,-1,0,1,2}.
R2-R4   E6, E7, E8 restricted to the G2 Cartan plane (x1+x2+x3 = 0 in span(e1,e2,e3)):
        roots per long tip, per short inner point, and at the origin are (1,9,12), (1,15,30), (1,27,72).
R5      E8 x E8 with the diagonal G2: (2,54,144).
R6      projected squared lengths are exactly 2 (long) and 2/3 (short): ratio sqrt3 at every rung.
R7      branching dimensions: 52 = 14+5*7+3, 78 = 14+7*8+8, 133 = 14+7*14+21, 248 = 14+7*26+52,
        and the counts follow: short = 1 + partner of the 7, origin = 2 + partner + centraliser - rank.
R8      paper decompositions: 78 = 52+26, 133 = 78+1+27+27, 248 = 133+3+2*56 = 120+128, 496 = 2*248.
R9      windings (pi): steps 1,2,4,4,4,1; cumulative on arrival 1,3,7,11,15,16.
R10     Higgs coset: dim E7/E6 = 55 and 28 = 56/2.
R11     Clifford dimensions: dim Cl(1,8) = 512 = 2*16^2, dim Cl(1,9) = 1024 = 32^2.
Exits non-zero on any failure.
"""
import itertools
import sys
from collections import Counter

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


half = sp.Rational(1, 2)
roots: list[tuple[sp.Expr, ...]] = []
for i, j in itertools.combinations(range(8), 2):
    for s, t in itertools.product((1, -1), repeat=2):
        v = [sp.Integer(0)] * 8
        v[i], v[j] = sp.Integer(s), sp.Integer(t)
        roots.append(tuple(v))
for sg in itertools.product((half, -half), repeat=8):
    if sum(1 for x in sg if x < 0) % 2 == 0:
        roots.append(tuple(sg))


def dot(a: tuple, b: tuple) -> sp.Expr:
    return sp.Add(*[x * y for x, y in zip(a, b)])


ips = {dot(a, b) for a, b in itertools.combinations(roots, 2)}
check("R1", "E8: 240 roots, |r|^2 = 2, inner products in {-2,-1,0,1,2}",
      len(roots) == 240 and all(dot(r, r) == 2 for r in roots) and ips <= {-2, -1, 0, 1, 2})

A = (0, 0, 0, 0, 0, 0, 1, 1)
B = (0, 0, 0, 0, 0, 1, -1, 0)
E8 = roots
E7 = [r for r in E8 if dot(r, A) == 0]
E6 = [r for r in E7 if dot(r, B) == 0]


def proj(r: tuple) -> tuple:
    m = (r[0] + r[1] + r[2]) / 3
    return (r[0] - m, r[1] - m, r[2] - m)


def counts(rs: list) -> tuple[tuple[int, int, int], set]:
    pts = Counter(proj(r) for r in rs)
    sq = {p: sp.Add(*[x * x for x in p]) for p in pts}
    tips = [p for p in pts if sq[p] == 2]
    inner = [p for p in pts if sq[p] == sp.Rational(2, 3)]
    zero = [p for p in pts if sq[p] == 0]
    assert len(tips) == 6 and len(inner) == 6 and len(zero) == 1 and len(pts) == 13
    t = {pts[p] for p in tips}
    s_ = {pts[p] for p in inner}
    assert len(t) == 1 and len(s_) == 1
    return (t.pop(), s_.pop(), pts[zero[0]]), set(sq.values())


c6, l6 = counts(E6)
c7, l7 = counts(E7)
c8, l8 = counts(E8)
check("R2", f"E6 ({len(E6)} roots) on the G2 plane: {c6}", len(E6) == 72 and c6 == (1, 9, 12))
check("R3", f"E7 ({len(E7)} roots) on the G2 plane: {c7}", len(E7) == 126 and c7 == (1, 15, 30))
check("R4", f"E8 ({len(E8)} roots) on the G2 plane: {c8}", len(E8) == 240 and c8 == (1, 27, 72))
c88 = tuple(2 * x for x in c8)
check("R5", f"E8 x E8, diagonal G2: {c88}, total {6 * c88[0] + 6 * c88[1] + c88[2]}",
      c88 == (2, 54, 144) and 6 * c88[0] + 6 * c88[1] + c88[2] == 480)
check("R6", "projected squared lengths {0, 2/3, 2}; long/short = sqrt3",
      l6 == l7 == l8 == {0, sp.Rational(2, 3), 2} and sp.sqrt(sp.Integer(2) / sp.Rational(2, 3)) == sp.sqrt(3))

# (dim, partner of the 7, centraliser dim, rank) for G2 x centraliser
br = {"F4": (52, 5, 3, 4), "E6": (78, 8, 8, 6), "E7": (133, 14, 21, 7), "E8": (248, 26, 52, 8)}
exp = {"F4": (1, 6, 6), "E6": c6, "E7": c7, "E8": c8}
ok7 = all(d == 14 + 7 * p + z and exp[k] == (1, 1 + p, 2 + p + z - rk) for k, (d, p, z, rk) in br.items())
check("R7", "branchings under G2 x {SU2, SU3, Sp6, F4} give the dimensions and the counts", ok7)
check("R8", "78 = 52+26, 133 = 78+1+27+27, 248 = 133+3+2*56 = 120+128, 496 = 2*248",
      78 == 52 + 26 and 133 == 78 + 1 + 27 + 27 and 248 == 133 + 3 + 2 * 56 == 120 + 128 and 496 == 2 * 248)
steps = [1, 2, 4, 4, 4, 1]
cum = [sum(steps[:k + 1]) for k in range(len(steps))]
check("R9", f"windings (pi) {steps}, cumulative {cum}", cum == [1, 3, 7, 11, 15, 16])
check("R10", "dim E7/E6 = 55, 28 = 56/2", 133 - 78 == 55 and sp.Rational(56, 2) == 28)
check("R11", "dim Cl(1,8) = 2^9 = 2*16^2, dim Cl(1,9) = 2^10 = 32^2",
      2 ** 9 == 2 * 16 ** 2 == 512 and 2 ** 10 == 32 ** 2 == 1024)

print(f"{'ALL PASS' if bad == 0 else f'{bad} FAILED'}")
sys.exit(1 if bad else 0)
