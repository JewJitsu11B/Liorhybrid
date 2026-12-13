"""Windings of the chain from the joint constraints (Proposition 3.2 of the paper; checks W1-W16 as printed).

Exact integer / Fraction arithmetic on root systems and Cartan matrices.  Run: python3 strong_cp_windings.py

For each rung X of the forced chain (Proposition 2.2) the maximal compact subalgebra k and the noncompact part p
are read off a root-system model: k = rank + the roots of the subsystem, p = the remaining roots.
  * p consists of spinor weights of so(n) (all coordinates +-1/2 on the support of the so(n) roots);
  * Weyl: a chiral spinor exists iff n is even;
  * Bott / Majorana: the reality of the spinor of Spin(n) is that of Cl^even(0,n) = Cl(0,n-1), by (n-1) mod 8;
  * reality of the minimal representation of X: Frobenius-Schur from w0 and <lambda, 2 rho^vee>.
Characters: Hodge at the two steps that supply an orientation (G2: phi; Cl(1,8) -> Cl(1,9): omega), otherwise
spinor if p is a Weyl spinor, tensor otherwise.  Phases: Hodge 1pi, tensor 2pi, spinor 4pi.
"""
import itertools
import sys
from fractions import Fraction as Fr

from dataclasses import dataclass, field

import sympy as sp

Root = tuple[int, ...]
TOT: dict[str, int] = {"PASS": 0, "FAIL": 0}
NID: list[int] = [0]


def verdict(ok: bool) -> str:
    """pre: True
    post: __return__ == ("PASS" if ok else "FAIL")
    """
    return "PASS" if ok else "FAIL"


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


assert (verdict(True), verdict(False), exit_code(0), exit_code(1), exit_code(3)) == ("PASS", "FAIL", 0, 1, 1)  # harness self-test


def chk(name: str, ok: bool, note: str = "") -> None:
    v = verdict(ok); NID[0] += 1; TOT[v] += 1
    print(f"{v} W{NID[0]} {name}" + (f"  [{note}]" if note else ""))


def reflect(a: Root, b: Root) -> Root:
    """s_b(a) = a - 2 (a,b)/(b,b) b, in doubled coordinates (exact integers)"""
    num = 2 * sum(x * y for x, y in zip(a, b)); den = sum(y * y for y in b)
    assert num % den == 0
    return tuple(x - (num // den) * y for x, y in zip(a, b))


def is_root_system(R: list[Root]) -> bool:
    """distinct, nonzero, closed under negation and under every reflection s_b (b in R)"""
    S = set(R)
    return (len(S) == len(R) and all(any(a) for a in R) and all(tuple(-x for x in a) in S for a in R)
            and all(reflect(a, b) in S for a in R for b in R))


# ---------------------------------------------------------------- E8 roots, doubled coordinates (integers)
E8: list[Root] = []
for i, j in itertools.combinations(range(8), 2):
    for si, sj in itertools.product([2, -2], repeat=2):
        v = [0] * 8; v[i] = si; v[j] = sj; E8.append(tuple(v))
for sg in itertools.product([1, -1], repeat=8):
    if sg.count(-1) % 2 == 0: E8.append(sg)


def ip(a: Root, b: Root) -> int:
    """Inner product of doubled-coordinate vectors (divided by 4).

    pre: len(a) == len(b)
    post: __return__ == ip(b, a)
    """
    return sum(x * y for x, y in zip(a, b)) // 4


theta = (0, 0, 0, 0, 0, 0, 2, 2)          # e7 + e8
r2 = (2, 0, 0, 0, 0, 0, -2, 0)            # e1 - e7, <r2, theta> = -1
E7 = [a for a in E8 if ip(a, theta) == 0]
E6 = [a for a in E7 if ip(a, r2) == 0]
chk("root systems: |E8| = 240, |E7| = 126, |E6| = 72 (E6 = roots orthogonal to theta and r2); each closed under reflections",
    len(E8) == 240 and len(E7) == 126 and len(E6) == 72 and theta in E8 and r2 in E8 and ip(theta, r2) == -1
    and is_root_system(E8) and is_root_system(E7) and is_root_system(E6)
    and all(sum(x * x for x in a) == 8 for a in E8))


def split(R: list[Root]) -> tuple[list[Root], list[Root]]:
    """integer-coordinate roots (subsystem of D8) and the rest

    post: len(__return__[0]) + len(__return__[1]) == len(R)
    post: all(all(x % 2 == 0 for x in a) for a in __return__[0])
    post: not any(all(x % 2 == 0 for x in a) for a in __return__[1])
    """
    integ = [a for a in R if all(x % 2 == 0 for x in a)]
    return integ, [a for a in R if a not in integ]


def d_support(roots: list[Root]) -> list[int]:
    """support of the D_k part: coordinates used by roots of the form +-e_i+-e_j with both signs present"""
    S: set[int] = set()
    for a in roots:
        nz = [i for i, x in enumerate(a) if x]
        if len(nz) == 2:
            b = list(a); b[nz[1]] = -b[nz[1]]
            if tuple(b) in roots: S |= set(nz)
    return sorted(S)


# F4 in its own coordinates (doubled): long +-e_i+-e_j, short +-e_i, short (+-1/2)^4
F4: list[Root] = []
for i, j in itertools.combinations(range(4), 2):
    for si, sj in itertools.product([2, -2], repeat=2):
        v = [0] * 4; v[i] = si; v[j] = sj; F4.append(tuple(v))
for i in range(4):
    for s in (2, -2):
        v = [0] * 4; v[i] = s; F4.append(tuple(v))
for sg in itertools.product([1, -1], repeat=4): F4.append(sg)
chk("F4: 48 distinct roots, closed under reflections; 24 long (norm 2), 24 short (norm 1)",
    len(F4) == 48 and is_root_system(F4)
    and sorted(sum(x * x for x in a) for a in F4) == [4] * 24 + [8] * 24)

@dataclass
class Rung:
    n: int
    kdim: int
    p: list[Root]
    S: list[int]
    extra: int
    kfull: int = 0
    droots: int = 0


rungs: dict[str, Rung] = {}
# F4(-20): k = so(9) = B4 = integer-coordinate roots (32) + rank 4; p = the 16 half-integer roots
kF, pF = split(F4)
rungs["F4"] = Rung(n=9, kdim=len(kF) + 4, p=pF, S=[0, 1, 2, 3], extra=0)
for name, R, rank, extra in (("E6", E6, 6, 1), ("E7", E7, 7, 3), ("E8", E8, 8, 0)):
    k, p = split(R)
    S = d_support(k)
    dk = [a for a in k if set(i for i, x in enumerate(a) if x) <= set(S)]
    rungs[name] = Rung(n=2 * len(S), kdim=len(dk) + len(S) + extra, p=p, S=S, extra=extra,
                       kfull=len(k) + rank, droots=len(dk))
# expected: E6 k = so(10)+u(1) (40 roots + 5 + 1 = 46); E7 k = so(12)+su(2) (60 + 6 + 3 = 69); E8 k = so(16) (120)
chk("maximal compact subalgebras: so(9) [36], so(10)+u(1) [46], so(12)+su(2) [69], so(16) [120]",
    (rungs["F4"].kdim, rungs["E6"].kdim, rungs["E7"].kdim, rungs["E8"].kdim) == (36, 46, 69, 120)
    and (rungs["E6"].n, rungs["E7"].n, rungs["E8"].n) == (10, 12, 16)
    and all(rungs[x].kfull == rungs[x].kdim for x in ("E6", "E7", "E8")),
    "these are the maximal compacts of F4(-20), E6(-14), E7(-5), E8(8) (Knapp App. C)")
chk("noncompact parts: dim p = 16, 32, 64, 128 (= 52-36, 78-46, 133-69, 248-120)",
    [len(rungs[x].p) for x in ("F4", "E6", "E7", "E8")] == [16, 32, 64, 128])


def spinor_weights(p: list[Root], S: list[int]) -> bool:
    return all(abs(a[i]) == 1 for a in p for i in S)


chk("each p consists of spinor weights of so(n): every coordinate on the so(n) support is +-1/2",
    all(spinor_weights(rungs[x].p, rungs[x].S) for x in ("F4", "E6", "E7", "E8")))
# p as a set of so(n)-weights: number of distinct projections and their chirality (parity of minus signs)
proj = {x: [tuple(a[i] for i in rungs[x].S) for a in rungs[x].p] for x in rungs}
par = {x: {sum(1 for c in w if c < 0) % 2 for w in proj[x]} for x in rungs}
chk("E8: the 128 are one chirality of Spin(16) (one Weyl spinor)", len(set(proj["E8"])) == 128 and len(par["E8"]) == 1)
# E7: (32,2): for each su(2) weight the Spin(12) weights have one chirality
def su2(a: Root) -> int:
    """pre: len(a) == 8
    post: __return__ == -su2(tuple(-x for x in a))
    """
    return a[6] - a[7]


k7 = split(E7)[0]
so12 = [a for a in k7 if set(i for i, x in enumerate(a) if x) <= set(rungs["E7"].S)]
e7ok = (len(so12) == 60 and all(su2(a) == 0 for a in so12)
        and {su2(a) for a in rungs["E7"].p} == {2, -2}
        and all(len({sum(1 for i in rungs["E7"].S if a[i] < 0) % 2 for a in rungs["E7"].p if su2(a) == s}) == 1
                and len([a for a in rungs["E7"].p if su2(a) == s]) == 32 for s in {su2(a) for a in rungs["E7"].p}))
chk("E7: p = (32,2): su(2) commutes with so(12); for each su(2) weight, 32 weights of one Spin(12) chirality (Weyl)", e7ok)
def u1(a: Root) -> int:   # a u(1) direction orthogonal to the so(10)
    """pre: len(a) == 8
    post: __return__ == -u1(tuple(-x for x in a))
    """
    return a[0] + a[6] - a[7]


k6 = split(E6)[0]
e6ok = all(u1(a) == 0 for a in k6) and len({u1(a) for a in rungs["E6"].p}) == 2 and all(
    len({sum(1 for i in rungs["E6"].S if a[i] < 0) % 2 for a in rungs["E6"].p if u1(a) == q}) == 1
    and len([a for a in rungs["E6"].p if u1(a) == q]) == 16 for q in {u1(a) for a in rungs["E6"].p})
chk("E6: p = 16_q + 16bar_-q: u(1) centralises so(10); each u(1) charge carries 16 weights of one Spin(10) chirality (Weyl)", e6ok)
chk("F4: p = 16 = the full spinor of Spin(9) (n odd: no chirality, both parities occur)",
    len(set(proj["F4"])) == 16 and par["F4"] == {0, 1})


# ---------------------------------------------------------------- Bott: reality of spinors of compact Spin(n)
def cl0(m: int) -> str:  # Cl(0,m): m generators squaring to -1 (Lawson-Michelsohn Cl_m), type by m mod 8
    """Bott periodicity of the type of Cl(0, m).

    pre: m >= 0
    post: __return__ in ("R", "C", "H", "H+H", "R+R")
    post: __return__ == cl0(m + 8)
    post: (__return__ in ("H+H", "R+R")) == (m % 4 == 3)
    """
    return {0: "R", 1: "C", 2: "H", 3: "H+H", 4: "H", 5: "C", 6: "R", 7: "R+R"}[m % 8]


def spin_reality(n: int) -> str:  # irreducible spinors of Spin(n) are modules of Cl^even(0,n) = Cl(0,n-1)
    """pre: n >= 1
    post: __return__ in ("real", "complex", "quaternionic")
    post: __return__ == spin_reality(n + 8)
    post: (__return__ == "complex") == (n % 8 in (2, 6))
    """
    t = cl0(n - 1)
    return {"R": "real", "R+R": "real", "C": "complex", "H": "quaternionic", "H+H": "quaternionic"}[t]


bott = {x: spin_reality(rungs[x].n) for x in ("F4", "E6", "E7", "E8")}
# the standard table of spinor reality of Spin(n), n = 1..8 (Lawson-Michelsohn, Table I.4.3 / Thm I.5.12 read for Spin)
BOTT_TABLE = ["real", "complex", "quaternionic", "quaternionic", "quaternionic", "complex", "real", "real"]
chk("Bott: spinors of Spin(9), Spin(10), Spin(12), Spin(16) are real, complex, quaternionic, real (Majorana)",
    [bott[x] for x in ("F4", "E6", "E7", "E8")] == ["real", "complex", "quaternionic", "real"]
    and [spin_reality(m) for m in range(1, 17)] == BOTT_TABLE * 2,
    "Cl(0,n-1) type by (n-1) mod 8; full clock n = 1..16 checked")


# ---------------------------------------------------------------- Frobenius-Schur of the minimal representations
def cartan(typ: str) -> list[list[int]]:
    if typ == "G2": return [[2, -1], [-3, 2]]
    if typ == "F4": return [[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]]
    n = int(typ[1]); A = [[0] * n for _ in range(n)]
    for i in range(n): A[i][i] = 2
    links = [(0, 2), (2, 3), (3, 4), (1, 3)] + [(k, k + 1) for k in range(4, n - 1)]
    for i, j in links: A[i][j] = A[j][i] = -1
    return A


def pos_roots(A: list[list[int]]) -> list[Root]:
    n = len(A); simple = [tuple(int(i == k) for i in range(n)) for k in range(n)]
    roots: set[Root] = set(simple); frontier = list(simple)

    def pair(b: Root, i: int) -> int:   # <beta, alpha_i^vee>, A[k][i] = <alpha_k, alpha_i^vee>
        return sum(b[k] * A[k][i] for k in range(n))
    while frontier:
        new: list[Root] = []
        for b in frontier:
            for i in range(n):
                q = 0; c = list(b)
                while True:
                    c[i] -= 1
                    if tuple(c) in roots: q += 1
                    else: break
                p_ = q - pair(b, i)
                if p_ > 0:
                    nbl = list(b); nbl[i] += 1; nb = tuple(nbl)
                    if nb not in roots: roots.add(nb); new.append(nb)
        frontier = new
    return sorted(roots)


def sym_form(A: list[list[int]]) -> list[Fr]:
    n = len(A); d: list[Fr | None] = [None] * n; d[0] = Fr(1)
    for _ in range(n):
        for i in range(n):
            for j in range(n):
                dj = d[j]
                if A[i][j] and dj is not None and d[i] is None: d[i] = dj * Fr(A[i][j], A[j][i])
    out = [x for x in d if x is not None]
    assert len(out) == n
    return out  # (alpha_i, alpha_j) = A[i][j] d[j] / 2


def weyl_dim(A: list[list[int]], lam: list[int]) -> tuple[Fr, int]:
    n = len(A); d = sym_form(A); R = pos_roots(A)
    def ipr(b: Root, c: Root) -> Fr:
        return sum((b[i] * c[j] * Fr(A[i][j]) * d[j] / 2 for i in range(n) for j in range(n)), Fr(0))

    num = Fr(1); den = Fr(1)
    for b in R:
        bb = ipr(b, b)
        def cor(w: list[int], b: Root = b, bb: Fr = bb) -> Fr:
            return sum((Fr(w[k]) * b[k] * d[k] / bb for k in range(n)), Fr(0))
        num *= cor([l + 1 for l in lam]); den *= cor([1] * n)
    return num / den, len(R)


def w0_matrix_action(A: list[list[int]], lam: list[int]) -> list[int]:
    n = len(A); v = [1] * n; word: list[int] = []
    while any(x > 0 for x in v):
        i = next(k for k in range(n) if v[k] > 0)
        v = [v[j] - v[i] * A[i][j] for j in range(n)]; word.append(i)
    x = list(lam)
    for i in reversed(word): x = [x[j] - x[i] * A[i][j] for j in range(n)]
    return x


def fs_type(A: list[list[int]], lam: list[int]) -> str:
    n = len(A)
    if [-c for c in w0_matrix_action(A, lam)] != list(lam): return "complex"
    inv = sp_inv(A)
    c = [2 * sum(inv[i][j] for j in range(n)) for i in range(n)]  # 2 rho^vee in simple coroots: c = 2 A^{-1} 1
    h = sum((Fr(lam[i]) * c[i] for i in range(n)), Fr(0))
    assert h.denominator == 1
    return "real" if h % 2 == 0 else "quaternionic"


def sp_inv(A: list[list[int]]) -> list[list[Fr]]:
    return [[Fr(int(sp.fraction(x)[0]), int(sp.fraction(x)[1])) for x in row] for row in sp.Matrix(A).inv().tolist()]


minimal: dict[str, tuple[int, str, int]] = {}
fund: dict[str, list[int]] = {}
for typ in ("G2", "F4", "E6", "E7", "E8"):
    A = cartan(typ); n = len(A)
    best: tuple[Fr, list[int]] | None = None
    fd: list[int] = []
    for kk in range(n):
        lam = [int(i == kk) for i in range(n)]
        dm, _npos = weyl_dim(A, lam)
        assert dm.denominator == 1
        fd.append(int(dm))
        if best is None or dm < best[0]: best = (dm, lam)
    fund[typ] = sorted(fd)
    assert best is not None
    npos = len(pos_roots(A))
    minimal[typ] = (int(best[0]), fs_type(A, best[1]), 2 * npos + n)
chk("algebra dimensions from the Cartan matrices: 14, 52, 78, 133, 248",
    [minimal[t][2] for t in ("G2", "F4", "E6", "E7", "E8")] == [14, 52, 78, 133, 248])
FUND = {"G2": [7, 14], "F4": [26, 52, 273, 1274], "E6": [27, 27, 78, 351, 351, 2925],
        "E7": [56, 133, 912, 1539, 8645, 27664, 365750],
        "E8": [248, 3875, 30380, 147250, 2450240, 6696000, 146325270, 6899079264]}
chk("minimal representations (Weyl dimension formula): 7, 26, 27, 56, 248",
    [minimal[t][0] for t in ("G2", "F4", "E6", "E7", "E8")] == [7, 26, 27, 56, 248] and fund == FUND,
    "all fundamental representations checked against the standard tables")
chk("Frobenius-Schur: 7 real, 26 real, 27 complex, 56 quaternionic (pseudoreal), 248 real",
    [minimal[t][1] for t in ("G2", "F4", "E6", "E7", "E8")] == ["real", "real", "complex", "quaternionic", "real"])
chk("joint constraint: the Bott reality of the spinor in p equals the reality of the rung's minimal representation",
    all(bott[x] == minimal[x][1] for x in ("F4", "E6", "E7", "E8")))

# ---------------------------------------------------------------- characters and phases; uniqueness
steps = ["G2->F4", "F4->E6", "E6->E7", "E7->E8", "E8->E8xE8", "E8xE8->Cl(1,8)", "Cl(1,8)->Cl(1,9)"]
initiator = ["G2", "F4", "E6", "E7", "E8", "E8xE8", "Cl18"]
orientation: dict[str, bool] = {"G2": True, "Cl18": True}           # phi on Im O; omega / epsilon at the closing step
weyl = {x: rungs[x].n % 2 == 0 for x in ("F4", "E6", "E7", "E8")}
weyl["E8xE8"] = weyl["E8"]                          # one real Weyl 128 in each factor
weyl["G2"] = False                                  # G2 compact: p = 0
phase: dict[str, int] = {"Hodge": 1, "tensor": 2, "spinor": 4}


def admissible(x: str, ch: str) -> bool:
    """Definition 3.1 at one rung.

    pre: x in ("G2", "F4", "E6", "E7", "E8", "E8xE8", "Cl18")
    pre: ch in ("Hodge", "tensor", "spinor")
    post: sum(1 for c in ("Hodge", "tensor", "spinor") if admissible(x, c)) == 1
    post: (not __return__) or (ch == "Hodge") == (x in ("G2", "Cl18"))
    """
    if orientation.get(x, False): return ch == "Hodge"
    if ch == "Hodge": return False
    return ch == ("spinor" if weyl[x] else "tensor")


sols = [chars for chars in itertools.product(phase, repeat=7) if all(admissible(x, c) for x, c in zip(initiator, chars))]
chk("the definition, evaluated on all 3^7 = 2187 candidate assignments, admits one (consistency check; the definition decides each step separately)", len(sols) == 1)
got: tuple[str, ...] = sols[0] if sols else ()
chk("it is Hodge, tensor, spinor, spinor, spinor, spinor, Hodge: phases 1,2,4,4,4,4,1 pi, total 20 pi",
    got == ("Hodge", "tensor", "spinor", "spinor", "spinor", "spinor", "Hodge") and sum(phase[c] for c in got) == 20)
for s_, c in zip(steps, got): print(f"     {s_:18s} {c:7s} {phase[c]} pi")


def main() -> None:
    print(f"\nPASS={TOT['PASS']} FAIL={TOT['FAIL']}")
    sys.exit(exit_code(TOT["FAIL"]))


if __name__ == "__main__":
    main()
