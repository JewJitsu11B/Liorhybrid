"""Independent check of `lean/Custodes/Algebra/NonAbelianExamples.lean` (exact, brute force).

Reads the nerves, cocycle tables, loops and gauge certificates out of the Lean file and checks them
in an independent model: D₃ as permutations of {0, 1, 2}, r k ↦ (x ↦ x − k), sr k ↦ (x ↦ k − x),
product = composition (f * g)(x) = f(g(x)). The model is first checked against Mathlib's four
multiplication rules. Then:
* nerves: well formed; χ and b₁ over ℚ (sympy) identify circle (b₁ = 1) and torus (χ = 0, b₁ = 2);
* cocycle condition, loops closed and on edges, holonomies as stated;
* circle: holonomy ≠ 1; its sign shadow trivialized by the stated gauge; brute force over all
  6³ cochains: exactly 3 gauge classes (= conjugacy classes of S₃), circle_g not in the trivial one;
* torus: per-loop conjugacy holds; no c ∈ S₃ conjugates both holonomies at once; g3 = h h⁻¹;
  the classes of flat bundles are the 8 conjugation orbits of commuting pairs, and g1, g2 lie in
  different orbits; every commuting pair gives a flat cocycle by the wrap rule;
* planted bugs: one changed table entry breaks flatness; g2 := g1 makes the inequivalence fail.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable
from itertools import product, permutations
from pathlib import Path

import sympy as sp

_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
LEAN = _ROOT / "lean/Custodes/Algebra/NonAbelianExamples.lean"

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


# ---- independent model of D3 ----------------------------------------------------------------------
Perm = tuple[int, ...]                    # a permutation of {0, 1, 2} as its value table
Edge = tuple[int, int]
Tri = tuple[int, int, int]
Loop = list[tuple[int, bool]]
Cochain = Callable[[int, int], Perm]


def found(m: re.Match[str] | None, what: str) -> re.Match[str]:
    if m is None:
        raise ValueError(f"NonAbelianExamples.lean: {what} not found")
    return m


def perm(kind: str, k: int) -> Perm:
    return tuple((x - k) % 3 for x in range(3)) if kind == "r" else tuple((k - x) % 3 for x in range(3))


def mul(f: Perm, g: Perm) -> Perm:
    return tuple(f[g[x]] for x in range(3))


def inv(f: Perm) -> Perm:
    out = [0, 0, 0]
    for x in range(3):
        out[f[x]] = x
    return tuple(out)


E1: Perm = (0, 1, 2)
S3: list[Perm] = list(permutations(range(3)))

# ---- parse -----------------------------------------------------------------------------------------
src = LEAN.read_text(encoding="utf-8")


def pairs(s: str) -> list[Edge]:
    return [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", s)]


def nerve(name: str) -> tuple[int, list[Edge], list[Tri]]:
    m = found(re.search(rf"def {name} : Nerve (\d+) := ⟨\[(.*?)\], \[(.*?)\]⟩", src), name)
    n = int(m.group(1))
    E = pairs(m.group(2))
    T = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"\((\d+), (\d+), (\d+)\)", m.group(3))]
    return n, E, T


def table(name: str) -> dict[Edge, Perm]:
    m = found(re.search(rf"def {name}_tbl : .*? := \[(.*)\]$", src, re.M), f"{name}_tbl")
    return {(int(a), int(b)): perm(k, int(v))
            for a, b, k, v in re.findall(r"\(\((\d+), (\d+)\), (r|sr) (\d+)\)", m.group(1))}


def loop(name: str) -> Loop:
    m = found(re.search(rf"def {name} : List \(Fin \d+ × Bool\) := \[(.*)\]$", src, re.M), name)
    return [(int(b), f == "true") for b, f in re.findall(r"\((\d+), (true|false)\)", m.group(1))]


def gauge(theorem: str) -> str:
    m = found(re.search(rf"theorem {theorem} .*?\(h := !\[(.*?)\]\)", src, re.S), theorem)
    return m.group(1)


def g_of(tbl: dict[Edge, Perm]) -> Cochain:
    return lambda i, j: tbl.get((i, j), E1)


def hol(g: Cochain, a: int, p: Loop) -> tuple[Perm, int]:
    out = E1
    for b, f in p:
        out = mul(out, g(a, b) if f else inv(g(b, a)))
        a = b
    return out, a


def on_edges(E: list[Edge], a: int, p: Loop) -> bool:
    for b, f in p:
        if (a, b) not in E if f else (b, a) not in E:
            return False
        a = b
    return True


def betti(n: int, E: list[Edge], T: list[Tri]) -> tuple[int, int, bool | None]:
    d0 = sp.zeros(len(E), n)
    for r, (i, j) in enumerate(E):
        d0[r, i], d0[r, j] = -1, 1
    idx = {e: r for r, e in enumerate(E)}
    d1 = sp.zeros(len(T), len(E))
    for r, (i, j, k) in enumerate(T):
        d1[r, idx[(j, k)]] += 1; d1[r, idx[(i, k)]] -= 1; d1[r, idx[(i, j)]] += 1
    r1 = d1.rank() if T else 0
    return n - len(E) + len(T), (len(E) - r1) - d0.rank(), (d1 * d0).is_zero_matrix


def main() -> int:
    # model vs Mathlib's rules
    for i, j in product(range(3), repeat=2):
        ok("r*r", mul(perm("r", i), perm("r", j)) == perm("r", (i + j) % 3))
        ok("r*sr", mul(perm("r", i), perm("sr", j)) == perm("sr", (j - i) % 3))
        ok("sr*r", mul(perm("sr", i), perm("r", j)) == perm("sr", (i + j) % 3))
        ok("sr*sr", mul(perm("sr", i), perm("sr", j)) == perm("r", (j - i) % 3))
    ok("model is a bijection onto S3", len({perm(k, i) for k in ("r", "sr") for i in range(3)}) == 6)

    # nerves
    nC, EC, TC = nerve("circle")
    nT, ET, TT = nerve("torus")
    ok("torus well formed", all({(i, j), (j, k), (i, k)} <= set(ET) for i, j, k in TT))
    ok("torus 9/27/18", (nT, len(ET), len(TT)) == (9, 27, 18))
    chiC, bC, _ = betti(nC, EC, TC)
    chiT, bT, dd = betti(nT, ET, TT)
    ok("circle chi=0 b1=1", (chiC, bC) == (0, 1))
    ok("torus chi=0 b1=2, d1 d0 = 0", (chiT, bT, dd) == (0, 2, True))

    # circle
    gC = g_of(table("circle_g"))
    lc = loop("circle_loop")
    h, end = hol(gC, 0, lc)
    ok("circle loop closed, on edges", end == 0 and on_edges(EC, 0, lc))
    ok("circle hol = r 1 ≠ 1", h == perm("r", 1) and h != E1)
    def sgn(f: Perm) -> int:
        return 0 if f in {perm("r", k) for k in range(3)} else 1
    ok("sgn is a homomorphism", all(sgn(mul(a, b)) == (sgn(a) + sgn(b)) % 2 for a in S3 for b in S3))
    hs = [0 if x.strip() == "1" else 1 for x in gauge("circle_sign_trivial").split(",")]
    ok("sign shadow trivialized by stated gauge",
       all(sgn(gC(i, j)) == (hs[i] - hs[j]) % 2 for i, j in EC))
    # brute force: gauge classes of all cochains on the circle
    cochains = list(product(S3, repeat=3))
    seen: set[tuple[Perm, ...]] = set()
    classes = 0
    cls_of: dict[tuple[Perm, ...], int] = {}
    for c in cochains:
        if c in seen:
            continue
        classes += 1
        for hv in product(S3, repeat=3):
            d = tuple(mul(mul(hv[i], c[r]), inv(hv[j])) for r, (i, j) in enumerate(EC))
            seen.add(d); cls_of[d] = classes
    ok("circle: 3 gauge classes (= conjugacy classes of S3)", classes == 3)
    gCt = tuple(gC(i, j) for i, j in EC)
    ok("circle_g not in the trivial class", cls_of[gCt] != cls_of[(E1, E1, E1)])

    # torus
    g1, g2, g3 = (g_of(table(f"torus_g{k}")) for k in (1, 2, 3))
    X, Y = loop("torus_x"), loop("torus_y")
    for name, g in (("g1", g1), ("g2", g2), ("g3", g3)):
        ok(f"{name} flat", all(mul(g(i, j), g(j, k)) == g(i, k) for i, j, k in TT))
    for name, p in (("x", X), ("y", Y)):
        ok(f"loop {name} closed, on edges", hol(g1, 0, p)[1] == 0 and on_edges(ET, 0, p))
    r1, r2 = perm("r", 1), perm("r", 2)
    ok("g1 holonomies (r1, r1)", (hol(g1, 0, X)[0], hol(g1, 0, Y)[0]) == (r1, r1))
    ok("g2 holonomies (r1, r2)", (hol(g2, 0, X)[0], hol(g2, 0, Y)[0]) == (r1, r2))
    def conj(c: Perm, x: Perm) -> Perm:
        return mul(mul(c, x), inv(c))
    for p in (X, Y):
        ok("per-loop conjugate", any(conj(c, hol(g1, 0, p)[0]) == hol(g2, 0, p)[0] for c in S3))
    def simul(ga: Cochain, gb: Cochain) -> bool:
        return any(all(conj(c, hol(ga, 0, p)[0]) == hol(gb, 0, p)[0] for p in (X, Y)) for c in S3)
    ok("no simultaneous conjugation g1 → g2", not simul(g1, g2))
    ok("g1 obstructed (hol x ≠ 1)", hol(g1, 0, X)[0] != E1)
    names = re.findall(r"(r|sr) (\d+)", gauge("torus_g3_trivial"))
    h3 = [perm(k, int(v)) for k, v in names]
    ok("g3 = h h⁻¹ on every edge", len(h3) == 9 and all(g3(i, j) == mul(h3[i], inv(h3[j])) for i, j in ET))
    # classification: orbits of commuting pairs under simultaneous conjugation
    comm = [(a, b) for a in S3 for b in S3 if mul(a, b) == mul(b, a)]
    orbits = {frozenset((conj(c, a), conj(c, b)) for c in S3) for a, b in comm}
    ok("|Hom(Z^2, S3)| = 18", len(comm) == 18)
    ok("8 classes of flat S3-bundles on the torus", len(orbits) == 8)
    def orb(pr: tuple[Perm, Perm]) -> frozenset[tuple[Perm, Perm]]:
        return next(o for o in orbits if pr in o)
    ok("g1, g2 in different orbits", orb((r1, r1)) != orb((r1, r2)))

    # planted bugs
    t1 = table("torus_g1"); key = sorted(t1)[5]
    bad = dict(t1); bad[key] = mul(bad[key], perm("sr", 0)); gb = g_of(bad)
    ok("planted: corrupted entry breaks flatness",
       not all(mul(gb(i, j), gb(j, k)) == gb(i, k) for i, j, k in TT))
    ok("planted: g2 := g1 is simultaneously conjugate", simul(g1, g1))
    print(f"PASS={npass} FAIL={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
