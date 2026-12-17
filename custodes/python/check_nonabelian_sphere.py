"""Independent check of `lean/Custodes/Algebra/NonAbelianSphere.lean` (exact, brute force).

Reads the octahedron nerve, its certificate and the torus candidate out of the Lean file, then:
* the octahedron nerve is the boundary of the cross-polytope: vertices ±e1, ±e2, ±e3 (0..5), an edge
  for every non-antipodal pair, a triangle for every octant, oriented by increasing vertex number;
* chi = 2 and b0 = 1, b1 = 0, b2 = 1 over Q (sympy ranks of the boundary matrices);
* the certificate, checked by an independent reimplementation: the tree is a spanning tree of the
  1-skeleton built in order (each edge attaches exactly one new vertex), each closing triangle is a
  triangle of the nerve containing the edge with its two other edges already handled, every edge
  is handled;
* brute force in S3 (permutations of {0,1,2}): backtracking over all 6^12 cochains with pruning on the
  triangle equations enumerates every cocycle; each one is gauge trivial, with h computed along the
  tree and checked on all 12 edges; the cocycle set equals the set {h_i h_j^-1} of all 6^6 gauges,
  of size 6^6 / 6 = 7776;
* the torus candidate is rejected by the same independent checker (and greedy closure of its tree
  stops with 11 edges left), the torus has b1 = 2;
* planted bugs: dropping a triangle from the nerve, dropping a closure from the certificate, dropping
  a tree edge, or misplacing a closing triangle each make the checker reject.
Prints PASS/FAIL counts; exits 1 on any FAIL.
"""
from __future__ import annotations

import ast
import os
import re
import sys
from collections.abc import Sequence
from itertools import permutations, product
from pathlib import Path
from typing import Any

import sympy as sp

_ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
LEAN = _ROOT / "lean/Custodes/Algebra/NonAbelianSphere.lean"
LEAN_EX = _ROOT / "lean/Custodes/Algebra/NonAbelianExamples.lean"

npass = nfail = 0


def ok(label: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print("FAIL", label)


# ---- parsing --------------------------------------------------------------------------------------
Edge = tuple[int, int]
Tri = tuple[int, int, int]
Cert = tuple[int, list[Edge], list[tuple[Edge, Tri]]]     # root, tree, closes
Perm = tuple[int, ...]


def found(m: re.Match[str] | None, what: str) -> re.Match[str]:
    if m is None:
        raise ValueError(f"{what} not found")
    return m


def lit(s: str) -> Any:  # ast.literal_eval: the value's type is whatever the Lean text spells
    return ast.literal_eval(s.strip())


def parse_nerve(text: str, name: str, n: int) -> tuple[list[Edge], list[Tri]]:
    m = found(re.search(rf"def {name} : Nerve {n} := ⟨(\[.*?\]), (\[.*?\])⟩", text), name)
    E: list[Edge] = lit(m.group(1))
    T: list[Tri] = lit(m.group(2))
    return E, T


def parse_cert(text: str, name: str, n: int) -> Cert:
    m = found(re.search(rf"def {name} : SCCert {n} where\n  root := (\d+)\n  tree := (\[.*?\])\n"
                        rf"  closes := (\[.*?\])\n", text), name)
    tree: list[Edge] = lit(m.group(2))
    closes: list[tuple[Edge, Tri]] = lit(m.group(3))
    return int(m.group(1)), tree, closes


# ---- independent certificate checker ----------------------------------------------------------------
def sides(t: Tri) -> list[Edge]:
    i, j, k = t
    return [(i, j), (j, k), (i, k)]


def check_cert(n: int, E: list[Edge], T: list[Tri], cert: Cert) -> bool:
    root, tree, closes = cert
    Es, Ts = set(E), set(T)
    reached = {root}
    for (a, b) in tree:
        if (a, b) not in Es:
            return False
        if (a in reached) == (b in reached):          # must attach exactly one new vertex
            return False
        reached |= {a, b}
    if reached != set(range(n)):
        return False
    handled = set(tree)
    for (e, t) in closes:
        if t not in Ts or e not in sides(t):
            return False
        if any(s not in handled for s in sides(t) if s != e):
            return False
        handled.add(e)
    return Es <= handled


def greedy_left(E: list[Edge], T: list[Tri], tree: list[Edge]) -> list[Edge]:
    H = set(tree)
    changed = True
    while changed:
        changed = False
        for t in T:
            miss = [s for s in sides(t) if s not in H]
            if len(miss) == 1:
                H.add(miss[0])
                changed = True
    return [e for e in E if e not in H]


# ---- homology over Q ------------------------------------------------------------------------------
def betti(n: int, E: list[Edge], T: list[Tri]) -> tuple[int, int, int]:
    d1 = sp.zeros(n, len(E))
    for c, (a, b) in enumerate(E):
        d1[a, c], d1[b, c] = -1, 1
    d2 = sp.zeros(len(E), len(T))
    idx = {e: c for c, e in enumerate(E)}
    for c, (i, j, k) in enumerate(T):
        d2[idx[(j, k)], c] += 1
        d2[idx[(i, k)], c] -= 1
        d2[idx[(i, j)], c] += 1
    ok("d1 d2 = 0", d1 * d2 == sp.zeros(n, len(T)))
    r1, r2 = d1.rank(), d2.rank()
    return n - r1, len(E) - r1 - r2, len(T) - r2


# ---- S3 ---------------------------------------------------------------------------------------------
S3: list[Perm] = list(permutations(range(3)))
ONE: Perm = (0, 1, 2)


def mul(f: Perm, g: Perm) -> Perm:
    return tuple(f[g[x]] for x in range(3))


def inv(f: Perm) -> Perm:
    out = [0, 0, 0]
    for x in range(3):
        out[f[x]] = x
    return tuple(out)


def all_cocycles(E: list[Edge], T: list[Tri], first: Sequence[Edge] = ()) -> list[dict[Edge, Perm]]:
    """Backtracking over all G^|E| cochains; a triangle is tested as soon as its 3 edges are set.
    The edges in `first` are assigned first (only the search order, not the search space, changes)."""
    order = list(dict.fromkeys([e for e in first if e in E] + list(E)))
    idx = {e: c for c, e in enumerate(order)}
    ready: list[list[Tri]] = [[] for _ in order]       # triangles whose last edge (in `order`) is order[c]
    for t in T:
        ready[max(idx[s] for s in sides(t))].append(t)
    out: list[dict[Edge, Perm]] = []
    val: dict[Edge, Perm] = {}

    def go(c: int) -> None:
        if c == len(order):
            out.append(dict(val))
            return
        for x in S3:
            val[order[c]] = x
            if all(mul(val[(t[0], t[1])], val[(t[1], t[2])]) == val[(t[0], t[2])] for t in ready[c]):
                go(c + 1)
        del val[order[c]]

    go(0)
    return out


def gauge_from_tree(g: dict[Edge, Perm], root: int, tree: list[Edge]) -> dict[int, Perm]:
    h = {root: ONE}
    for (a, b) in tree:           # g a b = h a h b^-1
        if a in h:
            h[b] = mul(inv(g[(a, b)]), h[a])
        else:
            h[a] = mul(g[(a, b)], h[b])
    return h


def main() -> None:
    src = LEAN.read_text()
    OCT_E, OCT_T = parse_nerve(src, "octahedron", 6)
    OCT_C = parse_cert(src, "octahedron_cert", 6)
    TOR_E, TOR_T = parse_nerve(LEAN_EX.read_text(), "torus", 9)
    TOR_C = parse_cert(src, "torus_candidate", 9)


    ok("S3 has 6 elements and is nonabelian", len(S3) == 6 and any(mul(a, b) != mul(b, a) for a in S3 for b in S3))


    # ---- octahedron -------------------------------------------------------------------------------------
    pos = {0: (1, 0, 0), 1: (-1, 0, 0), 2: (0, 1, 0), 3: (0, -1, 0), 4: (0, 0, 1), 5: (0, 0, -1)}
    def antip(a: int, b: int) -> bool:
        return all(x == -y for x, y in zip(pos[a], pos[b]))
    ok("octahedron edges = non-antipodal pairs, increasing",
       sorted(OCT_E) == [(a, b) for a in range(6) for b in range(a + 1, 6) if not antip(a, b)]
       and len(OCT_E) == 12)
    ok("octahedron triangles = octants, increasing",
       sorted(OCT_T) == sorted(product((0, 1), (2, 3), (4, 5))) and len(OCT_T) == 8)
    ok("octahedron well formed", all(s in set(OCT_E) for t in OCT_T for s in sides(t)))
    b = betti(6, OCT_E, OCT_T)
    ok("octahedron chi = 2", 6 - len(OCT_E) + len(OCT_T) == 2)
    ok(f"octahedron betti (1,0,1) got {b}", b == (1, 0, 1))
    ok("octahedron certificate accepted", check_cert(6, OCT_E, OCT_T, OCT_C))
    ok("octahedron tree has n-1 edges", len(OCT_C[1]) == 5)
    ok("octahedron greedy closure of the tree covers all edges", greedy_left(OCT_E, OCT_T, OCT_C[1]) == [])

    ORDER = OCT_C[1] + [e for e, _ in OCT_C[2]]
    cocs = all_cocycles(OCT_E, OCT_T, ORDER)
    ok(f"octahedron: {len(cocs)} S3 cocycles = 6^5", len(cocs) == 6 ** 5)
    ntriv = 0
    for g in cocs:
        h = gauge_from_tree(g, OCT_C[0], OCT_C[1])
        if len(h) == 6 and all(g[(a, b_)] == mul(h[a], inv(h[b_])) for (a, b_) in OCT_E):
            ntriv += 1
    ok(f"octahedron: every S3 cocycle gauge trivial ({ntriv}/{len(cocs)})", ntriv == len(cocs))
    gauged = {tuple(mul(hh[a], inv(hh[b_])) for (a, b_) in OCT_E) for hh in product(S3, repeat=6)}
    ok("octahedron: cocycles = {h_i h_j^-1} exactly",
       gauged == {tuple(g[e] for e in OCT_E) for g in cocs} and len(gauged) == 6 ** 6 // 6)

    # ---- torus contrast ---------------------------------------------------------------------------------
    ok("torus betti (1,2,1)", betti(9, TOR_E, TOR_T) == (1, 2, 1))
    ok("torus candidate rejected", not check_cert(9, TOR_E, TOR_T, TOR_C))
    ok("torus: greedy closure of the candidate tree leaves 11 edges",
       len(greedy_left(TOR_E, TOR_T, TOR_C[1])) == 11)

    # ---- planted bugs ----------------------------------------------------------------------------------
    root, tree, closes = OCT_C
    ok("planted: nerve without (1,2,4) rejected",
       not check_cert(6, OCT_E, [t for t in OCT_T if t != (1, 2, 4)], OCT_C))
    ok("planted: certificate without last closure rejected",
       not check_cert(6, OCT_E, OCT_T, (root, tree, closes[:-1])))
    ok("planted: certificate without tree edge (1,2) rejected",
       not check_cert(6, OCT_E, OCT_T, (root, tree[:-1], closes)))
    ok("planted: closures out of order rejected",
       not check_cert(6, OCT_E, OCT_T, (root, tree, closes[::-1])))
    ok("planted: closure with wrong triangle rejected",
       not check_cert(6, OCT_E, OCT_T, (root, tree, [((2, 4), (0, 3, 4))] + closes[1:])))
    # sanity of the brute force: without triangle (1,2,4) and (1,3,4) a nontrivial S3 cocycle appears
    T2 = [t for t in OCT_T if t not in ((1, 2, 4), (1, 3, 4))]
    ok("planted: 2 triangles removed -> b1 = 1 and more cocycles than gauges",
       betti(6, OCT_E, T2)[1] == 1 and len(all_cocycles(OCT_E, T2, ORDER)) > 6 ** 5)

    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
