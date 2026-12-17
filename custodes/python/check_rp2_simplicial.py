#!/usr/bin/env python3
"""Independent check of lean/Custodes/Matrix/RP2Simplicial.lean (exact arithmetic, sympy).

Matrices are parsed from the Lean file, not taken from the generator. Boundary maps are recomputed
here from the triangle list written in the Lean module doc, which must be the minimal 6-vertex ℝP²:
a closed simplicial surface (every vertex link one cycle), χ = 1, non-orientable. Then:
δ¹δ⁰ = 0; U, V unimodular with the stated inverses; U δ¹ V = diag(d); d agrees with sympy's SNF;
the all-ones list is rejected; (δ⁰ W) agrees with V on columns j ≥ len d; H² = ℤ/2 (ranks and
torsion); H¹ = 0 over ℤ (rank ker δ¹ = rank δ⁰ and coker δ⁰ torsion-free, so im δ⁰ is saturated);
H₁ = ℤ/2 from ∂₂ (universal coefficients). Prints PASS=<n> FAIL=<m>; exit 0 iff FAIL=0."""
import ast
import itertools
import os
import re
import sys
from pathlib import Path

import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from sympy.polys.domains import ZZ

ROOT = Path(os.environ["CUSTODES_TARGET_ROOT"]) if "CUSTODES_TARGET_ROOT" in os.environ \
    else Path(__file__).resolve().parents[1]
SRC = (ROOT / "lean/Custodes/Matrix/RP2Simplicial.lean").read_text()
npass = nfail = 0


def ok(name: str, cond: bool) -> None:
    global npass, nfail
    if cond:
        npass += 1
    else:
        nfail += 1
        print(f"FAIL {name}")


def found(m: re.Match[str] | None, what: str) -> re.Match[str]:
    if m is None:
        raise ValueError(f"RP2Simplicial.lean: {what} not found")
    return m


def mat(name: str) -> sp.Matrix:
    m = found(re.search(rf"def {name} : Matrix \(Fin (\d+)\) \(Fin (\d+)\) ℤ := !!\[(.*?)\]\n", SRC), name)
    r, c = int(m.group(1)), int(m.group(2))
    rows = [[int(x) for x in row.split(",")] for row in m.group(3).split(";")]
    A = sp.Matrix(rows)
    ok(f"{name}: shape {r}x{c}", A.shape == (r, c))
    return A

# ---- Smith certificate ----
def diag(dd: list[int], m: int, n: int) -> sp.Matrix:
    D = sp.zeros(m, n)
    for i, x in enumerate(dd):
        D[i, i] = x
    return D


def main() -> None:
    tri_lit: list[list[int]] = ast.literal_eval(
        "[" + found(re.search(r"Triangles \(sorted\): (.*?)\.\n", SRC), "triangles").group(1) + "]")
    edge_lit: list[list[int]] = ast.literal_eval(
        "[" + found(re.search(r"Edges \(sorted\): (.*?)\.\n", SRC), "edges").group(1) + "]")
    tris = [tuple(t) for t in tri_lit]
    edges = [tuple(e) for e in edge_lit]
    d = [int(x) for x in found(re.search(r"def rp2sd : List ℤ := \[(.*?)\]", SRC), "rp2sd").group(1).split(",")]
    d0, d1 = mat("rp2sδ0"), mat("rp2sδ1")
    U, Ui, V, Vi, W = mat("rp2sU"), mat("rp2sUinv"), mat("rp2sV"), mat("rp2sVinv"), mat("rp2sW")

    # ---- the complex ----
    NV = 6
    ok("10 triangles, 15 edges, 6 vertices", (len(tris), len(edges)) == (10, 15)
       and {v for t in tris for v in t} == set(range(NV)))
    ok("triangles distinct, 3 distinct vertices", len(set(tris)) == 10 and all(len(set(t)) == 3 for t in tris))
    ok("edge list = all edges of the triangles",
       sorted({e for t in tris for e in itertools.combinations(sorted(t), 2)}) == edges)
    for v in range(NV):  # link of v is a single cycle
        L = [tuple(x for x in t if x != v) for t in tris if v in t]
        adj: dict[int, list[int]] = {}
        for a, b in L:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        seen: set[int] = set()
        st = [next(iter(adj))]
        while st:
            x = st.pop()
            if x not in seen:
                seen.add(x)
                st += adj[x]
        ok(f"link({v}) is one cycle", all(len(n) == 2 for n in adj.values()) and seen == set(adj))
    ok("χ = 1", NV - len(edges) + len(tris) == 1)
    # non-orientable: no ±1 per triangle makes ∂₂ (with those signs) vanish, i.e. H₂(ℤ) = 0
    eidx = {e: i for i, e in enumerate(edges)}
    bd1 = sp.zeros(NV, 15)
    for i, (a, b) in enumerate(edges):
        bd1[a, i], bd1[b, i] = -1, 1
    bd2 = sp.zeros(15, 10)
    for i, (a, b, c) in enumerate(tris):
        bd2[eidx[(b, c)], i] += 1
        bd2[eidx[(a, c)], i] -= 1
        bd2[eidx[(a, b)], i] += 1
    ok("non-orientable: ker ∂₂ = 0", bd2.rank() == 10)
    ok("no global orientation by brute force",
       not any(bd2 * sp.Matrix(s) == sp.zeros(15, 1) for s in itertools.product([1, -1], repeat=10)))

    # ---- cochains ----
    ok("δ⁰ = ∂₁ᵀ", d0 == bd1.T)
    ok("δ¹ = ∂₂ᵀ", d1 == bd2.T)
    ok("δ¹δ⁰ = 0", d1 * d0 == sp.zeros(10, 6))


    ok("U Uinv = 1", U * Ui == sp.eye(10))
    ok("Uinv U = 1", Ui * U == sp.eye(10))
    ok("V Vinv = 1", V * Vi == sp.eye(15))
    ok("Vinv V = 1", Vi * V == sp.eye(15))
    ok("U δ¹ V = diag d", U * d1 * V == diag(d, 10, 15))
    ok("d_i > 0, d_i | d_i+1", all(x > 0 for x in d) and all(d[i + 1] % d[i] == 0 for i in range(len(d) - 1)))
    S = smith_normal_form(d1, domain=ZZ)
    ok("d = sympy SNF", [abs(S[i, i]) for i in range(10) if S[i, i] != 0] == d)
    ok("all-ones list rejected", U * d1 * V != diag([1] * len(d), 10, 15))
    r = len(d)
    ok("δ⁰ W = V on columns j ≥ len d", all((d0 * W)[i, j] == V[i, j] for i in range(15) for j in range(r, 15)))
    ok("W columns j < len d are irrelevant (zero)", all(W[i, j] == 0 for i in range(6) for j in range(r)))

    # ---- cohomology ----
    ok("H² = ℤ/2: rank δ¹ = 10, torsion [2]", d1.rank() == 10 and [x for x in d if x != 1] == [2])
    S0 = smith_normal_form(d0, domain=ZZ)
    f0 = [abs(S0[i, i]) for i in range(6) if S0[i, i] != 0]
    ok("H¹ = 0: rank ker δ¹ = rank δ⁰ = 5", 15 - d1.rank() == 5 and d0.rank() == 5)
    ok("H¹ = 0: coker δ⁰ torsion-free (im δ⁰ saturated)", f0 == [1] * 5)
    ok("connected (H⁰ = ℤ: ker δ⁰ rank 1)", 6 - d0.rank() == 1)
    Sb = smith_normal_form(bd2, domain=ZZ)
    ok("H₁ = ℤ/2 (SNF of ∂₂)", [abs(Sb[i, i]) for i in range(10) if Sb[i, i] not in (0, 1, -1)] == [2]
       and 15 - bd1.rank() - bd2.rank() == 0)
    # mutation: a wrong δ¹ entry must break U δ¹ V = diag d
    d1m = d1.copy()
    d1m[0, 0] += 1
    ok("mutated δ¹ breaks the certificate", U * d1m * V != diag(d, 10, 15))

    print(f"PASS={npass} FAIL={nfail}")
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
