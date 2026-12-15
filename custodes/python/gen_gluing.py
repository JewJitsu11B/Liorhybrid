"""Produce gluing certificates for `lean/Custodes/Algebra/Gluing.lean`.

A finite simplicial complex X is read as the nerve of its open-star cover: vertex i <-> open set U_i,
edge {i,j} <-> overlap U_ij, triangle {i,j,k} <-> triple overlap U_ijk. With constant coefficients Q
the Cech cochain complex is C^0 --d0--> C^1 --d1--> C^2 with (d0 t)_{ij} = t_j - t_i (i < j) and
(d1 c)_{ijk} = c_jk - c_ik + c_ij.

Gluing problem: local solutions s_i on U_i differ on overlaps by c_ij. They can be corrected by
constants t_i to agree everywhere iff c = d0 t. A discrepancy that is consistent on triple overlaps
(d1 c = 0) always glues iff dim ker d1 = rank d0, i.e. H^1 = 0.

Certificates (all exact, over Q):
* glue:       chain d1 d0 = 0; a nullity certificate (N,P,Q,R) giving dim ker d1 = k; a rank
              certificate for d0 giving dim range d0 = r; and k = r.
* obstructed: a dual vector y with y^T d0 = 0 and a cocycle c with y.c != 0, so c is not d0 t.

Usage: python3 gen_gluing.py > ../lean/Custodes/Algebra/GluingExamples.lean
"""
from __future__ import annotations

import importlib
import sys
from collections.abc import Iterable, Sequence
from fractions import Fraction as F
from typing import Any

# sympy ships neither inline types (py.typed) nor stubs, so its objects are Any at this boundary.
sp: Any = importlib.import_module("sympy")

Edge = tuple[int, int]
Tri = tuple[int, int, int]
QMat = list[list[F]]
Complex = tuple[list[Edge], list[Tri], QMat, QMat]


def _edge(e: Sequence[int]) -> Edge:
    a, b = sorted(e)
    return (a, b)


def _tri(t: Sequence[int]) -> Tri:
    a, b, c = sorted(t)
    return (a, b, c)


def complex_(vertices: int, triangles: Iterable[Sequence[int]], extra_edges: Iterable[Sequence[int]] = ()) -> Complex:
    tris = sorted(_tri(t) for t in triangles)
    edge_set = set(_edge(e) for e in extra_edges)
    for a, b, c in tris:
        edge_set |= {(a, b), (a, c), (b, c)}
    edges = sorted(edge_set)
    eidx = {e: i for i, e in enumerate(edges)}
    d0 = [[F(0)] * vertices for _ in edges]
    for r, (i, j) in enumerate(edges):
        d0[r][i] -= 1
        d0[r][j] += 1
    d1 = [[F(0)] * len(edges) for _ in tris]
    for r, (i, j, k) in enumerate(tris):
        d1[r][eidx[(j, k)]] += 1
        d1[r][eidx[(i, k)]] -= 1
        d1[r][eidx[(i, j)]] += 1
    return edges, tris, d0, d1


def rref(A: QMat) -> tuple[QMat, list[int]]:
    """Exact RREF of a list-of-lists of Fractions; returns (R, pivot_cols)."""
    M = [row[:] for row in A]
    m = len(M)
    n = len(M[0]) if m else 0
    piv: list[int] = []
    r = 0
    for c in range(n):
        p = next((i for i in range(r, m) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = 1 / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    return M, piv


def Q_(A: QMat) -> Any:  # a sympy Matrix (untyped library)
    return sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in row] for row in A])


def matmul(A: QMat, B: QMat) -> QMat:
    return [[sum((A[i][k] * B[k][j] for k in range(len(B))), F(0)) for j in range(len(B[0]))]
            for i in range(len(A))]


def transpose(A: QMat, ncols: int | None = None) -> QMat:
    if not A:
        return [[] for _ in range(ncols or 0)]
    return [list(c) for c in zip(*A)]


def nullity_cert(A: QMat, n: int) -> tuple[QMat, QMat, QMat, QMat]:
    """A: m x n. Returns (N n x k, P k x n, Q n x r, R r x m) with A N = 0, P N = 1, R (A Q) = 1."""
    m = len(A)
    if m == 0:
        ident = [[F(int(i == j)) for j in range(n)] for i in range(n)]
        return ident, [row[:] for row in ident], [[] for _ in range(n)], []
    R_, piv = rref(A)
    free = [c for c in range(n) if c not in piv]
    N = [[F(0)] * len(free) for _ in range(n)]
    for j, f in enumerate(free):
        N[f][j] = F(1)
        for i, pc in enumerate(piv):
            N[pc][j] = -R_[i][f]
    P = [[F(int(c == f)) for c in range(n)] for f in free]
    Q = [[F(int(c == pc)) for pc in piv] for c in range(n)]
    AQ = matmul(A, Q)                                       # m x r, full column rank
    _, rows = rref(transpose(AQ))                           # r independent rows of AQ
    block = Q_([[AQ[i][j] for j in range(len(piv))] for i in rows])
    binv = block.inv()
    Rm = [[F(0)] * m for _ in piv]
    for a in range(len(piv)):
        for b, i in enumerate(rows):
            e = binv[a, b]
            Rm[a][i] = F(int(e.p), int(e.q))
    return N, P, Q, Rm


def dual_witness(d0: QMat, d1: QMat, n1: int) -> tuple[list[F], list[F]] | None:
    """y with y^T d0 = 0 and a cocycle c (d1 c = 0) with y.c != 0, or None if H^1 = 0."""
    lefts = Q_(d0).T.nullspace()                     # y with d0^T y = 0
    cocycles = Q_(d1).nullspace() if d1 else [sp.eye(n1)[:, i] for i in range(n1)]
    for y in lefts:
        for c in cocycles:
            if (y.T * c)[0] != 0:
                ly = sp.ilcm(*[e.q for e in y]); y = y * ly
                lc = sp.ilcm(*[e.q for e in c]); c = c * lc
                return [F(int(e)) for e in y], [F(int(e)) for e in c]
    return None


def lean_q(x: F) -> str:
    s = str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    return f"({s})" if x < 0 else s


def lean_mat(A: QMat, rows: int, cols: int) -> str:
    if rows == 0 or cols == 0:
        return f"(0 : Matrix (Fin {rows}) (Fin {cols}) ℚ)"
    body = "; ".join(", ".join(lean_q(x) for x in row) for row in A)
    return f"(!![{body}] : Matrix (Fin {rows}) (Fin {cols}) ℚ)"


def lean_vec(v: list[F]) -> str:
    return "![" + ", ".join(lean_q(x) for x in v) + "]"


def torus7() -> list[Tri]:
    # Moebius/Csaszar 7-vertex torus: triangles {i, i+1, i+3} and {i, i+2, i+3} mod 7.
    tris: set[Tri] = set()
    for i in range(7):
        tris.add(_tri((i, (i + 1) % 7, (i + 3) % 7)))
        tris.add(_tri((i, (i + 2) % 7, (i + 3) % 7)))
    return sorted(tris)


Space = tuple[int, list[Tri], list[Edge], str]   # vertices, triangles, extra edges, doc
SPACES: dict[str, Space] = {
    # name: (vertices, triangles, extra edges, doc)
    "circle": (3, [], [(0, 1), (0, 2), (1, 2)], "hollow triangle ≃ S¹: three sets, cyclic overlaps, no triple overlap"),
    "disk": (3, [(0, 1, 2)], [], "filled triangle ≃ D²: three sets with a common triple overlap"),
    "sphere": (6, [(0, 2, 4), (0, 2, 5), (0, 3, 4), (0, 3, 5), (1, 2, 4), (1, 2, 5), (1, 3, 4), (1, 3, 5)], [],
               "octahedron boundary ≃ S²: six sets, every pair of non-antipodal sets overlaps"),
    "torus": (7, torus7(), [], "Császár 7-vertex torus T²: seven sets, 21 overlaps, 14 triple overlaps"),
}


def emit() -> str:
    out = ["import Custodes.Algebra.Gluing", "",
           "/-! # Gluing certificates: circle, disk, sphere, torus",
           "",
           "GENERATED by `python/gen_gluing.py`; do not edit. Each space is a triangulation read as the",
           "nerve of its open-star cover (see `Custodes.Algebra.Gluing`). -/", "",
           "namespace Custodes.Gluing.Examples", "", "open Matrix Custodes.Gluing", ""]
    for name, (nv, tris, extra, doc) in SPACES.items():
        edges, tris_s, d0, d1 = complex_(nv, tris, extra)
        n0, n1, n2 = nv, len(edges), len(tris_s)
        out += [f"/-! ## {name}: {doc}", "",
                f"Vertices {n0}, edges {n1}, triangles {n2}. Edges (i<j), in order: "
                + ", ".join(f"{i}{j}" for i, j in edges) + "."
                + (" Triangles: " + ", ".join(f"{a}{b}{c}" for a, b, c in tris_s) + "." if tris_s else "")
                + " -/", "",
                f"def {name}_d0 : Matrix (Fin {n1}) (Fin {n0}) ℚ := {lean_mat(d0, n1, n0)}",
                f"def {name}_d1 : Matrix (Fin {n2}) (Fin {n1}) ℚ := {lean_mat(d1, n2, n1)}", ""]
        N1, P1, Q1, R1 = nullity_cert(d1, n1)
        N0, P0, Q0, R0 = nullity_cert(d0, n0)
        k = len(P1)
        r = len(R0)
        r1 = len(R1)
        k0 = len(P0)
        out += [f"theorem {name}_chain : checkChain {name}_d0 {name}_d1 = true := by decide +kernel", ""]
        mats = [("N1", N1, n1, k), ("P1", P1, k, n1), ("Q1", Q1, n1, r1), ("R1", R1, r1, n2),
                ("N0", N0, n0, k0), ("P0", P0, k0, n0), ("Q0", Q0, n0, r), ("R0", R0, r, n1)]
        out += [f"def {name}_{t} : Matrix (Fin {a}) (Fin {b}) ℚ := {lean_mat(M, a, b)}" for t, M, a, b in mats]
        args = " ".join(f"{name}_{t}" for t, *_ in mats)
        out += ["", f"theorem {name}_H1_cert : checkH1 {name}_d0 {name}_d1 {args} = true := by decide +kernel", "",
                f"/-- dim ker δ₁ = {k}, dim range δ₀ = {r}, so dim Ȟ¹ = {k - r}. -/",
                f"theorem {name}_betti1 : Module.finrank ℚ (H1 {name}_d0 {name}_d1) = {k - r} :=",
                f"  finrank_H1_of_check {name}_H1_cert", "",
                "/-- A corrupted certificate (the range witness doubled) is rejected. -/",
                f"theorem {name}_H1_bad : checkH1 {name}_d0 {name}_d1 "
                + args.replace(f"{name}_R0", f"(2 • {name}_R0)") + " = false := by decide +kernel", ""]
        wit = dual_witness(d0, d1, n1)
        if k == r:
            assert wit is None
            out += [f"/-- On the {name}, every Čech 1-cocycle of the star cover is a coboundary: local",
                    "solutions whose discrepancies agree on triple overlaps can be corrected to glue. -/",
                    f"theorem {name}_glues (c : Fin {n1} → ℚ) (hc : {name}_d1 *ᵥ c = 0) :",
                    f"    ∃ t : Fin {n0} → ℚ, {name}_d0 *ᵥ t = c :=",
                    f"  (glue_iff_H1 (checkChain_sound {name}_chain)).2 {name}_betti1 c hc", ""]
        else:
            assert wit is not None, f"{name}: dim H1 = {k - r} > 0 but no dual witness found"
            y, c = wit
            out += [f"/-- The circulation `y` annihilates every coboundary but pairs nonzero with the cocycle `c`. -/",
                    f"def {name}_y : Fin {n1} → ℚ := {lean_vec(y)}",
                    f"def {name}_c : Fin {n1} → ℚ := {lean_vec(c)}", "",
                    f"theorem {name}_obstruction_cert : checkObstruction {name}_d0 {name}_d1 {name}_y {name}_c = true := by",
                    "  decide +kernel", "",
                    f"/-- On the {name}, there is a cocycle (discrepancies consistent on every triple overlap)",
                    "that no choice of local corrections removes. -/",
                    f"theorem {name}_obstructed :",
                    f"    {name}_d1 *ᵥ {name}_c = 0 ∧ ¬ ∃ t : Fin {n0} → ℚ, {name}_d0 *ᵥ t = {name}_c :=",
                    f"  obstructed_of_check {name}_obstruction_cert", ""]
    out += ["end Custodes.Gluing.Examples", ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.write(emit())
