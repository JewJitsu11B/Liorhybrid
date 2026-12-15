"""Produce refinement certificates for `lean/Custodes/Algebra/RefineZ.lean`.

X' = barycentric subdivision of X. Vertices of X' are the simplices of X (original vertices first,
then edge barycenters, then triangle barycenters, so every flag v < e < t is sorted); edges are
pairs σ ⊂ τ; triangles are flags v ⊂ e ⊂ t. The vertex map f : X' -> X, σ ↦ min σ, is a simplicial
approximation of the identity. Certificate (all integer):
* φ = f^* in degrees 0, 1, 2 (degenerate images give 0): a cochain map C(X) -> C(X');
* ψ = Sd^T in degrees 0, 1, 2 with Sd[v0 v1] = [v0,b] - [v1,b] and
  Sd[v0 v1 v2] = Σ_π sgn π [v_π0, b_{π0 π1}, b_{012}];
* ψ1 φ1 = 1 exactly (no homotopy on X);
* φ1 ψ1 = 1 + e0 K0 + K1 e1, with K0 sending a barycenter σ to minus its edge to min σ and K1
  solved exactly row by row.
Every equation is asserted here in exact arithmetic before emission; the kernel re-checks all of
them on integer lists (`checkMulL`).

Usage: python3 gen_refine.py <space> > ../lean/Custodes/Algebra/Refine<Space>.lean (one file per space)
"""
from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from fractions import Fraction as F
from itertools import permutations
from typing import TypedDict, cast

from custodes_cert.specs import zrows

Edge = tuple[int, int]
Tri = tuple[int, int, int]
IMat = list[list[int]]
QMat = list[list[F]]


# ---- the gluing complexes, shared with gen_gluing.py ----------------------------------------------
# gen_gluing.py sits on a .pth path that mypy treats as an untyped installed package, so it is
# imported dynamically and everything taken from it is checked for shape here.
_gluing = importlib.import_module("gen_gluing")


def _list(v: object) -> list[object]:
    assert isinstance(v, list)
    return cast(list[object], v)


def _tuple(v: object, k: int) -> tuple[object, ...]:
    assert isinstance(v, tuple) and len(cast(tuple[object, ...], v)) == k
    return cast(tuple[object, ...], v)


def _int(v: object) -> int:
    assert isinstance(v, int)
    return v


def _str(v: object) -> str:
    assert isinstance(v, str)
    return v


def _edges(v: object) -> list[Edge]:
    out: list[Edge] = []
    for e in _list(v):
        a, b = _tuple(e, 2)
        out.append((_int(a), _int(b)))
    return out


def _tris(v: object) -> list[Tri]:
    out: list[Tri] = []
    for t in _list(v):
        a, b, c = _tuple(t, 3)
        out.append((_int(a), _int(b), _int(c)))
    return out


def _qmat(v: object) -> QMat:
    out: QMat = []
    for row in _list(v):
        r: list[F] = []
        for x in _list(row):
            assert isinstance(x, F)
            r.append(x)
        out.append(r)
    return out


def _spaces(v: object) -> dict[str, tuple[int, list[Tri], list[Edge], str]]:
    assert isinstance(v, dict)
    out: dict[str, tuple[int, list[Tri], list[Edge], str]] = {}
    for name, sp in cast(dict[object, object], v).items():
        nv, tris, extra, doc = _tuple(sp, 4)
        out[_str(name)] = (_int(nv), _tris(tris), _edges(extra), _str(doc))
    return out


SPACES = _spaces(_gluing.SPACES)


def complex_(nv: int, tris: Sequence[Sequence[int]], extra: Sequence[Sequence[int]]
             ) -> tuple[list[Edge], list[Tri], QMat, QMat]:
    edges, tris_s, d0, d1 = _tuple(_gluing.complex_(nv, tris, extra), 4)
    return _edges(edges), _tris(tris_s), _qmat(d0), _qmat(d1)


def rref(A: QMat) -> tuple[QMat, list[int]]:
    R, piv = _tuple(_gluing.rref(A), 2)
    return _qmat(R), [_int(p) for p in _list(piv)]


# ---- integer matrices ----------------------------------------------------------------------------
def mul(A: IMat, B: IMat) -> IMat:
    if not A:
        return []
    Bt = list(zip(*B)) if B else []
    return [[sum(a * b for a, b in zip(r, c)) for c in Bt] if Bt else [] for r in A]


def T(A: IMat, rows: int, cols: int) -> IMat:
    return [[A[i][j] for i in range(rows)] for j in range(cols)]


def zeros(r: int, c: int) -> IMat:
    return [[0] * c for _ in range(r)]


def eye(n: int) -> IMat:
    return [[int(i == j) for j in range(n)] for i in range(n)]


def sign(seq: Sequence[int]) -> int:
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def ints(M: Sequence[Sequence[F | int]]) -> IMat:
    out: IMat = []
    for row in M:
        r: list[int] = []
        for x in row:
            assert F(x).denominator == 1, f"non-integer entry {x}"
            r.append(int(x))
        out.append(r)
    return out


class Cert(TypedDict):
    n: tuple[int, int, int]
    m: tuple[int, int, int]
    d0: IMat
    d1: IMat
    e0: IMat
    e1: IMat
    phi0: IMat
    phi1: IMat
    phi2: IMat
    psi0: IMat
    psi1: IMat
    psi2: IMat
    K0: IMat
    K1: IMat
    A: IMat
    B: IMat
    C: IMat
    D: IMat
    I: IMat
    P: IMat
    Q: IMat
    R: IMat


def certificate(nv: int, tris: list[Tri], extra: list[Edge]) -> Cert:
    edges, tris_s, d0q, d1q = complex_(nv, tris, extra)
    d0, d1 = ints(d0q), ints(d1q)
    simplices: list[tuple[int, ...]] = [(v,) for v in range(nv)] + list(edges) + list(tris_s)
    sidx: dict[tuple[int, ...], int] = {s: i for i, s in enumerate(simplices)}
    e2 = [(sidx[s], sidx[t]) for t in simplices for s in simplices
          if len(s) < len(t) and set(s) < set(t)]
    t2 = [(sidx[(v,)], sidx[e], sidx[t]) for t in tris_s for e in edges if set(e) < set(t) for v in e]
    m0 = len(simplices)
    edges2, tris2, e0q, e1q = complex_(m0, t2, e2)
    e0, e1 = ints(e0q), ints(e1q)
    n0, n1, n2 = nv, len(edges), len(tris_s)
    m1, m2 = len(edges2), len(tris2)
    f = [min(s) for s in simplices]
    eidx = {e: i for i, e in enumerate(edges)}
    tidx: dict[tuple[int, ...], int] = {t: i for i, t in enumerate(tris_s)}
    e2idx = {e: i for i, e in enumerate(edges2)}
    t2idx = {t: i for i, t in enumerate(tris2)}
    phi0 = [[int(f[u] == v) for v in range(n0)] for u in range(m0)]
    phi1 = zeros(m1, n1)
    for r, (u, v) in enumerate(edges2):
        a, b = f[u], f[v]
        if a != b:
            phi1[r][eidx[(min(a, b), max(a, b))]] = 1 if a < b else -1
    phi2 = zeros(m2, n2)
    for r, tri in enumerate(tris2):
        im = [f[x] for x in tri]
        if len(set(im)) == 3:
            phi2[r][tidx[tuple(sorted(im))]] = sign(im)
    psi0 = [[int(u == v) for u in range(m0)] for v in range(n0)]
    psi1 = zeros(n1, m1)
    for r, (a, b) in enumerate(edges):
        m = sidx[(a, b)]
        psi1[r][e2idx[(a, m)]] += 1
        psi1[r][e2idx[(b, m)]] -= 1
    psi2 = zeros(n2, m2)
    for r, t in enumerate(tris_s):
        bt = sidx[t]
        for p in permutations(t):
            be = sidx[tuple(sorted(p[:2]))]
            psi2[r][t2idx[(p[0], be, bt)]] += sign([t.index(x) for x in p])
    K0 = zeros(m0, m1)
    for v in range(nv, m0):
        K0[v][e2idx[(f[v], v)]] = -1
    # K1 e1 = M  <=>  e1^T K1^T = M^T: one elimination on [e1^T | M^T]
    M = [[a - b - c for a, b, c in zip(ra, rb, rc)]
         for ra, rb, rc in zip(mul(phi1, psi1), eye(m1), mul(e0, K0))]
    aug = [[F(e1[j][i]) for j in range(m2)] + [F(M[r][i]) for r in range(m1)] for i in range(m1)]
    R, piv = rref(aug)
    assert all(p < m2 for p in piv), "phi psi - 1 - e0 K0 is not of the form K1 e1"
    K1q: list[list[F | int]] = [[0] * m2 for _ in range(m1)]
    for row, pc in enumerate(piv):
        for r in range(m1):
            K1q[r][pc] = R[row][m2 + r]
    K1 = ints(K1q)
    A = mul(e0, phi0); B = mul(e1, phi1); C = mul(psi1, e0); D = mul(d1, psi1)
    P = mul(phi1, psi1); Q = mul(e0, K0); Rr = mul(K1, e1) if m2 else zeros(m1, m1)
    assert A == mul(phi1, d0), "phi cochain map, degree 0"
    assert B == mul(phi2, d1), "phi cochain map, degree 1"
    assert C == mul(d0, psi0), "psi cochain map, degree 0"
    assert D == mul(psi2, e1), "psi cochain map, degree 1"
    assert mul(psi1, phi1) == eye(n1), "psi phi = 1"
    assert P == [[i + q + r for i, q, r in zip(ri, rq, rr)] for ri, rq, rr in zip(eye(m1), Q, Rr)]
    return Cert(n=(n0, n1, n2), m=(m0, m1, m2), d0=d0, d1=d1, e0=e0, e1=e1, phi0=phi0, phi1=phi1,
                phi2=phi2, psi0=psi0, psi1=psi1, psi2=psi2, K0=K0, K1=K1,
                A=A, B=B, C=C, D=D, I=eye(n1), P=P, Q=Q, R=Rr)


SPLIT_ENTRIES = 2_000   # entrywise checks on more entries than this are split by row
SPLIT = 100_000   # products larger than this (n·p·m) are checked one row per declaration


def lst(M: IMat) -> str:
    return "[" + ", ".join("[" + ", ".join(str(x) for x in row) + "]" for row in M) + "]"


def emit(names: list[str]) -> str:
    out = ["import Custodes.Algebra.RefineZ", "import Custodes.Algebra.GluingExamples", "",
           "/-! # Certified refinement isomorphisms: barycentric subdivision",
           "",
           "GENERATED by `python/gen_refine.py`; do not edit. For each space X of",
           "`Custodes.Gluing.Examples`, X' is its barycentric subdivision. `<X>_refine`: the map",
           "Ȟ¹(X) → Ȟ¹(X') induced by the simplicial approximation X' → X is a bijection.",
           "`<X>_sd_agrees` identifies the complex of X with the one in `GluingExamples`. Each check",
           "is its own declaration, so the kernel evaluates one product at a time. -/",
           "", "set_option maxRecDepth 1000000", "", "namespace Custodes.Gluing.Refinements", "",
           "open Matrix Custodes.Cert Custodes.Gluing Custodes.Gluing.Examples", ""]
    for name in names:
        nv, tris, extra, _ = SPACES[name]
        c = certificate(nv, tris, extra)
        n0, n1, n2 = c["n"]
        m0, m1, m2 = c["m"]
        p = f"{name}_sd"
        L = {"d0": (c["d0"], n1, n0), "d1": (c["d1"], n2, n1), "e0": (c["e0"], m1, m0),
             "e1": (c["e1"], m2, m1), "φ1": (c["phi1"], m1, n1), "ψ1": (c["psi1"], n1, m1)}
        defs: dict[str, IMat] = {}
        for k, (Mx, r, cc) in L.items():
            defs[k] = Mx
            defs[k + "t"] = T(Mx, r, cc)
        defs.update({"φ0t": T(c["phi0"], m0, n0), "φ2": c["phi2"], "ψ0t": T(c["psi0"], n0, m0),
                     "ψ2": c["psi2"], "K0t": T(c["K0"], m0, m1), "K1": c["K1"],
                     "A": c["A"], "B": c["B"], "C": c["C"], "D": c["D"], "I": c["I"],
                     "P": c["P"], "Q": c["Q"], "R": c["R"]})
        out += [f"/-! ## {name}: X has {n0}/{n1}/{n2} cells, X' has {m0}/{m1}/{m2}. -/", ""]
        for k, v in defs.items():
            out += zrows(f"{p}_{k}", v)
        def q(k: str) -> str:
            return f"{p}_{k}"
        checks = [
            ("td0", f"isTransL {q('d0')} {q('d0t')} {n1} {n0}"),
            ("td1", f"isTransL {q('d1')} {q('d1t')} {n2} {n1}"),
            ("te0", f"isTransL {q('e0')} {q('e0t')} {m1} {m0}"),
            ("te1", f"isTransL {q('e1')} {q('e1t')} {m2} {m1}"),
            ("tφ1", f"isTransL {q('φ1')} {q('φ1t')} {m1} {n1}"),
            ("tψ1", f"isTransL {q('ψ1')} {q('ψ1t')} {n1} {m1}"),
            ("a1", f"checkMulL {q('e0')} {q('φ0t')} {q('A')} {m1} {m0} {n0}"),
            ("a2", f"checkMulL {q('φ1')} {q('d0t')} {q('A')} {m1} {n1} {n0}"),
            ("b1", f"checkMulL {q('e1')} {q('φ1t')} {q('B')} {m2} {m1} {n1}"),
            ("b2", f"checkMulL {q('φ2')} {q('d1t')} {q('B')} {m2} {n2} {n1}"),
            ("c1", f"checkMulL {q('ψ1')} {q('e0t')} {q('C')} {n1} {m1} {m0}"),
            ("c2", f"checkMulL {q('d0')} {q('ψ0t')} {q('C')} {n1} {n0} {m0}"),
            ("g1", f"checkMulL {q('d1')} {q('ψ1t')} {q('D')} {n2} {n1} {m1}"),
            ("g2", f"checkMulL {q('ψ2')} {q('e1t')} {q('D')} {n2} {m2} {m1}"),
            ("l1", f"checkMulL {q('ψ1')} {q('φ1t')} {q('I')} {n1} {m1} {n1}"),
            ("l2", f"isIdL {q('I')} {n1}"),
            ("r1", f"checkMulL {q('φ1')} {q('ψ1t')} {q('P')} {m1} {n1} {m1}"),
            ("r2", f"checkMulL {q('e0')} {q('K0t')} {q('Q')} {m1} {m0} {m1}"),
            ("r3", f"checkMulL {q('K1')} {q('e1t')} {q('R')} {m1} {m2} {m1}"),
            ("r4", f"isSum3L {q('P')} {q('Q')} {q('R')} {m1}"),
        ]
        out.append("")
        for k, stmt in checks:
            parts = stmt.split()
            if parts[0] == "checkMulL":
                _, A, Bt, Cn, n_, p_, m_ = parts
                if int(n_) * int(p_) * int(m_) > SPLIT:
                    nrows = int(n_)
                    out += [f"theorem {p}_{k}_r{i} : rowProd {Bt} {A}_{i} {Cn}_{i} = true := by decide +kernel"
                            for i in range(nrows)]
                    chain = "".join(f"(.cons {p}_{k}_r{i} " for i in range(nrows)) + ".nil" + ")" * nrows
                    out += [f"theorem {p}_{k}_rows : RowsProd {Bt} {A} {Cn} := {chain}",
                            f"theorem {p}_{k}_shape : checkMulShape {A} {Bt} {Cn} {n_} {p_} {m_} = true := by decide +kernel",
                            f"theorem {p}_{k} : {stmt} = true := checkMulL_of_rows {p}_{k}_shape {p}_{k}_rows"]
                    continue
            if parts[0] in ("isTransL", "isSum3L"):
                if parts[0] == "isTransL":
                    _, mname, mtname, n_, m_ = parts
                    pred, nrows = f"(transPred {mtname})", int(n_)
                    wfs = f"(wf {mname} {n_} {m_} && wf {mtname} {m_} {n_})"
                    lemma = "isTransL_of_rows"
                else:
                    _, mname, qname, rname, n_ = parts
                    pred, nrows = f"(sumPred {qname} {rname})", int(n_)
                    wfs = f"wf {mname} {n_} {n_}"
                    lemma = "isSum3L_of_rows"
                if nrows * nrows > SPLIT_ENTRIES:
                    out += [f"theorem {p}_{k}_r{i} : allIdxRow ({pred} {i}) 0 {mname}_{i} = true := by decide +kernel"
                            for i in range(nrows)]
                    chain = "".join(f"(.cons {p}_{k}_r{i} " for i in range(nrows)) + "(.nil _)" + ")" * nrows
                    out += [f"theorem {p}_{k}_rows : RowsAll {pred} 0 {mname} := {chain}",
                            f"theorem {p}_{k}_wf : {wfs} = true := by decide +kernel",
                            f"theorem {p}_{k} : {stmt} = true := {lemma} {p}_{k}_wf {p}_{k}_rows"]
                    continue
            out += [f"theorem {p}_{k} : {stmt} = true := by decide +kernel"]
        hyps = " ".join(f"{p}_{k}" for k, _ in checks)
        out += ["",
                f"/-- Subdividing the {name} neither creates nor destroys a gluing obstruction: the map",
                "on Ȟ¹ induced by the simplicial approximation of the identity is a bijection. -/",
                f"theorem {name}_refine :",
                f"    Function.Bijective (H1map (qMat {q('d0')} : Matrix (Fin {n1}) (Fin {n0}) ℚ)",
                f"      (qMat {q('d1')} : Matrix (Fin {n2}) (Fin {n1}) ℚ) (qMat {q('e0')} : Matrix (Fin {m1}) (Fin {m0}) ℚ)",
                f"      (qMat {q('e1')} : Matrix (Fin {m2}) (Fin {m1}) ℚ) (qMatT {q('φ0t')} : Matrix (Fin {m0}) (Fin {n0}) ℚ)",
                f"      (qMat {q('φ1')} : Matrix (Fin {m1}) (Fin {n1}) ℚ) (qMat {q('φ2')} : Matrix (Fin {m2}) (Fin {n2}) ℚ)",
                f"      (refZ_h0 {p}_td0 {p}_a1 {p}_a2) (refZ_h1 {p}_td1 {p}_tφ1 {p}_b1 {p}_b2)) :=",
                f"  refineZ_bijective {hyps}", "",
                f"/-- The complex of X here is the one certified in `GluingExamples`. -/",
                f"theorem {name}_sd_agrees : (qMat {q('d0')} : Matrix (Fin {n1}) (Fin {n0}) ℚ) = {name}_d0 ∧",
                f"    (qMat {q('d1')} : Matrix (Fin {n2}) (Fin {n1}) ℚ) = {name}_d1 := by",
                "  constructor <;> decide +kernel", ""]
    out += ["end Custodes.Gluing.Refinements", ""]
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1:] or ["circle", "disk", "sphere", "torus"]))
