#!/usr/bin/env python3
"""Emit lean/Custodes/Topology/CP2.lean: integral cohomology ring certificate for ℂP² (9 vertices).

Untrusted producer. The complex is the Kühnel–Banchoff minimal triangulation of ℂP² (9 vertices,
36 four-simplices), facets as listed in SageMath's `simplicial_complexes.ComplexProjectivePlane()`
(vertices renumbered 0–8). The ℍP² complex (Brehm–Kühnel, 15 vertices, 490 eight-simplices, the
orbit of 14 facets under the A₅ action of SageMath's `QuaternionicProjectivePlane()`) is built here
too and its certificate (x, z, F) written to python/data/hp2_cert.json; it is too large for the
kernel and is checked by python/check_projplanes.py.

For each degree k the certificate is:
* H^k ≅ ℤ: an integer cocycle x, an integer cycle z with ⟨x, z⟩ = 1, and integer matrices R, L, r
  with R δ_k = 1 + δ_{k-1} L + r zᵀ (`Custodes.Cert.cohom_equiv_int`);
* H^k = 0: R δ_k = 1 + δ_{k-1} L (`Custodes.Cert.ker_eq_range_of_split`).
The splittings come from a Smith form of δ_k (stacked with zᵀ) and an integer lift of the kernel
basis through δ_{k-1}. The cup square is the Alexander–Whitney product on vertex-ordered simplices."""
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from custodes_cert.smith import IMat, smith  # noqa: E402
from custodes_cert.reduce import Simplex, coboundary, faces, reduce_complex, transpose, cup_on  # noqa: E402

Cochain = dict[Simplex, int]
Gens = dict[int, tuple[Cochain, Cochain]]     # degree -> (cocycle x, cycle z) with <x, z> = 1

CP2_9 = [[1, 2, 4, 5, 6], [2, 3, 5, 6, 4], [3, 1, 6, 4, 5], [1, 2, 4, 5, 9], [2, 3, 5, 6, 7],
         [3, 1, 6, 4, 8], [2, 3, 6, 4, 9], [3, 1, 4, 5, 7], [1, 2, 5, 6, 8], [3, 1, 5, 6, 9],
         [1, 2, 6, 4, 7], [2, 3, 4, 5, 8], [4, 5, 7, 8, 9], [5, 6, 8, 9, 7], [6, 4, 9, 7, 8],
         [4, 5, 7, 8, 3], [5, 6, 8, 9, 1], [6, 4, 9, 7, 2], [5, 6, 9, 7, 3], [6, 4, 7, 8, 1],
         [4, 5, 8, 9, 2], [6, 4, 8, 9, 3], [4, 5, 9, 7, 1], [5, 6, 7, 8, 2], [7, 8, 1, 2, 3],
         [8, 9, 2, 3, 1], [9, 7, 3, 1, 2], [7, 8, 1, 2, 6], [8, 9, 2, 3, 4], [9, 7, 3, 1, 5],
         [8, 9, 3, 1, 6], [9, 7, 1, 2, 4], [7, 8, 2, 3, 5], [9, 7, 2, 3, 6], [7, 8, 3, 1, 4],
         [8, 9, 1, 2, 5]]

HP2_GENS: list[list[tuple[int, ...]]] = [[(1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)],
            [(1, 6, 11), (2, 15, 14), (3, 13, 8), (4, 7, 5), (9, 12, 10)]]
HP2_START = [(1, 2, 3, 6, 8, 11, 13, 14, 15), (1, 3, 6, 8, 9, 10, 11, 12, 13),
             (1, 2, 6, 9, 10, 11, 12, 14, 15), (1, 2, 3, 4, 7, 9, 12, 14, 15),
             (1, 2, 4, 7, 9, 10, 12, 13, 14), (1, 2, 6, 8, 9, 10, 11, 14, 15),
             (1, 2, 3, 4, 5, 6, 9, 11, 13), (1, 3, 5, 6, 8, 9, 10, 11, 12),
             (1, 3, 5, 6, 7, 8, 9, 10, 11), (1, 2, 3, 4, 5, 7, 10, 12, 15),
             (1, 2, 3, 7, 8, 10, 12, 13, 14), (2, 5, 6, 7, 8, 9, 10, 13, 14),
             (3, 4, 6, 7, 11, 12, 13, 14, 15), (3, 4, 6, 7, 10, 12, 13, 14, 15)]


def perm(cycles: Sequence[Sequence[int]], n: int = 15) -> tuple[int, ...]:
    p = list(range(n + 1))
    for c in cycles:
        for i, a in enumerate(c):
            p[a] = c[(i + 1) % len(c)]
    return tuple(p)


def hp2_facets() -> list[Simplex]:
    gens = [perm(c) for c in HP2_GENS]
    G: set[tuple[int, ...]] = {tuple(range(16))}
    todo: list[tuple[int, ...]] = [tuple(range(16))]
    while todo:
        g = todo.pop()
        for h in gens:
            hg = tuple(h[g[i]] for i in range(16))
            if hg not in G:
                G.add(hg)
                todo.append(hg)
    assert len(G) == 60
    return sorted({tuple(sorted(g[i] - 1 for i in t)) for t in HP2_START for g in G})


def cp2_facets() -> list[Simplex]:
    return sorted(tuple(sorted(v - 1 for v in f)) for f in CP2_9)


def dense_cob(lo: Sequence[Simplex], hi: Sequence[Simplex]) -> IMat:
    """δ: rows hi ((k+1)-simplices), columns lo (k-simplices)."""
    idx = {s: i for i, s in enumerate(lo)}
    M = [[0] * len(lo) for _ in hi]
    for r, t in enumerate(hi):
        for i in range(len(t)):
            M[r][idx[t[:i] + t[i + 1:]]] = (-1) ** i
    return M


def mm(A: IMat, B: IMat) -> IMat:
    if not A:
        return []
    p = len(B[0]) if B else 0
    return [[sum(a * B[t][j] for t, a in enumerate(row) if a) for j in range(p)] for row in A]


def tr(M: IMat, ncols: int | None = None) -> IMat:
    if not M:
        return [[] for _ in range(ncols or 0)]
    return [list(c) for c in zip(*M)]


def solve_int(A: IMat, b: list[int]) -> list[int]:
    U, _, V, _, d = smith(A)
    ub = [sum(U[i][k] * b[k] for k in range(len(b))) for i in range(len(U))]
    assert all(ub[i] == 0 for i in range(len(d), len(ub)))
    assert all(ub[i] % d[i] == 0 for i in range(len(d)))
    y = [ub[i] // d[i] if i < len(d) else 0 for i in range(len(A[0]))]
    return [sum(V[i][k] * y[k] for k in range(len(y))) for i in range(len(V))]


def split(A: IMat, B: IMat, n: int, p: int, z: list[int] | None = None) -> tuple[IMat, IMat, list[int] | None]:
    """R, L, r with R A = 1 + B L (+ r zᵀ). A: m×n (rows may be 0), B: n×p (cols may be 0)."""
    M = [list(r) for r in A] + ([list(z)] if z is not None else [])
    U, _, V, Vi, d = smith(M)
    assert all(x == 1 for x in d), d
    r = len(d)
    W = [[0] * n for _ in range(p)]
    for j in range(r, n):
        w = solve_int(B, [V[i][j] for i in range(n)])
        for q in range(p):
            W[q][j] = w[q]
    Rf = [[sum(V[i][j] * U[j][c] for j in range(r)) for c in range(len(M))] for i in range(n)]
    L = [[-sum(W[q][j] * Vi[j][i] for j in range(r, n)) for i in range(n)] for q in range(p)]
    m = len(A)
    R = [row[:m] for row in Rf]
    rv = [-row[m] for row in Rf] if z is not None else None
    # verify R A = 1 + B L + r zᵀ
    RA = mm(R, A) if m else [[0] * n for _ in range(n)]
    BL = mm(B, L) if p else [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            rhs = (i == j) + BL[i][j] + (rv[i] * z[j] if rv is not None and z is not None else 0)
            assert RA[i][j] == rhs, (i, j)
    return R, L, rv


def certificate(facets: Sequence[Simplex], k_gen: int) -> tuple[list[list[Simplex]], Gens, int]:
    """Cohomology certificate data for a 2k-dimensional complex with H* = ℤ in degrees 0, k, 2k."""
    fs = faces(facets)
    top = len(fs) - 1
    cob = coboundary(fs)
    alive, rem, rep = reduce_complex(cob)
    assert all(not rem[c] for c in alive)
    alive2, rem2, rep2 = reduce_complex(transpose(cob))
    assert all(not rem2[c] for c in alive2)
    degs = sorted(c[0] for c in alive)
    assert degs == [0, k_gen, 2 * k_gen] == sorted(c[0] for c in alive2), degs
    gens: Gens = {}
    for deg in degs:
        x = {c[1]: v for c, v in rep[[c for c in alive if c[0] == deg][0]].items()}
        z = {c[1]: v for c, v in rep2[[c for c in alive2 if c[0] == deg][0]].items()}
        pr = sum(x.get(s, 0) * v for s, v in z.items())
        assert pr in (1, -1)
        x = {s: pr * v for s, v in x.items()}
        gens[deg] = (x, z)
    x, _ = gens[k_gen]
    F = gens[top][1]
    assert set(F.values()) <= {1, -1} and len(F) == len(fs[top])
    cup = cup_on(x, F, k_gen)
    return fs, gens, cup


def zlit(v: int) -> str:
    return f"(.ofNat {v})" if v >= 0 else f"(.negSucc {-v - 1})"


class Emitter:
    """Large lists as one definition per row, integers as constructors (cheap to elaborate)."""

    def __init__(self, out: list[str]) -> None:
        self.out = out

    def zrow(self, v: Sequence[int]) -> str:
        return "[" + ", ".join(zlit(a) for a in v) + "]"

    def zmat(self, name: str, M: IMat) -> None:
        rows: list[str] = []
        for i, r in enumerate(M):
            self.out.append(f"def {name}_{i} : List ℤ := {self.zrow(r)}\n")
            rows.append(f"{name}_{i}")
        self.out.append(f"def {name} : List (List ℤ) := [{', '.join(rows)}]\n")

    def zvec(self, name: str, v: Sequence[int]) -> None:
        self.out.append(f"def {name} : List ℤ := {self.zrow(v)}\n")

    def simps(self, name: str, S: Sequence[Simplex]) -> None:
        self.out.append(f"def {name} : List (List ℕ) := [{', '.join('[' + ', '.join(map(str, t)) + ']' for t in S)}]\n")


def split_check(w: Callable[[str], None], k: int, n: int, m: int, p: int, Al: str, At: str, Bl: str, Bt: str,
                ring: bool) -> None:
    """Emit the degree-k certificate as row-split kernel checks (bounded memory per evaluation)."""
    def rn(name: str, cnt: int) -> list[str]:
        return [f"{name}_{i}" for i in range(cnt)]
    pre = f"c{k}"

    def rows_all(tag: str, pred: str, rows: list[str]) -> None:
        for i, r in enumerate(rows):
            w(f"theorem {pre}_{tag}_{i} : allIdxRow ({pred} {i}) 0 {r} = true := by decide +kernel\n")
        term = "(RowsAll.nil _)"
        for i in reversed(range(len(rows))):
            term = f"(RowsAll.cons {pre}_{tag}_{i} {term})"
        w(f"theorem {pre}_{tag} : RowsAll ({pred}) 0 [{', '.join(rows)}] := {term}\n\n")

    def rows_prod(tag: str, bt: str, arows: list[str], crows: list[str]) -> None:
        for i, (a, c) in enumerate(zip(arows, crows)):
            w(f"theorem {pre}_{tag}_{i} : rowProd {bt} {a} {c} = true := by decide +kernel\n")
        term = "RowsProd.nil"
        for i in reversed(range(len(arows))):
            term = f"(RowsProd.cons {pre}_{tag}_{i} {term})"
        w(f"theorem {pre}_{tag} : RowsProd {bt} [{', '.join(arows)}] [{', '.join(crows)}] := {term}\n\n")

    hs: list[str] = []
    # transposes
    if m:
        rows_all("tA", f"transPred {At}", rn(Al, m))
        w(f"theorem {pre}_hA : isTransL {Al} {At} {m} {n} = true := isTransL_of_rows (by decide +kernel) {pre}_tA\n")
    else:
        w(f"theorem {pre}_hA : isTransL {Al} {At} {m} {n} = true := by decide +kernel\n")
    if p:
        rows_all("tB", f"transPred {Bt}", rn(Bl, n))
        w(f"theorem {pre}_hB : isTransL {Bl} {Bt} {n} {p} = true := isTransL_of_rows (by decide +kernel) {pre}_tB\n")
    else:
        w(f"theorem {pre}_hB : isTransL {Bl} {Bt} {n} {p} = true := by decide +kernel\n")
    hs += [f"{pre}_hA", f"{pre}_hB"]
    # P = R A, Q = B L
    rows_prod("P", At, rn(f"R{k}", n), rn(f"P{k}", n))
    w(f"theorem {pre}_hP : checkMulL R{k} {At} P{k} {n} {m} {n} = true := checkMulL_of_rows (by decide +kernel) {pre}_P\n")
    if p:
        rows_prod("Q", f"L{k}t", rn(Bl, n), rn(f"Q{k}", n))
        w(f"theorem {pre}_hQ : checkMulL {Bl} L{k}t Q{k} {n} {p} {n} = true := checkMulL_of_rows (by decide +kernel) {pre}_Q\n")
    else:
        w(f"theorem {pre}_hQ : checkMulL {Bl} L{k}t Q{k} {n} {p} {n} = true := by decide +kernel\n")
    hs += [f"{pre}_hP", f"{pre}_hQ"]
    S3 = f"S{k}m" if ring else f"(zerosL {n} {n})"
    if ring:
        w(f"theorem {pre}_hS : checkMulL (colL r{k}) (colL z{k}) S{k}m {n} 1 {n} = true := by decide +kernel\n")
        hs.append(f"{pre}_hS")
    rows_all("sum", f"sumPred Q{k} {S3}", rn(f"P{k}", n))
    w(f"theorem {pre}_hsum : isSum3L P{k} Q{k} {S3} {n} = true := isSum3L_of_rows (by decide +kernel) {pre}_sum\n")
    hs.append(f"{pre}_hsum")
    if ring:
        w(f"theorem {pre}_hz : checkMulL [z{k}] {Bt} [List.replicate {p} 0] 1 {n} {p} = true := by decide +kernel\n")
        w(f"theorem {pre}_hx : checkMulL {Al} [x{k}] (colL (List.replicate {m} 0)) {m} {n} 1 = true := by decide +kernel\n")
        hs += [f"{pre}_hz", f"{pre}_hx"]
        w(f"theorem cp2_check{k} : checkCohomZ {n} {m} {p} {Al} {At} {Bl} {Bt} R{k} L{k}t P{k} Q{k} "
          f"S{k}m r{k} z{k} x{k} = true := by\n  rw [checkCohomZ, {', '.join(hs)}]; decide +kernel\n")
    else:
        if m and p:
            rows_prod("Z", Bt, rn(Al, m), [f"(List.replicate {p} 0)"] * m)
            w(f"theorem {pre}_hZ : checkMulL {Al} {Bt} (zerosL {m} {p}) {m} {n} {p} = true :=\n"
              f"  checkMulL_of_rows (by decide +kernel) {pre}_Z\n")
        else:
            w(f"theorem {pre}_hZ : checkMulL {Al} {Bt} (zerosL {m} {p}) {m} {n} {p} = true := by decide +kernel\n")
        hs.append(f"{pre}_hZ")
        w(f"theorem cp2_check{k} : checkExactZ {n} {m} {p} {Al} {At} {Bl} {Bt} R{k} L{k}t P{k} Q{k} "
          f"(zerosL {m} {p}) = true := by\n  rw [checkExactZ, {', '.join(hs)}]; decide +kernel\n")


def emit_cp2() -> None:
    facets = cp2_facets()
    fs, gens, cup = certificate(facets, 2)
    assert cup in (1, -1)
    n = [len(s) for s in fs]
    d = [dense_cob(fs[k], fs[k + 1]) for k in range(4)]
    vec = {deg: [g[0].get(s, 0) for s in fs[deg]] for deg, g in gens.items()}
    cyc = {deg: [g[1].get(s, 0) for s in fs[deg]] for deg, g in gens.items()}
    out: list[str] = []
    w = out.append
    w('''import Custodes.Matrix.CohomZList

/-! # The integral cohomology ring of ℂP² on its 9-vertex triangulation

GENERATED by `python/gen_projplanes.py`; checked independently by `python/check_projplanes.py`.

The complex is the Kühnel–Banchoff minimal triangulation of ℂP² (9 vertices, 36 four-simplices;
facets as in SageMath's `ComplexProjectivePlane()`, vertices renumbered 0–8). From the facet list
alone the kernel checks: the face lists (`cp2_faces*`), the coboundaries (`cp2_cob*`), and

* `cp2_H0`, `cp2_H2`, `cp2_H4`: `H⁰ ≅ H² ≅ H⁴ ≅ ℤ`, each isomorphism being pairing with an explicit
  integer cycle (for `H²`, a 2-sphere on 4 vertices; for `H⁴`, the fundamental cycle `F`, all
  coefficients `±1`);
* `cp2_H1`, `cp2_H3`: `H¹ = H³ = 0` (every cocycle is a coboundary);
* `cp2_ring`: the cocycle `x` generates `H²` and the Alexander–Whitney square `x ⌣ x` is sent to `-1`
  by the isomorphism `H⁴ ≃ ℤ`, so `x ⌣ x` generates `H⁴`: `H*(ℂP²; ℤ) ≅ ℤ[x]/(x³)` with `x` in
  degree 2.

Not formalised here (background): that this simplicial complex is homeomorphic to ℂP² (Kühnel–
Banchoff), that simplicial cohomology is singular cohomology, and that the cup product of cocycles
descends to cohomology. -/

namespace Custodes.CP2

open Matrix Custodes.Cert Custodes.Gluing

set_option maxRecDepth 1000000

''')
    E = Emitter(out)
    E.simps("facets", facets)
    for k in range(5):
        E.simps(f"S{k}", fs[k])
    w("\n")
    for k in range(5):
        w(f"theorem cp2_faces{k} : facesOK facets S{k} {k} = true := by decide +kernel\n")
    w("theorem cp2_S4 : S4 = facets := by decide +kernel\n\n")
    for k in range(4):
        E.zmat(f"d{k}", d[k])
        E.zmat(f"d{k}t", tr(d[k], n[k]))
        w(f"theorem cp2_cob{k} : cobL S{k} S{k + 1} = d{k} := by decide +kernel\n\n")
    w("end Custodes.CP2\n")
    base = HERE.parent / "lean/Custodes/Topology"
    (base / "CP2").mkdir(exist_ok=True)
    (base / "CP2/Data.lean").write_text("".join(out))
    def head(imp: str, doc: str) -> str:
        return (f"import {imp}\n\n/-! {doc} GENERATED by `python/gen_projplanes.py`. -/\n\n"
                "namespace Custodes.CP2\n\nopen Matrix Custodes.Cert Custodes.Gluing\n\n"
                "set_option maxRecDepth 1000000\n\n")
    # degree certificates, one module each (one kernel process per degree keeps memory bounded)
    for k in range(5):
        out.clear()
        w(head("Custodes.Topology.CP2.Data", f"Degree-{k} cohomology certificate for the 9-vertex ℂP²."))
        A: IMat = d[k] if k < 4 else []
        B: IMat = d[k - 1] if k > 0 else [[] for _ in range(n[0])]
        m = n[k + 1] if k < 4 else 0
        p = n[k - 1] if k > 0 else 0
        At = f"d{k}t" if k < 4 else "(List.replicate " + str(n[k]) + " [])"
        Al = f"d{k}" if k < 4 else "[]"
        Bl = f"d{k - 1}" if k > 0 else "(List.replicate " + str(n[0]) + " [])"
        Bt = f"d{k - 1}t" if k > 0 else "[]"
        zx = (cyc[k], vec[k]) if k in gens else None       # (cycle z, cocycle x) in a ring degree
        R, L, r = split(A, B, n[k], p, zx[0] if zx is not None else None)
        Lt = tr(L, n[k])
        P = mm(R, A) if m else [[0] * n[k] for _ in range(n[k])]
        Q = mm(B, L) if p else [[0] * n[k] for _ in range(n[k])]
        E.zmat(f"R{k}", R if m else [[] for _ in range(n[k])])
        E.zmat(f"L{k}t", Lt)
        E.zmat(f"P{k}", P)
        E.zmat(f"Q{k}", Q)
        if zx is not None:
            z, x = zx
            assert r is not None                           # split returns r exactly when z is given
            S = [[r[i] * z[j] for j in range(n[k])] for i in range(n[k])]
            E.zmat(f"S{k}m", S)
            E.zvec(f"r{k}", r)
            E.zvec(f"z{k}", z)
            E.zvec(f"x{k}", x)
            split_check(w, k, n[k], m, p, Al, At, Bl, Bt, True)
            w(f"""
/-- `H^{k}(ℂP²; ℤ) ≅ ℤ`, by pairing with the cycle `z{k}`. -/
theorem cp2_H{k} : ∃ e : Cohom (toMat {Al} : Matrix (Fin {m}) (Fin {n[k]}) ℤ)
    (toMat {Bl} : Matrix (Fin {n[k]}) (Fin {p}) ℤ) ≃ₗ[ℤ] ℤ,
    ∀ y, e (Submodule.Quotient.mk y) = vecL z{k} ⬝ᵥ (y : Fin {n[k]} → ℤ) :=
  cohom_equiv_int_of_check cp2_check{k}

""")
        else:
            split_check(w, k, n[k], m, p, Al, At, Bl, Bt, False)
            w(f"""
/-- `H^{k}(ℂP²; ℤ) = 0`: every integer {k}-cocycle is a coboundary. -/
theorem cp2_H{k} : LinearMap.ker (toLin' (toMat {Al} : Matrix (Fin {m}) (Fin {n[k]}) ℤ)) =
    LinearMap.range (toLin' (toMat {Bl} : Matrix (Fin {n[k]}) (Fin {p}) ℤ)) :=
  ker_eq_range_of_check cp2_check{k}

""")
        w("end Custodes.CP2\n")
        (base / f"CP2/Deg{k}.lean").write_text("".join(out))
    out.clear()
    w(head("Custodes.Topology.CP2.Deg0\nimport Custodes.Topology.CP2.Deg1\nimport Custodes.Topology.CP2.Deg2\n"
           "import Custodes.Topology.CP2.Deg3\nimport Custodes.Topology.CP2.Deg4",
           "The integral cohomology ring of ℂP²: assembly (see `CP2/Data.lean` for the overview)."))
    w(f"""/-- The cup square of the degree-2 generator, on the facets. -/
def xx : List ℤ := cupVec S2 x2 S4 2

theorem cp2_cup : dotL z4 xx = {cup} := by decide +kernel

theorem cp2_x_cocycle : checkMulL d2 [x2] (colL (List.replicate {n[3]} 0)) {n[3]} {n[2]} 1 = true := by
  decide +kernel

theorem cp2_pair2 : dotL z2 x2 = 1 := by decide +kernel

/-- **The ring.** `H²(ℂP²; ℤ) ≅ ℤ` and `H⁴(ℂP²; ℤ) ≅ ℤ` by pairing with `z2` and with the fundamental
cycle `z4`; the cocycle `x2` is sent to `1` and its cup square `x2 ⌣ x2` to `{cup}`. -/
theorem cp2_ring :
    (∃ e : Cohom (toMat d2 : Matrix (Fin {n[3]}) (Fin {n[2]}) ℤ) (toMat d1 : Matrix (Fin {n[2]}) (Fin {n[1]}) ℤ) ≃ₗ[ℤ] ℤ,
      ∀ y, e (Submodule.Quotient.mk y) = vecL z2 ⬝ᵥ (y : Fin {n[2]} → ℤ)) ∧
    (∃ e : Cohom (toMat [] : Matrix (Fin 0) (Fin {n[4]}) ℤ) (toMat d3 : Matrix (Fin {n[4]}) (Fin {n[3]}) ℤ) ≃ₗ[ℤ] ℤ,
      ∀ y, e (Submodule.Quotient.mk y) = vecL z4 ⬝ᵥ (y : Fin {n[4]} → ℤ)) ∧
    (toMat d2 : Matrix (Fin {n[3]}) (Fin {n[2]}) ℤ) *ᵥ vecL x2 = 0 ∧
    vecL z2 ⬝ᵥ (vecL x2 : Fin {n[2]} → ℤ) = 1 ∧ vecL z4 ⬝ᵥ (vecL xx : Fin {n[4]} → ℤ) = {cup} := by
  refine ⟨cp2_H2, cp2_H4, ?_, ?_, ?_⟩
  · funext i
    have e := congrFun (congrFun (checkMulL_sound cp2_x_cocycle) i) 0
    have z0 : ((colL (List.replicate {n[3]} 0)).getD i []).getD 0 0 = 0 := by
      rw [colL_getD, List.getD_eq_getElem?_getD, List.getElem?_replicate_of_lt i.isLt]; rfl
    simp only [Matrix.mul_apply, transpose_apply, toMat, Matrix.of_apply, Fin.val_zero, z0,
      List.getD_cons_zero] at e
    simpa only [mulVec, dotProduct, toMat, Matrix.of_apply, vecL, Pi.zero_apply] using e
  · rw [← cp2_pair2, dotL_eq z2 x2 {n[2]} (by decide) (by decide)]; rfl
  · rw [← cp2_cup, dotL_eq z4 xx {n[4]} (by decide) (by decide +kernel)]; rfl

end Custodes.CP2
""")
    path = base / "CP2.lean"
    path.write_text("".join(out))
    print(f"wrote {path}: f = {n}, cup = {cup}, |supp z2| = {sum(1 for v in cyc[2] if v)}")


def emit_hp2() -> None:
    facets = hp2_facets()
    fs, gens, cup = certificate(facets, 4)
    x, z = gens[4]
    F = gens[8][1]
    data: dict[str, object] = {"source": "Brehm-Kuehnel 15-vertex HP^2 (SageMath QuaternionicProjectivePlane), vertices 0-14",
            "facets": [list(f) for f in facets],
            "x4": [[list(s), v] for s, v in sorted(x.items())],
            "z4": [[list(s), v] for s, v in sorted(z.items())],
            "F": [[list(s), v] for s, v in sorted(F.items())],
            "x0": [[list(s), v] for s, v in sorted(gens[0][0].items())],
            "cup": cup, "f_vector": [len(s) for s in fs]}
    path = HERE / "data" / "hp2_cert.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {path}: f = {data['f_vector']}, cup = {cup}, |supp x4| = {len(x)}, |supp z4| = {len(z)}")


if __name__ == "__main__":
    emit_cp2()
    emit_hp2()
