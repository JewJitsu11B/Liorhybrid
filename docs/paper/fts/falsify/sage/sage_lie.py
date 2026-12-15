"""Sage second implementation: the Lie algebras and Killing forms of both FTS editions.

Claims checked (Matrix edition p. = M, Category edition p. = C):
  Killing section (M12-13, C11-12)
    gl(2) Killing form tr(ad_A ad_B) = 4 tr(A'B'), A' = A - (tr A/2) 1; centre in its kernel (degenerate on u(2)).
    su(2): kappa = 4 tr(AB), negative definite; det A = -1/2 tr A^2 = -1/8 kappa(A, A) for A in su(2).
    u(2) = u(1) + su(2): real Killing form has a 1-dimensional radical, the centre i1.
    det on the generator slice A = y0 (i1) + y.e is -(y0)^2 + |y|^2, signature (-,+,+,+); det(iX) = -det X.
    sl(2,C)_R = su(2) + i su(2): real Killing form = 8 Re tr(AB), signature (3,3), rotations < 0, boosts > 0.
    sl(2,C)_R = so(1,3): A -> (X -> AX + XA^dagger) is an injective Lie algebra map into so(1,3) (dim 6), carrying
      Killing to Killing (Sage computes both Killing forms from structure constants).
    Wedge Lambda^2 Herm -> sl(2,C)_R, U^V -> 1/4 (U adj V - V adj U): bijective, SL(2,C)-equivariant,
      -det h = 1/4 kappa_R(A, A) with h the Gram matrix of <X,Y> = 1/2 tr(X adj Y); timelike / null / spacelike planes.
    Three readouts: det X = 1/4 (tr X)^2 + 1/8 kappa(iX, iX) for Hermitian X (kappa from Sage's gl(2) Killing matrix).
  Lorentz section (M9, C8-9): det X = t^2 - |x|^2 = <X,X>, X adj X = det X 1, <,> symmetric and non-degenerate.
Each block has a negative control (a perturbed constant or sign that the check must reject).
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH sage sage_lie.py
"""
import itertools
from collections.abc import Callable

from sage.all import QQ, LieAlgebra, PolynomialRing, lie_algebras, matrix  # pyright: ignore[reportMissingImports]  # sage ships no stubs

from sgcommon import I_, KI, SageObj, Tally, adj2, dag, im_, mat, one2, pauli, re_, re_poly, signature

T = Tally(55)   # pinned: checks before finish()'s count check, its self-test included
SIG: list[SageObj] = pauli()
E: list[SageObj] = [-I_ * s for s in SIG]            # e_j = -i sigma_j (su(2) channel units)
SL_BASIS: list[SageObj] = E + SIG                     # rotations e_1..e_3, boosts sigma_1..sigma_3
HERM_BASIS: list[SageObj] = [one2()] + SIG            # time 1, space sigma_j
ETA: SageObj = matrix.diagonal(QQ, [1, -1, -1, -1])


def tr(m: SageObj) -> SageObj:
    return m.trace()


def sl_coords(a: SageObj) -> list[SageObj]:
    """Real coordinates of a traceless 2x2 complex matrix in SL_BASIS: a = sum c_j sigma_j, c_j = tr(a sigma_j)/2."""
    c = [tr(a * s) / 2 for s in SIG]
    return [-im_(z) for z in c] + [re_(z) for z in c]


def herm_coords(x: SageObj) -> list[SageObj]:
    """(t, x, y, z) of a Hermitian matrix t 1 + x.sigma."""
    return [re_(tr(x) / 2)] + [re_(tr(x * s) / 2) for s in SIG]


def from_sl(v: list[SageObj]) -> SageObj:
    out = mat([[0, 0], [0, 0]])
    for c, b in zip(v, SL_BASIS):
        out = out + c * b
    return out


def lie_from_basis(basis: list[SageObj], coords: Callable[[SageObj], list[SageObj]], names: str) -> SageObj:
    """Sage LieAlgebra over QQ from a matrix basis closed under the commutator (structure constants computed here)."""
    n = len(basis)
    nm = names.split(",")
    sc: dict[tuple[str, str], dict[str, SageObj]] = {}
    for a, b in itertools.combinations(range(n), 2):
        br = basis[a] * basis[b] - basis[b] * basis[a]
        cs = coords(br)
        d = {nm[k]: cs[k] for k in range(n) if cs[k] != 0}
        if d:
            sc[(nm[a], nm[b])] = d
    return LieAlgebra(QQ, sc, names=names)


def so_coords(m: SageObj, basis: list[SageObj]) -> list[SageObj]:
    """Coordinates of a 4x4 rational matrix in a given basis of so(1,3) (solved by Sage)."""
    a = matrix(QQ, [b.list() for b in basis]).transpose()
    return list(a.solve_right(matrix(QQ, [m.list()]).transpose()).column(0))


def cong_rep(a: SageObj) -> SageObj:
    """4x4 real matrix of X -> aX + X a^dagger on Herm (basis 1, sigma_j): the derivative of the congruence action."""
    return matrix(QQ, [herm_coords(a * h + h * dag(a)) for h in HERM_BASIS]).transpose()


def mink(x: SageObj, y: SageObj) -> SageObj:
    return tr(x * adj2(y)) / 2


def killing_blocks() -> None:
    # --- gl(2) (complex Lie algebra; same structure constants over QQ): Sage's Killing matrix vs 4 tr(A'B')
    g = lie_algebras.gl(QQ, 2)
    kg = g.killing_form_matrix()
    eij = [matrix(QQ, 2, 2, {(r, c): 1}) for r in range(2) for c in range(2)]  # Sage's gl(2) basis order E00,E01,E10,E11

    def k4(a: SageObj, b: SageObj) -> SageObj:
        ap = a - (a.trace() / 2) * matrix.identity(QQ, 2)
        bp = b - (b.trace() / 2) * matrix.identity(QQ, 2)
        return 4 * (ap * bp).trace()
    mine = matrix(QQ, 4, 4, [k4(a, b) for a in eij for b in eij])
    T.check(kg == mine, "gl(2) Killing form tr(ad ad) = 4 tr(A'B') (Sage killing_form_matrix)")
    T.control(kg == matrix(QQ, 4, 4, [4 * (a * b).trace() for a in eij for b in eij]), "kappa = 4 tr(AB) on all of gl(2)")
    ident = vector_of([1, 0, 0, 1])
    T.check(kg * ident == 0, "centre (identity) lies in the kernel of the gl(2) Killing form")

    # --- su(2) real Killing form (Sage) = 4 tr(AB), negative definite
    def su_coords(m: SageObj) -> list[SageObj]:
        return sl_coords(m)[:3]
    su = lie_from_basis(E, su_coords, "a,b,c")
    ksu = su.killing_form_matrix()
    T.check(ksu == matrix(QQ, 3, 3, [re_(4 * tr(a * b)) for a in E for b in E]), "su(2): Sage Killing = 4 tr(AB)")
    T.check(signature(ksu) == (0, 3, 0), "su(2) Killing form negative definite")
    T.control(signature(ksu) == (3, 0, 0), "su(2) Killing positive definite")
    # --- u(2): radical of the real Killing form is the centre i1
    u2 = [I_ * one2()] + E
    ku = matrix(QQ, 4, 4, [re_(4 * tr((a - tr(a) / 2 * one2()) * (b - tr(b) / 2 * one2()))) for a in u2 for b in u2])
    T.check(ku.rank() == 3, "kappa on u(2) degenerate, radical = span(i1) (centre) [1/2]")
    T.check(ku.column(0) == 0, "kappa on u(2) degenerate, radical = span(i1) (centre) [2/2]")
    T.check(signature(ku) == (0, 3, 1), "kappa on u(2): signature (0,3) plus a 1-dim radical")

    # --- sl(2,C)_R: Sage Killing of the real 6-dim Lie algebra vs 8 Re tr(AB); signature (3,3)
    sl = lie_from_basis(SL_BASIS, sl_coords, "r1,r2,r3,b1,b2,b3")
    ksl = sl.killing_form_matrix()
    k8 = matrix(QQ, 6, 6, [re_(8 * tr(a * b)) for a in SL_BASIS for b in SL_BASIS])
    T.check(ksl == k8, "sl(2,C)_R: Sage Killing form = 8 Re tr(AB)")
    T.control(ksl == matrix(QQ, 6, 6, [re_(4 * tr(a * b)) for a in SL_BASIS for b in SL_BASIS]), "real Killing = 4 Re tr(AB)")
    T.check(signature(ksl) == (3, 3, 0), "real Killing form of sl(2,C)_R has signature (3,3)")
    T.control(signature(ksl) == (4, 2, 0), "signature (4,2)")
    T.check(signature(ksl.submatrix(0, 0, 3, 3)) == (0, 3, 0), "rotations su(2): kappa < 0")
    T.check(signature(ksl.submatrix(3, 3, 3, 3)) == (3, 0, 0), "boosts (traceless Hermitian): kappa > 0")
    T.check(ksl.det() != 0, "sl(2,C)_R semisimple (Killing form non-degenerate, Cartan's criterion)")

    # --- so(1,3): basis from the defining equations, Sage Killing, and the congruence map as an isomorphism
    rows: list[list[SageObj]] = []
    for r, c in itertools.product(range(4), repeat=2):
        row = [QQ(0)] * 16
        # (M^T eta + eta M)[r,c] = M[c,r] eta[c,c] + eta[r,r] M[r,c]
        row[4 * c + r] += ETA[c, c]
        row[4 * r + c] += ETA[r, r]
        rows.append(row)
    so_basis = [matrix(QQ, 4, 4, list(v)) for v in matrix(QQ, rows).right_kernel().basis()]
    T.check(len(so_basis) == 6, "dim so(1,3) = 6")
    def so_c(m: SageObj) -> list[SageObj]:
        return so_coords(m, so_basis)
    so = lie_from_basis(so_basis, so_c, "m1,m2,m3,m4,m5,m6")
    kso = so.killing_form_matrix()
    T.check(signature(kso) == (3, 3, 0), "Killing form of so(1,3) has signature (3,3) (Sage)")
    imgs = [cong_rep(a) for a in SL_BASIS]
    T.check(all(m.transpose() * ETA + ETA * m == 0 for m in imgs), "congruence derivative lands in so(1,3)")
    T.check(matrix(QQ, [m.list() for m in imgs]).rank() == 6, "A -> (X -> AX + XA^dagger) is injective, onto so(1,3)")
    hom = all(cong_rep(a * b - b * a) == cong_rep(a) * cong_rep(b) - cong_rep(b) * cong_rep(a)
              for a in SL_BASIS for b in SL_BASIS)
    T.check(hom, "congruence derivative is a Lie algebra homomorphism (all 36 brackets)")
    p = matrix(QQ, [so_coords(m, so_basis) for m in imgs]).transpose()
    T.check(p.transpose() * kso * p == ksl, "the isomorphism sl(2,C)_R -> so(1,3) carries Killing form to Killing form")
    T.check(all(QQ(2) * (cong_rep(a) * cong_rep(b)).trace() == re_(8 * tr(a * b)) for a in SL_BASIS for b in SL_BASIS),
            "kappa_so(1,3) = 2 tr(L_A L_B) = 8 Re tr(AB)")


def vector_of(v: list[int]) -> SageObj:
    from sage.all import vector  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    return vector(QQ, v)


def symbolic_blocks() -> None:
    r = PolynomialRing(KI, "t,x,y,z,y0,y1,y2,y3")
    t, x, y, z, y0, y1, y2, y3 = r.gens()
    s = [matrix(r, m) for m in SIG]
    one = matrix.identity(r, 2)
    X = t * one + x * s[0] + y * s[1] + z * s[2]
    # Lorentz: det X = t^2 - |x|^2 = <X,X>, X adj X = det X 1
    T.check(X.det() == t**2 - x**2 - y**2 - z**2, "det X = t^2 - x^2 - y^2 - z^2")
    T.check(X * X.adjugate() == X.det() * one, "X adj X = (det X) 1")
    T.check((X * X.adjugate()).trace() / 2 == X.det(), "<X,X> = 1/2 tr(X adj X) = det X")
    T.check(X.adjugate() == t * one - x * s[0] - y * s[1] - z * s[2], "adj(t + x.sigma) = t - x.sigma")
    # generator slice A = y0 (i1) + y.e
    e = [-I_ * m for m in s]
    A = y0 * I_ * one + y1 * e[0] + y2 * e[1] + y3 * e[2]
    T.check(A.det() == -y0**2 + y1**2 + y2**2 + y3**2, "det A = -(y0)^2 + |y|^2 on the generator slice")
    T.control(A.det() == y0**2 + y1**2 + y2**2 + y3**2, "det A positive definite on u(2)")
    T.check((I_ * X).det() == -X.det(), "det(iX) = -det X")
    A0 = y1 * e[0] + y2 * e[1] + y3 * e[2]
    kap = 4 * (A0 * A0).trace()  # gl(2) Killing on traceless A0 (checked against Sage above)
    T.check(A0.det() == y1**2 + y2**2 + y3**2, "su(2): det A = |y|^2 = -1/2 tr A^2 = -1/8 kappa(A,A) [1/3]")
    T.check(A0.det() == -(A0 * A0).trace() / 2, "su(2): det A = |y|^2 = -1/2 tr A^2 = -1/8 kappa(A,A) [2/3]")
    T.check(A0.det() == -kap / 8, "su(2): det A = |y|^2 = -1/2 tr A^2 = -1/8 kappa(A,A) [3/3]")
    T.control(A0.det() == -kap / 4, "det A = -1/4 kappa(A,A)")
    # three readouts with Sage's gl(2) Killing matrix applied to iX
    kg = lie_algebras.gl(QQ, 2).killing_form_matrix().change_ring(r)
    from sage.all import vector  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    iX = I_ * X
    v = vector(r, [iX[0, 0], iX[0, 1], iX[1, 0], iX[1, 1]])
    kiX = v * kg * v
    T.check(X.det() == X.trace() ** 2 / 4 + kiX / 8, "det X = 1/4 (tr X)^2 + 1/8 kappa(iX,iX) (Sage gl(2) Killing)")
    T.control(X.det() == X.trace() ** 2 / 4 + kiX / 4, "three-way identity with 1/4 kappa")
    T.check(x**2 + y**2 + z**2 == X.trace() ** 2 / 4 - X.det(), "|x|^2 = 1/4 (tr X)^2 - det X = -1/8 kappa(iX,iX) [1/2]")
    T.check(x**2 + y**2 + z**2 == -kiX / 8, "|x|^2 = 1/4 (tr X)^2 - det X = -1/8 kappa(iX,iX) [2/2]")


def wedge_blocks() -> None:
    r = PolynomialRing(KI, "t0,x0,y0,z0,t1,x1,y1,z1")
    g = r.gens()
    one = matrix.identity(r, 2)
    s = [matrix(r, m) for m in SIG]
    U = g[0] * one + g[1] * s[0] + g[2] * s[1] + g[3] * s[2]
    V = g[4] * one + g[5] * s[0] + g[6] * s[1] + g[7] * s[2]
    T.check([(U * m).trace() / 2 for m in [one] + s] + [(V * m).trace() / 2 for m in [one] + s] == list(g),
            "the ansatz U, V is the general pair of Hermitian coordinates (t0..z0, t1..z1)")

    def mk(a: SageObj, b: SageObj) -> SageObj:
        return (a * b.adjugate()).trace() / 2

    def wedge(a: SageObj, b: SageObj) -> SageObj:
        return (a * b.adjugate() - b * a.adjugate()) / 4
    A = wedge(U, V)
    h = matrix(r, [[mk(U, U), mk(U, V)], [mk(V, U), mk(V, V)]])
    kap_r = re_poly(8 * (A * A).trace())
    T.check(A.trace() == 0, "U ^ V lands in sl(2,C) (traceless)")
    T.check(-h.det() == kap_r / 4, "-det h = 1/4 kappa_R(A,A), kappa_R = 8 Re tr")
    T.control(-h.det() == re_poly(4 * (A * A).trace()) / 4, "Gram identity with the complex 4 tr form")
    T.check(mk(U, V) == mk(V, U), "<X,Y> = 1/2 tr(X adj Y) symmetric")
    # equivariance for sample G in SL(2, QQ(i))
    gs = [mat([[1, 1], [0, 1]]), mat([[2, 0], [0, QQ(1) / 2]]), mat([[1, 0], [I_, 1]]), mat([[1 + I_, 1], [1, 1 - I_]])]
    eq = True
    for G0 in gs:
        if G0.det() != 1:
            eq = False
            continue
        G = G0.change_ring(r)
        Gd = matrix(r, dag(G0))
        if wedge(G * U * Gd, G * V * Gd) != G * A * G.inverse():
            eq = False
    T.check(eq, "wedge is SL(2,C)-equivariant: (GUG^dag) ^ (GVG^dag) = G (U^V) G^-1 (4 samples)")
    # bijective: images of the 6 basis bivectors span sl(2,C)_R
    hb = HERM_BASIS
    imgs = [sl_coords((hb[a] * adj2(hb[b]) - hb[b] * adj2(hb[a])) / 4) for a, b in itertools.combinations(range(4), 2)]
    T.check(matrix(QQ, imgs).rank() == 6, "Lambda^2 Herm -> sl(2,C)_R is bijective (rank 6)")
    # plane types
    one_k = one2()

    def gram_det_and_kappa(a: SageObj, b: SageObj) -> tuple[SageObj, SageObj, bool]:
        hh = matrix(KI, [[mink(a, a), mink(a, b)], [mink(b, a), mink(b, b)]])
        w = (a * adj2(b) - b * adj2(a)) / 4
        return (-hh.det(), re_(8 * tr(w * w)), w != 0)
    tl = gram_det_and_kappa(one_k, SIG[0])
    nl = gram_det_and_kappa(one_k + SIG[0], SIG[1])
    sp = gram_det_and_kappa(SIG[0], SIG[1])
    T.check(tl[0] > 0, "timelike plane span(1, sigma_x): -det h > 0, kappa > 0 (boost-like) [1/2]")
    T.check(tl[1] > 0, "timelike plane span(1, sigma_x): -det h > 0, kappa > 0 (boost-like) [2/2]")
    T.check(nl[0] == 0, "null plane span(1+sigma_x, sigma_y): -det h = 0, A != 0 nilpotent [1/3]")
    T.check(nl[1] == 0, "null plane span(1+sigma_x, sigma_y): -det h = 0, A != 0 nilpotent [2/3]")
    T.check(nl[2], "null plane span(1+sigma_x, sigma_y): -det h = 0, A != 0 nilpotent [3/3]")
    T.check(sp[0] < 0, "spacelike plane span(sigma_x, sigma_y): -det h < 0 (root not real), rotation [1/2]")
    T.check(sp[1] < 0, "spacelike plane span(sigma_x, sigma_y): -det h < 0 (root not real), rotation [2/2]")
    # printed (pre-correction) claim: root real only on boost-like (kappa > 0) planes. The null plane refutes it.
    T.control(not (nl[0] >= 0 and not nl[1] > 0), "'root real only on boost-like planes' (null plane is a counterexample)")


def main() -> None:
    T.check(all(sl_coords(from_sl([QQ(k == j) for k in range(6)])) == [QQ(k == j) for k in range(6)] for j in range(6)),
            "sl coordinates invert the basis")
    killing_blocks()
    symbolic_blocks()
    wedge_blocks()
    T.finish()


if __name__ in ("__main__", "sage.all"):  # "sage.all" when run as `sage <script>.py`
    main()
