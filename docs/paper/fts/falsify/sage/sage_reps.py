"""Sage second implementation: representation-theoretic claims of both FTS editions.

Equivariance is tested at the Lie-algebra level; SL(2,C), U(2) and SU(2) are connected, so invariance under the
Lie algebra is invariance under the group. All linear algebra is exact over QQ (real coordinates).
Claims checked (M = Matrix edition page, C = Category edition page):
  Motivation (M4-5, C4): K = SL(2,C) x U(2) on V = M2(C) by J -> G J U^dagger, on Herm by congruence:
    Hom_K(V, Herm) = 0; Hom_K(Sym^2_R V, Herm) = R c with c(J) = J J^dagger; Hom_S(V, Herm) = 0 (left action);
    Herm irreducible (End_S(Herm) = R); left V = two columns, each a copy of the spinor (1/2,0), End_S(V) = M2(C).
  Origin / Definition 1 (M4, C4): the only SL(2,C)-invariant linear functional on Herm is 0; Herm^* has dim 4.
  Lorentz (M9, C8): under congruence M2(C) = Herm + iHerm, two copies of the real (1/2,1/2).
  Killing (M12-13, C11-12): Hom_SU(2)(Sym^2 3, 1) = 1-dim; SU(2)-invariant quadratics on Herm = 1 + 3 span 2 dims;
    likewise on u(2); 1 (x) 3 has no invariant; channel index splits 1 + 3 under SU(2) conjugation.
  Wedge / necessity chain (M12, M18, C12, C17): (1/2,1/2)^{(x)2} = (0,0)+(1,0)+(0,1)+(1,1); Lambda^2 = (1,0)+(0,1);
    Sym^2 = (0,0)+(1,1); restriction to SU(2): (1/2,1/2) -> 1 + 3.
  Transpose bullet (M5, C5): Sym^2 C^2 under X -> G X G^T is (1,0), complex dim 3, irreducible (weights 2, 0, -2).
  Bell (M17, C16): Hom_S(C^2 (x) C^2, C) = C eps, eps antisymmetric; cup = eps^-1 also invariant (snake checked in
    sage_category.py).
  Real / complex / quaternionic type: (1/2) of SU(2) quaternionic (FS -1), adjoint 3 real (FS +1), by Sage's
    WeylCharacterRing and, as a second check, by GAP on the binary icosahedral group SL(2,5) < SU(2).
Run: PATH=/opt/miniforge/envs/sage/bin:$PATH sage sage_reps.py
"""
import itertools

from sage.all import QQ, WeylCharacterRing, libgap, matrix  # pyright: ignore[reportMissingImports]  # sage ships no stubs

from sgcommon import I_, SageObj, Tally, dag, mat, one2, pauli, re_, realify

T = Tally(49)   # pinned: checks before finish()'s count check, its self-test included
SIG: list[SageObj] = pauli()
E: list[SageObj] = [-I_ * s for s in SIG]
SL_BASIS: list[SageObj] = E + SIG
U2_BASIS: list[SageObj] = [I_ * one2()] + E
HERM_BASIS: list[SageObj] = [one2()] + SIG
# real basis of V = M2(C): E_kl then i E_kl, matching realify (Re of entries, then Im of entries)
V_BASIS: list[SageObj] = [mat([[int(k == 0), int(k == 1)], [int(k == 2), int(k == 3)]]) for k in range(4)]
V_BASIS = V_BASIS + [I_ * b for b in V_BASIS]


def herm_coords(x: SageObj) -> list[SageObj]:
    return [re_(x.trace() / 2)] + [re_((x * s).trace() / 2) for s in SIG]


def rep_on(basis: list[SageObj], coords_dim: int, f_img: list[list[SageObj]]) -> SageObj:
    """Matrix (columns = coordinates of images of the basis)."""
    m = matrix(QQ, f_img).transpose()
    assert m.nrows() == coords_dim and m.ncols() == len(basis)
    return m


def v_left(a: SageObj) -> SageObj:
    return rep_on(V_BASIS, 8, [realify(a * b) for b in V_BASIS])


def v_right(b: SageObj) -> SageObj:
    """Derivative of J -> J U^dagger at U = exp(tB): J -> -J B."""
    return rep_on(V_BASIS, 8, [realify(-(v * b)) for v in V_BASIS])


def v_cong(a: SageObj) -> SageObj:
    return rep_on(V_BASIS, 8, [realify(a * v + v * dag(a)) for v in V_BASIS])


def herm_cong(a: SageObj) -> SageObj:
    return rep_on(HERM_BASIS, 4, [herm_coords(a * h + h * dag(a)) for h in HERM_BASIS])


def zero(n: int) -> SageObj:
    return matrix(QQ, n, n)


def hom_dim(pairs: list[tuple[SageObj, SageObj]]) -> int:
    """dim of {L : rho_W(x) L = L rho_V(x) for all x}; pairs = [(rho_V(x), rho_W(x))]."""
    blocks = []
    for rv, rw in pairs:
        n = rv.nrows()
        m = rw.nrows()
        blocks.append(matrix.identity(QQ, n).tensor_product(rw) - rv.transpose().tensor_product(matrix.identity(QQ, m)))
    big = matrix(QQ, 0, blocks[0].ncols())
    for b in blocks:
        big = big.stack(b)
    return int(big.ncols() - big.rank())


def sym_basis(n: int) -> list[SageObj]:
    out = []
    for p in range(n):
        for q in range(p, n):
            s = matrix(QQ, n, n)
            s[p, q] = 1
            s[q, p] = 1
            out.append(s)
    return out


def quad_operator(pairs: list[tuple[SageObj, SageObj]], n: int, m: int) -> SageObj:
    """Linear map on tuples (B_0..B_{m-1}) of symmetric n x n matrices whose kernel is Hom(Sym^2 V, W):
    rho^T B_mu + B_mu rho - sum_nu sigma_{mu nu} B_nu = 0 for every generator (rho on V, sigma on W)."""
    sb = sym_basis(n)
    cols = []
    for nu in range(m):
        for s in sb:
            col: list[SageObj] = []
            for rv, rw in pairs:
                for mu in range(m):
                    blk = -rw[mu, nu] * s
                    if mu == nu:
                        blk = blk + rv.transpose() * s + s * rv
                    col.extend(blk.list())
            cols.append(col)
    return matrix(QQ, cols).transpose()


def sym_coords(b: list[SageObj], n: int) -> list[SageObj]:
    """Coordinates of symmetric matrices B_mu in the sym_basis (diagonal entries, then off-diagonal ones)."""
    out: list[SageObj] = []
    for bm in b:
        for p in range(n):
            for q in range(p, n):
                out.append(bm[p, q])
    return out


def motivation_blocks() -> None:
    k_pairs_lin = [(v_left(a), herm_cong(a)) for a in SL_BASIS] + [(v_right(b), zero(4)) for b in U2_BASIS]
    T.check(hom_dim(k_pairs_lin) == 0, "Hom_K(V, Herm) = 0")
    T.check(hom_dim([(v_left(a), herm_cong(a)) for a in SL_BASIS]) == 0, "Hom_S(V, Herm) = 0 for the left action")
    T.control(hom_dim([(zero(8), zero(4)) for _ in SL_BASIS]) == 0, "Hom = 0 for the trivial action (must be 32)")
    op = quad_operator(k_pairs_lin, 8, 4)
    kd = int(op.ncols() - op.rank())
    T.check(kd == 1, f"Hom_K(Sym^2_R V, Herm) is 1-dimensional (got {kd})")
    # the closure's polar form beta(J, K) = 1/2 (J K^dag + K J^dag), as 4 symmetric 8x8 matrices
    bmu = [matrix(QQ, 8, 8) for _ in range(4)]
    for p, q in itertools.product(range(8), repeat=2):
        hc = herm_coords((V_BASIS[p] * dag(V_BASIS[q]) + V_BASIS[q] * dag(V_BASIS[p])) / 2)
        for mu in range(4):
            bmu[mu][p, q] = hc[mu]
    from sage.all import vector  # pyright: ignore[reportMissingImports]  # sage ships no stubs
    cvec = vector(QQ, sym_coords(bmu, 8))
    T.check(cvec != 0, "c(J) = J J^dagger spans Hom_K(Sym^2 V, Herm) [1/2]")
    T.check(op * cvec == 0, "c(J) = J J^dagger spans Hom_K(Sym^2 V, Herm) [2/2]")
    # negative control: the transpose closure J J^T is not in it (not even Hermitian-valued; use its Hermitian part)
    bt = [matrix(QQ, 8, 8) for _ in range(4)]
    for p, q in itertools.product(range(8), repeat=2):
        w = (V_BASIS[p] * V_BASIS[q].transpose() + V_BASIS[q] * V_BASIS[p].transpose()) / 2
        hc = herm_coords((w + dag(w)) / 2)
        for mu in range(4):
            bt[mu][p, q] = hc[mu]
    T.control(op * vector(QQ, sym_coords(bt, 8)) == 0, "Hermitian part of J J^T is K-equivariant")
    # Definition 1: invariant functionals on Herm
    T.check(hom_dim([(herm_cong(a), zero(1)) for a in SL_BASIS]) == 0, "only SL(2,C)-invariant functional on Herm is 0")
    T.check(hom_dim([(zero(4), zero(1))]) == 4, "Herm^* = Hom_Vect(Herm, R) has dim 4 (separates Herm)")
    # Herm absolutely irreducible; V left: End = M2(C) (dim 8); V congruence: End = M2(R) (two real copies)
    T.check(hom_dim([(herm_cong(a), herm_cong(a)) for a in SL_BASIS]) == 1, "End_S(Herm) = R: Herm irreducible, real type")
    T.check(hom_dim([(v_left(a), v_left(a)) for a in SL_BASIS]) == 8, "End_S(V, left) = M2(C): two copies of complex-type (1/2,0)")
    T.check(hom_dim([(v_cong(a), v_cong(a)) for a in SL_BASIS]) == 4, "End_S(V, congruence) = M2(R): Herm + iHerm, two real copies")
    T.check(hom_dim([(herm_cong(a), v_cong(a)) for a in SL_BASIS]) == 2, "Hom_S(Herm, V_cong) = 2: H and A = i.H")
    # columns P+-: invariant, each a copy of the spinor, not isomorphic to Herm
    pp = (one2() + SIG[2]) / 2
    colp = [realify(v * pp) for v in V_BASIS]
    T.check(matrix(QQ, colp).rank() == 4, "V P+ is 4-dimensional (one column)")
    T.check(all(matrix(QQ, colp + [realify(a * v * pp) for v in V_BASIS]).rank() == 4 for a in SL_BASIS),
            "V P+ is invariant under the left action")


def su2_blocks() -> None:
    ad3 = [matrix(QQ, [[re_(((a * b - b * a) * dag(c)).trace() / 2) for b in E] for c in E]) for a in E]
    T.check(all((a * b - b * a) == sum((ad3[i][j, k] * E[j] for j in range(3)), mat([[0, 0], [0, 0]]))
                for i, a in enumerate(E) for k, b in enumerate(E)), "ad matrices of su(2) in the basis e_j")
    # invariant symmetric forms: Hom(Sym^2 W, 1)
    def inv_forms(reps: list[SageObj], n: int) -> int:
        op = quad_operator([(r, zero(1)) for r in reps], n, 1)
        return int(op.ncols() - op.rank())
    T.check(inv_forms(ad3, 3) == 1, "Hom_SU(2)(Sym^2 3, 1) is 1-dimensional")
    hc = [herm_cong(a) for a in E]
    T.check(inv_forms(hc, 4) == 2, "SU(2)-invariant quadratics on Herm (1 + 3) span 2 dimensions")
    T.control(inv_forms(hc, 4) == 3, "three independent invariant quadratics (a cross term 1 (x) 3)")
    u2c = [rep_on(U2_BASIS, 4, [[re_((((a * b - b * a)) * dag(c)).trace() / 2) for c in U2_BASIS] for b in U2_BASIS]) for a in E]
    T.check(inv_forms(u2c, 4) == 2, "SU(2)-invariant quadratics on u(2) = 1 + 3 span 2 dimensions")
    T.check(hom_dim([(zero(1), r.submatrix(1, 1, 3, 3)) for r in hc]) == 0, "Hom_SU(2)(1, 3) = 0: no 1 (x) 3 invariant")
    # channel index a = 0..3 under conjugation: e0 singlet, span(e_j) irreducible 3
    T.check(all(r.column(0) == 0 and r.row(0) == 0 for r in u2c), "e0 (here i1) spans a trivial summand")
    T.check(hom_dim([(r.submatrix(1, 1, 3, 3), r.submatrix(1, 1, 3, 3)) for r in u2c]) == 1, "span(e_j) is irreducible (End = R)")


def spinor_blocks() -> None:
    h = matrix(QQ, [[1, 0], [0, -1]])
    e = matrix(QQ, [[0, 1], [0, 0]])
    f = matrix(QQ, [[0, 0], [1, 0]])
    sl2 = [h, e, f]
    # all invariant bilinear forms B: x^T B + B x = 0
    rows = []
    for x in sl2:
        rows.append(matrix.identity(QQ, 2).tensor_product(x.transpose()) + x.transpose().tensor_product(matrix.identity(QQ, 2)))
    big = rows[0].stack(rows[1]).stack(rows[2])
    ker = big.right_kernel()
    T.check(ker.dimension() == 1, "Hom_S(C^2 (x) C^2, C) is 1-dimensional")
    b = ker.basis()[0]
    bm = matrix(QQ, 2, 2, list(b)).transpose()
    eps = matrix(QQ, [[0, 1], [-1, 0]])
    T.check(bm == bm[0, 1] * eps, "the invariant bilinear form is a multiple of eps = [[0,1],[-1,0]] [1/2]")
    T.check(bm[0, 1] != 0, "the invariant bilinear form is a multiple of eps = [[0,1],[-1,0]] [2/2]")
    T.check(bm.transpose() == -bm, "eps is antisymmetric (no invariant symmetric form on C^2)")
    T.check(all(x * eps.inverse() + eps.inverse() * x.transpose() == 0 for x in sl2), "the cup eps^-1 is invariant: (x (x) 1 + 1 (x) x) cup = 0")
    # Sym^2 C^2 under X -> A X + X A^T
    sb = sym_basis(2)

    def symc(m: SageObj) -> list[SageObj]:
        return [m[0, 0], m[0, 1], m[1, 1]]
    reps = [matrix(QQ, [symc(x * s + s * x.transpose()) for s in sb]).transpose() for x in sl2]
    T.check(sorted(reps[0].eigenvalues()) == [-2, 0, 2], "Sym^2 C^2: weights of h are 2, 0, -2 (the (1,0) = spin 1)")
    T.check(hom_dim([(r, r) for r in reps]) == 1, "Sym^2 C^2 irreducible (commutant dim 1)")


def character_blocks() -> None:
    w2 = WeylCharacterRing("A1xA1", style="coroots")
    vec = w2(1, 1)
    T.check(vec.degree() == 4, "(1/2,1/2) has dimension 4")
    T.check(vec * vec == w2(0, 0) + w2(2, 0) + w2(0, 2) + w2(2, 2), "(1/2,1/2)^2 = (0,0)+(1,0)+(0,1)+(1,1)")
    T.check(vec.exterior_square() == w2(2, 0) + w2(0, 2), "Lambda^2 (1/2,1/2) = (1,0)+(0,1)")
    T.check(vec.symmetric_square() == w2(0, 0) + w2(2, 2), "Sym^2 (1/2,1/2) = (0,0)+(1,1)")
    T.control(vec.exterior_square() == w2(2, 2), "Lambda^2 = (1,1)")
    a1 = WeylCharacterRing("A1", style="coroots")
    om = a1.fundamental_weights()[1]
    half = a1(om)
    three = a1(2 * om)
    T.check(half * half == a1(0 * om) + three, "restriction of (1/2,1/2) to the diagonal SU(2): 1/2 (x) 1/2 = 1 + 3")
    T.check(three.symmetric_square() == a1(0 * om) + a1(4 * om), "Sym^2 3 = 1 + 5: one invariant")
    T.check((a1(0 * om) + three).symmetric_square().multiplicity(a1(0 * om)) == 2, "Sym^2(1 + 3) contains 1 twice")
    T.check(three.multiplicity(a1(0 * om)) == 0, "1 (x) 3 = 3 contains no invariant")
    T.check(half.frobenius_schur_indicator() == -1, "spinor 1/2 of SU(2) is quaternionic (FS -1)")
    T.check(three.frobenius_schur_indicator() == 1, "adjoint 3 is real (FS +1)")
    T.control(half.frobenius_schur_indicator() == 1, "spinor of real type")
    # second implementation: GAP, binary icosahedral group SL(2,5) (a finite subgroup of SU(2))
    g = libgap.SL(2, 5)
    tbl = g.CharacterTable()
    irr = tbl.Irr()
    ind = libgap.Indicator(tbl, 2)
    degs = [int(chi.DegreeOfCharacter()) for chi in irr]
    inds = [int(x) for x in ind]
    T.check(int(g.Size()) == 120, "|SL(2,5)| = |2I| = 120")
    T.check(all(inds[k] == -1 for k in range(len(degs)) if degs[k] == 2), "both 2-dim irreps of 2I are quaternionic (FS -1) [1/2]")
    T.check(degs.count(2) == 2, "both 2-dim irreps of 2I are quaternionic (FS -1) [2/2]")
    T.check(all(inds[k] == 1 for k in range(len(degs)) if degs[k] == 3), "both 3-dim irreps of 2I are real (FS +1) [1/2]")
    T.check(degs.count(3) == 2, "both 3-dim irreps of 2I are real (FS +1) [2/2]")
    # the 2-dim irreps square to 1 + 3: Sym^2(2) = 3, Lambda^2(2) = 1 (invariant antisymmetric form = eps)
    two = [chi for chi in irr if int(chi.DegreeOfCharacter()) == 2][0]
    sym2 = libgap.Symmetrizations(tbl, [two], 2)
    triv = irr[0]
    T.check(int(libgap.ScalarProduct(tbl, sym2[0], triv)) + int(libgap.ScalarProduct(tbl, sym2[1], triv)) == 1,
            "2 (x) 2 of 2I contains exactly one invariant (the eps form)")


def main() -> None:
    motivation_blocks()
    su2_blocks()
    spinor_blocks()
    character_blocks()
    T.finish()


if __name__ in ("__main__", "sage.all"):  # "sage.all" when run as `sage <script>.py`
    main()
