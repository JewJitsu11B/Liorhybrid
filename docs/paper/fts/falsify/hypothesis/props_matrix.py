"""Hypothesis properties for the rows of the Matrix edition (and the same rows of the Category edition).

Locations: "M p.N" is the Matrix edition (Matrix_5.pdf), "C p.N" the Category edition (Category_3.pdf).
Every property is exact (Gaussian rationals); every counterexample to a printed (or previously printed) claim is kept
as an @example of a property that asserts the counterexample's failure, so that it is re-run on every execution.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from hypothesis import example, given
from hypothesis import strategies as st

from fts_core import (
    C, EPS, EUNITS, I, ONE, SIG, SX, SZ, ZERO, Mat, Prop, adj2, bent, c, carrier, cfg, channels, closure, conjm,
    coords, cover, dag, det, det2, dot_sigma, eye, fracs, gl2, gq, herm, hermitian, inv2, invertible2,
    is_herm, is_unitary, is_zero, killing_ad, killing_c, kron, madd, mat, mat2, mink, mmul, mprod, msub, observer,
    outer, ptrace_right, rank2, sl2, smul, su2, tr, transpose, u2, unit3, unit_c,
)

PROPS: list[Prop] = []

HALF: C = c(Fraction(1, 2))


def in_cone(x: Mat) -> bool:
    """X Hermitian positive semidefinite (2 x 2): tr X >= 0 and det X >= 0."""
    return is_herm(x) and tr(x).re >= 0 and det2(x).re >= 0


def vsq_of(x: Mat) -> Fraction:
    """|v|^2 = |x|^2 / t^2 for a nonzero positive X = t 1 + x . sigma."""
    t, a, b, z = coords(x)
    return (a * a + b * b + z * z) / (t * t)


def csq(x: Mat) -> Fraction:
    """C^2 = 4 det X / (tr X)^2 at the rest observer (Lean concRatio; 0 at X = 0 by Lean's x/0 = 0)."""
    t = tr(x).re
    if t == 0:
        return Fraction(0)
    return 4 * det2(x).re / (t * t)


def rhohat(x: Mat) -> Mat:
    return smul(tr(x).inv(), x)


# ----------------------------------------------------------------------------- Born rule: closure, rhohat, effects

N = 150


@cfg(N)
@given(gl2(), mat2())
def closure_natural(g: Mat, j: Mat) -> None:
    """c(GJ) = G c(J) G^dagger for every G in GL(2, C): the naturality square of c (M p.8, p.16; C p.7, p.15)."""
    assert closure(mmul(g, j)) == mprod(g, closure(j), dag(g))
    cover("closure_natural")


PROPS.append(Prop("closure_natural", "M p.8 / C p.7: c(GJ) = G c(J) G^dag, all G in GL(2,C)", N, closure_natural))


@cfg(N)
@given(mat2(), u2())
def closure_coequalizes(j: Mat, u: Mat) -> None:
    """c(JU) = c(J) for U in U(2), and c(J) lies in the positive cone t >= |x| (M p.8; C p.7)."""
    assert closure(mmul(j, u)) == closure(j)
    cj = closure(j)
    assert in_cone(cj)
    t, a, b, z = coords(cj)
    assert t * t >= a * a + b * b + z * z and t >= 0
    cover("closure_coequalizes")


PROPS.append(Prop("closure_coequalizes", "M p.8,13 / C p.7,12: c(JU) = c(J), image in Herm+", N, closure_coequalizes))


@cfg(N)
@given(invertible2(), u2(), mat2(), st.booleans())
@example(mat([[ONE, ZERO], [ZERO, ONE]]), mat([[ONE, ZERO], [ZERO, ONE]]), mat([[ZERO, ZERO], [ZERO, ZERO]]), False)
def closure_fibre_iff(j: Mat, u: Mat, n: Mat, perturb: bool) -> None:
    """For invertible J: c(K) = c(J) iff J^(-1) K is unitary (K = JU) (M p.8, p.13; C p.8, p.12)."""
    k = madd(mmul(j, u), n) if perturb else mmul(j, u)
    same = closure(k) == closure(j)
    w = mmul(inv2(j), k)
    assert same == is_unitary(w)
    cover("closure_fibre_iff: same fibre" if same else "closure_fibre_iff: other fibre")


PROPS.append(Prop("closure_fibre_iff", "M p.8 / C p.8: c(K)=c(J) <=> K=JU (invertible J)", N, closure_fibre_iff))


@cfg(N)
@given(gq(), gq(), gq(), gq(), u2())
def closure_fibre_rank_one(a0: C, a1: C, b0: C, b1: C, u: Mat) -> None:
    """Rank one J = a b^dagger: K = JU is rank one with the same closure |b|^2 a a^dagger (M p.8 'rank one included')."""
    j = outer((a0, a1), (b0, b1))
    k = mmul(j, u)
    assert closure(k) == closure(j)
    nb = b0.norm2() + b1.norm2()
    assert closure(j) == smul(c(nb), outer((a0, a1), (a0, a1)))
    if not is_zero(j):
        assert rank2(j) == 1 and rank2(k) == 1
        cover("closure_fibre_rank_one")


PROPS.append(Prop("closure_fibre_rank_one", "M p.8,13 / C p.8,12: fibre of c at rank one", N, closure_fibre_rank_one))


@cfg(N)
@given(mat2(), sl2(), fracs(1, 9, 3))
def rhohat_rows(j: Mat, g: Mat, s: Fraction) -> None:
    """rhohat = JJ^dag / tr = (1/2)(1 + v.sigma); tr rhohat^2 = 1 - 2 det rhohat = (1/2)(1 + v^2); |v| <= 1;
    rhohat is invariant under dilations and commutes with congruence projectively (M p.8, p.10; C p.8, p.9)."""
    x = closure(j)
    if is_zero(x):
        return
    r = rhohat(x)
    t, a, b, z = coords(r)
    assert t == Fraction(1, 2)
    v = (2 * a, 2 * b, 2 * z)
    vv = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
    assert vv == vsq_of(x) and vv <= 1
    assert r == smul(HALF, madd(eye(2), herm(Fraction(0), v[0], v[1], v[2])))
    p = tr(mmul(r, r))
    assert p == c(1) - c(2) * det2(r) == c(Fraction(1, 2) * (1 + vv))
    assert rhohat(smul(c(s), x)) == r
    gx = mprod(g, x, dag(g))
    assert rhohat(gx) == rhohat(mprod(g, r, dag(g)))
    cover("rhohat_rows")


PROPS.append(Prop("rhohat_rows", "M p.8,10 / C p.8,9: rhohat, Bloch vector, purity, dilations", N, rhohat_rows))


@cfg(N)
@given(mat2(), su2(), sl2())
@example(mat([[ONE, ZERO], [ZERO, ZERO]]), eye(2), mat([[c(2), ZERO], [ZERO, c(Fraction(1, 2))]]))
def euclid_ball_needs_observer(j: Mat, r: Mat, g: Mat) -> None:
    """SU(2) congruence preserves tr and |v| (rotations of v); a non-unitary G in SL(2,C) changes tr for some X
    (boosts do not preserve the trace) (M p.8; C p.8)."""
    x = closure(j)
    rx = mprod(r, x, dag(r))
    assert tr(rx) == tr(x)
    if not is_zero(x):
        assert vsq_of(rx) == vsq_of(x)
    if not is_unitary(g):
        moved = [tr(mprod(g, b, dag(g))) != tr(b) for b in (eye(2), SX, herm(Fraction(0), Fraction(0), Fraction(1), Fraction(0)), SZ)]
        assert any(moved)
        cover("euclid_ball_needs_observer: boost moves trace")


PROPS.append(Prop("euclid_ball_needs_observer", "M p.8 / C p.8: SU(2) rotates v, boosts change tr", N, euclid_ball_needs_observer))


@cfg(N)
@given(mat2(), mat2(), u2(), u2(), su2(), su2())
def hs_and_channels(j: Mat, k: Mat, u: Mat, v: Mat, p: Mat, q: Mat) -> None:
    """(1/2) Re tr(JK^dag) invariant under J -> U J V^dag; (1/2) tr(JJ^dag) = sum |Z_a|^2; det J = sum Z_a^2;
    J -> pJq^dag (p, q in SU(2)) acts on Z by a real orthogonal matrix of det 1 (M p.7, p.9; C p.7, p.8)."""
    def hs(a: Mat, b: Mat) -> Fraction:
        return tr(mmul(a, dag(b))).re / 2
    assert hs(mprod(u, j, dag(v)), mprod(u, k, dag(v))) == hs(j, k)
    z = channels(j)
    assert carrier(z) == j
    assert tr(closure(j)) == c(2 * sum((za.norm2() for za in z), Fraction(0)))
    sq = ZERO
    for za in z:
        sq = sq + za * za
    assert det2(j) == sq
    # the matrix R of Z -> Z' for J -> p J q^dag, column a = channels of p e_a q^dag
    cols = [channels(mprod(p, ea, dag(q))) for ea in EUNITS]
    rr = [[cols[col][row] for col in range(4)] for row in range(4)]
    assert all(x.is_real() for row in rr for x in row)
    rm = mat(rr)
    assert mmul(rm, transpose(rm)) == eye(4) and det(rm) == ONE
    cover("hs_and_channels")


PROPS.append(Prop("hs_and_channels", "M p.7,9 / C p.7,8: HS invariance, channels orthonormal, SO(4)", N, hs_and_channels))


@cfg(N)
@given(mat2(), hermitian(), gl2(), st.lists(hermitian(), min_size=1, max_size=3))
@example(eye(2), SZ, mat([[c(Fraction(3, 5)), c(Fraction(4, 5))], [c(Fraction(-4, 5)), c(Fraction(3, 5))]]), [SX])
def effect_pairing(j: Mat, e: Mat, g: Mat, es: list[Mat]) -> None:
    """tr(E rho) is invariant under rho -> G rho G^dag, E -> G^(-dag) E G^(-1) (all G in GL(2,C)); a family with
    sum E_n = 1 keeps summing to 1 after the contragredient action iff G is unitary (M p.9; C p.8)."""
    rho = closure(j)
    gi = inv2(g)
    assert tr(mprod(dag(gi), e, gi, g, rho, dag(g))) == tr(mmul(e, rho))
    rest = msub(eye(2), es[0] if len(es) == 1 else madd(es[0], es[1]))
    fam = ([rest] + es[:2]) if len(es) > 1 else [rest, es[0]]
    total = fam[0]
    for f in fam[1:]:
        total = madd(total, f)
    assert total == eye(2)
    moved = fam[0]
    moved = mprod(dag(gi), fam[0], gi)
    for f in fam[1:]:
        moved = madd(moved, mprod(dag(gi), f, gi))
    assert (moved == eye(2)) == is_unitary(g)
    cover("effect_pairing: unitary G" if is_unitary(g) else "effect_pairing: non-unitary G")


PROPS.append(Prop("effect_pairing", "M p.9 / C p.8: evaluation natural; sum E_n = 1 survives iff unitary", N, effect_pairing))


@cfg(N)
@given(hermitian(), fracs(-6, 6, 2), fracs(-6, 6, 2), fracs(-6, 6, 2), fracs(-6, 6, 2))
def effects_positive_dual_cone(e: Mat, t: Fraction, x: Fraction, y: Fraction, z: Fraction) -> None:
    """[corrected] Effects are functionals in the positive dual cone: the cone Herm+ is self-dual for tr(EX):
    E >= 0 implies tr(EX) >= 0 for all X >= 0; if E is not >= 0 an explicit X >= 0 has tr(EX) < 0 (M p.9, 17; C p.8, 16)."""
    xx = herm(abs(t) + abs(x) + abs(y) + abs(z), x, y, z)   # a positive matrix: t' >= |x|_1 >= |x|_2
    assert in_cone(xx)
    if in_cone(e):
        assert tr(mmul(e, xx)).re >= 0
        cover("effects_positive_dual_cone: E >= 0")
    else:
        te, a, b, zz = coords(e)
        ee = a * a + b * b + zz * zz
        if te < 0:
            w = eye(2)
        else:
            # here 0 <= te and te^2 < ee; pick rational r with r^2 >= ee and te * r < ee, then W = r 1 - e.sigma >= 0
            lo, hi = Fraction(0), ee + 1
            for _ in range(200):
                mid = (lo + hi) / 2
                if mid * mid >= ee:
                    hi = mid
                else:
                    lo = mid
                if te * hi < ee:
                    break
            r = hi
            assert r * r >= ee and te * r < ee
            w = herm(r, -a, -b, -zz)
        assert in_cone(w) and tr(mmul(e, w)).re < 0
        cover("effects_positive_dual_cone: E not >= 0, witness found")


PROPS.append(Prop("effects_positive_dual_cone", "M p.9,17 / C p.8,16 [corrected]: effects = positive dual cone", N,
                  effects_positive_dual_cone))


# ----------------------------------------------------------------------------- Lorentz signature

@cfg(N)
@given(mat2(), sl2())
def h_a_projectors(q: Mat, g: Mat) -> None:
    """H(q) = (q + q^dag)/2, A(q) = (q - q^dag)/2: idempotent, H + A = id, both intertwine q -> G q G^dag;
    A(q) = i H(-i q); multiplication by i carries Herm onto iHerm and commutes with congruence (M p.9, 12; C p.9, 11)."""
    def hh(m: Mat) -> Mat:
        return smul(HALF, madd(m, dag(m)))

    def aa(m: Mat) -> Mat:
        return smul(HALF, msub(m, dag(m)))
    assert hh(hh(q)) == hh(q) and aa(aa(q)) == aa(q) and madd(hh(q), aa(q)) == q
    assert hh(aa(q)) == mat([[ZERO, ZERO], [ZERO, ZERO]])
    gq_ = mprod(g, q, dag(g))
    assert hh(gq_) == mprod(g, hh(q), dag(g)) and aa(gq_) == mprod(g, aa(q), dag(g))
    assert aa(q) == smul(I, hh(smul(-I, q)))
    x = hh(q)
    assert is_herm(x) and dag(smul(I, x)) == smul(-ONE, smul(I, x))
    assert smul(I, mprod(g, x, dag(g))) == mprod(g, smul(I, x), dag(g))
    cover("h_a_projectors")


PROPS.append(Prop("h_a_projectors", "M p.9,12 / C p.9,11: H, A biproduct projections, i. an iso", N, h_a_projectors))


@cfg(N)
@given(hermitian(), hermitian(), gl2(), sl2())
def det_adj_mink(x: Mat, y: Mat, g: Mat, s: Mat) -> None:
    """(det X) 1 = X adj X; det X = t^2 - |x|^2 = <X, X>; <X, Y> symmetric; det(G X G^dag) = |det G|^2 det X (GL);
    adj(S X S^dag) = S^(-dag) adj(X) S^(-1) (SL); <S X S^dag, S Y S^dag> = <X, Y> (M p.9; C p.9)."""
    t, a, b, z = coords(x)
    assert mmul(x, adj2(x)) == smul(det2(x), eye(2))
    assert det2(x) == c(t * t - a * a - b * b - z * z) and mink(x, x) == det2(x).re
    assert mink(x, y) == mink(y, x)
    assert det2(mprod(g, x, dag(g))) == c(det2(g).norm2()) * det2(x)
    si = inv2(s)
    assert adj2(mprod(s, x, dag(s))) == mprod(dag(si), adj2(x), si)
    assert mink(mprod(s, x, dag(s)), mprod(s, y, dag(s))) == mink(x, y)
    if det2(g).norm2() != 1:
        cover("det_adj_mink: conformal factor != 1")


PROPS.append(Prop("det_adj_mink", "M p.9 / C p.9: det, adj contragredient, Minkowski pairing", N, det_adj_mink))


@cfg(N)
@given(hermitian(), hermitian())
@example(herm(Fraction(1), Fraction(0), Fraction(0), Fraction(0)), herm(Fraction(0), Fraction(0), Fraction(0), Fraction(0)))
def mink_nondegenerate(x: Mat, y: Mat) -> None:
    """<X, Y> is non-degenerate: the pairings with 1, sigma_x, sigma_y, sigma_z recover X (M p.9; C p.9)."""
    basis = [eye(2), SX, herm(Fraction(0), Fraction(0), Fraction(1), Fraction(0)), SZ]
    t, a, b, z = coords(x)
    assert [mink(x, e) for e in basis] == [t, -a, -b, -z]
    if x != y:
        assert any(mink(x, e) != mink(y, e) for e in basis)


PROPS.append(Prop("mink_nondegenerate", "M p.9 / C p.9: Minkowski form non-degenerate", N, mink_nondegenerate))


@cfg(N)
@given(sl2())
@example(smul(-ONE, eye(2)))
@example(eye(2))
def spinor_kernel(g: Mat) -> None:
    """For G in SL(2, C): G X G^dag = X for all Hermitian X iff G = +-1 (kernel {+-1}) (M p.9; C p.9)."""
    basis = [eye(2), SX, herm(Fraction(0), Fraction(0), Fraction(1), Fraction(0)), SZ]
    trivial = all(mprod(g, b, dag(g)) == b for b in basis)
    assert trivial == (g in (eye(2), smul(-ONE, eye(2))))
    if trivial:
        cover("spinor_kernel: kernel element")


PROPS.append(Prop("spinor_kernel", "M p.9 / C p.9: kernel of SL(2,C) -> GL(Herm) is {+-1}", N, spinor_kernel))


@cfg(N)
@given(sl2(), mat2())
def orthochronous(g: Mat, j: Mat) -> None:
    """Congruence by SL(2, C) preserves the future cone (tr > 0, det >= 0) and the past cone det >= 0, tr <= 0
    (M p.18 necessity chain; C p.17)."""
    x = closure(j)
    gx = mprod(g, x, dag(g))
    assert in_cone(gx)
    if not is_zero(x):
        assert tr(gx).re > 0
    nx = smul(-ONE, x)
    gnx = mprod(g, nx, dag(g))
    assert det2(gnx).re >= 0 and tr(gnx).re <= 0


PROPS.append(Prop("orthochronous", "M p.18 / C p.17: cones preserved by SO+(1,3)", N, orthochronous))


def is_r_independent(ms: list[Mat]) -> bool:
    """Real linear independence of 2 x 2 complex matrices, by exact Gaussian elimination on 8 real coordinates."""
    rows = [[x for z in (m[0][0], m[0][1], m[1][0], m[1][1]) for x in (z.re, z.im)] for m in ms]
    rank, ncol = 0, 8
    rws = [list(r) for r in rows]
    for col in range(ncol):
        piv = next((i for i in range(rank, len(rws)) if rws[i][col] != 0), None)
        if piv is None:
            continue
        rws[rank], rws[piv] = rws[piv], rws[rank]
        for i in range(len(rws)):
            if i != rank and rws[i][col] != 0:
                f = rws[i][col] / rws[rank][col]
                rws[i] = [a - f * b for a, b in zip(rws[i], rws[rank])]
        rank += 1
    return rank == len(ms)


@cfg(40)
@given(st.permutations([0, 1, 2]))
def clifford_dictionary(perm: list[int]) -> None:
    """sigma_j sigma_k + sigma_k sigma_j = 2 delta_jk; I = sigma_x sigma_y sigma_z = i 1, central, I^2 = -1; the 8 Clifford
    monomials are R-independent in M2(C) (M2(C) = Cl(3,0), dim 8); the conjugate Paulis give a second iso with I -> -i;
    e_1 = -i sigma_x = sigma_z sigma_y etc. (M p.1, 7, 9-10; C p.1, 7, 9)."""
    s = [SIG[p] for p in perm]
    for a_, b_ in product(range(3), range(3)):
        ac = madd(mmul(s[a_], s[b_]), mmul(s[b_], s[a_]))
        assert ac == (smul(c(2), eye(2)) if a_ == b_ else mat([[ZERO, ZERO], [ZERO, ZERO]]))
    ips = mprod(SIG[0], SIG[1], SIG[2])
    assert ips == smul(I, eye(2)) and mmul(ips, ips) == smul(-ONE, eye(2))
    assert all(mmul(ips, m) == mmul(m, ips) for m in SIG)
    mons = [eye(2), SIG[0], SIG[1], SIG[2], mmul(SIG[0], SIG[1]), mmul(SIG[0], SIG[2]), mmul(SIG[1], SIG[2]), ips]
    assert is_r_independent(mons)
    cs = [conjm(m) for m in SIG]
    for a_, b_ in product(range(3), range(3)):
        assert madd(mmul(cs[a_], cs[b_]), mmul(cs[b_], cs[a_])) == (smul(c(2), eye(2)) if a_ == b_ else mat([[ZERO, ZERO], [ZERO, ZERO]]))
    assert mprod(cs[0], cs[1], cs[2]) == smul(-I, eye(2))
    sx, sy, sz = SIG
    assert EUNITS[1] == mmul(sz, sy) and EUNITS[2] == mmul(sx, sz) and EUNITS[3] == mmul(sy, sx)
    for jj, kk in product(range(1, 4), range(1, 4)):
        prodjk = mmul(EUNITS[jj], EUNITS[kk])
        if jj == kk:
            assert prodjk == smul(-ONE, eye(2))
        else:
            ll = 6 - jj - kk
            sign = 1 if (jj, kk) in ((1, 2), (2, 3), (3, 1)) else -1
            assert prodjk == smul(c(sign), EUNITS[ll])
    cover("clifford_dictionary")


PROPS.append(Prop("clifford_dictionary", "M p.1,7,9 / C p.1,7,9: Pauli/Clifford relations, two I -> +-i", 40,
                  clifford_dictionary))


# ----------------------------------------------------------------------------- purity, observers

@cfg(N)
@given(mat2(), sl2(), sl2())
@example(mat([[c(2), ZERO], [ZERO, ONE]]), eye(2), mat([[c(2), ZERO], [ZERO, c(Fraction(1, 2))]]))
def purity_observer(j: Mat, g: Mat, h: Mat) -> None:
    """At u = 1: gamma^2 = <X^,1>^2 = t^2/det X, tanh^2 d = |v|^2 = 1 - 1/gamma^2, 1 - tr rhohat^2 = 1/(2 gamma^2).
    For a general observer u = G G^dag the identity holds with rhohat taken in the observer's frame
    (X pulled back by G^(-1), as in Lean cat_obs_purity); with the literal tr rhohat^2 of the printed row it fails for
    u != 1 (finding F-H1; kept as the @example). <X, u> is invariant on pairs (M p.10; C p.9)."""
    x = closure(j)
    if det2(x).re == 0:
        return
    dx = det2(x).re
    t = tr(x).re / 2
    gam2 = t * t / dx
    r = rhohat(x)
    assert vsq_of(x) == 1 - 1 / gam2
    assert c(1) - tr(mmul(r, r)) == c(1 / (2 * gam2))
    u = mmul(g, dag(g))
    gu2 = Fraction(mink(x, u)) ** 2 / dx
    gi = inv2(g)
    xf = mprod(gi, x, dag(gi))
    rf = rhohat(xf)
    assert c(1) - tr(mmul(rf, rf)) == c(1 / (2 * gu2))
    literal = (c(1) - tr(mmul(r, r))) == c(1 / (2 * gu2))
    if not literal:
        cover("purity_observer: literal tr rhohat^2 differs from 1/(2 gamma_u^2) (u != 1)")
    hx, hu = mprod(h, x, dag(h)), mprod(h, u, dag(h))
    assert mink(hx, hu) == mink(x, u)


PROPS.append(Prop("purity_observer", "M p.10 / C p.9: cosh d = gamma, purity = 1/(2 gamma^2) (observer frame)", N,
                  purity_observer))


@cfg(N)
@given(sl2())
@example(mat([[c(2), ZERO], [ZERO, c(Fraction(1, 2))]]))
def born_stabilizer_iff(g: Mat) -> None:
    """For G in SL(2, C): <G X G^dag, 1> = <X, 1> for all Hermitian X iff G G^dag = 1 (G in SU(2)); Born is natural
    only in the slice over H3 (M p.9-10; C p.8-9)."""
    basis = [eye(2), SX, herm(Fraction(0), Fraction(0), Fraction(1), Fraction(0)), SZ]
    inv = all(mink(mprod(g, b, dag(g)), eye(2)) == mink(b, eye(2)) for b in basis)
    assert inv == is_unitary(g)
    cover("born_stabilizer_iff: unitary" if inv else "born_stabilizer_iff: boost-like")


PROPS.append(Prop("born_stabilizer_iff", "M p.9-10 / C p.8-9: Born invariant exactly for SU(2)", N, born_stabilizer_iff))


@cfg(N)
@given(st.tuples(gq(), gq(), gq(), gq()), unit_c(), su2(), su2(), fracs(1, 9, 3))
@example((C(Fraction(0), Fraction(0)), I, C(Fraction(0), Fraction(0)), C(Fraction(0), Fraction(0))), ONE, eye(2), eye(2), Fraction(1))
def purity_channels(z: tuple[C, C, C, C], w: C, p: Mat, q: Mat, s: Fraction) -> None:
    """v^2 = 1 - |det J|^2 / ((1/2) tr JJ^dag)^2 = 1 - |sum Z^2|^2/(sum|Z|^2)^2 = 4 sum_{a<b} (Im Z_a conj Z_b)^2/(sum|Z|^2)^2;
    invariant under global phase, scaling and the SO(4) action; real Z give JJ^dag = J adj J = (sum Z^2) 1, v = 0;
    v = 1 iff sum Z_a^2 = 0 (M p.10-11; C p.10)."""
    j = carrier(z)
    n2 = sum((za.norm2() for za in z), Fraction(0))
    if n2 == 0:
        return
    s2 = ZERO
    for za in z:
        s2 = s2 + za * za
    v1 = 1 - det2(j).norm2() / (tr(closure(j)).re / 2) ** 2
    v2 = 1 - s2.norm2() / n2 ** 2
    v3 = 4 * sum(((z[a] * z[b].conj()).im ** 2 for a in range(4) for b in range(a + 1, 4)), Fraction(0)) / n2 ** 2
    assert v1 == v2 == v3 == vsq_of(closure(j))
    for jj in (smul(w, j), smul(c(s), j), mprod(p, j, dag(q))):
        assert vsq_of(closure(jj)) == v1
    assert (v1 == 1) == s2.is_zero()
    if all(za.is_real() for za in z):
        assert closure(j) == mmul(j, adj2(j)) == smul(s2, eye(2)) and v1 == 0
        cover("purity_channels: real channels")
    # the Lean counterexample to monotonicity: Z = (0, i, 0, 0) has v^2 = 0; adding 1/2 to every channel gives 3/4
    if z == (ZERO, I, ZERO, ZERO):
        zz = tuple(za + c(Fraction(1, 2)) for za in z)
        assert vsq_of(closure(carrier((zz[0], zz[1], zz[2], zz[3])))) == Fraction(3, 4)
        cover("purity_channels: non-monotone example")


PROPS.append(Prop("purity_channels", "M p.10-11 / C p.10: purity from channels, limits, scope", N, purity_channels))


# ----------------------------------------------------------------------------- entanglement, concurrence

@cfg(N)
@given(mat2(), u2(), su2(), sl2(), observer())
@example(mat([[c(2), ZERO], [ZERO, ONE]]), eye(2), eye(2), mat([[c(2), ZERO], [ZERO, c(Fraction(1, 2))]]), eye(2))
def concurrence(j: Mat, u: Mat, r: Mat, g: Mat, obs: Mat) -> None:
    """C^2 = 4 det c/(tr c)^2 = 4 p+ p- = 1 - v^2, tr rhohat^2 = 1 - C^2/2; p+ + p- = 1, p+ p- = det X/(tr X)^2;
    C_u^2 = det X / <X, u>^2 is invariant on pairs under SL(2,C); at u = 1 fixed by SU(2) on the rows and U(2) on the
    columns; a boost moves it (kept example); C = 1 iff JJ^dag is scalar (J a multiple of a unitary); C = 0 iff det J = 0
    iff rank J <= 1 (M p.11; C p.10-11)."""
    x = closure(j)
    if is_zero(x):
        return
    r_ = rhohat(x)
    dr = det2(r_).re
    # p+- are the roots of lambda^2 - lambda + det rhohat
    assert tr(r_) == ONE
    assert csq(x) == 4 * dr == 1 - vsq_of(x)
    assert tr(mmul(r_, r_)) == c(1 - csq(x) / 2)
    assert dr == det2(x).re / tr(x).re ** 2
    assert csq(closure(mmul(r, j))) == csq(x) == csq(closure(mmul(j, u)))
    cu = Fraction(det2(x).re) / Fraction(mink(x, obs)) ** 2
    gx, gu = mprod(g, x, dag(g)), mprod(g, obs, dag(g))
    assert Fraction(det2(gx).re) / Fraction(mink(gx, gu)) ** 2 == cu
    if not is_unitary(g) and det2(x).re != 0 and csq(mprod(g, x, dag(g))) != csq(x):
        cover("concurrence: boost moves C")
    scal = x[0][1].is_zero() and x[0][0] == x[1][1]
    assert (csq(x) == 1) == scal
    assert (csq(x) == 0) == det2(j).is_zero() == (rank2(j) <= 1)


PROPS.append(Prop("concurrence", "M p.11 / C p.10-11: C = 2|det J|/tr = sqrt(1-v^2), Schmidt weights", N, concurrence))


@cfg(N)
@given(fracs(1, 6, 3), fracs(1, 6, 3))
def boost_rapidity(a: Fraction, b: Fraction) -> None:
    """Collinear boosts B_a = diag(a, 1/a) add rapidities: with e^eta = a^2, cosh and sinh of the distance of B B^dag from
    u = 1 satisfy the addition law for B_a B_b; the Schmidt weights of B_a are the Doppler factors e^(+-eta)/(2 cosh eta)
    (M p.11; C p.11)."""
    def ch_sh(x: Fraction) -> tuple[Fraction, Fraction]:
        return ((x * x + 1 / (x * x)) / 2, (x * x - 1 / (x * x)) / 2)
    ba = mat([[c(a), ZERO], [ZERO, c(1 / a)]])
    bb = mat([[c(b), ZERO], [ZERO, c(1 / b)]])
    xab = closure(mmul(ba, bb))
    cab = mink(xab, eye(2))   # cosh d(X^, 1), det X = 1
    (ca, sa), (cb, sb) = ch_sh(a), ch_sh(b)
    assert det2(xab) == ONE and cab == ca * cb + sa * sb
    xa = closure(ba)
    pplus = xa[0][0].re / tr(xa).re
    eta = a * a   # e^eta
    assert pplus == eta / (2 * ((eta + 1 / eta) / 2))
    cover("boost_rapidity")


PROPS.append(Prop("boost_rapidity", "M p.11 / C p.11: collinear boosts add rapidities, Doppler weights", N, boost_rapidity))


@cfg(N)
@given(gq(), sl2())
@example(ZERO, mat([[ZERO, ONE], [c(-1), ZERO]]))
def mobius(z: C, g: Mat) -> None:
    """Null rays X = psi psi^dag, psi = (z, 1): G X G^dag is the null ray of G psi, whose point is the Moebius image
    (az + b)/(cz + d), or infinity when cz + d = 0 (M p.11-12; C p.11)."""
    psi = (z, ONE)
    x = outer(psi, psi)
    assert det2(x) == ZERO
    gpsi = (g[0][0] * z + g[0][1], g[1][0] * z + g[1][1])
    assert mprod(g, x, dag(g)) == outer(gpsi, gpsi)
    if not gpsi[1].is_zero():
        zp = gpsi[0] * gpsi[1].inv()
        assert outer((zp, ONE), (zp, ONE)) == smul(c(gpsi[1].norm2()).inv(), outer(gpsi, gpsi))
    else:
        cover("mobius: point to infinity")


PROPS.append(Prop("mobius", "M p.12 / C p.11: Moebius action on null rays", N, mobius))


@cfg(N)
@given(mat2(), mat2(), hermitian(), hermitian())
@example(eye(2), eye(2), smul(c(2), eye(2)), eye(2))
def kronecker(a: Mat, b: Mat, x: Mat, y: Mat) -> None:
    """c(A (x) B) = c(A) (x) c(B), c(1) = 1; tr(X (x) Y) = tr X tr Y; det(X (x) Y) = (det X)^2 (det Y)^2, not
    det X det Y (kept example X = 2.1, Y = 1) (M p.12; C p.11)."""
    assert closure(kron(a, b)) == kron(closure(a), closure(b))
    assert closure(eye(4)) == eye(4)
    assert tr(kron(x, y)) == tr(x) * tr(y)
    dx, dy = det2(x), det2(y)
    assert det(kron(x, y)) == dx * dx * dy * dy
    if det(kron(x, y)) != dx * dy:
        cover("kronecker: det not multiplicative")


PROPS.append(Prop("kronecker", "M p.12 / C p.11: closure strict monoidal, tr multiplicative, det squared", N, kronecker))


@cfg(N)
@given(mat2(), u2(), st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3), gq()), max_size=6))
@example(eye(2), smul(c(2), eye(2)), [])
def partial_trace(j: Mat, u: Mat, rho_entries: list[tuple[int, int, C]]) -> None:
    """c(J) = Tr_right |J>><<J| with |J>> = (J (x) 1)|cup>; discarding forgets a unitary on the column factor
    (causality, Tr_2((1 (x) U) rho (1 (x) U)^dag) = Tr_2 rho); U = 2.1 is not unitary and breaks it (kept example)
    (M p.11; C p.10)."""
    vj = bent(j)
    assert ptrace_right(outer(vj, vj)) == closure(j)
    rho = [[ZERO] * 4 for _ in range(4)]
    for (r, s, val) in rho_entries:
        rho[r][s] = rho[r][s] + val
        rho[s][r] = rho[s][r] + val.conj()
    rh = mat(rho)
    w = kron(eye(2), u)
    lhs = ptrace_right(mprod(w, rh, dag(w)))
    if is_unitary(u):
        assert lhs == ptrace_right(rh)
    else:
        assert not is_zero(rh) or lhs == ptrace_right(rh)
        if not is_zero(rh):
            assert lhs != ptrace_right(rh)
        cover("partial_trace: non-unitary breaks causality")
    # right action J -> JU corresponds to (1 (x) U^T) |J>>
    vju = bent(mmul(j, u))
    ut = kron(eye(2), transpose(u))
    vv = tuple(sum((ut[i][k] * vj[k] for k in range(4)), ZERO) for i in range(4))
    assert vv == vju


PROPS.append(Prop("partial_trace", "M p.11 / C p.10: closure = partial trace; causality axiom", N, partial_trace))


# ----------------------------------------------------------------------------- Killing form

@cfg(N)
@given(mat2(), mat2(), sl2(), hermitian())
def killing(a: Mat, b: Mat, g: Mat, x: Mat) -> None:
    """kappa(A, B) = tr(ad_A ad_B) = 4 tr(A'B'); Ad-invariant; centre in the kernel; det(iX) = -det X; on the generator
    slice A = y0 (i1) + y^j e_j: det A = -(y0)^2 + |y|^2; on su(2): det A = -(1/2) tr A^2 = -(1/8) kappa(A, A) <= 0 ...
    three readouts det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX) (M p.12-13; C p.11-12)."""
    assert killing_ad(a, b) == killing_c(a, b)
    gi = inv2(g)
    assert killing_c(mprod(g, a, gi), mprod(g, b, gi)) == killing_c(a, b)
    assert killing_c(smul(I, eye(2)), b) == ZERO and killing_ad(eye(2), b) == ZERO
    assert det2(smul(I, x)) == -det2(x)
    t, y1, y2, y3 = coords(x)
    gen = smul(I, herm(t, -y1, -y2, -y3))   # = t (i1) + y^j e_j  (e_j = -i sigma_j)
    assert gen == madd(smul(c(t), smul(I, eye(2))), madd(smul(c(y1), EUNITS[1]), madd(smul(c(y2), EUNITS[2]), smul(c(y3), EUNITS[3]))))
    assert det2(gen) == c(-t * t + y1 * y1 + y2 * y2 + y3 * y3)
    su = madd(smul(c(y1), EUNITS[1]), madd(smul(c(y2), EUNITS[2]), smul(c(y3), EUNITS[3])))
    yy = y1 * y1 + y2 * y2 + y3 * y3
    assert det2(su) == c(yy) == c(Fraction(-1, 2)) * tr(mmul(su, su)) == c(Fraction(-1, 8)) * killing_c(su, su)
    assert killing_c(su, su).re <= 0 and (killing_c(su, su).is_zero() == (yy == 0))
    assert det2(x) == c(Fraction(1, 4)) * tr(x) * tr(x) + c(Fraction(1, 8)) * killing_c(smul(I, x), smul(I, x))
    xx = herm(Fraction(0), y1, y2, y3)
    assert c(yy) == c(Fraction(1, 4)) * tr(x) * tr(x) - det2(x) == c(Fraction(-1, 8)) * killing_c(smul(I, x), smul(I, x))
    assert is_herm(xx)
    cover("killing")


PROPS.append(Prop("killing", "M p.12-13 / C p.11-12: Killing form, det on generator slice, three readouts", N, killing))


def killing_r(a: Mat, b: Mat) -> Fraction:
    """Real Killing form of sl(2, C)_R used by the papers: 8 Re tr(AB)."""
    return 8 * tr(mmul(a, b)).re


@cfg(N)
@given(hermitian(), hermitian(), sl2(), fracs(), fracs())
@example(herm(Fraction(1), Fraction(0), Fraction(0), Fraction(1)), herm(Fraction(0), Fraction(1), Fraction(0), Fraction(0)),
         mat([[ONE, ZERO], [ZERO, ONE]]), Fraction(1), Fraction(1))
def wedge_gram(u: Mat, v: Mat, g: Mat, a: Fraction, b: Fraction) -> None:
    """W(U, V) = (1/4)(U adj V - V adj U) is traceless, S-equivariant (W(GUG^dag, GVG^dag) = G W G^(-1)), and
    -det h = (1/4) kappa_R(W, W) with kappa_R = 8 Re tr; real Killing negative on su(2), positive on traceless
    Hermitian. [corrected] The root sqrt(-det h) is real iff some nonzero (a, b) has <aU+bV, aU+bV> >= 0; the printed
    'real root => boost-like plane' fails on the null plane U = 1 + sigma_z, V = sigma_x (kept example)
    (M p.13; C p.12)."""
    def w_(p: Mat, q: Mat) -> Mat:
        return smul(c(Fraction(1, 4)), msub(mmul(p, adj2(q)), mmul(q, adj2(p))))
    w = w_(u, v)
    assert tr(w) == ZERO
    gi = inv2(g)
    assert w_(mprod(g, u, dag(g)), mprod(g, v, dag(g))) == mprod(g, w, gi)
    huu, huv, hvv = mink(u, u), mink(u, v), mink(v, v)
    mdeth = huv * huv - huu * hvv
    assert mdeth == Fraction(1, 4) * killing_r(w, w)
    _, x1, x2, x3 = coords(u)
    rot = madd(smul(c(x1), EUNITS[1]), madd(smul(c(x2), EUNITS[2]), smul(c(x3), EUNITS[3])))
    boost = herm(Fraction(0), x1, x2, x3)
    if (x1, x2, x3) != (0, 0, 0):
        assert killing_r(rot, rot) < 0 < killing_r(boost, boost)
    q = a * a * huu + 2 * a * b * huv + b * b * hvv
    if (a, b) != (0, 0) and q >= 0:
        assert mdeth >= 0
    if mdeth > 0:
        # witness of a timelike vector in the plane (an explicit (a, b) with q > 0)
        cands = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (hvv, -huv), (huv, -huu), (Fraction(1), huv)]
        assert any(p_ * p_ * huu + 2 * p_ * r_ * huv + r_ * r_ * hvv > 0 for p_, r_ in cands)
    if u == herm(Fraction(1), Fraction(0), Fraction(0), Fraction(1)) and v == SX:
        # the printed W4: real root -> boost-like (timelike) plane; here -det h = 0 and q(a, b) = -b^2 <= 0 everywhere
        assert mdeth == 0 and q == -b * b
        cover("wedge_gram: W4 null-plane counterexample")
    if mdeth == 0 and not is_zero(w):
        cover("wedge_gram: null plane")


PROPS.append(Prop("wedge_gram", "M p.13 / C p.12 [corrected W4]: wedge iso, Gram = Killing, root real iff", N, wedge_gram))


@cfg(N)
@given(hermitian(), observer())
def slice_form(x: Mat, u: Mat) -> None:
    """For every observer u: det X = <X, u>^2 - |X_perp|^2 with X_perp = X - <X,u> u and |X_perp|^2 = -<X_perp, X_perp> >= 0
    (Lorentz = Born^2 - Killing) (M p.13; C p.12)."""
    m = mink(x, u)
    xp = msub(x, smul(c(m), u))
    perp2 = -mink(xp, xp)
    assert mink(xp, u) == 0
    assert det2(x).re == m * m - perp2 and perp2 >= 0
    cover("slice_form")


PROPS.append(Prop("slice_form", "M p.13 / C p.12: slice form for every observer", N, slice_form))


# ----------------------------------------------------------------------------- gauge, two paths, flux

@cfg(N)
@given(mat2(), mat2(), unit_c(), sl2())
def two_paths(j1: Mat, j2: Mat, w: C, g: Mat) -> None:
    """tr c(J1 + e^{iD} J2) = tr c(J1) + tr c(J2) + 2 Re(e^{-iD} tr J1 J2^dag); c(e^{iphi} J) = c(J);
    G(e^{i theta} J) = e^{i theta}(G J) (M p.13-14; C p.12-13)."""
    lhs = tr(closure(madd(j1, smul(w, j2))))
    rhs = tr(closure(j1)) + tr(closure(j2)) + c(2 * (w.conj() * tr(mmul(j1, dag(j2)))).re)
    assert lhs == rhs
    assert closure(smul(w, j1)) == closure(j1)
    assert mmul(g, smul(w, j1)) == smul(w, mmul(g, j1))
    cover("two_paths")


PROPS.append(Prop("two_paths", "M p.13-14 / C p.12-13: two-path cross term, phase blindness", N, two_paths))


@cfg(N)
@given(mat2(), unit_c())
@example(eye(2), c(-1))
def flux_equal_carriers(j: Mat, w: C) -> None:
    """J1 = J2 = J: c(J + wJ) = |1 + w|^2 c(J) with |1 + w|^2 = 2 + 2 Re w = 4 cos^2(Phi/2); tr scales by it, det by its
    square; [corrected] C is unchanged iff w != -1 or C(J) = 0; at w = -1 the closure is 0 (kept example)
    (M p.14; C p.13)."""
    x = closure(j)
    f = (ONE + w).norm2()
    assert f == 2 + 2 * w.re
    y = closure(madd(j, smul(w, j)))
    assert y == smul(c(f), x)
    assert tr(y) == c(f) * tr(x) and det2(y) == c(f * f) * det2(x)
    if w == c(-1):
        assert is_zero(y)
        if csq(x) != 0:
            assert csq(y) != csq(x)
            cover("flux_equal_carriers: Phi = pi changes C")
    else:
        assert csq(y) == csq(x)


PROPS.append(Prop("flux_equal_carriers", "M p.14 / C p.13 [corrected Phi = pi]: flux on equal carriers", N,
                  flux_equal_carriers))


@cfg(N)
@given(mat2(), u2(), unit_c())
@example(mat([[ONE, I], [ZERO, ZERO]]), eye(2), I)
def transpose_vs_dagger(j: Mat, u: Mat, w: C) -> None:
    """(i) tr(JJ^dag) = 0 iff J = 0, while tr(JJ^T) vanishes on J = [[1, i], [0, 0]]; (ii) JJ^T need not be Hermitian;
    (iii) (wJ)(wJ)^T = w^2 JJ^T while c(wJ) = c(J); (iv) (U J U^dag)^dag = U J^dag U^dag always, the transpose analogue
    fails for some U, J; eps J^T eps^(-1) = adj J (M p.5; C p.5)."""
    assert (tr(closure(j)) == ZERO) == is_zero(j)
    jt = mmul(j, transpose(j))
    assert mmul(smul(w, j), transpose(smul(w, j))) == smul(w * w, jt)
    assert closure(smul(w, j)) == closure(j)
    uju = mprod(u, j, dag(u))
    assert dag(uju) == mprod(u, dag(j), dag(u))
    assert mprod(EPS, transpose(j), inv2(EPS)) == adj2(j)
    if j == mat([[ONE, I], [ZERO, ZERO]]):
        assert tr(jt) == ZERO and not is_zero(j)
        jj = mat([[ONE, I], [ZERO, ONE]])
        assert not is_herm(mmul(jj, transpose(jj)))
        rot = mat([[c(Fraction(3, 5)), c(Fraction(4, 5))], [c(Fraction(-4, 5)), c(Fraction(3, 5))]])
        uu = mmul(mat([[ONE, ZERO], [ZERO, I]]), rot)
        assert is_unitary(uu)
        kk = mat([[ONE, ONE], [ZERO, ZERO]])
        assert transpose(mprod(uu, kk, dag(uu))) != mprod(uu, transpose(kk), dag(uu))
        cover("transpose_vs_dagger: counterexamples (i), (ii), (iv)")


PROPS.append(Prop("transpose_vs_dagger", "M p.5 / C p.5: transpose vs adjoint (i)-(iv), eps J^T eps^-1 = adj J", N,
                  transpose_vs_dagger))


# ----------------------------------------------------------------------------- Bell

def bell_rho() -> Mat:
    """rho = (1/4)(1 (x) 1 + sum_j e_j (x) e_j)."""
    acc = kron(eye(2), eye(2))
    for e in EUNITS[1:]:
        acc = madd(acc, kron(e, e))
    return smul(c(Fraction(1, 4)), acc)


@cfg(N)
@given(unit3(), unit3(), unit3(), unit3(), gl2())
def bell(a: tuple[Fraction, Fraction, Fraction], a2: tuple[Fraction, Fraction, Fraction],
         b: tuple[Fraction, Fraction, Fraction], b2: tuple[Fraction, Fraction, Fraction], g: Mat) -> None:
    """E(a, b) = tr((a.sigma (x) b.sigma) rho) = -a.b; marginals are fair coins; 2|eps><eps| = sum_a e_a (x) e_a;
    G eps G^T = (det G) eps; S^2 <= 8 at rational unit settings; |b+b'| + |b-b'| = 2 sqrt 2 iff b . b' = 0
    (M p.17; C p.16)."""
    rho = bell_rho()

    def e_(x: tuple[Fraction, Fraction, Fraction], y: tuple[Fraction, Fraction, Fraction]) -> C:
        return tr(mmul(kron(dot_sigma(x), dot_sigma(y)), rho))

    def dot(x: tuple[Fraction, Fraction, Fraction], y: tuple[Fraction, Fraction, Fraction]) -> Fraction:
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
    assert e_(a, b) == c(-dot(a, b))
    assert tr(mmul(kron(dot_sigma(a), eye(2)), rho)) == ZERO == tr(mmul(kron(eye(2), dot_sigma(b)), rho))
    epsv = (ZERO, ONE, -ONE, ZERO)
    cupcap = smul(c(2), outer(epsv, epsv))
    acc = kron(EUNITS[0], EUNITS[0])
    for e in EUNITS[1:]:
        acc = madd(acc, kron(e, e))
    assert cupcap == acc
    assert mprod(g, EPS, transpose(g)) == smul(det2(g), EPS)
    s = (e_(a, b) - e_(a, b2) + e_(a2, b) + e_(a2, b2)).re
    assert s * s <= 8
    d = dot(b, b2)
    # (|b+b'| + |b-b'|)^2 = 4 + 2 sqrt((2+2d)(2-2d)) = 8 iff (2+2d)(2-2d) = 4 iff d = 0
    assert ((2 + 2 * d) * (2 - 2 * d) == 4) == (d == 0)
    cover("bell")


PROPS.append(Prop("bell", "M p.17 / C p.16: singlet correlations, cup-cap, eps invariance, Tsirelson", N, bell))


@cfg(N)
@given(st.lists(st.integers(0, 20), min_size=16, max_size=16))
def chsh_local_mixture(ws: list[int]) -> None:
    """Every deterministic +-1 answer sheet gives S = A(B - B') + A'(B + B') = +-2, so every convex mixture has
    |S| <= 2 (M p.17; C p.16)."""
    sheets = list(product((-1, 1), repeat=4))
    vals = [aa * (bb - bb2) + aa2 * (bb + bb2) for aa, aa2, bb, bb2 in sheets]
    assert all(v in (-2, 2) for v in vals)
    tot = sum(ws)
    if tot == 0:
        return
    sm = sum((Fraction(wi, tot) * v for wi, v in zip(ws, vals)), Fraction(0))
    assert abs(sm) <= 2
    cover("chsh_local_mixture")


PROPS.append(Prop("chsh_local_mixture", "M p.17 / C p.16: local answer sheets and mixtures |S| <= 2", N, chsh_local_mixture))


# ----------------------------------------------------------------------------- Legend: uniqueness

@cfg(N)
@given(unit_c(), unit3(), fracs(-8, 8, 4))
@example(ONE, (Fraction(0), Fraction(0), Fraction(1)), Fraction(2))
@example(c(-1), (Fraction(0), Fraction(0), Fraction(1)), Fraction(2))
def uniqueness_alpha(lam: C, n: tuple[Fraction, Fraction, Fraction], alpha: Fraction) -> None:
    """J_lam = 1 + lam R_n (|lam| = 1, R_n = n . sigma): J J^dag = 2 + (lam + conj lam) R_n, and alpha J = J J^dag iff
    alpha = 2 and lam = +-1; then J/2 = (1/2)(1 +- R_n) is a dagger idempotent of rank one (M p.17; C p.16)."""
    rn = dot_sigma(n)
    j = madd(eye(2), smul(lam, rn))
    assert closure(j) == madd(smul(c(2), eye(2)), smul(lam + lam.conj(), rn))
    holds = smul(c(alpha), j) == closure(j)
    assert holds == (alpha == 2 and lam in (ONE, c(-1)))
    if holds:
        p = smul(HALF, j)
        assert p == dag(p) == mmul(p, p) and rank2(p) == 1
        cover("uniqueness_alpha: solution")


PROPS.append(Prop("uniqueness_alpha", "M p.17 / C p.16: alpha J = JJ^dag forces alpha = 2, lam = +-1", N, uniqueness_alpha))


# ----------------------------------------------------------------------------- Galois / invariance of the invariant

@cfg(N)
@given(mat2(), u2(), invertible2(), mat2())
@example(mat([[ONE, ONE], [ZERO, ONE]]), eye(2), mat([[c(2), ZERO], [ZERO, ONE]]), eye(2))
def galois_readouts(j: Mat, u: Mat, g: Mat, b: Mat) -> None:
    """Entrywise conjugation sends det J to conj(det J); real readouts (Re tr, |det|, tr and det on Herm, real Killing)
    are carried to themselves by every R-algebra automorphism (inner by GL(2,C), possibly after conjugation); v and C
    are carried to themselves by the *-automorphisms (unitary inner, conjugation) but not by inner automorphisms by a
    non-unitary G [corrected; kept example G = diag(2, 1)] (M p.16-17; C p.15)."""
    jc = conjm(j)
    assert det2(jc) == det2(j).conj()
    gi = inv2(g)
    for phi in (lambda m: mprod(g, m, gi), lambda m: mprod(g, conjm(m), gi)):
        pj = phi(j)
        assert tr(pj).re == tr(j).re and det2(pj).norm2() == det2(j).norm2()
        assert killing_r(phi(j), phi(b)) == killing_r(j, b)
        xh = closure(j)
        assert tr(phi(xh)) == tr(xh) and det2(phi(xh)) == det2(xh)
    x = closure(j)
    if not is_zero(x):
        for psi in (lambda m: mprod(u, m, dag(u)), conjm):
            assert csq(closure(psi(j))) == csq(x) and vsq_of(closure(psi(j))) == vsq_of(x)
        y = closure(mprod(g, j, gi))
        if not is_unitary(g) and csq(y) != csq(x):
            cover("galois_readouts: non-unitary inner automorphism moves C")


PROPS.append(Prop("galois_readouts", "M p.16-17 / C p.15 [corrected]: real readouts vs v, C under automorphisms", N,
                  galois_readouts))


@cfg(N)
@given(u2(), mat2(), mat2())
@example(mat([[ONE, ZERO], [ZERO, I]]), SIG[0], eye(2))
def clifford_iso_count(u: Mat, a: Mat, b: Mat) -> None:
    """'There are two such isomorphisms, I -> i and I -> -i' (M p.9; C p.9; also M p.1, C p.1): for every unitary U,
    Ad_U composed with the standard isomorphism Cl(3,0) -> M2(C) is again an R-algebra isomorphism carrying reversion
    to dagger, the Clifford conjugate to adj, the norm to det and the scalar part to (1/2) Re tr, and it sends I to the
    same +i; it differs from the standard one whenever U is not scalar (kept example U = diag(1, i), moves sigma_x).
    So the printed count 'two' holds only for the image of I (Z3: central square roots of -1 are +-i), not for the
    isomorphisms, which form a family parametrized by PU(2) (x Gal(C/R))."""
    ud = dag(u)

    def phi(m: Mat) -> Mat:
        return mprod(u, m, ud)

    assert phi(mmul(a, b)) == mmul(phi(a), phi(b)) and phi(madd(a, b)) == madd(phi(a), phi(b))
    assert phi(dag(a)) == dag(phi(a)) and phi(adj2(a)) == adj2(phi(a))
    assert det2(phi(a)) == det2(a) and tr(phi(a)) == tr(a)
    ii = smul(I, eye(2))
    assert phi(ii) == ii
    if any(phi(s) != s for s in SIG):
        cover("clifford_iso_count: a third *-isomorphism (non-scalar unitary U)")


PROPS.append(Prop("clifford_iso_count", "M p.9 / C p.9: 'two such isomorphisms' -- Ad_U gives more", N, clifford_iso_count))
