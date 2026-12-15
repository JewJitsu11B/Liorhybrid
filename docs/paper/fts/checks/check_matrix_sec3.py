"""Matrix edition, pp. 12-18: Killing form, wedge and Gram, three-way identity, gauge/transport/flux (Aharonov-Bohm),
the two diagrams, Bell/CHSH, Legend (uniqueness), necessity chain.

Independent exact re-derivation (sympy):
  K  generator slice: A = (q - q^+)/2 onto span{i1, e_j}; det A = -(y0)^2 + |y|^2; det(iX) = -det X; the Killing form
     computed as tr(ad_A ad_B) from 4x4 ad matrices on gl(2,C) (not from the printed formula) = 4 tr(A'B');
     Ad-invariance; centre in the kernel; det A = |y|^2 = -(1/2) tr A^2 = -(1/8) kappa(A,A) on su(2); kappa negative
     definite on su(2); invariant forms on the adjoint 3 (dim 1) and SU(2)-invariant quadratics on Herm = 1 + 3 (dim 2),
     solved as linear systems; the real Killing form computed as the trace of ad on the 6-dim real Lie algebra
     sl(2,C)_R, = 8 Re tr(AB), signature (3,3), rotations < 0, boosts > 0.
  W  wedge A = (U adj V - V adj U)/4: lands in sl(2,C), SL(2,C)-equivariant, bijective from Lambda^2 Herm (rank 6),
     -det h = (1/4) kappa_R(A,A) with the REAL Killing form (and = (1/2) kappa_C(A,A) with the complex one);
     timelike / null / spacelike planes and the sign of -det h.
  T  three-way identity det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX); |x|^2 = (1/4)(tr X)^2 - det X = -(1/8) kappa(iX,iX).
  G  gauge: phase central, D_A covariance, transport solves D_A J = 0, line integral additivity / reparametrization /
     gauge shift, two-path cross term, flux tube: tr(N X dX) = 2 i n.(x x dx), dA = 0 off the axis, m-turn circle and
     ellipse integrals = m Phi, e^{i Phi} = 1 iff Phi in 2 pi Z, chi_Phi a homomorphism, equal carriers
     (4 cos^2, 16 cos^4, C fixed iff e^{i Phi} != -1; the closure also vanishes at Phi = 3 pi, -pi).
  C  Bell: joint closure = singlet, E(a,b) = -a.b, fair marginals, 2|eps><eps| = sum e_a x e_a, G eps G^T = det G eps,
     invariant bilinear forms on C^2 = C eps, local sheets give S = +-2, Tsirelson 2 sqrt 2 sharp iff b . b' = 0,
     attained at the stated configuration, the local line gives exactly 2 there.
  U  Legend uniqueness: alpha J = J J^+ on J = 1 + lam R_n forces alpha = 2, lam = +-1, J/2 a rank-one projector.
  N  necessity chain: weights of (1/2,1/2)^{x2}, Lambda^2 = (1,0)+(0,1), Sym^2 = (0,0)+(1,1); fractional integral
     I^alpha e^{s tau} = s^{-alpha} e^{s tau}, semigroup via the Beta integral; past cone preserved; dilations,
     translations; Schur: commutants of the adjoint 3 (R) and of the spinor (C, a division algebra).
Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import itertools

import numpy as np
import sympy as sp

from fts_common import (EPS, EU, I, ONE, SIG, SIG4, SX, SY, SZ, MatLike, adj, as_mat, check, control, cvar, dag, det,
                        entry, esum, finish, generic, herm, kron, meq, mink, minv, msum, mzero, rand_sl2_exact, szero, tr)

EXPECTED_CHECKS: int = 123   # checks before finish()'s count check, its three self-tests included

RNG_SEED: int = 31415

GL_BASIS: list[sp.Matrix] = [sp.Matrix(2, 2, [1 if k == m else 0 for k in range(4)]) for m in range(4)]


def gl_coords(M: MatLike) -> list[sp.Expr]:
    m = as_mat(M)
    return [entry(m, 0, 0), entry(m, 0, 1), entry(m, 1, 0), entry(m, 1, 1)]


def ad_matrix(A: MatLike) -> sp.Matrix:
    """Matrix of ad_A = [A, .] on gl(2,C) in the basis E_11, E_12, E_21, E_22."""
    a = as_mat(A)
    cols = [gl_coords(a * Eb - Eb * a) for Eb in GL_BASIS]
    return sp.Matrix(4, 4, lambda r, c: cols[c][r])


def kappa_c(A: MatLike, B: MatLike) -> sp.Expr:
    """Killing form of gl(2,C), computed as the trace of ad_A ad_B."""
    return sp.expand((ad_matrix(A) * ad_matrix(B)).trace())


REAL_BASIS: list[sp.Matrix] = [as_mat(EU[j]) for j in (1, 2, 3)] + [as_mat(S) for S in SIG]   # rotations, boosts


def real_coords6(M: MatLike) -> list[sp.Expr]:
    """Coordinates of a traceless M = sum r_j e_j + sum b_j sigma_j (r, b real) in REAL_BASIS."""
    m = as_mat(M)
    out: list[sp.Expr] = []
    for B in REAL_BASIS:                    # (1/2) Re tr(B^+ M) is the orthonormal projection
        out.append(sp.expand(sp.re(sp.expand((dag(B) * m).trace())) / 2))
    return out


def kappa_r(A: MatLike, B: MatLike) -> sp.Expr:
    """Killing form of the REAL Lie algebra sl(2,C)_R: trace of ad_A ad_B as a 6x6 real matrix."""
    a, b = as_mat(A), as_mat(B)

    def ad6(x: sp.Matrix) -> sp.Matrix:
        cols = [real_coords6(x * Bb - Bb * x) for Bb in REAL_BASIS]
        return sp.Matrix(6, 6, lambda r, c: cols[c][r])

    return sp.expand((ad6(a) * ad6(b)).trace())


def sec_killing() -> None:
    q = generic("q")
    Aq = as_mat((q - dag(q)) / 2)
    y = sp.symbols("y0:4", real=True)
    Ay = as_mat(ONE * (I * y[0]) + msum([EU[j] * y[j] for j in (1, 2, 3)]))
    sp_ = [I * ONE] + [as_mat(EU[j]) for j in (1, 2, 3)]
    check(meq(dag(Aq), -Aq), "K: A(q) is anti-Hermitian; iHerm(2) = span_R{i1, e1, e2, e3} (rank 4) = u(1) + su(2) [1/2]")
    check(sp.Matrix([[c for x_ in B for c in (sp.re(x_), sp.im(x_))] for B in sp_]).rank() == 4, "K: A(q) is anti-Hermitian; iHerm(2) = span_R{i1, e1, e2, e3} (rank 4) = u(1) + su(2) [2/2]")
    check(meq(Ay * adj(Ay), ONE * det(Ay)), "K: (det A) 1 = A adj A, det A = -(y0)^2 + |y|^2 (signature (-,+,+,+)) [1/2]")
    check(szero(det(Ay) - (-y[0] ** 2 + y[1] ** 2 + y[2] ** 2 + y[3] ** 2)), "K: (det A) 1 = A adj A, det A = -(y0)^2 + |y|^2 (signature (-,+,+,+)) [2/2]")
    X = herm(*sp.symbols("t x1 x2 x3", real=True))
    check(szero(det(I * X) + det(X)), "K: det(iX) = -det X")
    A, B = generic("a"), generic("b")
    Ap = as_mat(A - ONE * (tr(A) / 2))
    Bp = as_mat(B - ONE * (tr(B) / 2))
    kab = kappa_c(A, B)
    check(szero(kab - 4 * tr(Ap * Bp)), "K: tr(ad_A ad_B) = 4 tr(A'B') = 4 tr(AB) - 2 tr A tr B on gl(2,C) [1/2]")
    check(szero(kab - (4 * tr(A * B) - 2 * tr(A) * tr(B))), "K: tr(ad_A ad_B) = 4 tr(A'B') = 4 tr(AB) - 2 tr A tr B on gl(2,C) [2/2]")
    control(szero(kab - 4 * tr(A * B)), "kappa = 4 tr(AB) on all of gl(2) (the trace term matters off sl(2))")
    rng = np.random.default_rng(RNG_SEED)
    g = rand_sl2_exact(rng)
    gi = minv(g)
    check(szero(kappa_c(g * A * gi, g * B * gi) - kab), "K: kappa is Ad-invariant")
    check(szero(kappa_c(ONE, B)), "K: the centre (i1) is in the kernel of kappa [1/2]")
    check(szero(kappa_c(I * ONE, B)), "K: the centre (i1) is in the kernel of kappa [2/2]")
    A0 = as_mat(Ay.subs(y[0], 0))
    yy = y[1] ** 2 + y[2] ** 2 + y[3] ** 2
    check(szero(det(A0) - yy), "K: det A = |y|^2 = -(1/2) tr A^2 = -(1/8) kappa(A,A) on su(2) (y0 = 0) [1/3]")
    check(szero(-tr(A0 * A0) / 2 - yy), "K: det A = |y|^2 = -(1/2) tr A^2 = -(1/8) kappa(A,A) on su(2) (y0 = 0) [2/3]")
    check(szero(-kappa_c(A0, A0) / 8 - yy), "K: det A = |y|^2 = -(1/2) tr A^2 = -(1/8) kappa(A,A) on su(2) (y0 = 0) [3/3]")
    gram_su2 = sp.Matrix(3, 3, lambda r, c: kappa_c(EU[r + 1], EU[c + 1]))
    check(gram_su2 == -8 * sp.eye(3), "K: kappa = 4 tr(AB) on su(2) has Gram -8 I: negative definite")
    # invariant symmetric bilinear forms on su(2) (adjoint) and SU(2)-invariant quadratics on Herm = 1 + 3
    bs = sp.symbols("bf0:6", real=True)
    Bm = sp.Matrix([[bs[0], bs[1], bs[2]], [bs[1], bs[3], bs[4]], [bs[2], bs[4], bs[5]]])

    def ad3(j: int) -> sp.Matrix:
        cols = [[sp.expand(-(EU[k] * (EU[j] * EU[i] - EU[i] * EU[j])).trace() / 2) for k in (1, 2, 3)] for i in (1, 2, 3)]
        return sp.Matrix(3, 3, lambda r, c: cols[c][r])

    check(Bm == Bm.T, "K: the bilinear-form ansatz is symmetric")
    check(Bm.free_symbols == set(bs), "K: the ansatz is the general symmetric 3x3 form (6 free coefficients)")
    check({j: ad3(j) == sp.Matrix(3, 3, lambda r, c: 2 * sp.LeviCivita(j, c + 1, r + 1)) for j in (1, 2, 3)} == {1: True, 2: True, 3: True},
          "K: ad(e_j) e_c = [e_j, e_c] = 2 eps_jcr e_r (the adjoint matrices)")
    eqs = [e for j in (1, 2, 3) for e in (ad3(j).T * Bm + Bm * ad3(j))]
    sol = sp.linsolve(eqs, list(bs))
    assert isinstance(sol, sp.FiniteSet)
    free3 = set().union(*[sp.sympify(v).free_symbols for v in sol.args[0].args])
    check(len(free3) == 1, "K: SU(2)-invariant symmetric bilinear forms on the adjoint 3: dimension 1 (Hom(Sym^2 3, 1) = R)")
    cs = sp.symbols("cf0:10", real=True)
    C4 = sp.Matrix(4, 4, lambda r, c: cs[[0, 1, 2, 3, 1, 4, 5, 6, 2, 5, 7, 8, 3, 6, 8, 9][4 * r + c]])

    def act4(j: int) -> sp.Matrix:
        xi = as_mat(EU[j] / 2)
        cols = [[sp.expand((S2 * (xi * S1 - S1 * xi)).trace() / 2) for S2 in SIG4] for S1 in SIG4]
        return sp.Matrix(4, 4, lambda r, c: cols[c][r])

    check(C4 == C4.T, "K: the quadratic-form ansatz on Herm(2) is symmetric")
    check(C4.free_symbols == set(cs), "K: the ansatz is the general symmetric 4x4 form (10 free coefficients)")
    eqs4 = [e for j in (1, 2, 3) for e in (act4(j).T * C4 + C4 * act4(j))]
    sol4 = sp.linsolve(eqs4, list(cs))
    assert isinstance(sol4, sp.FiniteSet)
    free4 = set().union(*[sp.sympify(v).free_symbols for v in sol4.args[0].args])
    check(len(free4) == 2, "K: SU(2)-invariant quadratic forms on Herm(2) = 1 + 3: dimension 2 (none from the cross term)")
    # real Killing form on sl(2,C)_R
    check(all(szero(kappa_r(Bi, Bj) - 8 * sp.re(tr(Bi * Bj))) for Bi in REAL_BASIS for Bj in REAL_BASIS),
          "K: the Killing form of the real Lie algebra sl(2,C)_R (6x6 trace) equals 8 Re tr(AB) = 2 Re kappa_C")
    G6 = sp.Matrix(6, 6, lambda r, c: kappa_r(REAL_BASIS[r], REAL_BASIS[c]))
    check(G6 == sp.diag(-16, -16, -16, 16, 16, 16), "K: real Killing Gram diag(-16 x3, +16 x3): signature (3,3), rotations < 0, boosts > 0")
    Ag, Bg = as_mat(generic("p")), as_mat(generic("r"))
    Ag0, Bg0 = as_mat(Ag - ONE * (tr(Ag) / 2)), as_mat(Bg - ONE * (tr(Bg) / 2))
    check(szero(sp.re(tr(g * Ag0 * gi * g * Bg0 * gi)) - sp.re(tr(Ag0 * Bg0))), "K: 8 Re tr(AB) is SL(2,C)-invariant")
    check(sp.Matrix([real_coords6(B_) for B_ in REAL_BASIS]).rank() == 6, "K: su(2) + i su(2) = sl(2,C)_R, real dimension 6")


def wedge(U: MatLike, V: MatLike) -> sp.Matrix:
    u, v = as_mat(U), as_mat(V)
    return as_mat((u * adj(v) - v * adj(u)) / 4)


def gram_det(U: MatLike, V: MatLike) -> sp.Expr:
    return sp.expand(mink(U, U) * mink(V, V) - mink(U, V) ** 2)


def sec_wedge() -> None:
    U = herm(*sp.symbols("u0:4", real=True))
    V = herm(*sp.symbols("v0:4", real=True))
    W = wedge(U, V)
    check(szero(tr(W)), "W: the wedge (U adj V - V adj U)/4 is traceless: lands in sl(2,C)")
    rng = np.random.default_rng(RNG_SEED + 1)
    g = rand_sl2_exact(rng)
    check(meq(wedge(g * U * dag(g), g * V * dag(g)), g * W * minv(g)), "W: wedge(G U G^+, G V G^+) = G wedge(U,V) G^-1 (equivariant)")
    pairs = list(itertools.combinations(range(4), 2))
    rank = sp.Matrix([real_coords6(wedge(SIG4[a], SIG4[b])) for a, b in pairs]).rank()
    check(rank == 6, "W: the 6 wedges sigma_mu ^ sigma_nu are R-independent: Lambda^2 Herm(2) -> sl(2,C)_R is an isomorphism")
    lhs = -gram_det(U, V)
    kr = sp.expand(8 * sp.re(tr(W * W)))
    check(szero(lhs - kr / 4), "W: -det h = (1/4) kappa_R(A,A) with the real Killing form 8 Re tr(A^2)")
    kc = sp.expand(4 * tr(W * W))
    check(szero(sp.im(kc)), "W: on wedges kappa_C(A,A) = 4 tr A^2 is real and -det h = (1/2) kappa_C(A,A) [1/2]")
    check(szero(lhs - kc / 2), "W: on wedges kappa_C(A,A) = 4 tr A^2 is real and -det h = (1/2) kappa_C(A,A) [2/2]")
    control(szero(lhs - kc / 4), "-det h = (1/4) kappa_C(A,A) with the complex Killing form kappa = 4 tr of the previous display")
    cases = [(ONE, SX, "timelike"), (as_mat(ONE + SX), SY, "null"), (SX, SY, "spacelike")]
    sg = [sp.sign(-gram_det(a, b)) for a, b, _ in cases]
    check(sg == [1, 0, -1], "W: -det h > 0 on the timelike plane span(1, sigma_x), = 0 on the null plane span(1 + sigma_x, sigma_y), < 0 on span(sigma_x, sigma_y)")
    ks = [sp.sign(sp.expand(8 * sp.re(tr(wedge(a, b) * wedge(a, b))))) for a, b, _ in cases]
    check(ks == [1, 0, -1], "W: kappa_R of the wedge is > 0 (boost-like), 0, < 0 (rotation-like) on the same planes")
    check(sg[1] == 0, "W: the Nambu-Goto root sqrt(-det h) is real (= 0) on the null plane, not only on boost-like planes [corrected]")


def sec_threeway() -> None:
    t, x1, x2, x3 = sp.symbols("t x1 x2 x3", real=True)
    X = herm(t, x1, x2, x3)
    k = kappa_c(I * X, I * X)
    check(szero(det(X) - (tr(X) ** 2 / 4 + k / 8)), "T: det X = (1/4)(tr X)^2 + (1/8) kappa(iX, iX)")
    check(szero((x1 ** 2 + x2 ** 2 + x3 ** 2) - (tr(X) ** 2 / 4 - det(X))), "T: |x|^2 = (1/4)(tr X)^2 - det X = -(1/8) kappa(iX, iX) [1/2]")
    check(szero((x1 ** 2 + x2 ** 2 + x3 ** 2) + k / 8), "T: |x|^2 = (1/4)(tr X)^2 - det X = -(1/8) kappa(iX, iX) [2/2]")
    control(szero(det(X) - (tr(X) ** 2 / 4 - k / 8)), "det X = Born^2 - (1/8) kappa (wrong sign)")
    Xn = herm(1, sp.Rational(3, 5), 0, sp.Rational(4, 5))
    check(szero(det(Xn)), "T: at rank one (det X = 0) Killing = Born^2 [1/2]")
    check(szero(-kappa_c(I * Xn, I * Xn) / 8 - tr(Xn) ** 2 / 4), "T: at rank one (det X = 0) Killing = Born^2 [2/2]")


def sec_gauge() -> None:
    th = sp.symbols("theta", real=True)
    J = generic("j")
    G = generic("g")
    check(meq(G * as_mat(J * sp.exp(I * th)), as_mat(G * J) * sp.exp(I * th)), "G: G(e^{i th} J) = e^{i th}(G J)")
    ms = sp.symbols("m0:8", real=True)
    M = sp.Matrix(2, 2, [ms[2 * k] + I * ms[2 * k + 1] for k in range(4)])
    eqs = [e for B in (EU[1], EU[2], EU[3], SX) for x in (M * B - B * M) for e in (sp.re(sp.expand(x)), sp.im(sp.expand(x)))]
    sol = sp.linsolve([e for e in eqs if e != 0], list(ms))
    assert isinstance(sol, sp.FiniteSet)
    Msol = as_mat(M.subs({a: b for a, b in zip(ms, sol.args[0].args)}))
    check(entry(Msol, 0, 1) == 0, "G: the centre of M2(C) is C 1; in U(2) it is U(1) generated by i1 [1/3]")
    check(entry(Msol, 1, 0) == 0, "G: the centre of M2(C) is C 1; in U(2) it is U(1) generated by i1 [2/3]")
    check(szero(entry(Msol, 0, 0) - entry(Msol, 1, 1)), "G: the centre of M2(C) is C 1; in U(2) it is U(1) generated by i1 [3/3]")
    check(mzero(ad_matrix(I * ONE)), "G: ad_{i1} = 0, so i1 is in the kernel of kappa o ad")
    s = sp.symbols("s", real=True)
    f = [sp.Function(f"J{k}")(s) for k in range(4)]
    Js = sp.Matrix(2, 2, f)
    th_f, A_f = sp.Function("theta")(s), sp.Function("A")(s)

    def D(Afun: sp.Expr, Y: MatLike) -> sp.Matrix:
        y = as_mat(Y)
        return as_mat(y.diff(s) - y * (I * Afun))

    check(meq(D(A_f + th_f.diff(s), as_mat(Js * sp.exp(I * th_f))), as_mat(D(A_f, Js) * sp.exp(I * th_f))),
          "G: D_{A + d theta}(e^{i theta} J) = e^{i theta} D_A J")
    J0 = generic("z")
    sv = sp.symbols("sv", real=True)
    Ap = sp.cos(s) + s ** 2                                      # a sample connection component
    Jt = as_mat(J0 * sp.exp(I * sp.integrate(Ap.subs(s, sv), (sv, 0, s))))
    check(meq(D(Ap, Jt), sp.zeros(2, 2)), "G: J(s) = e^{i int_0^s A} J(0) solves D_A J = 0")
    check(meq(as_mat(Jt * dag(Jt)), J0 * dag(J0)), "G: c(e^{i phi} J) = c(J): the transported closure does not see A")
    # line integral: concatenation, reparametrization, gauge shift (A = x^2 y dx + x dy on R^2)
    xx, yy, uu = sp.symbols("x y u", real=True)
    Ax, Ay = xx ** 2 * yy, xx

    def lint(px: sp.Expr, py: sp.Expr, a: sp.Expr | int, b: sp.Expr | int, var: sp.Symbol, ax: sp.Expr = Ax, ay: sp.Expr = Ay) -> sp.Expr:
        integrand = ax.subs({xx: px, yy: py}) * sp.diff(px, var) + ay.subs({xx: px, yy: py}) * sp.diff(py, var)
        return sp.simplify(sp.integrate(sp.expand(integrand), (var, a, b)))

    g1 = lint(uu, uu ** 2, 0, 1, uu)
    g2 = lint(1 + uu, 1 - uu, 0, 2, uu)
    g12 = lint(sp.Piecewise((uu, uu <= 1), (uu, True)), sp.Piecewise((uu ** 2, uu <= 1), (2 - uu, True)), 0, 3, uu)
    check(szero(g12 - (g1 + g2)), "G: the line integral is additive under concatenation of paths")
    check(szero(lint(uu ** 3, uu ** 6, 0, 1, uu) - g1), "G: the line integral is unchanged by the reparametrization u -> u^3")
    thf = xx * yy ** 2 + xx
    gauge = lint(uu, uu ** 2, 0, 1, uu, Ax + sp.diff(thf, xx), Ay + sp.diff(thf, yy))
    check(szero(gauge - g1 - (thf.subs({xx: 1, yy: 1}) - thf.subs({xx: 0, yy: 0}))),
          "G: under A -> A + d theta the integral shifts by theta(end) - theta(start)")
    # two paths
    J1, J2 = generic("k"), generic("l")
    pc, qs = sp.symbols("pc qs", real=True)                           # e^{i Delta} = pc + i qs, pc^2 + qs^2 = 1
    w = pc + I * qs
    Jsum = as_mat(J1 + J2 * w)
    rhs = tr(J1 * dag(J1)) + tr(J2 * dag(J2)) + 2 * sp.re(sp.expand(sp.conjugate(w) * tr(J1 * dag(J2))))
    diff2 = sp.expand(tr(Jsum * dag(Jsum)) - rhs)
    red = sp.rem(sp.Poly(diff2, qs), sp.Poly(qs ** 2 + pc ** 2 - 1, qs))
    check(red.is_zero, "G: tr c(J1 + e^{i Delta} J2) = tr c(J1) + tr c(J2) + 2 Re(e^{-i Delta} tr J1 J2^+) (mod |e^{i Delta}| = 1)")
    # flux tube
    n = sp.Matrix(sp.symbols("n1:4", real=True))
    xv = sp.Matrix(sp.symbols("p1:4", real=True))
    dx = sp.Matrix(sp.symbols("d1:4", real=True))

    def dot_sig(v: sp.Matrix) -> sp.Matrix:
        return msum([SIG[k] * entry(v, k, 0) for k in range(3)])

    check(szero(tr(dot_sig(n) * dot_sig(xv) * dot_sig(dx)) - 2 * I * sp.expand(n.dot(xv.cross(dx)))),
          "G: tr(N X dX) = 2 i n.(x x dx)")
    e3 = sp.Matrix([0, 0, 1])
    check(szero(sp.expand(e3.dot(xv.cross(dx))) - (entry(xv, 0, 0) * entry(dx, 1, 0) - entry(xv, 1, 0) * entry(dx, 0, 0))), "G: for n = e3 the numerator is x dy - y dx and |n x x|^2 = x^2 + y^2 [1/2]")
    check(szero(sp.expand(e3.cross(xv).dot(e3.cross(xv))) - entry(xv, 0, 0) ** 2 - entry(xv, 1, 0) ** 2), "G: for n = e3 the numerator is x dy - y dx and |n x x|^2 = x^2 + y^2 [2/2]")
    Phi = sp.symbols("Phi", real=True)
    ax_, ay_ = -Phi / (2 * sp.pi) * yy / (xx ** 2 + yy ** 2), Phi / (2 * sp.pi) * xx / (xx ** 2 + yy ** 2)
    check(szero(sp.simplify(sp.diff(ay_, xx) - sp.diff(ax_, yy))), "G: dA = 0 off the axis")
    tt = sp.symbols("tt", real=True)
    for m_ in (1, 2, -1, 3):
        val = lint(2 * sp.cos(m_ * tt), 2 * sp.sin(m_ * tt), 0, 2 * sp.pi, tt, ax_, ay_)
        check(szero(val - m_ * Phi), f"G: the {m_}-turn circle gives oint A = {m_} Phi")
    a_, b_ = sp.Integer(3), sp.Integer(2)                              # b != 1, so powers of b are seen
    integrand = sp.simplify((a_ * b_) / (a_ ** 2 * sp.cos(tt) ** 2 + b_ ** 2 * sp.sin(tt) ** 2))
    px, py = a_ * sp.cos(tt), b_ * sp.sin(tt)
    pull = (ax_.subs({xx: px, yy: py}) * sp.diff(px, tt) + ay_.subs({xx: px, yy: py}) * sp.diff(py, tt)) * 2 * sp.pi / Phi
    check(szero(sp.simplify(pull - integrand)), "G: the pull-back of A to the ellipse is (Phi/2pi) ab/(a^2 cos^2 t + b^2 sin^2 t) dt")
    uu2 = sp.symbols("uu2", nonnegative=True)                                 # u = tan t on [0, pi/2); 4 equal quarters
    quarter = sp.integrate(a_ * b_ / (a_ ** 2 + b_ ** 2 * uu2 ** 2), (uu2, 0, sp.oo))
    check(szero(sp.simplify(4 * quarter * Phi / (2 * sp.pi)) - Phi), "G: the ellipse (3 cos t, sin t) gives oint A = Phi")
    # e^{i Phi} = 1 iff cos Phi = 1 (then sin Phi = 0); sympy's solveset of exp(i Phi) - 1 over the reals returns only {0}
    sols = sp.solveset(sp.cos(Phi) - 1, Phi, sp.S.Reals)
    check(all(sols.contains(2 * sp.pi * k) == sp.true for k in range(-3, 4)), "G: e^{i Phi} = 1 iff Phi in 2 pi Z [1/2]")
    check(all(sols.contains(v) == sp.false for v in (sp.pi, sp.Integer(1), 3 * sp.pi, sp.pi / 2)), "G: e^{i Phi} = 1 iff Phi in 2 pi Z [2/2]")
    mm, nn = sp.symbols("mm nn", integer=True)
    check(szero(sp.exp(I * (mm + nn) * Phi) - sp.exp(I * mm * Phi) * sp.exp(I * nn * Phi)), "G: chi_Phi(m) = e^{i m Phi} is a homomorphism Z -> U(1)")
    # equal carriers
    Jc = generic("c")
    wq = cvar("wq")                                                          # w = e^{i Phi}; identities hold for any w
    Jf = as_mat(Jc * (1 + wq))
    fac = sp.expand((1 + wq) * sp.conjugate(1 + wq))
    fphi = sp.expand((1 + sp.exp(I * Phi)) * (1 + sp.exp(-I * Phi)))
    check(szero(sp.simplify((fphi - 4 * sp.cos(Phi / 2) ** 2).rewrite(sp.exp))), "G: |1 + e^{i Phi}|^2 = 4 cos^2(Phi/2)")
    check(meq(Jf * dag(Jf), Jc * dag(Jc) * fac), "G: c(J + w J) = |1 + w|^2 c(J), so tr c -> 4 cos^2(Phi/2) tr c(J)")
    check(szero(det(Jf * dag(Jf)) - sp.expand(fac ** 2 * det(Jc * dag(Jc)))), "G: det c -> |1 + w|^4 det c(J) = 16 cos^4(Phi/2) det c(J)")
    zeros = [ph for ph in (sp.pi, 3 * sp.pi, -sp.pi, 5 * sp.pi) if sp.simplify(4 * sp.cos(ph / 2) ** 2) == 0]
    check(zeros == [sp.pi, 3 * sp.pi, -sp.pi, 5 * sp.pi],
          "G: the closure of J + e^{i Phi} J vanishes at Phi = pi, 3 pi, -pi, 5 pi (e^{i Phi} = -1), not only at Phi = pi")
    Jx = sp.Matrix([[1, 2 * I], [3, -1 + I]])

    def conc(Mx: MatLike) -> sp.Expr:
        mx = as_mat(Mx)
        return sp.simplify(2 * sp.Abs(det(mx)) / tr(mx * dag(mx)))

    ws = [sp.Integer(1), I, (3 + 4 * I) / 5, (-5 + 12 * I) / 13]                # e^{i Phi} != -1 on the unit circle
    check(all(szero(conc(Jx * (1 + w_)) - conc(Jx)) for w_ in ws),
          "G: C(J + e^{i Phi} J) = C(J) for e^{i Phi} = 1, i, (3+4i)/5, (-5+12i)/13 (all != -1)")
    check(meq(Jx * (1 + sp.Integer(-1)), sp.zeros(2, 2)), "G: at e^{i Phi} = -1 the carrier J + e^{i Phi} J is 0 (closure 0, C undefined/0)")


def sec_bell() -> None:
    e0, e1 = sp.Matrix([1, 0]), sp.Matrix([0, 1])
    rho = as_mat(msum([kron(EU[a], EU[a]) for a in range(4)], 4) / 4)
    eps_v = kron(e0, e1) - kron(e1, e0)
    check(meq(rho, eps_v * dag(eps_v) / 2), "C: rho = (1/4)(1 x 1 + sum e_j x e_j) = the singlet |eps><eps|/2, trace 1 [1/2]")
    check(szero(tr(rho) - 1), "C: rho = (1/4)(1 x 1 + sum e_j x e_j) = the singlet |eps><eps|/2, trace 1 [2/2]")
    check(meq(eps_v * dag(eps_v) * 2, msum([kron(EU[a], EU[a]) for a in range(4)], 4)), "C: 2 |eps><eps| = sum_a e_a x e_a")
    a = sp.Matrix(sp.symbols("a1:4", real=True))
    b = sp.Matrix(sp.symbols("b1:4", real=True))

    def ds(v: sp.Matrix) -> sp.Matrix:
        return msum([SIG[k] * entry(v, k, 0) for k in range(3)])

    Eab = tr(kron(ds(a), ds(b)) * rho)
    check(szero(Eab + a.dot(b)), "C: E(a,b) = tr((a.sigma x b.sigma) rho) = -a.b")
    check(szero(tr(kron(ds(a), ONE) * rho)), "C: each marginal is a fair coin (zero mean) [1/2]")
    check(szero(tr(kron(ONE, ds(b)) * rho)), "C: each marginal is a fair coin (zero mean) [2/2]")
    G = generic("g")
    check(meq(G * EPS * G.T, EPS * det(G)), "C: G eps G^T = (det G) eps, = eps on SL(2,C)")
    bs = [cvar(f"be{k}") for k in range(4)]
    Bm = sp.Matrix(2, 2, bs)
    gens = [SX / 2, SY / 2, SZ / 2]
    eqs = [e for xi in gens for x in (xi.T * Bm + Bm * xi) for e in (sp.re(sp.expand(x)), sp.im(sp.expand(x)))]
    rv = sorted(set().union(*[set(v.free_symbols) for v in bs]), key=str)
    sol = sp.linsolve([e for e in eqs if e != 0], rv)
    assert isinstance(sol, sp.FiniteSet)
    Bsol = as_mat(Bm.subs({r: v for r, v in zip(rv, sol.args[0].args)}))
    check(entry(Bsol, 0, 0) == 0, "C: the SL(2,C)-invariant bilinear forms on C^2 are the multiples of eps (complex dimension 1) [1/3]")
    check(entry(Bsol, 1, 1) == 0, "C: the SL(2,C)-invariant bilinear forms on C^2 are the multiples of eps (complex dimension 1) [2/3]")
    check(szero(entry(Bsol, 0, 1) + entry(Bsol, 1, 0)), "C: the SL(2,C)-invariant bilinear forms on C^2 are the multiples of eps (complex dimension 1) [3/3]")
    vals = {A0 * (B0 - B1) + A1 * (B0 + B1) for A0, A1, B0, B1 in itertools.product((1, -1), repeat=4)}
    check(vals == {2, -2}, "C: every deterministic +-1 answer sheet gives S = A(B - B') + A'(B + B') = +-2, so |S| <= 2 for mixtures")
    cth = sp.symbols("c", real=True)
    f2 = sp.expand((sp.sqrt(2 - 2 * cth) + sp.sqrt(2 + 2 * cth)) ** 2)
    check(szero(f2 - (4 + 2 * sp.sqrt(2 - 2 * cth) * sp.sqrt(2 + 2 * cth))), "C: (|b - b'| + |b + b'|)^2 = 4 + 2 sqrt(4 - 4 c^2) <= 8 for unit b, b' with c = b.b' [1/2]")
    check(szero(sp.expand((2 - 2 * cth) * (2 + 2 * cth)) - (4 - 4 * cth ** 2)), "C: (|b - b'| + |b + b'|)^2 = 4 + 2 sqrt(4 - 4 c^2) <= 8 for unit b, b' with c = b.b' [2/2]")
    sol_c = sp.solve(sp.Eq(4 + 2 * sp.sqrt(4 - 4 * cth ** 2), 8), cth)
    check(sol_c == [0], "C: the bound 2 sqrt 2 is attained iff b . b' = 0 (sharp)")
    bb, bp = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0])
    av, ap = as_mat((bp - bb) / sp.sqrt(2)), as_mat(-(bb + bp) / sp.sqrt(2))

    def Ecor(u: sp.Matrix, v: sp.Matrix) -> sp.Expr:
        return sp.expand(-u.dot(v))

    S = Ecor(av, bb) - Ecor(av, bp) + Ecor(ap, bb) + Ecor(ap, bp)
    check(szero(S - 2 * sp.sqrt(2)), "C: S = 2 sqrt 2 at b = e1, b' = e2, a = (b' - b)/sqrt 2, a' = -(b + b')/sqrt 2 [1/3]")
    check(szero(av.dot(av) - 1), "C: S = 2 sqrt 2 at b = e1, b' = e2, a = (b' - b)/sqrt 2, a' = -(b + b')/sqrt 2 [2/3]")
    check(szero(ap.dot(ap) - 1), "C: S = 2 sqrt 2 at b = e1, b' = e2, a = (b' - b)/sqrt 2, a' = -(b + b')/sqrt 2 [3/3]")
    S_from_rho = (tr(kron(ds(av), ds(bb)) * rho) - tr(kron(ds(av), ds(bp)) * rho) + tr(kron(ds(ap), ds(bb)) * rho)
                  + tr(kron(ds(ap), ds(bp)) * rho))
    check(szero(sp.simplify(S_from_rho - 2 * sp.sqrt(2))), "C: the same S computed from the joint closure rho is 2 sqrt 2")

    def angle(u: sp.Matrix, v: sp.Matrix) -> sp.Expr:
        return sp.acos(sp.simplify(u.dot(v)))

    Eline = [-(1 - 2 * angle(u, v) / sp.pi) for u, v in ((av, bb), (av, bp), (ap, bb), (ap, bp))]
    Sline = sp.simplify(Eline[0] - Eline[1] + Eline[2] + Eline[3])
    check(Sline == 2, "C: the local line -(1 - 2 theta/pi) gives exactly S = 2 at the same settings")
    control(szero(S - 2), "S = 2 for the cosine correlation")


def sec_uniqueness() -> None:
    p, q, al = sp.symbols("p q alpha", real=True)
    nsyms = sp.symbols("n1:4", real=True)
    n = sp.Matrix(nsyms)
    R = msum([SIG[k] * entry(n, k, 0) for k in range(3)])
    nn = sp.expand(n.dot(n))
    R2 = as_mat(R * R)
    check(meq(R2, ONE * nn), "U: R_n^+ = R_n, R_n^2 = |n|^2 1 (= 1 for unit n), tr R_n = 0 [1/3]")
    check(meq(dag(R), R), "U: R_n^+ = R_n, R_n^2 = |n|^2 1 (= 1 for unit n), tr R_n = 0 [2/3]")
    check(szero(tr(R)), "U: R_n^+ = R_n, R_n^2 = |n|^2 1 (= 1 for unit n), tr R_n = 0 [3/3]")
    lam = p + I * q
    Jl = as_mat(ONE + R * lam)
    lhs = as_mat(Jl * dag(Jl))
    check(meq(lhs, as_mat(ONE + R * (2 * p) + R2 * (p ** 2 + q ** 2))),
          "U: J J^+ = 1 + (lam + conj lam) R + |lam|^2 R^2 = 2 + (lam + conj lam) R on |lam| = 1, |n| = 1")
    # alpha J = J J^+ on |lam| = 1, |n| = 1: coefficients of 1 and R
    eqs = [sp.Eq(al, 2), sp.Eq(al * p, 2 * p), sp.Eq(al * q, 0), sp.Eq(p ** 2 + q ** 2, 1)]
    sols = sp.solve(eqs, [al, p, q], dict=True)
    check(sorted([(s_[al], s_[p], s_[q]) for s_ in sols]) == [(2, -1, 0), (2, 1, 0)], "U: alpha J = J J^+ forces alpha = 2 and lam = +-1")
    for sgn in (1, -1):
        Pm = as_mat((ONE + R * sgn) / 2).subs(list(zip(nsyms, [sp.Rational(3, 5), sp.Integer(0), sp.Rational(4, 5)])))
        Pm = as_mat(Pm)
        check(meq(Pm * Pm, Pm), f"U: J/2 = (1 {'+' if sgn > 0 else '-'} R_n)/2 is a rank-one dagger idempotent (a point of the boundary) [1/4]")
        check(meq(dag(Pm), Pm), f"U: J/2 = (1 {'+' if sgn > 0 else '-'} R_n)/2 is a rank-one dagger idempotent (a point of the boundary) [2/4]")
        check(szero(det(Pm)), f"U: J/2 = (1 {'+' if sgn > 0 else '-'} R_n)/2 is a rank-one dagger idempotent (a point of the boundary) [3/4]")
        check(szero(tr(Pm) - 1), f"U: J/2 = (1 {'+' if sgn > 0 else '-'} R_n)/2 is a rank-one dagger idempotent (a point of the boundary) [4/4]")


def sec_necessity() -> None:
    half = sp.Rational(1, 2)
    wv = [(a, b) for a in (half, -half) for b in (half, -half)]

    def irrep(j1: sp.Rational, j2: sp.Rational) -> list[tuple[sp.Rational, sp.Rational]]:
        out = []
        m1 = -j1
        while m1 <= j1:
            m2 = -j2
            while m2 <= j2:
                out.append((m1, m2))
                m2 += 1
            m1 += 1
        return sorted(out)

    sq = sorted((a[0] + b[0], a[1] + b[1]) for a in wv for b in wv)
    dec = sorted(irrep(sp.Integer(0), sp.Integer(0)) + irrep(sp.Integer(1), sp.Integer(0)) + irrep(sp.Integer(0), sp.Integer(1)) + irrep(sp.Integer(1), sp.Integer(1)))
    check(sq == dec, "N: weights of (1/2,1/2)^{x2} = (0,0) + (1,0) + (0,1) + (1,1) (16 = 1 + 3 + 3 + 9)")
    lam2 = sorted((wv[i][0] + wv[j][0], wv[i][1] + wv[j][1]) for i in range(4) for j in range(i + 1, 4))
    check(lam2 == sorted(irrep(sp.Integer(1), sp.Integer(0)) + irrep(sp.Integer(0), sp.Integer(1))), "N: Lambda^2 (1/2,1/2) = (1,0) + (0,1)")
    sym2 = sorted((wv[i][0] + wv[j][0], wv[i][1] + wv[j][1]) for i in range(4) for j in range(i, 4))
    check(sym2 == sorted(irrep(sp.Integer(0), sp.Integer(0)) + irrep(sp.Integer(1), sp.Integer(1))), "N: Sym^2 (1/2,1/2) = (0,0) + (1,1)")
    al, s, u = sp.symbols("alpha s u", positive=True)
    Ia = sp.simplify(sp.integrate(u ** (al - 1) * sp.exp(-s * u), (u, 0, sp.oo), conds="none") / sp.gamma(al))
    check(szero(sp.simplify(Ia - s ** (-al))), "N: I^alpha e^{s tau} = s^{-alpha} e^{s tau} (lower limit -oo, s > 0)")
    be, xx = sp.symbols("beta x", positive=True)
    Bint = sp.integrate(xx ** (al - 1) * (1 - xx) ** (be - 1), (xx, 0, 1), conds="none")
    check(szero(sp.gammasimp(sp.Add(Bint, -sp.gamma(al) * sp.gamma(be) / sp.gamma(al + be)))),
          "N: Beta integral, hence I^alpha I^beta = I^(alpha + beta) on the Riemann-Liouville kernels")
    check(szero(s ** (-al) * s ** (-be) - s ** (-(al + be))), "N: on characters: s^-alpha s^-beta = s^-(alpha + beta)")
    rng = np.random.default_rng(RNG_SEED + 2)
    ok: list[bool] = []
    for _ in range(10):
        g = rand_sl2_exact(rng)
        Xp = herm(-5, 1, 2, -3)                                  # past cone: det > 0, tr < 0
        Y = as_mat(g * Xp * dag(g))
        ok += [bool(det(Y) >= 0), bool(sp.re(tr(Y)) <= 0)]
    check(ok == [True] * 20, "N: the past cone det X >= 0, tr X <= 0 is preserved by SL(2,C) (10 exact samples) [1/2]")
    check(bool(det(herm(-5, 1, 2, -3)) > 0), "N: the past cone det X >= 0, tr X <= 0 is preserved by SL(2,C) (10 exact samples) [2/2]")
    lam_ = sp.Rational(5, 2)
    Xf = herm(3, 1, 1, 1)
    check(det(Xf * lam_) == lam_ ** 2 * det(Xf), "N: dilations by lam > 0 preserve the cone and its time direction [1/2]")
    check(tr(Xf * lam_) == lam_ * tr(Xf), "N: dilations by lam > 0 preserve the cone and its time direction [2/2]")
    # Schur: commutants
    cs = sp.symbols("k0:9", real=True)
    Km = sp.Matrix(3, 3, cs)

    def ad3(j: int) -> sp.Matrix:
        cols = [[sp.expand(-(EU[k] * (EU[j] * EU[i] - EU[i] * EU[j])).trace() / 2) for k in (1, 2, 3)] for i in (1, 2, 3)]
        return sp.Matrix(3, 3, lambda r, c: cols[c][r])

    check({j: ad3(j) == sp.Matrix(3, 3, lambda r, c: 2 * sp.LeviCivita(j, c + 1, r + 1)) for j in (1, 2, 3)} == {1: True, 2: True, 3: True},
          "N: ad(e_j) e_c = 2 eps_jcr e_r (the adjoint matrices used for Schur)")
    sol = sp.linsolve([e for j in (1, 2, 3) for e in (ad3(j) * Km - Km * ad3(j))], list(cs))
    assert isinstance(sol, sp.FiniteSet)
    check(len(set().union(*[sp.sympify(v).free_symbols for v in sol.args[0].args])) == 1, "N: End_{su(2)}(3) = R (Schur)")
    ks = sp.symbols("q0:16", real=True)
    Q = sp.Matrix(4, 4, ks)

    def left_real(xi: MatLike) -> sp.Matrix:
        """xi acting on the column spinor C^2 = R^4 (Re, Im)."""
        x = as_mat(xi)
        cols = []
        for v in ([1, 0], [I, 0], [0, 1], [0, I]):
            w = x * sp.Matrix(v)
            cols.append([sp.re(entry(w, 0, 0)), sp.im(entry(w, 0, 0)), sp.re(entry(w, 1, 0)), sp.im(entry(w, 1, 0))])
        return sp.Matrix(4, 4, lambda r, c: cols[c][r])

    gens = [as_mat(S / 2) for S in SIG] + [as_mat(I * S / 2) for S in SIG]
    sol2 = sp.linsolve([e for xi in gens for e in (left_real(xi) * Q - Q * left_real(xi))], list(ks))
    assert isinstance(sol2, sp.FiniteSet)
    vec = sol2.args[0].args
    fs = sorted(set().union(*[sp.sympify(v).free_symbols for v in vec]), key=str)
    Qs = as_mat(Q.subs({k: v for k, v in zip(ks, vec)}))
    Jm = left_real(I * ONE)
    check(len(fs) == 2, "N: End_{SL(2,C)} of the spinor (1/2,0) as a real rep = R 1 + R i = C, a division algebra (Schur) [1/2]")
    check(meq(Qs, sp.eye(4) * Qs[0, 0] + Jm * Qs[1, 0]), "N: End_{SL(2,C)} of the spinor (1/2,0) as a real rep = R 1 + R i = C, a division algebra (Schur) [2/2]")


def main() -> None:
    sec_killing()
    sec_wedge()
    sec_threeway()
    sec_gauge()
    sec_bell()
    sec_uniqueness()
    sec_necessity()
    finish(EXPECTED_CHECKS)


if __name__ == "__main__":
    main()
