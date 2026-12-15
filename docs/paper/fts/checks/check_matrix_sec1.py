"""Matrix edition, pp. 1-7: dictionary, Definition 1, Motivation (Schur), the lift from self-attention, CAL, Carrier.

Independent exact re-derivation (sympy) of every computational claim on those pages:
  D  dictionary: M2(C) = Cl(3,0) through sigma_j (relations, injectivity, real dimension 8, grade dimensions 1,3,3,1),
     reversion <-> dagger, Clifford conjugation <-> adj, norm <-> det (q adj q = det q 1), scalar part <-> (1/2) Re tr,
     <q>_0 + <q>_3 <-> (1/2) tr, I = sigma_x sigma_y sigma_z central with I^2 = -1, grades 0+1 <-> Herm(2),
     grades 3+2 <-> u(2), bivectors <-> su(2), rotors in SU(2), e^{I phi} in U(1); the second isomorphism I -> -i;
     paravectors with <q>_0 > |<q>_1| <-> positive DEFINITE Hermitian (open ball), with >= <-> positive semidefinite;
     quaternion notation h = i1, h i = sigma_x.
  O  Definition 1 (Group class): {X -> tr(E X)} is all of Herm(2)^*, separates; the only SL(2,C)-invariant
     functional is 0.
  M  Motivation: Hom_K(V, Herm) = 0 and Hom_K(Sym^2 V, Herm) = R c, solved as linear systems over Q on the Lie
     algebra of K = SL(2,C) x U(2) (connected, so infinitesimal equivariance is equivalent).
  L  the lift: transpose claims (i)-(iv), eps J^T eps^-1 = adj J, ab = a.b + a^b, rotation about q keeps the score,
     RoPE identity, signature (1,3) of det, real transpose = adjoint.
  T  CAL at alpha = 2 with trivial transport: alpha J(x) - (1 - alpha) J(x') = 2 J(x) + J(x'); theta = alpha pi / 2.
  Q  Carrier: e_a table, e_a^dagger, i e_j = sigma_j, e_1 = sigma_z sigma_y etc., orthonormality for (1/2) Re tr(J K^+),
     (1/2) tr(J J^+) = sum |Z_a|^2, det J = sum Z_a^2, SU(2) conjugation splits the index 1 + 3 by SO(3) matrices.
Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import itertools

import numpy as np
import sympy as sp

from fts_common import (EPS, EU, I, ONE, SIG, SIG4, SX, SY, SZ, adj, as_mat, check, control, cvar, dag, det,
                        finish, generic, herm, meq, msum, mzero, szero, tr)

EXPECTED_CHECKS: int = 86   # checks before finish()'s count check, its three self-tests included

BLADES: list[tuple[int, ...]] = [s for k in range(4) for s in itertools.combinations((0, 1, 2), k)]


def blade(phi: list[sp.Matrix], s: tuple[int, ...]) -> sp.Matrix:
    out: sp.Matrix = sp.eye(2)
    for j in s:
        out = out * phi[j]
    return out


def real_coords(M: sp.Matrix) -> list[sp.Expr]:
    """The 8 real coordinates (Re, Im of the four entries) of a 2x2 complex matrix."""
    return [f(sp.expand(x)) for x in M for f in (sp.re, sp.im)]


def posdef(X: sp.Matrix) -> bool:
    return all(bool(v > 0) for v in X.eigenvals())


def herm_act(g: sp.Matrix, H: sp.Matrix) -> sp.Matrix:
    """Infinitesimal action of g in sl(2,C) on Herm(2): H -> g H + H g^+ (derivative of G H G^+ at G = 1)."""
    return as_mat(g * H + H * dag(g))


def sec_dictionary() -> None:
    # Clifford relations sigma_j sigma_k + sigma_k sigma_j = 2 delta_jk
    check(all(meq(SIG[j] * SIG[k] + SIG[k] * SIG[j], 2 * (1 if j == k else 0) * ONE) for j in range(3) for k in range(3)),
          "D: sigma_j sigma_k + sigma_k sigma_j = 2 delta_jk 1")
    imgs = [blade(SIG, s) for s in BLADES]
    rank = sp.Matrix([real_coords(m) for m in imgs]).rank()
    check(rank == 8, "D: the 8 blade images are R-independent, so Cl(3,0) -> M2(C) is injective; real dim M2(C) = 8 (onto)")
    dims = [sum(1 for s in BLADES if len(s) == k) for k in range(4)]
    check(dims == [1, 3, 3, 1], "D: grade dimensions 1, 3, 3, 1")
    Ib = blade(SIG, (0, 1, 2))
    check(meq(Ib, I * ONE), "D: I = sigma_x sigma_y sigma_z = i 1")
    check(meq(Ib * Ib, -ONE), "D: I central, I^2 = -1 [1/2]")
    check(all(meq(Ib * m, m * Ib) for m in imgs), "D: I central, I^2 = -1 [2/2]")
    # reversion flips grades 2,3; Clifford conjugation flips grades 1,2
    rev = all(meq(dag(blade(SIG, s)), (-1) ** (len(s) * (len(s) - 1) // 2) * blade(SIG, s)) for s in BLADES)
    check(rev, "D: reversion (sign (-1)^{k(k-1)/2} on grade k) is the conjugate transpose")
    ccj = all(meq(adj(blade(SIG, s)), (-1) ** (len(s) * (len(s) + 1) // 2) * blade(SIG, s)) for s in BLADES)
    check(ccj, "D: Clifford conjugation (sign (-1)^{k(k+1)/2}) is the adjugate")
    control(all(meq(dag(blade(SIG, s)), (-1) ** (len(s) * (len(s) + 1) // 2) * blade(SIG, s)) for s in BLADES),
            "dagger = Clifford conjugation (swapped dictionary rows)")
    q = generic("q")
    check(meq(q * adj(q), det(q) * ONE), "D: q adj q = (det q) 1 (norm q qbar in the centre)")
    half_tr = [sp.expand(blade(SIG, s).trace() / 2) for s in BLADES]
    check(half_tr == [1, 0, 0, 0, 0, 0, 0, I], "D: (1/2) tr picks <q>_0 + i <q>_3; (1/2) Re tr picks <q>_0")
    # grades -> Herm / iHerm / su(2)
    g01 = [blade(SIG, s) for s in BLADES if len(s) <= 1]
    g23 = [blade(SIG, s) for s in BLADES if len(s) >= 2]
    check(all(meq(dag(m), m) for m in g01), "D: paravectors (grades 0+1) span Herm(2) (dim 4) [1/2]")
    check(sp.Matrix([real_coords(m) for m in g01]).rank() == 4, "D: paravectors (grades 0+1) span Herm(2) (dim 4) [2/2]")
    check(all(meq(dag(m), -m) for m in g23), "D: grades 3+2 span iHerm(2) = u(2) (dim 4) [1/2]")
    check(sp.Matrix([real_coords(m) for m in g23]).rank() == 4, "D: grades 3+2 span iHerm(2) = u(2) (dim 4) [2/2]")
    biv = [blade(SIG, s) for s in BLADES if len(s) == 2]
    check(all(meq(dag(m), -m) for m in biv), "D: bivectors are anti-Hermitian")
    check(all(szero(tr(m)) for m in biv), "D: bivectors are traceless: su(2)")
    th = sp.symbols("theta", real=True)
    R = sp.cos(th / 2) * ONE + sp.sin(th / 2) * blade(SIG, (0, 1))
    check(meq(sp.simplify(R * dag(R)), ONE), "D: rotor cos + sin e1e2 lies in SU(2) [1/2]")
    check(szero(sp.simplify(det(R) - 1)), "D: rotor cos + sin e1e2 lies in SU(2) [2/2]")
    ph = sp.symbols("phi", real=True)
    E = sp.cos(ph) * ONE + sp.sin(ph) * Ib
    check(meq(E, sp.exp(I * ph).rewrite(sp.cos) * ONE), "D: e^{I phi} = e^{i phi} 1 in U(1)")
    # second isomorphism I -> -i: sigma'_j = conj(sigma_j)
    S2 = [m.conjugate() for m in SIG]
    rel2 = all(meq(S2[j] * S2[k] + S2[k] * S2[j], 2 * (1 if j == k else 0) * ONE) for j in range(3) for k in range(3))
    check(rel2, "D: conj(sigma_j) also satisfy the relations, with I -> -i [1/2]")
    check(meq(blade(S2, (0, 1, 2)), -I * ONE), "D: conj(sigma_j) also satisfy the relations, with I -> -i [2/2]")
    check(meq(adj(q).conjugate(), adj(q.conjugate())), "D: complex conjugation sends det J to conj(det J) [1/2]")
    check(szero(det(q.conjugate()) - sp.conjugate(det(q))), "D: complex conjugation sends det J to conj(det J) [2/2]")
    # quaternion notation h = i1, h i = sigma_x (i = e_1 = -i sigma_x)
    check(meq((I * ONE) * EU[1], SX), "D: h = i1, h i = sigma_x")
    # Bloch-ball row: <q>_0 > |<q>_1| is positive definite (open ball); boundary needs >=
    t, x, y, z = sp.symbols("t x y z", real=True)
    ev = list(sp.Matrix(herm(t, x, y, z)).eigenvals(multiple=True))
    r = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    check(set(sp.simplify(e) for e in ev) == {t - r, t + r}, "D: eigenvalues of t1 + x.sigma are t +- |x|")
    Xb = herm(sp.Integer(1), sp.Integer(1), sp.Integer(0), sp.Integer(0))   # <q>_0 = |<q>_1| = 1: pure state
    psd = all(v >= 0 for v in Xb.eigenvals())
    check(posdef(herm(2, 1, 0, 0)), "D: an interior state (t = 2 > |x| = 1) satisfies the strict <q>_0 > |<q>_1|")
    check(psd, "D: the pure state (t = |x|) is in Herm+ but violates the strict <q>_0 > |<q>_1| of the Clifford column [1/2]")
    check(not posdef(Xb), "D: the pure state (t = |x|) is in Herm+ but violates the strict <q>_0 > |<q>_1| of the Clifford column [2/2]")


def sec_definition1() -> None:
    gram = sp.Matrix(4, 4, lambda m, n: tr(SIG4[m] * SIG4[n]))
    check(gram == 2 * sp.eye(4), "O: tr(sigma_mu sigma_nu) = 2 delta, so E -> tr(E .) is an iso Herm -> Herm^*")
    e = sp.symbols("e0:4", real=True)
    E = herm(*e)
    gens = [s / 2 for s in SIG] + [I * s / 2 for s in SIG]
    eqs: list[sp.Expr] = []
    for xi in gens:
        M = herm_act(dag(xi), E)                   # d/dt (G^+ E G) at G = 1 for G = exp(t xi)
        eqs += [c for m in M for c in (sp.re(sp.expand(m)), sp.im(sp.expand(m)))]
    sol = sp.linsolve([q for q in eqs if q != 0], list(e))
    check(sol == sp.FiniteSet((0, 0, 0, 0)), "O: the only SL(2,C)-invariant functional tr(E .) on Herm(2) is 0")
    sol_u = sp.linsolve([q for xi in [I * s / 2 for s in SIG] for m in herm_act(dag(xi), E)
                         for q in (sp.re(sp.expand(m)), sp.im(sp.expand(m))) if q != 0], list(e))
    control(sol_u == sp.FiniteSet((0, 0, 0, 0)), "SU(2)-invariant functionals are also only 0 (wrong: tr is SU(2)-invariant)")
    check(all(mzero(herm_act(dag(I * S / 2), ONE)) for S in SIG), "O: the trace functional (E = 1) is su(2)-invariant")
    check(all(not mzero(herm_act(dag(S / 2), ONE)) for S in SIG), "O: the trace functional is not invariant under boosts")


def herm_coords_of(M: sp.Matrix) -> list[sp.Expr]:
    return [sp.expand((S * M).trace() / 2) for S in SIG4]


def sec_motivation() -> None:
    u = sp.symbols("u0:4", real=True)
    w = sp.symbols("w0:4", real=True)
    J = sp.Matrix(2, 2, [u[k] + I * w[k] for k in range(4)])
    var = [s for k in range(4) for s in (u[k], w[k])]   # same order as real_coords
    left = [s / 2 for s in SIG] + [I * s / 2 for s in SIG]          # sl(2,C) as a real Lie algebra
    right = [I * ONE] + [I * s for s in SIG]                        # u(2)
    # linear maps V -> Herm
    a = sp.symbols("a0:32", real=True)
    Lc = [sum(a[8 * m + k] * var[k] for k in range(8)) for m in range(4)]

    def Lmap(K: sp.Matrix) -> sp.Matrix:
        kc = real_coords(K)
        out = [sum(a[8 * m + k] * kc[k] for k in range(8)) for m in range(4)]
        return msum([SIG4[m] * out[m] for m in range(4)])

    LJ = msum([SIG4[m] * Lc[m] for m in range(4)])
    check(sp.Matrix(4, 8, lambda m, k: sp.diff(Lc[m], var[k])) == sp.Matrix(4, 8, a),
          "M: the linear ansatz is the general real-linear map V -> Herm (32 independent coefficients)")
    check(meq(Lmap(J), LJ), "M: the two encodings of the linear ansatz agree")
    eqs: list[sp.Expr] = []
    for xi in left:
        D = as_mat(Lmap(xi * J) - herm_act(xi, LJ))
        eqs += [c for x in herm_coords_of(D) for c in sp.Poly(sp.expand(sp.re(x)), *var).coeffs()]
    for et in right:
        D = Lmap(-J * et)
        eqs += [c for x in herm_coords_of(D) for c in sp.Poly(sp.expand(sp.re(x)), *var).coeffs()]
    sol = sp.linsolve(eqs, list(a))
    check(sol == sp.FiniteSet(tuple([0] * 32)), "M: Hom_K(V, Herm) = 0 (only the zero real-linear map is equivariant)")
    # quadratic maps V -> Herm
    mons = [var[i] * var[j] for i in range(8) for j in range(i, 8)]
    b = sp.symbols(f"b0:{4 * len(mons)}", real=True)
    Qc = [sum(b[len(mons) * m + k] * mons[k] for k in range(len(mons))) for m in range(4)]
    QJ = msum([SIG4[m] * Qc[m] for m in range(4)])
    check(sp.Matrix(4, len(mons), lambda m, k: sp.Poly(Qc[m], *var).coeff_monomial(mons[k])) == sp.Matrix(4, len(mons), b),
          "M: the quadratic ansatz is the general real quadratic map V -> Herm (144 independent coefficients)")
    def quad_solutions(gens: list[tuple[sp.Matrix, bool]]) -> list[sp.Symbol]:
        """Free parameters of the solution space of the infinitesimal equivariance equations for the given generators."""
        eqs2: list[sp.Expr] = []
        for gen, act_herm in gens:
            dJ = gen * J if act_herm else -J * gen
            dcoords = real_coords(dJ)
            dQ = sum((sum(sp.diff(Qc[m], var[k]) * dcoords[k] for k in range(8)) * SIG4[m] for m in range(4)), sp.zeros(2, 2))
            target = herm_act(gen, QJ) if act_herm else sp.zeros(2, 2)
            eqs2 += [c for x in herm_coords_of(dQ - target) for c in sp.Poly(sp.expand(sp.re(x)), *var).coeffs()]
        sols = sp.linsolve(eqs2, list(b))
        assert isinstance(sols, sp.FiniteSet) and len(sols) == 1
        vec_: tuple[sp.Expr, ...] = tuple(v for v in sols.args[0].args if isinstance(v, sp.Expr))
        assert len(vec_) == len(b)
        vecs.append(vec_)
        fs: set[sp.Symbol] = set()
        for v in vec_:
            fs |= {f for f in v.free_symbols if isinstance(f, sp.Symbol)}
        return sorted(fs, key=str)

    vecs: list[tuple[sp.Expr, ...]] = []
    free = quad_solutions([(xi, True) for xi in left] + [(et, False) for et in right])
    vec = vecs[0]
    check(len(free) == 1, "M: Hom_K(Sym^2 V, Herm) is one-dimensional")
    control(len(quad_solutions([(xi, True) for xi in left])) == 1,
            "dimension 1 also without the right U(2) (wrong: J -> J M J^+, M Hermitian, gives dimension 4)")
    Qsol = as_mat(as_mat(QJ.subs(dict(zip(b, vec)))).subs(free[0], 1))
    cJ = J * dag(J)
    ratio = [sp.simplify(sp.expand(x)) for x in herm_coords_of(Qsol)]
    target = [sp.expand(x) for x in herm_coords_of(cJ)]
    lam = sp.simplify(ratio[0] / target[0])
    check(lam.free_symbols == set(), "M: the equivariant quadratic maps are the real multiples of c(J) = J J^+ [1/2]")
    check(all(szero(ratio[m] - lam * target[m]) for m in range(4)), "M: the equivariant quadratic maps are the real multiples of c(J) = J J^+ [2/2]")
    control(all(szero(x) for x in herm_coords_of(J * J.T - (J * J.T).H)), "J J^T is Hermitian (it is not)")


def sec_lift() -> None:
    J = sp.Matrix([[1, I], [0, 0]])
    check(not mzero(J), "L(i): tr(J J^T) = 0 for J = [[1, i], [0, 0]] != 0 [1/2]")
    check(szero(tr(J * J.T)), "L(i): tr(J J^T) = 0 for J = [[1, i], [0, 0]] != 0 [2/2]")
    Jg = generic("j")
    check(szero(tr(Jg * dag(Jg)) - sp.Add(*[sp.expand(x * sp.conjugate(x)) for x in Jg])),
          "L(i): tr(J J^+) = sum |J_ij|^2, zero only at J = 0")
    J2 = sp.Matrix([[1, I], [0, 1]])
    check(not meq(J2 * J2.T, dag(J2 * J2.T)), "L(ii): J J^T is not Hermitian for J = [[1, i], [0, 1]]")
    th = sp.symbols("theta", real=True)
    ph = sp.exp(I * th)
    pJ = as_mat(Jg * ph)
    check(meq(pJ * pJ.T, Jg * Jg.T * sp.exp(2 * I * th)), "L(iii): e^{i th} J -> e^{2 i th} J J^T")
    check(meq(pJ * dag(pJ), Jg * dag(Jg)), "L(iii): c(e^{i th} J) = c(J)")
    U = (ONE + I * SX) / sp.sqrt(2)
    check(meq(U * dag(U), ONE), "L(iv): U = (1 + i sigma_x)/sqrt 2 is unitary")
    J3 = sp.Matrix([[1, 2], [3, 4 * I]])
    check(not meq((U * J3 * dag(U)).T, U * J3.T * dag(U)), "L(iv): (U J U^+)^T != U J^T U^+ for that U and J")
    check(meq(dag(U * Jg * dag(U)), U * dag(Jg) * dag(U)), "L(iv): (U J U^+)^+ = U J^+ U^+ always")
    check(meq(EPS * Jg.T * EPS.inv(), adj(Jg)), "L: eps J^T eps^-1 = adj J")
    control(meq(EPS * Jg.T * EPS.inv(), dag(Jg)), "eps J^T eps^-1 = J^+")
    Jr = sp.Matrix(2, 2, sp.symbols("r0:4", real=True))
    check(meq(Jr.T, dag(Jr)), "L: over R the transpose is the adjoint")
    # JK^+ has 8 real components; the score keeps Re tr
    a = sp.Matrix(sp.symbols("a1:4", real=True))
    bv = sp.Matrix(sp.symbols("b1:4", real=True))
    A = sum((a[k] * SIG[k] for k in range(3)), sp.zeros(2, 2))
    B = sum((bv[k] * SIG[k] for k in range(3)), sp.zeros(2, 2))
    cr = a.cross(bv)
    check(meq(A * B, a.dot(bv) * ONE + I * sum((cr[k] * SIG[k] for k in range(3)), sp.zeros(2, 2))),
          "L: (a.sigma)(b.sigma) = a.b 1 + i (a x b).sigma (ab = a.b + a^b)")
    al = sp.symbols("alpha", real=True)
    Rz = sp.Matrix([[sp.cos(al), -sp.sin(al), 0], [sp.sin(al), sp.cos(al), 0], [0, 0, 1]])
    check(meq(sp.simplify(Rz.T * Rz), sp.eye(3)), "L: R_z(alpha) is orthogonal")
    check(szero(det(Rz) - 1), "L: R_z(alpha) has det 1 (a rotation)")
    check(meq(Rz * sp.Matrix([0, 0, 1]), sp.Matrix([0, 0, 1])), "L: R_z(alpha) fixes its axis e_3")
    qv = sp.Matrix([0, 0, 1])
    check(szero(sp.simplify(qv.dot(Rz * bv) - qv.dot(bv))), "L: every k rotated about q scores the same (q = e_3)")
    # RoPE: <R_i q, R_j k> = <q, R_{j-i} k>
    i_, j_, w = sp.symbols("i j omega", real=True)

    def rot(n: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[sp.cos(n * w), -sp.sin(n * w)], [sp.sin(n * w), sp.cos(n * w)]])

    q2 = sp.Matrix(sp.symbols("q1 q2", real=True))
    k2 = sp.Matrix(sp.symbols("k1 k2", real=True))
    check(szero(sp.simplify(sp.expand_trig((rot(i_) * q2).dot(rot(j_) * k2) - q2.dot(rot(j_ - i_) * k2)))),
          "L: RoPE identity <R_i q, R_j k> = <q, R_{j-i} k>")
    # signature (1,3) of det on Herm(2)
    t, x, y, z = sp.symbols("t x y z", real=True)
    gram = sp.hessian(det(herm(t, x, y, z)), (t, x, y, z)) / 2
    check(gram == sp.diag(1, -1, -1, -1), "L: det on Herm(2) has Gram diag(1,-1,-1,-1), signature (1,3)")
    # symmetric matrices under X -> G X G^T: closed, complex dimension 3
    G = generic("g")
    S = sp.Matrix(2, 2, [cvar("s0"), cvar("s1"), cvar("s1"), cvar("s2")])
    check(meq(G * S * G.T, (G * S * G.T).T), "L(ii): X -> G X G^T preserves symmetric matrices (Sym^2 C^2, complex dim 3)")


def sec_cal() -> None:
    al, th = sp.symbols("alpha theta", real=True)
    Jx, Jp = sp.symbols("Jx Jp")
    T = al * Jx - (1 - al) * Jp
    check(szero(T.subs(al, 2) - (2 * Jx + Jp)), "T: alpha J(x) - (1 - alpha) J(x') = 2 J(x) + J(x') at alpha = 2")
    check(sp.solve(sp.Eq(al, 2 * th / sp.pi), th) == [al * sp.pi / 2], "T: alpha = 2 theta/pi <=> theta = alpha pi/2")
    check(sp.exp(I * sp.pi * 2 / 2) == -1, "T: at alpha = 2, theta = pi and e^{i theta} = -1 (half turn)")


def sec_carrier() -> None:
    check(meq(EU[1], SZ * SY), "Q: -i sigma_x = sigma_z sigma_y, -i sigma_y = sigma_x sigma_z, -i sigma_z = sigma_y sigma_x [1/3]")
    check(meq(EU[2], SX * SZ), "Q: -i sigma_x = sigma_z sigma_y, -i sigma_y = sigma_x sigma_z, -i sigma_z = sigma_y sigma_x [2/3]")
    check(meq(EU[3], SY * SX), "Q: -i sigma_x = sigma_z sigma_y, -i sigma_y = sigma_x sigma_z, -i sigma_z = sigma_y sigma_x [3/3]")
    eps3 = sp.LeviCivita
    tab = {(j, k): meq(EU[j] * EU[k], -(1 if j == k else 0) * ONE + sum((eps3(j, k, m) * EU[m] for m in (1, 2, 3)), sp.zeros(2, 2)))
              for j in (1, 2, 3) for k in (1, 2, 3)}
    check(tab == {(j, k): True for j in range(1, 4) for k in range(1, 4)}, "Q: e_j e_k = -delta_jk + eps_jkl e_l (the printed multiplication table)")
    printed = {(1, 2): EU[3], (1, 3): -EU[2], (2, 1): -EU[3], (2, 3): EU[1], (3, 1): EU[2], (3, 2): -EU[1]}
    check(sorted(printed) == [(j, k) for j in (1, 2, 3) for k in (1, 2, 3) if j != k], "Q: the table lists all 6 off-diagonal products")
    check(all(meq(EU[j] * EU[k], v) for (j, k), v in printed.items()), "Q: table entries e1e2 = e3, e1e3 = -e2, ...")
    control(meq(EU[1] * EU[2], -EU[3]), "e1 e2 = -e3")
    check(meq(dag(EU[0]), EU[0]), "Q: e_0^+ = e_0, e_j^+ = -e_j [1/2]")
    check({j: meq(dag(EU[j]), -EU[j]) for j in (1, 2, 3)} == {1: True, 2: True, 3: True}, "Q: e_0^+ = e_0, e_j^+ = -e_j [2/2]")
    check({j: meq(I * EU[j], SIG[j - 1]) for j in (1, 2, 3)} == {1: True, 2: True, 3: True}, "Q: i e_j = sigma_j (iHerm -> Herm)")
    ip = sp.Matrix(4, 4, lambda m, n: sp.re(sp.expand((EU[m] * dag(EU[n])).trace())) / 2)
    check(ip == sp.eye(4), "Q: the e_a are orthonormal for (1/2) Re tr(J K^+)")
    Z = [cvar(f"Z{a}") for a in range(4)]
    J = sum((Z[a] * EU[a] for a in range(4)), sp.zeros(2, 2))
    check(szero(tr(J * dag(J)) / 2 - sum(sp.expand(z * sp.conjugate(z)) for z in Z)), "Q: (1/2) tr(J J^+) = sum |Z_a|^2")
    check(szero(det(J) - sum(z ** 2 for z in Z)), "Q: det J = sum Z_a^2")
    control(szero(det(J) - sum(sp.expand(z * sp.conjugate(z)) for z in Z)), "det J = sum |Z_a|^2")
    # SU(2) conjugation: e_0 singlet, e_j by an SO(3) matrix (exact unitary with rational entries)
    U = (3 * ONE + 4 * I * SZ) / 5 * (ONE + I * SX) / sp.sqrt(2)
    R = sp.Matrix(3, 3, lambda m, n: sp.simplify(sp.re((dag(EU[m + 1]) * U * EU[n + 1] * dag(U)).trace()) / 2))
    check(meq(U * EU[0] * dag(U), EU[0]), "Q: under SU(2) conjugation e_0 is fixed and (e_1, e_2, e_3) turn by an SO(3) matrix (1 + 3) [1/3]")
    check(meq(R.T * R, sp.eye(3)), "Q: under SU(2) conjugation e_0 is fixed and (e_1, e_2, e_3) turn by an SO(3) matrix (1 + 3) [2/3]")
    check(szero(sp.expand(R.det()) - 1), "Q: under SU(2) conjugation e_0 is fixed and (e_1, e_2, e_3) turn by an SO(3) matrix (1 + 3) [3/3]")


def main() -> None:
    sec_dictionary()
    sec_definition1()
    sec_motivation()
    sec_lift()
    sec_cal()
    sec_carrier()
    finish(EXPECTED_CHECKS)


if __name__ == "__main__":
    main()
