"""Matrix edition, pp. 7-12: Born rule, Lorentz signature, purity, purity from the channels, entanglement.

Independent exact re-derivation (sympy over Q(i) and polynomial rings in real symbols); the polar decomposition and the
fibre statement c(K) = c(J) => K = J U (rank one included) are also tested on seeded random numpy instances
(np.random.default_rng, jaxtyping-annotated), because they are existence statements.
  B  Born: columns P+-, closure right-U(2) invariance, left congruence, positivity (tr >= 0, det c = |det J|^2),
     image = cone t >= |x|, fibre/polar decomposition, rho_hat = (1 + v.sigma)/2, Klein model (ball, null rays = CP^1
     stereographically, hyperbolic distance invariant), SU(2) -> SO(3) on v, boosts change the trace, half turn,
     Hilbert-Schmidt invariance, SO(4) on the channel index, POVM probabilities (pairing invariance, sum E_n = 1 kept
     exactly by unitaries), effects = PSD matrices.
  L  Lorentz: H idempotent intertwiner, A = i H(-i .), kernel {+-1}, image in SO+(1,3) (exact instances, explicit
     rotations and boosts), det = interval, X adj X = det X 1, adj contragredient, <X,Y> symmetric non-degenerate,
     conformal factor |det G|^2 for GL(2,C), purity and Klein-model formulas, observer slice det X = <X,u>^2 - |X_perp|^2,
     Born natural exactly for the stabilizer.
  P  purity from the channels: v^2 formula, Lagrange identity, |w|^2 - Re w^2 = 2 (Im w)^2, invariances, real
     channels, phase branch, Boltzmann limit, scope claims (scaling, single-channel and real-branch limits, non-monotone
     example).
  E  entanglement: partial trace, Schmidt weights, concurrence formulas, sech/cosh/tanh relations, invariance on pairs,
     boosts add rapidities, Doppler factors, C = 1 / C = 0 characterizations, Moebius action, Kronecker product.
Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from fts_common import (C22, EU, ETA, I, ONE, SIG, SIG4, SX, SY, SZ, MatLike, adj, as_mat, check, close, control, cvar,
                        dag, det, finish, generic, herm, kron, lorentz_matrix, meq, mink, msum, ndag, psd_sqrt,
                        rand_c22, rand_sl2_exact, rand_unitary, szero, tr, entry, block, minv, esum)

EXPECTED_CHECKS: int = 165   # checks before finish()'s count check, its three self-tests included

RNG_SEED: int = 20261214


def su2_exact(p: int, q: int, r: int, s: int, n: int) -> sp.Matrix:
    """[[a, -conj b], [b, conj a]] with a = (p + i q)/n, b = (r + i s)/n, p^2 + q^2 + r^2 + s^2 = n^2."""
    assert p * p + q * q + r * r + s * s == n * n
    a = sp.Rational(p, n) + I * sp.Rational(q, n)
    b = sp.Rational(r, n) + I * sp.Rational(s, n)
    return sp.Matrix([[a, -sp.conjugate(b)], [b, sp.conjugate(a)]])


def not_timelike(Y: MatLike) -> bool:
    """<Y, Y> <= 0 (spacelike or null)."""
    return bool(mink(Y, Y) <= 0)


def num_close(a: float, b: float) -> bool:
    return bool(abs(a - b) < 1e-9)


def is_psd2(X: MatLike) -> bool:
    x = as_mat(X)
    return bool(sp.re(tr(x)) >= 0 and sp.re(det(x)) >= 0)


def hcoords(X: MatLike) -> list[sp.Expr]:
    x = as_mat(X)
    return [sp.expand((S * x).trace() / 2) for S in SIG4]


# ---------------------------------------------------------------- Born
def fibre_unitary(J: C22, K: C22) -> C22:
    """A unitary U with J U = K, built from SVDs, assuming J J^+ = K K^+ (any rank)."""
    X = J @ ndag(J)
    w, W = np.linalg.eigh(X)
    # J = W S V1^+ and K = W S V2^+ with the same W, S; columns of V are W^+ J / s (or completed orthonormally)
    def right_frame(M: C22) -> C22:
        cols = []
        smax = float(np.sqrt(max(w[1], 0.0)))
        for k in range(2):
            s = np.sqrt(max(w[k], 0.0))
            if s > 1e-6 * smax:
                cols.append((ndag(M) @ W[:, k]) / s)
            else:
                cols.append(None)
        filled: list[np.ndarray] = []
        for k in range(2):
            c = cols[k]
            if c is not None:
                filled.append(c)
            else:
                other = cols[1 - k]
                base = np.array([1.0 + 0j, 0j]) if other is None else np.array([-np.conj(other[1]), np.conj(other[0])])
                filled.append(base / np.linalg.norm(base))
        out: C22 = np.stack(filled, axis=1)
        return out
    V1 = right_frame(J)
    V2 = right_frame(K)
    out: C22 = V1 @ ndag(V2)
    return out


def sec_born() -> None:
    P = [(ONE + SZ) / 2, (ONE - SZ) / 2]
    check(meq(P[0] + P[1], ONE), "B: P+- = (1 +- sigma_z)/2 are complementary idempotents: M2(C) = M2(C)P+ + M2(C)P- (the two columns) [1/3]")
    check(meq(P[0] * P[0], P[0]), "B: P+- = (1 +- sigma_z)/2 are complementary idempotents: M2(C) = M2(C)P+ + M2(C)P- (the two columns) [2/3]")
    check(meq(P[0] * P[1], sp.zeros(2, 2)), "B: P+- = (1 +- sigma_z)/2 are complementary idempotents: M2(C) = M2(C)P+ + M2(C)P- (the two columns) [3/3]")
    J, G = generic("j"), generic("g")
    check(meq(as_mat(G * J) * P[0], G * as_mat(J * P[0])), "B: left multiplication preserves each column summand")
    a, b = cvar("ua"), cvar("ub")
    ph = sp.symbols("phi", real=True)
    U = as_mat(sp.Matrix([[a, -sp.conjugate(b)], [b, sp.conjugate(a)]]) * sp.exp(I * ph))
    nrm = sp.expand(a * sp.conjugate(a) + b * sp.conjugate(b))
    check(meq(sp.simplify(U * dag(U)), ONE * nrm), "B: U U^+ = (|a|^2 + |b|^2) 1 for the general U(2) element")
    check(meq(J * U * dag(J * U) - J * dag(J), J * dag(J) * (nrm - 1)),
          "B: c(J U) = c(J) on |a|^2 + |b|^2 = 1 (right U(2) invariance)")
    c = J * dag(J)
    check(meq(G * J * dag(G * J), G * c * dag(G)), "B: c(G J) = G c(J) G^+ for every G in GL(2,C)")
    check(szero(det(c) - sp.expand(det(J) * sp.conjugate(det(J)))), "B: det c(J) = |det J|^2 >= 0")
    check(szero(tr(c) - sp.Add(*[sp.expand(x * sp.conjugate(x)) for x in J])), "B: tr c(J) = sum |J_ij|^2 >= 0")
    control(szero(det(c) - sp.expand(det(J) ** 2)), "det c(J) = (det J)^2")
    rng = np.random.default_rng(RNG_SEED)
    # image = the cone: every PSD X is c(sqrt X); fibre: c(K) = c(J) => K = J U, any rank
    ok_img: list[bool] = []
    ok_fib: list[bool] = []
    ok_fib1: list[bool] = []
    ok_polar: list[bool] = []
    for _ in range(200):
        K = rand_c22(rng)
        X = K @ ndag(K)
        R = psd_sqrt(X)
        ok_img.append(close(R @ ndag(R), X))
        Jc: C22 = np.linalg.cholesky(X).astype(complex)               # another square root of X
        Uf = fibre_unitary(Jc, K)
        ok_fib += [close(Uf @ ndag(Uf), np.eye(2, dtype=complex)), close(Jc @ Uf, K)]
        xi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        phi = rand_unitary(rng) @ psi                                   # |phi| = |psi|
        J1: C22 = np.outer(xi, psi.conj())
        K1: C22 = np.outer(xi, phi.conj())
        U1 = fibre_unitary(J1, K1)
        ok_fib1 += [close(J1 @ ndag(J1), K1 @ ndag(K1)), close(U1 @ ndag(U1), np.eye(2, dtype=complex)), close(J1 @ U1, K1)]
        Pp = psd_sqrt(K @ ndag(K))
        Up: C22 = np.linalg.solve(Pp, K)
        ok_polar += [close(Up @ ndag(Up), np.eye(2, dtype=complex)), close(Pp @ Up, K)]
    check(ok_img == [True] * 200, "B: every PSD X is a closure (X = c(sqrt X)); 200 seeded instances")
    check(ok_fib == [True] * 400, "B: c(K) = c(J) => K = J U with U unitary (rank 2, J the Cholesky root); 200 seeded instances")
    check(ok_fib1 == [True] * 600, "B: the same for rank one J = xi psi^+, K = xi phi^+, |phi| = |psi|; 200 seeded instances")
    check(ok_polar == [True] * 400, "B: polar decomposition G = P U, P = sqrt(G G^+) > 0, U unitary; 200 seeded instances")
    Jbad: C22 = np.array([[1, 0], [0, 1]], dtype=complex)
    Kbad: C22 = np.array([[1, 0], [0, 2]], dtype=complex)
    control(close(Jbad @ ndag(Jbad), Kbad @ ndag(Kbad)), "closures of 1 and diag(1,2) agree")
    # rho_hat and the Bloch vector
    t, x, y, z = sp.symbols("t x y z", real=True)
    X = herm(t, x, y, z)
    check(meq(X / (2 * t), (ONE + SX * (x / t) + SY * (y / t) + SZ * (z / t)) / 2), "B: X / tr X = (1 + v.sigma)/2, v = x/t")
    G2 = rand_sl2_exact(rng)
    Xs = herm(3, 1, -2, 2)
    lam = sp.Rational(7, 3)
    r1 = as_mat(G2 * Xs * dag(G2)) / tr(G2 * Xs * dag(G2))
    r2 = as_mat(G2 * as_mat(Xs * lam) * dag(G2)) / tr(G2 * as_mat(Xs * lam) * dag(G2))
    check(meq(r1, r2), "B: rho_hat(G (lam X) G^+) = rho_hat(G X G^+): dilations commute with congruence")
    # null rays = CP^1 by the stereographic map
    zz = cvar("z")
    xi = sp.Matrix([zz, 1])
    N = xi * dag(xi)
    n = [sp.simplify(hc / hcoords(N)[0]) for hc in hcoords(N)[1:]]
    mod2 = sp.expand(zz * sp.conjugate(zz))
    check(szero(det(N)), "B: null ray of xi = (z, 1) has det 0 and Bloch vector (2 Re z, -2 Im z, |z|^2 - 1)/(|z|^2 + 1): stereographic, a bijection CP^1 -> S^2 [1/2]")
    check(all(szero(sp.simplify(n[k] - e)) for k, e in
                                enumerate([2 * sp.re(zz) / (mod2 + 1), -2 * sp.im(zz) / (mod2 + 1), (mod2 - 1) / (mod2 + 1)])), "B: null ray of xi = (z, 1) has det 0 and Bloch vector (2 Re z, -2 Im z, |z|^2 - 1)/(|z|^2 + 1): stereographic, a bijection CP^1 -> S^2 [2/2]")
    check(szero(sp.simplify(esum([e ** 2 for e in n]) - 1)), "B: pure states lie on the unit sphere |v| = 1")
    # SU(2) acts on v by SO(3) rotations; boosts change the trace
    for (p, q, r, s, m) in [(1, 2, 2, 4, 5), (2, 3, 6, 0, 7), (1, 4, 8, 0, 9)]:
        Ru = su2_exact(p, q, r, s, m)
        L = lorentz_matrix(Ru)
        Rb = block(L, 1, 4, 1, 4)
        check(meq(Ru * dag(Ru), ONE), f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [1/6]")
        check(szero(det(Ru) - 1), f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [2/6]")
        check(entry(L, 0, 0) == 1, f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [3/6]")
        check(all(entry(L, 0, k) == 0 for k in (1, 2, 3)), f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [4/6]")
        check(all(entry(L, k, 0) == 0 for k in (1, 2, 3)), f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [4b/6]")
        check(meq(Rb.T * Rb, sp.eye(3)), f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [5/6]")
        check(szero(sp.expand(Rb.det()) - 1), f"B: SU(2) element {p, q, r, s}/{m} fixes t and rotates v by an SO(3) matrix [6/6]")
    Bst = sp.diag(2, sp.Rational(1, 2))
    check(tr(Bst * ONE * dag(Bst)) != 2, "B: the boost diag(2, 1/2) does not preserve the trace (tr = 17/4 at X = 1)")
    # half turn, sign character
    th = sp.symbols("theta", real=True)
    check(sp.exp(I * sp.pi) == -1, "B: e^{i theta} at theta = 0, pi restricts to the sign character of Z_2 (and e^{2 pi i} = 1) [1/3]")
    check(sp.exp(I * 0) == 1, "B: e^{i theta} at theta = 0, pi restricts to the sign character of Z_2 (and e^{2 pi i} = 1) [2/3]")
    check(sp.exp(2 * I * sp.pi) == 1, "B: e^{i theta} at theta = 0, pi restricts to the sign character of Z_2 (and e^{2 pi i} = 1) [3/3]")
    control(sp.exp(I * th).subs(th, sp.pi / 2) == -1, "e^{i pi/2} = -1")
    # Hilbert-Schmidt and SO(4)
    K2 = generic("k")
    Ua, Ub = su2_exact(1, 2, 2, 4, 5), su2_exact(2, 3, 6, 0, 7)
    hs = sp.re(tr(J * dag(K2)))
    hs2 = sp.re(tr(Ua * J * dag(Ub) * dag(Ua * K2 * dag(Ub))))
    check(szero(hs - hs2), "B: (1/2) Re tr(J K^+) is invariant under J -> U J V^+")
    Zs = [cvar(f"Z{k}") for k in range(4)]
    Jz = msum([EU[k] * Zs[k] for k in range(4)])
    Jt = Ua * Jz * dag(Ub)
    Znew = [sp.expand((dag(EU[k]) * Jt).trace() / 2) for k in range(4)]
    # read the 4x4 matrix off by substituting unit channel vectors (real coefficients)
    cols = []
    for k in range(4):
        Jk = Ua * EU[k] * dag(Ub)
        cols.append([sp.expand((dag(EU[m]) * Jk).trace() / 2) for m in range(4)])
    Rm = sp.Matrix(4, 4, lambda m, k: cols[k][m])
    real = all(sp.im(e) == 0 for e in Rm)
    check(real, "B: J -> p J q^+ acts on the channel index by a real SO(4) matrix [1/3]")
    check(meq(Rm.T * Rm, sp.eye(4)), "B: J -> p J q^+ acts on the channel index by a real SO(4) matrix [2/3]")
    check(szero(sp.expand(Rm.det()) - 1), "B: J -> p J q^+ acts on the channel index by a real SO(4) matrix [3/3]")
    check(szero(sp.Add(*[sp.expand(w * sp.conjugate(w)) for w in Znew]) - sp.Add(*[sp.expand(w * sp.conjugate(w)) for w in Zs])), "B: the SO(4) action keeps sum |Z_a|^2 and det J = sum Z_a^2 [1/2]")
    check(szero(sp.Add(*[w ** 2 for w in Znew]) - sp.Add(*[w ** 2 for w in Zs])), "B: the SO(4) action keeps sum |Z_a|^2 and det J = sum Z_a^2 [2/2]")
    # Born probabilities
    E1 = herm(sp.Rational(1, 2), sp.Rational(1, 4), 0, sp.Rational(1, 3))
    E2 = as_mat(ONE - E1)
    rho = herm(5, 1, 2, -3)
    check(is_psd2(herm(sp.Rational(1, 4), 0, 0, 0)), "B: the PSD test accepts (1/4) 1 (trace 1/2)")
    control(is_psd2(herm(1, 2, 0, 0)), "(1; 2, 0, 0) (det < 0) is PSD")
    control(is_psd2(herm(-1, 0, 0, 0)), "-1 (tr < 0, det > 0) is PSD")
    check(is_psd2(E1), "B: {E1, E2} is a detector (PSD effects summing to 1) [1/3]")
    check(is_psd2(E2), "B: {E1, E2} is a detector (PSD effects summing to 1) [2/3]")
    check(meq(E1 + E2, ONE), "B: {E1, E2} is a detector (PSD effects summing to 1) [3/3]")
    pm = [tr(E * rho) / (tr(E1 * rho) + tr(E2 * rho)) for E in (E1, E2)]
    check(all(szero(pm[k] - tr(E * rho) / tr(rho)) for k, E in enumerate((E1, E2))), "B: p_m = tr(E_m rho)/sum_n tr(E_n rho) = tr(E_m rho)/tr rho, p_m >= 0, sum p_m = 1 [1/3]")
    check(szero(esum(pm) - 1), "B: p_m = tr(E_m rho)/sum_n tr(E_n rho) = tr(E_m rho)/tr rho, p_m >= 0, sum p_m = 1 [2/3]")
    check(all(v >= 0 for v in pm), "B: p_m = tr(E_m rho)/sum_n tr(E_n rho) = tr(E_m rho)/tr rho, p_m >= 0, sum p_m = 1 [3/3]")
    Ginv = minv(G2)
    check(szero(tr(as_mat(dag(Ginv) * E1 * Ginv) * as_mat(G2 * rho * dag(G2))) - tr(E1 * rho)),
          "B: tr(E rho) is invariant under rho -> G rho G^+, E -> G^-+ E G^-1")
    Bi = minv(Bst)
    E1b, E2b = as_mat(dag(Bi) * E1 * Bi), as_mat(dag(Bi) * E2 * Bi)
    check(not meq(E1b + E2b, ONE), "B: under a boost the transformed effects no longer sum to 1 (p_m not boost-natural)")
    u_b = as_mat(Bst * dag(Bst))                                       # the image of the rest observer under the boost
    check(meq(E1b + E2b, adj(u_b)), "B: the boosted detector sums to adj u = u^-1 (u = G G^+ the boosted observer), not to u: 'summing to one observer' holds as matrices only at u = 1 [1/3]")
    check(meq(adj(u_b), minv(u_b)), "B: the boosted detector sums to adj u = u^-1 (u = G G^+ the boosted observer), not to u: 'summing to one observer' holds as matrices only at u = 1 [2/3]")
    check(not meq(E1b + E2b, u_b), "B: the boosted detector sums to adj u = u^-1 (u = G G^+ the boosted observer), not to u: 'summing to one observer' holds as matrices only at u = 1 [3/3]")
    Xs_ = herm(3, 1, 2, 0)
    check(szero(tr(as_mat(E1b + E2b) * Xs_) - 2 * mink(Xs_, u_b)), "B: sum_n tr(E_n X) = tr(adj(u) X) = 2 <X, u> for the boosted detector")
    Uq = su2_exact(1, 2, 2, 4, 5)
    E1u, E2u = as_mat(Uq * E1 * dag(Uq)), as_mat(Uq * E2 * dag(Uq))
    check(meq(E1u + E2u, ONE), "B: under a unitary the effects still sum to 1 (p_m natural for U(2))")
    Eneg = herm(0, 1, 0, 0)
    ev = sp.Matrix([1, -1]) / sp.sqrt(2)
    check(bool(sp.simplify(entry(dag(ev) * Eneg * ev, 0, 0)) < 0), "B: an E with a negative eigenvalue is negative on a pure state (effects must be PSD)")
    psi = sp.Matrix([cvar("p0"), cvar("p1")])
    Epsd = herm(2, 1, 0, 1)                                   # eigenvalues 2 +- sqrt 2 >= 0
    q = sp.expand((dag(psi) * Epsd * psi)[0, 0])
    check(szero(sp.im(q)), "B: tr(E psi psi^+) = psi^+ E psi >= 0 for PSD E (functional non-negative on the cone) [1/2]")
    check(all(e >= 0 for e in Epsd.eigenvals(multiple=True)), "B: tr(E psi psi^+) = psi^+ E psi >= 0 for PSD E (functional non-negative on the cone) [2/2]")


# ---------------------------------------------------------------- Lorentz
def sec_lorentz() -> None:
    q, G = generic("q"), generic("g")

    def H(m: MatLike) -> sp.Matrix:
        return as_mat((as_mat(m) + dag(m)) / 2)

    def A(m: MatLike) -> sp.Matrix:
        return as_mat((as_mat(m) - dag(m)) / 2)

    check(meq(H(H(q)), H(q)), "L: H is idempotent onto Herm(2) [1/2]")
    check(meq(dag(H(q)), H(q)), "L: H is idempotent onto Herm(2) [2/2]")
    check(meq(H(G * q * dag(G)), G * H(q) * dag(G)), "L: H and A commute with q -> G q G^+ [1/2]")
    check(meq(A(G * q * dag(G)), G * A(q) * dag(G)), "L: H and A commute with q -> G q G^+ [2/2]")
    check(meq(H(q) + A(q), q), "L: H + A = 1, A(q) = i H(-i q) [1/3]")
    check(meq(dag(A(q)), -A(q)), "L: H + A = 1, A(q) = i H(-i q) [2/3]")
    check(meq(A(q), I * H(-I * q)), "L: H + A = 1, A(q) = i H(-i q) [3/3]")
    # kernel {+-1}
    gs = sp.symbols("g0:8", real=True)
    Gm = sp.Matrix(2, 2, [gs[2 * k] + I * gs[2 * k + 1] for k in range(4)])
    eqs = [e for s_ in SIG for m in (Gm * s_ - s_ * Gm) for e in (sp.re(sp.expand(m)), sp.im(sp.expand(m)))]
    sol = sp.linsolve([e for e in eqs if e != 0], list(gs))
    assert isinstance(sol, sp.FiniteSet)
    Gsol = as_mat(Gm.subs({g_: v_ for g_, v_ in zip(gs, sol.args[0].args)}))
    check(entry(Gsol, 0, 1) == 0, "L: G commuting with every sigma_j is scalar; with G G^+ = 1 (X = 1) and det G = 1, G = +-1: kernel {+-1} [1/3]")
    check(entry(Gsol, 1, 0) == 0, "L: G commuting with every sigma_j is scalar; with G G^+ = 1 (X = 1) and det G = 1, G = +-1: kernel {+-1} [2/3]")
    check(szero(entry(Gsol, 0, 0) - entry(Gsol, 1, 1)), "L: G commuting with every sigma_j is scalar; with G G^+ = 1 (X = 1) and det G = 1, G = +-1: kernel {+-1} [3/3]")
    check(meq(-ONE * herm(1, 2, 3, 4) * dag(-ONE), herm(1, 2, 3, 4)), "L: -1 acts trivially")
    rng = np.random.default_rng(RNG_SEED + 1)
    ok: list[bool] = []
    for _ in range(12):
        Gx = rand_sl2_exact(rng)
        L = lorentz_matrix(Gx)
        ok += [meq(L.T * ETA * L, ETA), szero(sp.expand(L.det()) - 1), bool(entry(L, 0, 0) >= 1), all(sp.im(e) == 0 for e in L)]
    check(ok == [True] * 48, "L: Lambda(G) is real, Lambda^T eta Lambda = eta, det Lambda = 1, Lambda_00 >= 1 (12 exact SL(2,Q(i)) samples)")
    th, et = sp.symbols("theta eta", real=True)
    Rz = lorentz_matrix(sp.diag(sp.exp(-I * th / 2), sp.exp(I * th / 2)))
    check(meq(Rz, sp.Matrix([[1, 0, 0, 0], [0, sp.cos(th), -sp.sin(th), 0], [0, sp.sin(th), sp.cos(th), 0], [0, 0, 0, 1]])),
          "L: exp(-i theta sigma_z/2) maps to the rotation by theta about z")
    Bz = lorentz_matrix(sp.diag(sp.exp(et / 2), sp.exp(-et / 2)))
    check(meq(Bz, sp.Matrix([[sp.cosh(et), 0, 0, sp.sinh(et)], [0, 1, 0, 0], [0, 0, 1, 0], [sp.sinh(et), 0, 0, sp.cosh(et)]])),
          "L: exp(eta sigma_z/2) maps to the boost of rapidity eta along z")
    t, x, y, z = sp.symbols("t x y z", real=True)
    X = herm(t, x, y, z)
    check(szero(det(X) - (t ** 2 - x ** 2 - y ** 2 - z ** 2)), "L: det X = t^2 - x^2 - y^2 - z^2")
    xs = msum([SX * x, SY * y, SZ * z])
    check(meq(X * adj(X), ONE * det(X)), "L: (det X) 1 = X adj X = (t + x.sigma)(t - x.sigma) [1/2]")
    check(meq(as_mat(ONE * t + xs) * as_mat(ONE * t - xs), ONE * det(X)), "L: (det X) 1 = X adj X = (t + x.sigma)(t - x.sigma) [2/2]")
    check(szero(mink(X, X) - det(X)), "L: <X, X> = (1/2) tr(X adj X) = det X")
    Y = herm(*sp.symbols("s u v w", real=True))
    check(szero(mink(X, Y) - mink(Y, X)), "L: <X, Y> is symmetric")
    gram = sp.Matrix(4, 4, lambda m, n: mink(SIG4[m], SIG4[n]))
    check(gram == ETA, "L: <sigma_mu, sigma_nu> = diag(1,-1,-1,-1): non-degenerate [1/2]")
    check(gram.det() != 0, "L: <sigma_mu, sigma_nu> = diag(1,-1,-1,-1): non-degenerate [2/2]")
    Xg = generic("x")
    Xh = H(Xg)
    check(szero(det(G * Xh * dag(G)) - sp.expand(det(G) * sp.conjugate(det(G))) * det(Xh)),
          "L: det(G X G^+) = |det G|^2 det X for every G in GL(2,C)")
    G2 = rand_sl2_exact(rng)
    check(meq(adj(G2 * X * dag(G2)), dag(minv(G2)) * adj(X) * minv(G2)), "L: adj(G X G^+) = G^-+ (adj X) G^-1 for G in SL(2,C)")
    check(szero(mink(G2 * X * dag(G2), G2 * Y * dag(G2)) - mink(X, Y)), "L: <G X G^+, G Y G^+> = <X, Y> (SL(2,C))")
    Gg = sp.diag(2, 1)
    control(meq(adj(Gg * X * dag(Gg)), dag(minv(Gg)) * adj(X) * minv(Gg)), "adj contragredient also for det G = 2")
    # purity
    v = sp.symbols("v1:4", real=True)
    vv = sum(e ** 2 for e in v)
    rh = as_mat((ONE + msum([SIG[k] * v[k] for k in range(3)])) / 2)
    check(szero(tr(rh * rh) - (1 - 2 * det(rh))), "L: tr rho^2 = 1 - 2 det rho = (1 + v^2)/2 [1/2]")
    check(szero(tr(rh * rh) - (1 + vv) / 2), "L: tr rho^2 = 1 - 2 det rho = (1 + v^2)/2 [2/2]")
    vs = sp.symbols("vs", positive=True)
    gam = 1 / sp.sqrt(1 - vs ** 2)
    d = sp.atanh(vs)
    check(szero(sp.simplify(sp.cosh(d) - gam)), "L: cosh d = gamma, |v| = tanh d, 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 d (0 <= |v| < 1) [1/4]")
    check(szero(sp.simplify(sp.tanh(d) - vs)), "L: cosh d = gamma, |v| = tanh d, 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 d (0 <= |v| < 1) [2/4]")
    check(szero(sp.simplify(1 - (1 + vs ** 2) / 2 - 1 / (2 * gam ** 2))), "L: cosh d = gamma, |v| = tanh d, 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 d (0 <= |v| < 1) [3/4]")
    check(szero(sp.simplify(1 / (2 * gam ** 2) - sp.sech(d) ** 2 / 2)), "L: cosh d = gamma, |v| = tanh d, 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 d (0 <= |v| < 1) [4/4]")
    tp = sp.symbols("tp", positive=True)
    Xp = herm(tp, tp * vs, 0, 0)
    check(szero(sp.simplify(mink(Xp, ONE) / sp.sqrt(det(Xp)) - gam)), "L: <X/sqrt det X, 1> = t/sqrt(t^2 - |x|^2) = gamma, v = |x|/t")
    # observer slice: det X = <X,u>^2 - |X_perp|^2, |X_perp|^2 >= 0
    ok2: list[bool] = []
    for _ in range(10):
        Go = rand_sl2_exact(rng)
        u = as_mat(Go * dag(Go))
        ok2 += [szero(det(u) - 1), bool(sp.re(tr(u)) > 0)]
        Xr = herm(*[sp.Rational(int(k), 3) for k in rng.integers(-9, 10, size=4)])
        Xperp = as_mat(Xr - u * mink(Xr, u))
        ok2 += [szero(mink(Xperp, u)), szero(det(Xr) - (mink(Xr, u) ** 2 + mink(Xperp, Xperp))), not_timelike(Xperp)]
    control(not_timelike(ONE), "the observer 1 itself (<1, 1> = 1) is not timelike")
    check(ok2 == [True] * 50, "L: for 10 exact observers u = G G^+ (det u = 1, tr u > 0): det X = <X,u>^2 - |X_perp|^2 with |X_perp|^2 >= 0")
    # Born natural exactly for the stabilizer: tr(G X G^+) = tr X for all X iff G^+ G = 1
    Gh = sp.Matrix(2, 2, [cvar(f"m{k}") for k in range(4)])
    Mg = dag(Gh) * Gh
    check(all(szero(tr(Gh * s_ * dag(Gh)) - (Mg * s_).trace()) for s_ in SIG4), "L: tr(G X G^+) = tr(G^+ G X), so trace-preserving iff G^+ G = 1")
    # purity SU(2)-invariant, boost-dependent; stratum invariant
    Xm = herm(3, 1, 1, 1)
    Ub = su2_exact(1, 2, 2, 4, 5)

    def pur(M: MatLike) -> sp.Expr:
        m = as_mat(M)
        return sp.simplify(tr(m * m) / tr(m) ** 2)

    check(szero(pur(Ub * Xm * dag(Ub)) - pur(Xm)), "L: purity is SU(2)-invariant and changed by a boost [1/2]")
    check(not szero(pur(Bst() * Xm * dag(Bst())) - pur(Xm)), "L: purity is SU(2)-invariant and changed by a boost [2/2]")
    check(sp.sign(det(Bst() * Xm * dag(Bst()))) == sp.sign(det(Xm)), "L: the stratum (sign of det) is boost-invariant")


def Bst() -> sp.Matrix:
    return sp.diag(2, sp.Rational(1, 2))


# ---------------------------------------------------------------- purity from the channels
def sec_channels() -> None:
    Z = [cvar(f"Z{a}") for a in range(4)]
    J = msum([EU[a] * Z[a] for a in range(4)])
    S2 = sp.Add(*[sp.expand(w * sp.conjugate(w)) for w in Z])
    D = sp.Add(*[w ** 2 for w in Z])
    absD2 = sp.expand(D * sp.conjugate(D))
    X = J * dag(J)
    tX = tr(X) / 2
    x2 = sp.Add(*[sp.expand(hc ** 2) for hc in [sp.expand((s_ * X).trace() / 2) for s_ in SIG]])
    check(szero(tX ** 2 - x2 - absD2), "P: t^2 - |x|^2 = |det J|^2 for X = J J^+, so v^2 = 1 - |det J|^2/((1/2) tr J J^+)^2")
    check(szero(tX - S2), "P: (1/2) tr J J^+ = sum |Z_a|^2")
    imsum = sp.Add(*[sp.expand(sp.im(sp.expand(Z[a] * sp.conjugate(Z[b]))) ** 2) for a in range(4) for b in range(a + 1, 4)])
    check(szero(S2 ** 2 - absD2 - 4 * imsum), "P: (sum |Z|^2)^2 - |sum Z^2|^2 = 4 sum_{a<b} (Im Z_a conj Z_b)^2 (Lagrange)")
    control(szero(S2 ** 2 - absD2 - 2 * imsum), "factor 2 instead of 4 in the Lagrange identity")
    w = cvar("w")
    check(szero(sp.expand(w * sp.conjugate(w)) - sp.re(sp.expand(w ** 2)) - 2 * sp.im(w) ** 2), "P: |w|^2 - Re(w^2) = 2 (Im w)^2")
    lam = cvar("lam")
    Zl = [sp.expand(lam * w_) for w_ in Z]
    S2l = sp.Add(*[sp.expand(w_ * sp.conjugate(w_)) for w_ in Zl])
    Dl = sp.Add(*[w_ ** 2 for w_ in Zl])
    l2 = sp.expand(lam * sp.conjugate(lam))
    check(szero(S2l - l2 * S2), "P: Z -> lam Z scales both |det J|^2 and (sum|Z|^2)^2 by |lam|^4: v is homogeneous of degree 0 (phase and scale) [1/2]")
    check(szero(sp.expand(Dl * sp.conjugate(Dl)) - l2 ** 2 * absD2), "P: Z -> lam Z scales both |det J|^2 and (sum|Z|^2)^2 by |lam|^4: v is homogeneous of degree 0 (phase and scale) [2/2]")
    r = sp.symbols("r0:4", real=True)
    Jr = msum([EU[a] * r[a] for a in range(4)])
    check(meq(Jr * dag(Jr), Jr * adj(Jr)), "P: real Z_a: J in H, J J^+ = J adj J = (sum Z_a^2) 1, rho_hat = 1/2, v = 0 [1/2]")
    check(meq(Jr * dag(Jr), ONE * sum(e ** 2 for e in r)), "P: real Z_a: J in H, J J^+ = J adj J = (sum Z_a^2) 1, rho_hat = 1/2, v = 0 [2/2]")
    B = sp.symbols("B0:4", positive=True)
    S = sp.symbols("S0:4", real=True)
    Zp = [B[a] * sp.exp(I * S[a]) for a in range(4)]
    Jp = msum([EU[a] * Zp[a] for a in range(4)])
    check(szero(sp.simplify(det(Jp) - sp.Add(*[B[a] ** 2 * sp.exp(2 * I * S[a]) for a in range(4)]))),
          "P: phase branch: det J = sum B_a^2 e^{2 i S_a}, so v = 1 iff sum B_a^2 e^{2 i S_a / hbar} = 0 (J != 0)")
    Hc, tau = sp.symbols("H tau", positive=True)
    check(sp.limit(sp.exp(-Hc / tau), tau, 0, "+") == 0, "P: e^{-H/tau_E} -> 0 as tau_E -> 0+ (H > 0): Z_a -> B_a e^{i S_a/hbar}")
    eps = sp.symbols("epsilon", positive=True)

    def vsq(zs: list[sp.Expr]) -> sp.Expr:
        s2 = sp.Add(*[sp.expand(q * sp.conjugate(q)) for q in zs])
        dd = sp.Add(*[q ** 2 for q in zs])
        return sp.simplify(1 - sp.expand(dd * sp.conjugate(dd)) / s2 ** 2)

    single = vsq([sp.Integer(1), eps * (1 + I), eps * 2 * I, eps * 3])
    check(sp.limit(single, eps, 0) == 0, "P: v -> 0 when a single channel dominates")
    realdom = vsq([1 + eps * I, 2 - eps, 3 + 2 * eps * I, -1 + eps])
    check(sp.limit(realdom, eps, 0) == 0, "P: v -> 0 when the real branch dominates every channel")
    v0 = vsq([I, I, sp.Integer(0), sp.Integer(0)])
    v1 = vsq([1 + I, I, sp.Integer(0), sp.Integer(0)])
    check(v0 == 0, "P: adding a positive real offset can raise v (v^2: 0 -> " + str(v1) + "): not monotone" + " [1/2]")
    check(v1 > 0, "P: adding a positive real offset can raise v (v^2: 0 -> " + str(v1) + "): not monotone" + " [2/2]")


# ---------------------------------------------------------------- entanglement
def sec_entanglement() -> None:
    J = generic("j")
    e0, e1 = sp.Matrix([1, 0]), sp.Matrix([0, 1])
    cup = kron(e0, e0) + kron(e1, e1)
    vecJ = kron(J, ONE) * cup
    rhoAB = vecJ * dag(vecJ)

    def ptrace_right(M: MatLike) -> sp.Matrix:
        m = as_mat(M)
        return sp.Matrix(2, 2, [esum([entry(m, 2 * i + j, 2 * k + j) for j in range(2)]) for i in range(2) for k in range(2)])

    check(meq(ptrace_right(rhoAB), J * dag(J)), "E: tr_right |J>><<J| = J J^+ with |J>> = (J x 1)|cup>")
    V = generic("v")
    check(meq(kron(ONE, V) * vecJ, kron(J * V.T, ONE) * cup), "E: (1 x V)|J>> = |J V^T>> (map-state duality)")
    Uq = su2_exact(2, 3, 6, 0, 7)
    vecU = kron(ONE, Uq) * vecJ
    check(meq(ptrace_right(vecU * dag(vecU)), J * dag(J)), "E: a unitary on the column factor is forgotten by the partial trace")
    vsym = sp.symbols("v", nonnegative=True)
    pp, pm = (1 + vsym) / 2, (1 - vsym) / 2
    t, x, y, z = sp.symbols("t x y z", real=True)
    X = herm(t, x, y, z)
    evs = list(sp.Matrix(X / (2 * t)).eigenvals(multiple=True))
    r = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    check(set(sp.simplify(e) for e in evs) == {sp.simplify((1 + r / t) / 2), sp.simplify((1 - r / t) / 2)},
          "E: eigenvalues of rho_hat are p+- = (1 +- |v|)/2")
    check(szero(pp + pm - 1), "E: p+ + p- = 1, p+ p- = det X/(tr X)^2 [1/2]")
    check(szero(sp.simplify(((1 + r / t) / 2) * ((1 - r / t) / 2) - det(X) / tr(X) ** 2)), "E: p+ + p- = 1, p+ p- = det X/(tr X)^2 [2/2]")
    rng = np.random.default_rng(RNG_SEED + 2)
    ok = []
    for _ in range(100):
        Jn = rand_c22(rng)
        s = np.linalg.svd(Jn, compute_uv=False)
        X_ = Jn @ ndag(Jn)
        w = np.linalg.eigvalsh(X_ / np.trace(X_).real)
        ok.append(bool(np.allclose(np.sort(s ** 2 / np.sum(s ** 2)), np.sort(w))))
        Cn = 2 * abs(np.linalg.det(Jn)) / np.trace(X_).real
        ok.append(num_close(Cn, 2 * np.sqrt(w[0] * w[1])))
    control(num_close(1.0, 1.0 + 1e-6), "1 and 1 + 1e-6 agree to the 1e-9 tolerance")
    check(ok == [True] * 200, "E: Schmidt weights of |J>> = eigenvalues of rho_hat; C = 2 sqrt(p+ p-) (100 seeded instances)")
    et = sp.symbols("eta", positive=True)
    vt = sp.tanh(et)
    C = sp.sqrt(1 - vt ** 2)
    check(szero(sp.simplify(2 * sp.sqrt(((1 + vt) / 2) * ((1 - vt) / 2)) - C)), "E: 2 sqrt(p+ p-) = sqrt(1 - v^2) = 1/gamma = sech eta (v = tanh eta) [1/3]")
    check(szero(sp.simplify(C - sp.sech(et))), "E: 2 sqrt(p+ p-) = sqrt(1 - v^2) = 1/gamma = sech eta (v = tanh eta) [2/3]")
    check(szero(sp.simplify(sp.cosh(et) - 1 / C)), "E: 2 sqrt(p+ p-) = sqrt(1 - v^2) = 1/gamma = sech eta (v = tanh eta) [3/3]")
    check(szero(sp.simplify(((1 + vt) / 2 - sp.exp(et) / (2 * sp.cosh(et))).rewrite(sp.exp))), "E: p+- = e^{+-eta}/(2 cosh eta) [1/2]")
    check(szero(sp.simplify(((1 - vt) / 2 - sp.exp(-et) / (2 * sp.cosh(et))).rewrite(sp.exp))), "E: p+- = e^{+-eta}/(2 cosh eta) [2/2]")
    Cc = sp.symbols("C", nonnegative=True)
    check(szero(sp.expand((1 + (1 - Cc ** 2)) / 2 - (1 - Cc ** 2 / 2))), "E: tr rho_hat^2 = (1 + v^2)/2 = 1 - C^2/2")
    # C on pairs (state, observer): sqrt(det X)/<X,u>, SL(2,C)-invariant
    G = rand_sl2_exact(rng)
    Xs = herm(5, 1, 2, -3)
    u = as_mat(G * dag(G))
    Gp = rand_sl2_exact(rng)
    c1 = sp.sqrt(det(Xs)) / mink(Xs, u)
    c2 = sp.sqrt(det(Gp * Xs * dag(Gp))) / mink(Gp * Xs * dag(Gp), Gp * u * dag(Gp))
    check(szero(sp.simplify(c1 - c2)), "E: C(X, u) = sqrt(det X)/<X, u> is invariant under (X, u) -> (G X G^+, G u G^+)")
    check(szero(sp.sqrt(det(Xs)) / mink(Xs, ONE) - 2 * sp.sqrt(det(Xs)) / tr(Xs)), "E: at u = 1, C = 2 sqrt(det X)/tr X")
    Jx = sp.Matrix([[1, 2 * I], [3, -1 + I]])

    def conc(M: MatLike) -> sp.Expr:
        m = as_mat(M)
        return sp.simplify(2 * sp.Abs(det(m)) / tr(m * dag(m)))

    Us = su2_exact(1, 2, 2, 4, 5)
    check(szero(conc(Us * Jx) - conc(Jx)), "E: local unitaries (left SU(2), right U(2)) fix C; a boost changes it [1/3]")
    check(szero(conc(Jx * Us) - conc(Jx)), "E: local unitaries (left SU(2), right U(2)) fix C; a boost changes it [2/3]")
    check(not szero(conc(Bst() * Jx) - conc(Jx)), "E: local unitaries (left SU(2), right U(2)) fix C; a boost changes it [3/3]")
    check(meq(Bst(), dag(Bst())), "E: the boost diag(2, 1/2) is a Hermitian positive element of SL(2,C) [1/3]")
    check(szero(det(Bst()) - 1), "E: the boost diag(2, 1/2) is a Hermitian positive element of SL(2,C) [2/3]")
    check(all(e > 0 for e in Bst().eigenvals(multiple=True)), "E: the boost diag(2, 1/2) is a Hermitian positive element of SL(2,C) [3/3]")
    a1, a2 = sp.symbols("a1 a2", real=True)

    def Bz(e: sp.Expr) -> sp.Matrix:
        return sp.diag(sp.exp(e / 2), sp.exp(-e / 2))

    check(meq(Bz(a1) * Bz(a2), Bz(a1 + a2)), "E: collinear boosts compose by adding rapidities")
    Xb = as_mat(Bz(et) * dag(Bz(et)))
    check(szero(sp.simplify(mink(Xb, ONE) / sp.sqrt(det(Xb)) - sp.cosh(et))), "E: the boosted state B(eta)B(eta)^+ is at distance eta from u = 1; its Schmidt weights are prop. to e^{+-eta} [1/2]")
    check(set(Xb.eigenvals(multiple=True)) == {sp.exp(et), sp.exp(-et)}, "E: the boosted state B(eta)B(eta)^+ is at distance eta from u = 1; its Schmidt weights are prop. to e^{+-eta} [2/2]")
    Uq = su2_exact(1, 4, 8, 0, 9)
    check(conc(Uq * 3) == 1, "E: C = 1 for a multiple of a unitary, C = 0 for rank one, 0 < C < 1 otherwise [1/3]")
    check(conc(sp.Matrix([[1, 2], [2, 4]])) == 0, "E: C = 1 for a multiple of a unitary, C = 0 for rank one, 0 < C < 1 otherwise [2/3]")
    check(conc(sp.Matrix([[1, 0], [0, 2]])) < 1, "E: C = 1 for a multiple of a unitary, C = 0 for rank one, 0 < C < 1 otherwise [3/3]")
    xi, ps = sp.Matrix([1, 2 + I]), sp.Matrix([3, -I])
    check(meq(kron(xi * ps.T, ONE) * cup, kron(xi, ps)), "E: rank one J = xi psi^T gives the product vector |J>> = xi x psi")
    Jg = generic("q")
    Gg = generic("g")
    check(szero(sp.expand(det(Gg * Jg) * sp.conjugate(det(Gg * Jg))) - sp.expand(det(Gg) * sp.conjugate(det(Gg))) * sp.expand(det(Jg) * sp.conjugate(det(Jg)))), "E: J -> G J: |det J| fixed for G in SL(2,C); t = <X, 1> not (boost example) [1/2]")
    check(tr(Bst() * Jx * dag(Bst() * Jx)) != tr(Jx * dag(Jx)), "E: J -> G J: |det J| fixed for G in SL(2,C); t = <X, 1> not (boost example) [2/2]")
    # Moebius action on the null rays
    zz = cvar("z")
    gs = [cvar(f"m{k}") for k in range(4)]
    Gm = sp.Matrix([[gs[0], gs[1]], [gs[2], gs[3]]])
    im_ = Gm * sp.Matrix([zz, 1])
    check(szero(sp.simplify(im_[0] / im_[1] - (gs[0] * zz + gs[1]) / (gs[2] * zz + gs[3]))),
          "E: G xi xi^+ G^+ is the null ray of G xi; on z = xi_1/xi_2 it acts by z -> (a z + b)/(c z + d)")
    inf_ = Gm * sp.Matrix([1, 0])
    check(szero(sp.simplify(inf_[0] / inf_[1] - gs[0] / gs[2])), "E: the point at infinity goes to a/c")
    # Kronecker
    JA, JB = generic("A"), generic("B")
    check(meq(kron(JA, JB) * dag(kron(JA, JB)), kron(JA * dag(JA), JB * dag(JB))), "E: (J_A x J_B)(J_A x J_B)^+ = J_A J_A^+ x J_B J_B^+")
    XA, XB = herm(*sp.symbols("a0:4", real=True)), herm(*sp.symbols("b0:4", real=True))
    check(szero(tr(kron(XA, XB)) - tr(XA) * tr(XB)), "E: tr(X x Y) = tr X tr Y")
    check(szero(det(kron(XA, XB)) - det(XA) ** 2 * det(XB) ** 2), "E: det(X x Y) = (det X)^2 (det Y)^2 for 2x2 factors")
    control(szero(det(kron(XA, XB)) - det(XA) * det(XB)), "det(X x Y) = det X det Y")
    check(meq(kron(ONE, ONE) * dag(kron(ONE, ONE)), sp.eye(4)), "E: closure of the unit is the unit")


def main() -> None:
    sec_born()
    sec_lorentz()
    sec_channels()
    sec_entanglement()
    finish(EXPECTED_CHECKS)


if __name__ == "__main__":
    main()
