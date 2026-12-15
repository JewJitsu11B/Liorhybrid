"""Category edition 3: independent exact re-check of every item marked [added in this edition] that is computational.

The Category edition states the Matrix edition's content in categorical language; items absent from the Matrix
edition are marked [added in this edition] (Category pp. 1, 6, 7, 8, 9, 10, 11, 13, 16). The computational ones are
re-derived here with fresh code and other samples than check_matrix_sec{1,2,3}.py use (seeded generator 777):
  CA1 (p. 1, p. 8) the musical isomorphism flat: Herm -> Herm^*, X -> <X, .> = (1/2) tr(X adj .), is invertible and
      natural for the contragredient action (adj(G X G^+) = G^-+ adj X G^-1 for G in SL(2,C));
  CA2 (p. 1, p. 8) P(Herm+) = (Herm+ minus 0)/R>0 is the closed ball |v| <= 1 (every non-zero PSD X is t(1 + v.sigma),
      t > 0, |v| <= 1, uniquely), its interior is H^3 (X/sqrt det X has det 1, tr > 0), its boundary the null rays;
      SL(2,C) acts through SO+(1,3) and preserves the hyperbolic distance cosh d = <X^, Y^>;
  CA3 (p. 6) causal paths: the future cone is pointed (cone and -cone meet in 0), so a closed forward path is
      constant; two forward routes with common endpoints give the phase hol(g1) hol(g2)^-1 = e^{i oint A} of the loop,
      formed in U(1) and unchanged by a gauge change;
  CA4 (p. 7) polar decomposition and the fibre c(K) = c(J) => K = J U (exact rank-2 and rank-1 instances with
      unitaries constructed in Q(i));
  CA5 (p. 9) cosh d = gamma, |v| = tanh d, 1 - tr rho^2 = 1/(2 gamma^2) = (1/2) sech^2 d on exact states;
  CA6 (p. 10) C is SL(2,C)-natural on (state, observer) pairs;
  CA7 (p. 11) the boundary action is Moebius: the null ray of (z, 1) goes to that of ((a z + b)/(c z + d), 1);
  CA8 (p. 13) line integral: concatenation, reparametrization, gauge shift theta(end) - theta(start);
  CA9 (p. 16) Definition 1 corrected: all linear functionals separate Herm(2); the SL(2,C)-invariant ones are 0;
  CA10 (p. 16) complex conjugation (the second isomorphism I -> -i) sends det J = sum Z_a^2 to its conjugate.
Prints PASS n / FAIL m; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from fts_common import (EU, I, ONE, SIG, SIG4, SX, SY, SZ, MatLike, adj, as_mat, check, control, cvar, dag, det, entry,
                        finish, generic, herm, lorentz_matrix, meq, mink, minv, msum, rand_sl2_exact, szero, tr, ETA)

EXPECTED_CHECKS: int = 79   # checks before finish()'s count check, its three self-tests included

SEED: int = 777


def unitary_from(p: int, q: int, r: int, s: int, n: int) -> sp.Matrix:
    assert p * p + q * q + r * r + s * s == n * n
    a = sp.Rational(p, n) + I * sp.Rational(q, n)
    b = sp.Rational(r, n) + I * sp.Rational(s, n)
    return sp.Matrix([[a, -sp.conjugate(b)], [b, sp.conjugate(a)]])


def ca1(rng: np.random.Generator) -> None:
    M = sp.Matrix(4, 4, lambda m, n: mink(SIG4[m], SIG4[n]))
    check(M.det() != 0, "CA1: the Gram matrix of <X,Y> = (1/2) tr(X adj Y) is invertible: flat is an isomorphism")
    check(meq(M, ETA), "CA1: that Gram matrix is exactly diag(1, -1, -1, -1) in the basis (1, sigma)")
    X = herm(*sp.symbols("x0:4", real=True))
    Y = herm(*sp.symbols("y0:4", real=True))
    for _ in range(3):
        G = rand_sl2_exact(rng)
        Gi = minv(G)
        check(meq(adj(G * X * dag(G)), dag(Gi) * adj(X) * Gi), "CA1: adj is contragredient (exact sample)")
        check(szero(mink(G * X * dag(G), G * Y * dag(G)) - mink(X, Y)), "CA1: <., .> is SL(2,C)-invariant (exact sample)")


def bloch_r2(X: sp.Matrix) -> sp.Expr:
    """|v|^2 for X = t(1 + v.sigma), t = tr X / 2."""
    t = tr(X) / 2
    return sp.expand(sum((sp.expand((S * X).trace() / 2) / t) ** 2 for S in SIG))


def in_ball(r2: sp.Expr) -> bool:
    return bool(r2 <= 1)


def ca2(rng: np.random.Generator) -> None:
    Ks = [sp.Matrix(2, 2, [sp.Rational(int(a), 1 + abs(int(b))) + I * int(c) for a, b, c in rng.integers(-4, 5, size=(4, 3))])
          for _ in range(8)]
    # fixed instances: rank one (|v| = 1, det X = 0) and a small trace (t = 1/8 < 1)
    Ks += [sp.Matrix([[1, 2 * I], [3, 6 * I]]), sp.Matrix([[sp.Rational(1, 2), 0], [0, 0]])]
    pos: list[bool] = []
    ball: list[bool] = []
    decomp: list[bool] = []
    unit_det: list[bool] = []
    pos_tr: list[bool] = []
    radii: list[sp.Expr] = []
    for K in Ks:
        X = as_mat(K * dag(K))
        if szero(tr(X)):
            continue
        t = tr(X) / 2
        v = [sp.expand((S * X).trace() / 2) / t for S in SIG]
        r2 = bloch_r2(X)
        radii.append(r2)
        pos.append(bool(t > 0))
        ball.append(in_ball(r2))
        decomp.append(meq(X, as_mat(ONE + msum([SIG[k] * v[k] for k in range(3)])) * t))
        if det(X) != 0:
            u = as_mat(X / sp.sqrt(det(X)))
            unit_det.append(szero(det(u) - 1))
            pos_tr.append(bool(sp.re(tr(u)) > 0))
    check(pos == [True] * 10, "CA2: every non-zero PSD X (10 instances) has t = tr X / 2 > 0")
    check(ball == [True] * 10, "CA2: every non-zero PSD X has |v| <= 1")
    check(decomp == [True] * 10, "CA2: every non-zero PSD X is t(1 + v.sigma)")
    control(in_ball(bloch_r2(herm(10, 9, 9, 0))), "(10; 9, 9, 0), not PSD (|v|^2 = 81/50), lies in the Bloch ball")
    check(radii.count(sp.Integer(1)) == 2, "CA2: exactly the two rank-one instances lie on the boundary |v| = 1")
    check(unit_det == [True] * 8, "CA2: X/sqrt det X has det 1 for the 8 instances with det X > 0")
    check(pos_tr == [True] * 8, "CA2: X/sqrt det X has positive trace (a point of H^3)")
    check(any(bool(tr(as_mat(K * dag(K))) / 2 < 1) for K in Ks), "CA2: the instances include a small trace t < 1")
    Xn = herm(5, 3, 0, 4)
    check(szero(det(Xn)), "CA2: (5; 3, 0, 4) is a null ray (|v| = 1, det = 0): a boundary point")
    check(bool(tr(Xn) > 0), "CA2: (5; 3, 0, 4) is future-pointing")
    G = rand_sl2_exact(rng)
    # the random sample, a boost along z (Lambda_01 = 0) and a rotation (Lambda_00 = 1, the equality case)
    for Gk in (G, sp.diag(2, sp.Rational(1, 2)), unitary_from(1, 2, 2, 4, 5)):
        check(szero(det(Gk) - 1), "CA2: the sample is in SL(2,C)")
        L = lorentz_matrix(Gk)
        check(meq(L.T * ETA * L, ETA), "CA2: SL(2,C) acts through O(1,3)")
        check(bool(entry(L, 0, 0) >= 1), "CA2: the action is orthochronous (Lambda_00 >= 1)")
        check(szero(sp.expand(L.det()) - 1), "CA2: the action has det 1 (SO+(1,3))")
    check(szero(entry(lorentz_matrix(unitary_from(1, 2, 2, 4, 5)), 0, 0) - 1), "CA2: a rotation has Lambda_00 = 1 exactly")
    A, B = herm(3, 1, 0, 0), herm(5, 0, 2, 1)

    def coshd(P: MatLike, Q: MatLike) -> sp.Expr:
        return sp.simplify(mink(P, Q) / sp.sqrt(det(P) * det(Q)))

    check(szero(coshd(G * A * dag(G), G * B * dag(G)) - coshd(A, B)), "CA2: cosh d([X],[Y]) = <X^, Y^> is SL(2,C)-invariant")
    check(szero(coshd(ONE, herm(5, 3, 0, 0)) - sp.Rational(5, 4)), "CA2: cosh d(1, (5; 3, 0, 0)) = 5/4 = gamma (value pinned)")
    control(szero(coshd(G * A * dag(G), B) - coshd(A, B)), "the distance is unchanged when only the state is moved")


def ca3() -> None:
    t, x = sp.symbols("t x", real=True)
    # X in the cone (t >= |x|) and in -cone (-t >= |x|): the two slacks add to -2|x|, which must be >= 0
    slack = sp.expand((t - sp.Abs(x)) + (-t - sp.Abs(x)))
    check(slack == -2 * sp.Abs(x), "CA3: (t - |x|) + (-t - |x|) = -2|x|")
    check(bool(slack.is_nonpositive), "CA3: so both slacks are >= 0 only if |x| = 0, and then t >= 0 >= t: the cone is pointed")
    grid = [sp.Rational(k, 2) for k in range(-6, 7)]
    meet = [(a, b) for a in grid for b in grid if a >= abs(b) and -a >= abs(b)]
    check(meet == [(0, 0)], "CA3: on the grid (1/2)Z in [-3, 3]^2, cone and -cone meet only in 0")
    half = [(a, b) for a in grid for b in grid if a >= 0 and -a >= 0]
    control(half == [(0, 0)], "the half-plane t >= 0 (not a pointed cone) meets its negative only in 0")
    ts = sp.symbols("t1:4", nonnegative=True)
    (t1sol,) = sp.solve(sp.Add(*ts), ts[0])
    check(sp.expand(t1sol + ts[1] + ts[2]) == 0, "CA3: on a closed path sum t_k = 0 gives t_1 = -(t_2 + t_3)")
    check(bool(t1sol.is_nonpositive),
          "CA3: forward steps have t_k >= 0, so t_1 = -(t_2 + t_3) <= 0 forces t_k = 0 and (t_k >= |x_k|) every step is 0")
    xx, yy, u = sp.symbols("x y u", real=True)
    Ax, Ay = yy ** 2, xx * yy + xx

    def lint(px: sp.Expr, py: sp.Expr, a: int, b: int, ax: sp.Expr = Ax, ay: sp.Expr = Ay) -> sp.Expr:
        f = ax.subs({xx: px, yy: py}) * sp.diff(px, u) + ay.subs({xx: px, yy: py}) * sp.diff(py, u)
        return sp.expand(sp.integrate(sp.expand(f), (u, a, b)))

    g1 = lint(u, u ** 2, 0, 1)                        # (0,0) -> (1,1) along y = x^2
    g2 = lint(u, u, 0, 1)                             # (0,0) -> (1,1) along y = x
    loop = g1 + lint(1 - u, 1 - u, 0, 1)              # g1 then g2 reversed
    check(szero(loop - (g1 - g2)), "CA3: hol(g1) hol(g2)^-1 = e^{i oint A} for the loop g1 g2^-1")
    check(not szero(g1 - g2), "CA3: the phase is non-trivial here")
    # Stokes, computed independently: oint A = iint (d_x A_y - d_y A_x) over x^2 <= y <= x (counter-clockwise)
    curl = sp.diff(Ay, xx) - sp.diff(Ax, yy)
    area = sp.integrate(sp.integrate(curl, (yy, xx ** 2, xx)), (xx, 0, 1))
    check(szero(loop - area), "CA3: the loop phase equals the curl integral over the enclosed region (Stokes)")
    check(szero(loop - sp.Rational(1, 10)), "CA3: oint A = 1/10 for A = (y^2, xy + x) (value pinned)")
    th = xx ** 3 * yy
    h1 = lint(u, u ** 2, 0, 1, Ax + sp.diff(th, xx), Ay + sp.diff(th, yy))
    h2 = lint(u, u, 0, 1, Ax + sp.diff(th, xx), Ay + sp.diff(th, yy))
    check(szero((h1 - h2) - (g1 - g2)), "CA3: the interference phase is gauge invariant (common endpoints)")


def ca4() -> None:
    U = unitary_from(1, 2, 2, 4, 5)
    U2 = unitary_from(2, 3, 6, 0, 7)
    J = sp.Matrix([[2, 1 + I], [0, 3]])
    K = as_mat(J * U)
    Uback = as_mat(minv(J) * K)
    check(meq(K * dag(K), J * dag(J)), "CA4: c(K) = c(J) for K = J U")
    check(meq(Uback * dag(Uback), ONE), "CA4: with J invertible, U = J^-1 K is unitary")
    xi, psi = sp.Matrix([1, 2 * I]), sp.Matrix([3, 4])
    phi = as_mat(U2 * psi)
    J1, K1 = as_mat(xi * dag(psi)), as_mat(xi * dag(phi))
    W = as_mat(dag(U2))                                                      # J1 W = xi psi^+ U2^+ = xi (U2 psi)^+ = K1
    check(meq(J1 * dag(J1), K1 * dag(K1)), "CA4: rank one: c(xi phi^+) = c(xi psi^+) for |phi| = |psi|")
    check(meq(J1 * W, K1), "CA4: rank one: xi phi^+ = (xi psi^+) U")
    check(meq(W * dag(W), ONE), "CA4: rank one: that U is unitary")
    G = sp.Matrix([[2, I], [0, 1]])
    P = as_mat(G * dag(G))
    w = P.eigenvals(multiple=True)
    check(all(bool(e > 0) for e in w), "CA4: polar factor G G^+ has positive eigenvalues")
    check(meq(P, dag(P)), "CA4: polar factor G G^+ is Hermitian")
    Kbad = sp.Matrix([[2, 0], [0, 3]])
    control(meq(Kbad * dag(Kbad), J * dag(J)), "diag(2,3) has the same closure as J")


def ca5() -> None:
    for (tt, xx) in ((5, 3), (13, 5), (17, 8)):
        X = herm(tt, xx, 0, 0)
        v = sp.Rational(xx, tt)
        gamma = sp.Rational(tt) / sp.sqrt(det(X))
        d = sp.acosh(gamma)
        rho = as_mat(X / tr(X))
        check(szero(sp.simplify(sp.tanh(d) - v)), f"CA5: state ({tt}; {xx}, 0, 0): tanh d = |v|")
        check(szero(sp.simplify(1 - tr(rho * rho) - 1 / (2 * gamma ** 2))), f"CA5: state ({tt}; {xx}, 0, 0): 1 - tr rho^2 = 1/(2 gamma^2)")
        check(szero(sp.simplify(1 / (2 * gamma ** 2) - sp.sech(d) ** 2 / 2)), f"CA5: state ({tt}; {xx}, 0, 0): 1/(2 gamma^2) = sech^2(d)/2")


def ca6(rng: np.random.Generator) -> None:
    X = herm(7, 2, -3, 1)
    Gu = rand_sl2_exact(rng)
    u = as_mat(Gu * dag(Gu))
    G = rand_sl2_exact(rng)

    def C(P: MatLike, w: MatLike) -> sp.Expr:
        return sp.simplify(sp.sqrt(det(P)) / mink(P, w))

    check(szero(C(G * X * dag(G), G * u * dag(G)) - C(X, u)), "CA6: C(X, u) = sqrt(det X)/<X, u> is natural on pairs")
    check(not szero(C(G * X * dag(G), u) - C(X, u)), "CA6: moving the state alone (a boost) changes C")
    check(szero(C(herm(5, 3, 0, 0), ONE) - sp.Rational(4, 5)), "CA6: C((5; 3, 0, 0), 1) = 4/5 = 1/gamma (value pinned)")


def ca7() -> None:
    z = cvar("z")
    a, b, c, d = (cvar(f"g{k}") for k in range(4))
    G = sp.Matrix([[a, b], [c, d]])
    xi = sp.Matrix([z, 1])
    N = as_mat(G * xi * dag(G * xi))
    w = (a * z + b) / (c * z + d)
    eta = sp.Matrix([w, 1])
    lam = sp.expand((c * z + d) * sp.conjugate(c * z + d))
    check(meq(N, eta * dag(eta) * lam), "CA7: G (z,1)(z,1)^+ G^+ = |cz + d|^2 (w,1)(w,1)^+ with w = (a z + b)/(c z + d)")


def ca8() -> None:
    u, s = sp.symbols("u s", real=True)
    xx, yy = sp.symbols("x y", real=True)
    Ax, Ay = sp.exp(xx) * yy, xx ** 3

    def lint(px: sp.Expr, py: sp.Expr, var: sp.Symbol, a: sp.Expr | int, b: sp.Expr | int, ax: sp.Expr = Ax, ay: sp.Expr = Ay) -> sp.Expr:
        f = ax.subs({xx: px, yy: py}) * sp.diff(px, var) + ay.subs({xx: px, yy: py}) * sp.diff(py, var)
        return sp.simplify(sp.integrate(sp.expand(f), (var, a, b)))

    a1 = lint(u, 2 * u, u, 0, 1)            # (0,0) -> (1,2)
    a2 = lint(1 + u, 2 - u, u, 0, 1)        # (1,2) -> (2,1)
    a12 = lint(2 * s, 4 * s, s, 0, sp.Rational(1, 2)) + lint(1 + s, 2 - s, s, 0, 1)
    check(szero(a12 - (a1 + a2)), "CA8: the line integral is additive under concatenation")
    check(szero(lint(u ** 2, 2 * u ** 2, u, 0, 1) - a1), "CA8: reparametrization u -> u^2 leaves it unchanged")
    th = sp.cos(xx) + yy ** 2                # theta(start) = 1 != 0
    g = lint(u, 2 * u, u, 0, 1, Ax + sp.diff(th, xx), Ay + sp.diff(th, yy))
    check(szero(g - a1 - (th.subs({xx: 1, yy: 2}) - th.subs({xx: 0, yy: 0}))), "CA8: the gauge change shifts it by theta(end) - theta(start)")


def ca9() -> None:
    X1, X2 = herm(1, 0, 0, 0), herm(1, 1, 0, 0)
    E = herm(0, 1, 0, 0)
    check(tr(E * X1) != tr(E * X2), "CA9: a linear functional tr(E .) separates two distinct states")
    check(szero(tr(ONE * as_mat(X2 - X1))), "CA9: the trace alone (SU(2)-invariant) does not separate them")
    G = sp.diag(2, sp.Rational(1, 2))
    check(det(G) == 1, "CA9: the boost diag(2, 1/2) is in SL(2,C)")
    check(tr(ONE * as_mat(G * X1 * dag(G))) != tr(X1), "CA9: the trace is not SL(2,C)-invariant (only the zero functional is)")


def ca10() -> None:
    Z = [cvar(f"Z{a}") for a in range(4)]
    J = msum([EU[a] * Z[a] for a in range(4)])
    Jc = as_mat(J.conjugate())
    S2 = [m.conjugate() for m in SIG]
    check(meq(as_mat(S2[0] * S2[1] * S2[2]), ONE * (-I)), "CA10: under complex conjugation I = sigma_x sigma_y sigma_z -> -i")
    check(szero(det(Jc) - sp.conjugate(sp.Add(*[w ** 2 for w in Z]))), "CA10: det(conj J) = conj(sum Z_a^2)")
    check(not szero(det(Jc) - sp.Add(*[w ** 2 for w in Z])), "CA10: so the complex readout det J is not fixed by the second isomorphism")


def main() -> None:
    rng = np.random.default_rng(SEED)
    ca1(rng)
    ca2(rng)
    ca3()
    ca4()
    ca5()
    ca6(rng)
    ca7()
    ca8()
    ca9()
    ca10()
    finish(EXPECTED_CHECKS)


if __name__ == "__main__":
    main()
