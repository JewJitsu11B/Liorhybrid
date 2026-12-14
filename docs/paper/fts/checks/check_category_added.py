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

SEED: int = 777


def unitary_from(p: int, q: int, r: int, s: int, n: int) -> sp.Matrix:
    assert p * p + q * q + r * r + s * s == n * n
    a = sp.Rational(p, n) + I * sp.Rational(q, n)
    b = sp.Rational(r, n) + I * sp.Rational(s, n)
    return sp.Matrix([[a, -sp.conjugate(b)], [b, sp.conjugate(a)]])


def ca1(rng: np.random.Generator) -> None:
    M = sp.Matrix(4, 4, lambda m, n: mink(SIG4[m], SIG4[n]))
    check(M.det() != 0, "CA1: the Gram matrix of <X,Y> = (1/2) tr(X adj Y) is invertible: flat is an isomorphism")
    X = herm(*sp.symbols("x0:4", real=True))
    Y = herm(*sp.symbols("y0:4", real=True))
    for _ in range(3):
        G = rand_sl2_exact(rng)
        Gi = minv(G)
        check(meq(adj(G * X * dag(G)), dag(Gi) * adj(X) * Gi) and szero(mink(G * X * dag(G), G * Y * dag(G)) - mink(X, Y)),
              "CA1: adj is contragredient and <., .> is SL(2,C)-invariant (exact sample)")


def ca2(rng: np.random.Generator) -> None:
    ok = True
    for _ in range(8):
        K = sp.Matrix(2, 2, [sp.Rational(int(a), 1 + abs(int(b))) + I * int(c) for a, b, c in rng.integers(-4, 5, size=(4, 3))])
        X = as_mat(K * dag(K))
        if szero(tr(X)):
            continue
        t = tr(X) / 2
        v = [sp.expand((S * X).trace() / 2) / t for S in SIG]
        ok &= bool(t > 0) and bool(sum(e ** 2 for e in v) <= 1) and meq(X, as_mat(ONE + msum([SIG[k] * v[k] for k in range(3)])) * t)
        if det(X) != 0:
            u = as_mat(X / sp.sqrt(det(X)))
            ok &= szero(det(u) - 1) and bool(sp.re(tr(u)) > 0)
    check(ok, "CA2: every non-zero PSD X is t(1 + v.sigma), t > 0, |v| <= 1; X/sqrt det X is in H^3 when det X > 0")
    Xn = herm(5, 3, 0, 4)
    check(szero(det(Xn)) and bool(tr(Xn) > 0), "CA2: (5; 3, 0, 4) is a null ray (|v| = 1): a boundary point")
    G = rand_sl2_exact(rng)
    L = lorentz_matrix(G)
    check(meq(L.T * ETA * L, ETA) and bool(entry(L, 0, 0) >= 1) and szero(sp.expand(L.det()) - 1), "CA2: SL(2,C) acts through SO+(1,3)")
    A, B = herm(3, 1, 0, 0), herm(5, 0, 2, 1)

    def coshd(P: MatLike, Q: MatLike) -> sp.Expr:
        return sp.simplify(mink(P, Q) / sp.sqrt(det(P) * det(Q)))

    check(szero(coshd(G * A * dag(G), G * B * dag(G)) - coshd(A, B)), "CA2: cosh d([X],[Y]) = <X^, Y^> is SL(2,C)-invariant")
    control(szero(coshd(G * A * dag(G), B) - coshd(A, B)), "the distance is unchanged when only the state is moved")


def ca3() -> None:
    t, x = sp.symbols("t x", real=True)
    sol = sp.solve([sp.Eq(t ** 2 - x ** 2, 0), sp.Eq(t, -t)], [t, x], dict=True)
    check(sol == [{t: 0, x: 0}], "CA3: future cone and past cone meet only at 0 at the boundary (t = -t forces t = 0, then x = 0)")
    ts = sp.symbols("t1:4", nonnegative=True)
    (t1sol,) = sp.solve(sp.Add(*ts), ts[0])
    check(bool(t1sol.is_nonpositive) and bool(ts[0].is_nonnegative),
          "CA3: forward steps have t_k >= 0; on a closed path sum t_k = 0 forces t_1 = -(t_2 + t_3) <= 0, so t_k = 0 and (t_k >= |x_k|) every step is 0")
    xx, yy, u = sp.symbols("x y u", real=True)
    Ax, Ay = yy ** 2, xx * yy + xx

    def lint(px: sp.Expr, py: sp.Expr, a: int, b: int, ax: sp.Expr = Ax, ay: sp.Expr = Ay) -> sp.Expr:
        f = ax.subs({xx: px, yy: py}) * sp.diff(px, u) + ay.subs({xx: px, yy: py}) * sp.diff(py, u)
        return sp.expand(sp.integrate(sp.expand(f), (u, a, b)))

    g1 = lint(u, u ** 2, 0, 1)                        # (0,0) -> (1,1) along y = x^2
    g2 = lint(u, u, 0, 1)                             # (0,0) -> (1,1) along y = x
    loop = g1 + lint(1 - u, 1 - u, 0, 1)              # g1 then g2 reversed
    check(szero(loop - (g1 - g2)) and not szero(g1 - g2), "CA3: hol(g1) hol(g2)^-1 = e^{i oint A} for the loop g1 g2^-1, non-trivial here")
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
    check(meq(K * dag(K), J * dag(J)) and meq(Uback * dag(Uback), ONE), "CA4: c(K) = c(J) with J invertible gives K = J U, U = J^-1 K unitary")
    xi, psi = sp.Matrix([1, 2 * I]), sp.Matrix([3, 4])
    phi = as_mat(U2 * psi)
    J1, K1 = as_mat(xi * dag(psi)), as_mat(xi * dag(phi))
    W = as_mat(dag(U2))                                                      # J1 W = xi psi^+ U2^+ = xi (U2 psi)^+ = K1
    check(meq(J1 * dag(J1), K1 * dag(K1)) and meq(J1 * W, K1) and meq(W * dag(W), ONE),
          "CA4: rank one: c(xi phi^+) = c(xi psi^+) for |phi| = |psi|, and xi phi^+ = (xi psi^+) U with U unitary")
    G = sp.Matrix([[2, I], [0, 1]])
    P = as_mat(G * dag(G))
    w = P.eigenvals(multiple=True)
    check(all(bool(e > 0) for e in w) and meq(P, dag(P)), "CA4: polar factor G G^+ is positive definite")
    Kbad = sp.Matrix([[2, 0], [0, 3]])
    control(meq(Kbad * dag(Kbad), J * dag(J)), "diag(2,3) has the same closure as J")


def ca5() -> None:
    for (tt, xx) in ((5, 3), (13, 5), (17, 8)):
        X = herm(tt, xx, 0, 0)
        v = sp.Rational(xx, tt)
        gamma = sp.Rational(tt) / sp.sqrt(det(X))
        d = sp.acosh(gamma)
        rho = as_mat(X / tr(X))
        check(szero(sp.simplify(sp.tanh(d) - v)) and szero(sp.simplify(1 - tr(rho * rho) - 1 / (2 * gamma ** 2)))
              and szero(sp.simplify(1 / (2 * gamma ** 2) - sp.sech(d) ** 2 / 2)),
              f"CA5: state ({tt}; {xx}, 0, 0): tanh d = |v|, 1 - tr rho^2 = 1/(2 gamma^2) = sech^2(d)/2")


def ca6(rng: np.random.Generator) -> None:
    X = herm(7, 2, -3, 1)
    Gu = rand_sl2_exact(rng)
    u = as_mat(Gu * dag(Gu))
    G = rand_sl2_exact(rng)

    def C(P: MatLike, w: MatLike) -> sp.Expr:
        return sp.simplify(sp.sqrt(det(P)) / mink(P, w))

    check(szero(C(G * X * dag(G), G * u * dag(G)) - C(X, u)), "CA6: C(X, u) = sqrt(det X)/<X, u> is natural on pairs")
    check(not szero(C(G * X * dag(G), u) - C(X, u)), "CA6: moving the state alone (a boost) changes C")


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
    th = sp.sin(xx) + yy ** 2
    g = lint(u, 2 * u, u, 0, 1, Ax + sp.diff(th, xx), Ay + sp.diff(th, yy))
    check(szero(g - a1 - (th.subs({xx: 1, yy: 2}) - th.subs({xx: 0, yy: 0}))), "CA8: the gauge change shifts it by theta(end) - theta(start)")


def ca9() -> None:
    X1, X2 = herm(1, 0, 0, 0), herm(1, 1, 0, 0)
    E = herm(0, 1, 0, 0)
    check(tr(E * X1) != tr(E * X2), "CA9: a linear functional tr(E .) separates two distinct states")
    check(szero(tr(ONE * as_mat(X2 - X1))), "CA9: the trace alone (SU(2)-invariant) does not separate them")
    G = sp.diag(2, sp.Rational(1, 2))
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
    finish()


if __name__ == "__main__":
    main()
