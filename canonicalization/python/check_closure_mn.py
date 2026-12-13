"""The closure c(J) = J J^dagger for a carrier (current) J in M_n(C), n = 2, 3, 4.  Labels M1--M10, exact sympy.

Which of the M_2(C) results carry over to M_n(C), and which only hold at n = 2.

M1  naturality:         c(gJ) = g c(J) g^dagger for g in GL(n,C); c(JU) = c(J) for U in U(n)
M2  determinant:        det c(J) = |det J|^2
M3  Hermitian split:    J = H + iK  =>  c(J) = H^2 + K^2 - i[H,K]
M4  Killing form:       the Killing form of gl(n,C), built from ad matrices, equals 2n tr(AB) - 2 trA trB
M5  readout relation:   e2(X) = (n-1)/(2n) (tr X)^2 + 1/(4n) kappa(iX0, iX0) for every complex X  (X0 = traceless part)
                        e2 = det only at n = 2: a counterexample for n = 3, 4
M6  signature:          e2 is a Lorentzian form on Herm(n), signature (1, n^2 - 1)
M7  cones:              c(J) lies in the closed future cone of e2; rank one is null, rank >= 2 timelike;
                        n = 3: a null and a timelike future vector that are not semidefinite, so the image is a proper subcone
M8  partial trace:      |J>> = sum J_ij |i>|j>  =>  Tr_2 |J>><<J| = J J^dagger
M9  two concurrences:   I^2 = 2(1 - tr w^2) = 4 e2(w),  G = n (det w)^(1/n), w = c(J)/tr c(J);
                        equal at n = 2, different at n = 3; G^n and I fixed by local unitaries
M10 congruence:         SL(n,C) congruence fixes det for every n; it fixes e2 only at n = 2, where e2 = det
                        (so at n >= 3 a congruence moves the Killing readout independently of det)

Exit code 0 iff every check passes."""
import random
import sys

import sympy as sp

random.seed(20261213)
I = sp.I
RES = []


def check(label, ok, text):
    RES.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label + " :: " + text)


def mzero(M):
    return all(sp.expand(v) == 0 for v in M)


def rq():
    return sp.Rational(random.randint(-9, 9), random.randint(1, 5))


def rc():
    return rq() + I * rq()


def rmat(n):
    return sp.Matrix(n, n, lambda i, j: rc())


def rherm(n):
    A = rmat(n)
    return (A + A.H) / 2


def dag(A):
    return A.H


def cayley(H):
    n = H.shape[0]
    return sp.simplify((sp.eye(n) - I * H) * (sp.eye(n) + I * H).inv())


def e2(X):
    return sp.expand((X.trace() ** 2 - (X * X).trace()) / 2)


def kron(A, B):
    return sp.kronecker_product(A, B)


def ad(A):
    # row-major vec: vec(AX - XA) = (A (x) 1 - 1 (x) A^T) vec X
    n = A.shape[0]
    return kron(A, sp.eye(n)) - kron(sp.eye(n), A.T)


def kappa(A, B):
    return sp.expand((ad(A) * ad(B)).trace())


def traceless(X):
    n = X.shape[0]
    return X - X.trace() / n * sp.eye(n)


def herm_basis(n):
    B = []
    for i in range(n):
        E = sp.zeros(n); E[i, i] = 1; B.append(E)
    for i in range(n):
        for j in range(i + 1, n):
            E = sp.zeros(n); E[i, j] = 1; E[j, i] = 1; B.append(E)
            F = sp.zeros(n); F[i, j] = -I; F[j, i] = I; B.append(F)
    return B


for n in (2, 3, 4):
    print("\n--- n = %d ---" % n)
    J, g, H = rmat(n), rmat(n), rherm(n)
    U = cayley(H)
    C = J * dag(J)

    # M1
    check("M1a n=%d" % n, mzero(U * dag(U) - sp.eye(n)), "Cayley transform U = (1-iH)(1+iH)^-1 is unitary")
    check("M1b n=%d" % n, mzero((g * J) * dag(g * J) - g * C * dag(g)), "c(gJ) = g c(J) g^dagger")
    check("M1c n=%d" % n, mzero((J * U) * dag(J * U) - C), "c(JU) = c(J)")

    # M2
    d = J.det()
    check("M2 n=%d" % n, sp.expand(C.det() - d * sp.conjugate(d)) == 0, "det c(J) = |det J|^2")

    # M3
    Hp, Kp = (J + dag(J)) / 2, (J - dag(J)) / (2 * I)
    check("M3 n=%d" % n, mzero(C - (Hp * Hp + Kp * Kp - I * (Hp * Kp - Kp * Hp))), "c(H+iK) = H^2 + K^2 - i[H,K]")

    # M4
    A, B = rmat(n), rmat(n)
    check("M4 n=%d" % n, kappa(A, B) == sp.expand(2 * n * (A * B).trace() - 2 * A.trace() * B.trace()),
          "kappa(A,B) = tr(ad_A ad_B) = 2n tr(AB) - 2 trA trB")

    # M5
    ok = True
    for X in (C, rherm(n), rmat(n)):
        rhs = sp.Rational(n - 1, 2 * n) * X.trace() ** 2 + kappa(I * traceless(X), I * traceless(X)) / (4 * n)
        ok &= sp.expand(e2(X) - rhs) == 0
    check("M5a n=%d" % n, ok, "e2(X) = (n-1)/(2n)(trX)^2 + kappa(iX0,iX0)/(4n) for X = JJ^dag, Hermitian, complex")
    if n == 2:
        X = rmat(2)
        check("M5b n=2", sp.expand(e2(X) - X.det()) == 0, "e2 = det: the three-readout relation of the M2(C) paper")
    else:
        X = sp.diag(*([2] * n))
        check("M5b n=%d" % n, e2(X) != X.det(), "e2 != det: X = 2*1 gives e2 = %s, det = %s" % (e2(X), X.det()))

    # M6
    Bs = herm_basis(n)
    Gm = sp.Matrix(len(Bs), len(Bs), lambda a, b: sp.expand((Bs[a].trace() * Bs[b].trace() - (Bs[a] * Bs[b]).trace()) / 2))
    ev = Gm.eigenvals()
    pos = sum(m for v, m in ev.items() if v > 0)
    neg = sum(m for v, m in ev.items() if v < 0)
    check("M6 n=%d" % n, (pos, neg) == (1, n * n - 1), "e2 on Herm(%d) has signature (%d, %d), eigenvalues %s" % (n, pos, neg, dict(ev)))

    # M7
    v = sp.Matrix([rc() for _ in range(n)])
    R1 = v * dag(v)
    J2 = sp.Matrix.hstack(sp.Matrix([rc() for _ in range(n)]), sp.Matrix([rc() for _ in range(n)]), *([sp.zeros(n, 1)] * (n - 2)))
    R2 = J2 * dag(J2)
    check("M7a n=%d" % n, e2(R1) == 0 and R1.trace() > 0, "rank one closure vv^dag is null and future: e2 = 0, tr > 0")
    check("M7b n=%d" % n, e2(R2) > 0 and e2(C) > 0 and C.trace() > 0, "rank-2 and generic closures are timelike: e2 > 0")
    if n >= 3:
        N = sp.diag(2, 2, -1, *([0] * (n - 3)))
        T = sp.diag(1, 1, -sp.Rational(1, 10), *([0] * (n - 3)))
        check("M7c n=%d" % n, e2(N) == 0 and N.trace() > 0 and min(N.eigenvals()) < 0,
              "diag(2,2,-1,0..): null, future, not semidefinite")
        check("M7d n=%d" % n, e2(T) > 0 and T.trace() > 0 and min(T.eigenvals()) < 0,
              "diag(1,1,-1/10,0..): timelike, future, not semidefinite")

    # M8
    psi = sp.Matrix([J[i, j] for i in range(n) for j in range(n)])
    rho = psi * dag(psi)
    red = sp.Matrix(n, n, lambda i, k: sum(rho[i * n + j, k * n + j] for j in range(n)))
    check("M8 n=%d" % n, mzero(red - C), "Tr_2 |J>><<J| = J J^dagger")

    # M9
    t = C.trace()
    w = C / t
    I2 = sp.expand(2 * (1 - (w * w).trace()))
    check("M9a n=%d" % n, sp.expand(I2 - 4 * e2(w)) == 0, "I^2 = 2(1 - tr w^2) = 4 e2(w)")
    Gn = sp.expand(n ** n * w.det())  # G^n
    V = cayley(rherm(n))
    Jp = U * J * V.T
    wp = Jp * dag(Jp) / (Jp * dag(Jp)).trace()
    check("M9b n=%d" % n, sp.expand(n ** n * wp.det() - Gn) == 0 and sp.expand(e2(wp) - e2(w)) == 0,
          "G^n and I unchanged by J -> U J V^T")
    if n == 2:
        check("M9c n=2", sp.expand(I2 ** 1 - 4 * w.det()) == 0, "I^2 = G^2 = 4 det w: one concurrence")
    else:
        Jd = sp.diag(1, 1, *([0] * (n - 2)))
        wd = Jd * dag(Jd) / (Jd * dag(Jd)).trace()
        check("M9c n=%d" % n, wd.det() == 0 and e2(wd) > 0,
              "J = diag(1,1,0..): G = 0 (det w = 0) but I^2 = %s: the concurrences separate" % (4 * e2(wd)))

    # M10
    g1 = sp.eye(n); g1[0, 0] = 2; g1[1, 1] = sp.Rational(1, 2)   # boost in SL(n)
    Cg = g1 * C * dag(g1)
    check("M10a n=%d" % n, sp.expand(Cg.det() - C.det()) == 0, "SL(n) congruence fixes det")
    if n == 2:
        check("M10b n=2", sp.expand(e2(Cg) - e2(C)) == 0, "and e2 (= det): the Killing readout trades only with trace")
    else:
        check("M10b n=%d" % n, sp.expand(e2(Cg) - e2(C)) != 0, "but not e2: det and the Killing readout decouple")

print("\nPASS %d / FAIL %d" % (sum(RES), len(RES) - sum(RES)))
sys.exit(0 if all(RES) else 1)
