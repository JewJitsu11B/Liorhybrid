"""Checks P1--P12 for the closure family M_n(C): enlargements, Born weights and the component law.  Exact sympy.

Independent of the Lean file `lean/CalChecks/ClosureMn.lean`; labels name the matching theorem.

P1  J -> J (+) 0 is a *-homomorphism: c(J (+) 0) = c(J) (+) 0                     clo_fromBlocks
P2  it is not unital: 1_2 (+) 0 != 1_3                                              embed_det_nonunital
P3  it keeps tr and e2 of the closure and sends det to 0                           embed_trace_e2, embed_det_nonunital
P4  the unital J -> J (x) 1_3 multiplies tr by 3 and raises det to the 3rd power   kron_one_trace_det
P5  c(J (x) K) = c(J) (x) c(K), and (J (x) K)_{(i,k),(j,l)} = J_ij K_kl            clo_kronecker, kronecker_entries
P6  c(J (+) K) = c(J) (+) c(K); e2(X (+) Y) = e2 X + e2 Y + trX trY; det multiplies e2_fromBlocks, det_fromBlocks_diag
P7  dim su(n-1) + dim u(1) + 2(n-1) = dim su(n)
P8  Born weights: e0 = 1_3, e_a = i lambda_a gives tr X = 3|Z0|^2 + 2 sum |Za|^2;
    e0 = 1_3/sqrt(3)*sqrt(2) restores equal weights
P9  law, A in [0,1], r = e^{-H/tau} in [0,1], |w| = 1: |Z| <= 1                  law_bound
P10 |z| <= 1: A = (1-|z|^2)/(2(1-Re z)) in [0,1], r = 1, |w| = 1 with Z = z        law_unit_disk
P11 |z| > 1, Re z != 1: the same A (< 0 or > 1) and r = 1 reach z                    law_surj
P12 Re z = 1, z != 1: r = 1 cannot reach z; r = 1/2, A = -t, (3/4)t^2 + t = y^2 does law_surj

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


def rq():
    return sp.Rational(random.randint(-9, 9), random.randint(1, 5))


def rm(n):
    return sp.Matrix(n, n, lambda i, j: rq() + I * rq())


def c(J):
    return J * J.H


def e2(X):
    return sp.expand((X.trace() ** 2 - (X * X).trace()) / 2)


def mz(M):
    return all(sp.expand(v) == 0 for v in M)


J, K = rm(2), rm(3)
X, Y = c(J), c(K)
E = sp.diag(J, sp.zeros(1))
check("P1", mz(c(E) - sp.diag(X, sp.zeros(1))), "c(J (+) 0) = c(J) (+) 0")
check("P2", sp.diag(sp.eye(2), sp.zeros(1)) != sp.eye(3), "1_2 (+) 0 = diag(1,1,0) != 1_3")
check("P3", sp.expand(c(E).trace() - X.trace()) == 0 and sp.expand(e2(c(E)) - e2(X)) == 0
      and sp.expand(c(E).det()) == 0, "tr, e2 kept; det -> 0")
T = sp.kronecker_product(J, sp.eye(3))
check("P4", sp.expand(c(T).trace() - 3 * X.trace()) == 0 and sp.expand(c(T).det() - X.det() ** 3) == 0,
      "J (x) 1_3: tr x 3, det -> det^3")
JK = sp.kronecker_product(J, K)
check("P5", mz(c(JK) - sp.kronecker_product(X, Y))
      and all(JK[i * 3 + k, j * 3 + l] == J[i, j] * K[k, l] for i in range(2) for j in range(2)
              for k in range(3) for l in range(3)), "c(J (x) K) = c(J) (x) c(K); entries factor")
D = sp.diag(X, Y)
check("P6", mz(c(sp.diag(J, K)) - D) and sp.expand(e2(D) - e2(X) - e2(Y) - X.trace() * Y.trace()) == 0
      and sp.expand(D.det() - X.det() * Y.det()) == 0, "direct sum: closure, e2 cross term, det product")
n = sp.symbols("n")
check("P7", sp.expand(((n - 1) ** 2 - 1) + 1 + 2 * (n - 1) - (n ** 2 - 1)) == 0, "(n^2-2n) + 1 + 2(n-1) = n^2-1")

lam = [sp.Matrix(m) for m in (
    [[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, -I, 0], [I, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
    [[0, 0, 1], [0, 0, 0], [1, 0, 0]], [[0, 0, -I], [0, 0, 0], [I, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 0, 0], [0, 0, -I], [0, I, 0]])] + [sp.diag(1, 1, -2) / sp.sqrt(3)]
z = sp.symbols("z0:9")
w = sp.symbols("w0:9")   # w_a stands for conj(z_a)


def born(e):
    Jz = sum((z[a] * e[a] for a in range(9)), sp.zeros(3))
    Jw = sum((w[a] * e[a].H for a in range(9)), sp.zeros(3))
    return sp.Poly(sp.expand((Jz * Jw).trace()), *z, *w)


p1 = born([sp.eye(3)] + [I * m for m in lam])
p2 = born([sp.sqrt(sp.Rational(2, 3)) * sp.eye(3)] + [I * m for m in lam])
target1 = sp.Poly(3 * z[0] * w[0] + 2 * sum(z[a] * w[a] for a in range(1, 9)), *z, *w)
target2 = sp.Poly(2 * sum(z[a] * w[a] for a in range(9)), *z, *w)
check("P8", p1 == target1 and p2 == target2,
      "e0 = 1: tr X = 3|Z0|^2 + 2 sum|Za|^2;  e0 = sqrt(2/3) 1: tr X = 2 sum |Za|^2")

# component law Z = A r + (1 - A) w, r = e^{-H/tau}, |w| = 1
ok = True
for _ in range(500):
    A = sp.Rational(random.randint(0, 100), 100)
    r = sp.Rational(random.randint(0, 100), 100)
    a, b = sp.Rational(random.randint(-50, 50)), sp.Rational(random.randint(-50, 50))
    if a == b == 0:
        continue
    wq = (a + I * b) ** 2 / (a ** 2 + b ** 2)       # exact unit complex number
    Z = A * r + (1 - A) * wq
    ok &= sp.Abs(Z) ** 2 <= 1
check("P9", ok, "A, r in [0,1], |w| = 1  =>  |Z|^2 <= 1 (500 exact samples)")


def solve_r1(zz):
    A = (1 - sp.Abs(zz) ** 2) / (2 * (1 - sp.re(zz)))
    wq = (zz - A) / (1 - A)
    return A, sp.simplify(wq)


ok10 = ok11 = True
for _ in range(400):
    zz = rq() / 3 + I * rq() / 3
    if zz == 1 or sp.re(zz) == 1:
        continue
    A, wq = solve_r1(zz)
    good = sp.simplify(sp.Abs(wq) ** 2 - 1) == 0 and sp.simplify(A + (1 - A) * wq - zz) == 0
    if sp.Abs(zz) <= 1:
        ok10 &= good and 0 <= A <= 1
    else:
        ok11 &= good and ((A < 0) if sp.re(zz) < 1 else (A > 1))
check("P10", ok10, "|z| <= 1: A = (1-|z|^2)/(2(1-Re z)) in [0,1], r = 1, |w| = 1, Z = z")
check("P11", ok11, "|z| > 1, Re z != 1: same A, outside [0,1] (A < 0 if Re z < 1, A > 1 if Re z > 1), r = 1 reaches z")

ok12 = True
for _ in range(40):
    y = rq()
    if y == 0:
        continue
    zz = 1 + I * y
    # r = 1 impossible: |z - A|^2 - (1 - A)^2 = y^2 > 0 for every real A
    Asym = sp.symbols("A", real=True)
    ok12 &= sp.expand(sp.Abs(zz - Asym) ** 2 - (1 - Asym) ** 2) == y ** 2
    t = (sp.sqrt(1 + 3 * y ** 2) - 1) * sp.Rational(2, 3)
    A, r = -t, sp.Rational(1, 2)
    wq = (zz - A * r) / (1 - A)
    ok12 &= sp.simplify(sp.Abs(wq) ** 2 - 1) == 0 and sp.simplify(A * r + (1 - A) * wq - zz) == 0
check("P12", ok12, "Re z = 1: r = 1 misses z by y^2; r = 1/2, A = -t reaches it")

print("\nPASS %d / FAIL %d" % (sum(RES), len(RES) - sum(RES)))
sys.exit(0 if all(RES) else 1)
