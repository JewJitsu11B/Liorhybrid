"""SageMath cross-check of the exact identities in Sections 2, 4 and 6 (independent of SymPy)."""
import sys

from sage.all import I, QQ, SR, exp, matrix, var

PASS = FAIL = 0


def check(c, msg):
    global PASS, FAIL
    if c:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL", msg)


q0, q1, q2, q3 = var("q0 q1 q2 q3", domain="real")
Q = matrix(SR, [[q0 + q3, q1 - I * q2], [q1 + I * q2, q0 - q3]])
check(bool((Q.det() - (q0**2 - q1**2 - q2**2 - q3**2)).expand() == 0), "eq (1)")

a, b, c, d = var("a b c d")
A = matrix(SR, [[a, b], [c, d]])
X = matrix(SR, 2, 2, var("x0 x1 x2 x3"))
check(bool(((A * X * A.transpose()).det() - A.det() ** 2 * X.det()).expand() == 0),
      "Prop 2.4 (congruence scales det by det(A)^2)")

Y = matrix(SR, 2, 2, var("y0 y1 y2 y3"))
F = X * Y - Y * X
check(bool(F.trace().expand() == 0), "tr [X, Y] = 0")
check(bool((X * F - F * X).trace().expand() == 0), "tr [X, [X, Y]] = 0")

H = matrix(QQ, [[1, 1], [0, 1]])
check(H.charpoly().roots() == [(1, 2)], "Prop 6.3: spectrum {1 (x2)}")
t = var("t", domain="real")
Hs = H.change_ring(SR)
N = Hs - 1
check(N * N == 0, "Prop 6.3: H - I nilpotent")
U = exp(-I * t) * (1 - I * t * N)          # e^{-itH} = e^{-it} e^{-itN}, series ends at N
dU = U.apply_map(lambda e: e.diff(t))
check(all(bool(e.expand() == 0) for e in (dU + I * Hs * U).list()), "Prop 6.3: U' = -iHU")
check(U.subs(t=0) == 1, "Prop 6.3: U(0) = I")
check(bool((U.det() - exp(-2 * I * t)).expand() == 0), "Prop 6.3: det e^{-itH} = e^{-2it}")

r1, r2, r3, mu = var("r1 r2 r3 mu", domain="real")
rho = matrix(SR, [[1 + r3, r1 - I * r2], [r1 + I * r2, 1 - r3]]) / 2
cp = (rho - mu).det()
check(bool((cp - (mu**2 - mu + (1 - r1**2 - r2**2 - r3**2) / 4)).expand() == 0), "Lemma 6.1")

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
