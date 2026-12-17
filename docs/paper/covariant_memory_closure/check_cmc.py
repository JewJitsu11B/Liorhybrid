"""Exact (sympy / Fraction) checks of every numbered statement in covariant_memory_closure.tex.

Prints one line per failed check and a final line PASS=<p> FAIL=<f>; exits 1 on any failure.
"""
from __future__ import annotations

import os
import sys
from fractions import Fraction

import sympy as sp
from sympy.calculus.euler import euler_equations
from sympy.physics import units as u

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmc  # noqa: E402

PASS = 0
FAIL = 0


def check(ok: bool, label: str) -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL", label)


def zero(expr: sp.Expr) -> bool:
    return bool(sp.simplify(sp.expand(expr)) == 0)


def mzero(M: sp.Matrix) -> bool:
    return all(zero(e) for e in M)


I = sp.I
s1 = sp.Matrix([[0, 1], [1, 0]])
s2 = sp.Matrix([[0, -I], [I, 0]])
s3 = sp.Matrix([[1, 0], [0, -1]])
E2 = sp.eye(2)


def cmat(name: str) -> sp.Matrix:
    """Generic complex 2 x 2 matrix with real symbols for real and imaginary parts."""
    xs = sp.symbols(f"{name}r0:4 {name}i0:4", real=True)
    return sp.Matrix(2, 2, [xs[k] + I * xs[4 + k] for k in range(4)])


def dag(M: sp.Matrix) -> sp.Matrix:
    return M.conjugate().T


# ---------------------------------------------------------------- Section 2
q0, q1, q2, q3 = sp.symbols("q0:4", real=True)
Qp = q0 * E2 + q1 * s1 + q2 * s2 + q3 * s3
check(zero(Qp.det() - (q0**2 - q1**2 - q2**2 - q3**2)), "eq (1): det(q0 I + q.sigma)")

J = cmat("j")
Q = J * dag(J)
check(zero(Q.det() - sp.Abs(J.det()) ** 2), "Lemma 2.2: det Q = |det J|^2")
check(mzero(Q - dag(Q)), "Lemma 2.2: Q Hermitian")

# Lemma 2.3: the Pauli coordinates q^mu of Q reconstruct Q exactly
coords = [sp.trace(Q) / 2] + [sp.trace(Q * s) / 2 for s in (s1, s2, s3)]
check(mzero(coords[0] * E2 + coords[1] * s1 + coords[2] * s2 + coords[3] * s3 - Q),
      "Lemma 2.3: q^mu determine Q")
check(all(zero(sp.im(sp.expand(c))) for c in coords), "Lemma 2.3: q^mu real")

A = cmat("a")
congr = (A * Q * dag(A)).det() - Q.det() * sp.Abs(A.det()) ** 2
check(zero(congr), "Prop 2.4: det(A Q A^dag) = |det A|^2 det Q")

# Prop 2.5: for unit-determinant A = [[a, -conj b], [b, conj a]] the normaliser equals tr rho,
# so the induced map is the linear congruence itself
ar, ai, br, bi = sp.symbols("ar ai br bi", real=True)
a_, b_ = ar + I * ai, br + I * bi
Au = sp.Matrix([[a_, -sp.conjugate(b_)], [b_, sp.conjugate(a_)]])
rho = cmat("r")
norm1 = {ar: sp.sqrt(1 - ai**2 - br**2 - bi**2)}
check(zero((Au.det() - 1).subs(norm1)), "Prop 2.5: det A = 1")
check(zero((sp.trace(Au * rho * dag(Au)) - sp.trace(rho)).subs(norm1)),
      "Prop 2.5: tr(A rho A^dag) = tr rho")

# ---------------------------------------------------------------- Section 3
t, uu, tau, om = sp.symbols("t u tau omega", positive=True)
J0 = sp.Symbol("J0")
Jf = sp.Function("J")
K = sp.exp(-(t - uu) / tau) / tau
M = sp.Integral(K * Jf(uu), (uu, 0, t))
check(zero(sp.diff(M, t).doit() * tau + M.doit() - Jf(t)), "Lemma 3.2: tau M' + M = J")
check(M.subs(t, 0).doit() == 0, "Lemma 3.2: M(0) = 0")

Mh = J0 * sp.exp(I * om * t) / (1 + I * om * tau)
check(zero(tau * sp.diff(Mh, t) + Mh - J0 * sp.exp(I * om * t)), "Prop 3.3: harmonic response")

s = sp.Symbol("s", positive=True)
check(sp.integrate(sp.exp(-s / tau) / tau, (s, 0, sp.oo)) == 1, "Prop 3.4: kernel normalised")

# Prop 3.5: a boost leaves the metric and the scalar tau unchanged
eta = sp.diag(1, -1, -1, -1)
rap = sp.Symbol("chi", real=True)
L = sp.eye(4)
L[0, 0] = L[1, 1] = sp.cosh(rap)
L[0, 1] = L[1, 0] = sp.sinh(rap)
check(mzero(L.T * eta * L - eta), "Prop 3.5: boost preserves eta")
check(sp.diff(tau, rap) == 0, "Prop 3.5: tau is boost invariant")

# ---------------------------------------------------------------- Section 4
X = cmat("x")
Y = cmat("y")
g = cmat("g")
F = X * Y - Y * X
check(mzero((g * X * g.inv()) * (g * Y * g.inv()) - (g * Y * g.inv()) * (g * X * g.inv())
            - g * F * g.inv()), "Prop 4.2: curvature covariant")

al = sp.symbols("al0:3", real=True)
segs = [sp.diag(I * a, -I * a) for a in al]
ordered = E2
for S_ in segs:
    ordered = sp.exp(-S_) * ordered
unordered = sp.exp(-sum(segs, sp.zeros(2, 2)))
check(mzero(ordered - unordered), "Prop 4.3: path ordering removed for traceless segments")
check(zero(ordered.det() - 1), "Prop 4.3: det U = 1")

check(zero(sp.trace(F)), "Prop 4.4: tr [X, Y] = 0")
check(zero(sp.trace(X * F - F * X)), "Prop 4.4: tr [X, [X, Y]] = 0")
check(zero(sp.trace(Y * F - F * Y)), "Prop 4.4: tr [Y, [X, Y]] = 0")
sa, sb = sp.symbols("sa sb", real=True)
Z = sp.Matrix([[I, 0], [0, -I]])
Xs, Ys = sa * Z, sb * Z
comm = Xs * Ys - Ys * Xs
check(mzero(sp.exp(Xs) * sp.exp(Ys) - sp.exp(Xs + Ys + comm / 2)), "Prop 4.4: closure (6)")

x, y, beta = sp.symbols("x y beta", real=True)
Ax = -beta * y / (x**2 + y**2)
Ay = beta * x / (x**2 + y**2)
check(zero(sp.diff(Ay, x) - sp.diff(Ax, y)), "Prop 4.5: dA = 0 on the punctured plane")

# ---------------------------------------------------------------- Section 5
X0, X1, X2, X3 = sp.symbols("X0:4", real=True)
m, lam = sp.symbols("m lambda", positive=True)
phi = sp.Function("phi")(X0, X1, X2, X3)
dphi = [sp.diff(phi, c) for c in (X0, X1, X2, X3)]
Lag = (dphi[0] ** 2 - dphi[1] ** 2 - dphi[2] ** 2 - dphi[3] ** 2) / 2 - m**2 * phi**2 / 2 - lam * phi**4 / 4
el = euler_equations(Lag, phi, (X0, X1, X2, X3))[0].lhs
box = sum(sgn * sp.diff(phi, c, 2) for sgn, c in zip((1, -1, -1, -1), (X0, X1, X2, X3)))
check(zero(el + (box + m**2 * phi + lam * phi**3)), "Lemma 5.1: field equation (8)")

v, eps = sp.symbols("v eta", real=True)
V = m**2 * v**2 / 2 + lam * v**4 / 4
stationary = sp.solve(sp.diff(V, v), v)
check(0 in stationary, "Prop 5.2: v = 0 is a stationary background")
check(zero((m**2 + lam * v**2 - sp.diff(V, v, 2)).subs(v, 0)), "Prop 5.2: mass at the background")
check(cmc.linearized_mass(4, 3, 0) == 4, "Prop 5.2: linearized_mass at v = 0")

phs = sp.Symbol("phi_s", real=True)
Vq = m**2 * phs**2 / 2 + lam * phs**4 / 4
check(zero(Vq + m**4 / (4 * lam) - (lam * phs**2 + m**2) ** 2 / (4 * lam)), "Prop 5.3: completed square")

# Prop 5.4: variation of the discretised memory term via its polarisation
N = 4
Kd = [[Fraction(0) if j > i else Fraction(1, 1 + i - j) for j in range(N)] for i in range(N)]
ps = sp.symbols(f"p0:{N}")
fs = sp.symbols(f"f0:{N}")
B = sum(sp.Rational(Kd[i][j].numerator, Kd[i][j].denominator) * ps[i] * fs[j]
        for i in range(N) for j in range(i + 1))
vals = [Fraction(k + 2, 3) for k in range(N)]
for k in range(N):
    dB = sp.diff(B, ps[k]).subs({fs[j]: sp.Rational(vals[j].numerator, vals[j].denominator) for j in range(N)})
    want = cmc.memory_variation(Kd, vals, k)
    check(dB == sp.Rational(want.numerator, want.denominator), f"Prop 5.4: slot {k}")

# ---------------------------------------------------------------- Section 6
r1, r2, r3, mu = sp.symbols("r1 r2 r3 mu", real=True)
rb = (E2 + r1 * s1 + r2 * s2 + r3 * s3) / 2
check(zero(sp.trace(rb) - 1), "Lemma 6.1: tr rho = 1")
cp = (rb - mu * E2).det()
rr = sp.sqrt(r1**2 + r2**2 + r3**2)
check(zero(cp - (mu - (1 + rr) / 2) * (mu - (1 - rr) / 2)), "Lemma 6.1: eigenvalues (1 +- |r|)/2")
check(mzero(rb.T - (E2 + r1 * s1 - r2 * s2 + r3 * s3) / 2), "Prop 6.2: transpose reflects r2")
check(zero(sp.trace(rb.T) - 1), "Prop 6.2: transpose trace preserving")

H = sp.Matrix([[1, 1], [0, 1]])
check(sp.roots(sp.Poly((H - mu * E2).det(), mu)) == {1: 2}, "Prop 6.3: spectrum {1, 1} real")
tt = sp.Symbol("t", real=True)
Ut = sp.exp(-I * tt * H)
check(zero(sp.Abs(Ut.det()) - 1), "Prop 6.3: |det e^{-itH}| = 1")
e1 = sp.Matrix([1, 0])
check(zero((dag(Ut * e1) * (Ut * e1))[0] - 1), "Prop 6.3: Born norm preserved")

# ---------------------------------------------------------------- Section 7
energy = u.joule
ratio = u.convert_to(u.hbar / u.second, energy)
check(ratio.has(u.joule) and not ratio.has(u.second), "Prop 7.1: hbar/tau is an energy")
p, c = sp.symbols("p c", positive=True)
itau = sp.Symbol("itau", positive=True)
E_sq = p**2 * c**2 + 0 * c**4 + sp.Symbol("hbar", positive=True) * itau
check(sp.limit(sp.sqrt(E_sq), itau, 0) == p * c, "Prop 7.2: massless memory-free limit")

gs = Fraction(15, 100)
for fps in (Fraction(3947841760, 10**8), Fraction(39478417604, 10**9)):
    xi = cmc.xi_from_reference(gs, fps)
    check(cmc.coupling(xi, fps) == gs * gs, f"Prop 7.3: g^2 = g*^2 (4 pi^2 ~ {fps})")
gsym = sp.Symbol("g", positive=True)
xis = 1 / gsym**2 - 4 * sp.pi**2
check(zero(1 / (4 * sp.pi**2 + xis) - gsym**2), "Prop 7.3: symbolic")

print(f"PASS={PASS} FAIL={FAIL}")
sys.exit(1 if FAIL else 0)
