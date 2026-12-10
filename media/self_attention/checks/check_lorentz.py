"""Exact SymPy checks for chapter 5 (Sylvester's law and the light cone); exits non-zero on any failure."""
import sys

import sympy as sp

bad = 0


def check(label: str, text: str, ok: bool) -> None:
    global bad
    print(("PASS" if ok else "FAIL"), label, text, flush=True)
    bad += 0 if ok else 1


I = sp.I
sx = sp.Matrix([[0, 1], [1, 0]])
sy = sp.Matrix([[0, -I], [I, 0]])
sz = sp.Matrix([[1, 0], [0, -1]])
one = sp.eye(2)
t, x, y, z, r = sp.symbols("t x y z r", real=True)
X = t * one + x * sx + y * sy + z * sz


def dag(m: sp.Matrix) -> sp.Matrix:
    return m.conjugate().T


def kappa(a: sp.Matrix, b: sp.Matrix) -> sp.Expr:
    """Killing form of gl(2,C): 4 tr(AB) - 2 tr A tr B (CalChecks: killingForm_gl2)."""
    return 4 * (a * b).trace() - 2 * a.trace() * b.trace()


def inertia(m: sp.Matrix) -> tuple[int, int]:
    """Exact (positive, negative) eigenvalue counts of a real symmetric matrix.

    Its characteristic polynomial is real-rooted, so Descartes' rule of signs counts the positive
    roots exactly; the negative roots are the positive roots of p(-l)."""
    lam = sp.symbols("lam")
    p = sp.Poly(m.charpoly(lam).as_expr(), lam)

    def changes(poly: sp.Poly) -> int:
        cs = [c for c in poly.all_coeffs() if c != 0]
        return sum(1 for u, v in zip(cs, cs[1:]) if u * v < 0)

    return changes(p), changes(sp.Poly(p.as_expr().subs(lam, -lam), lam))


check("L1", "det of t 1 + x sx + y sy + z sz is t^2 - x^2 - y^2 - z^2 (signature 1,3)",
      sp.expand(X.det() - (t**2 - x**2 - y**2 - z**2)) == 0)

a, b, c, d = sp.symbols("a b c d")
G = sp.Matrix([[a, b], [c, d]])
check("L2", "congruence scales det by |det G|^2, so G in SL(2,C) preserves it",
      sp.expand(sp.simplify((G * X * dag(G)).det() - G.det() * sp.conjugate(G.det()) * X.det())) == 0)

B = sp.cosh(r / 2) * one + sp.sinh(r / 2) * sx
Xb = B * X.subs({y: 0, z: 0}) * dag(B)
check("L3", "a boost changes the Born reading tr X = 2t to 2(t cosh r + x sinh r) and keeps det",
      sp.simplify((Xb.trace() - 2 * (t * sp.cosh(r) + x * sp.sinh(r))).rewrite(sp.exp)) == 0
      and sp.simplify((Xb.det() - (t**2 - x**2)).rewrite(sp.exp)) == 0)

check("L4", "det X = (tr X)^2/4 + kappa(iX, iX)/8 with the Killing form of gl(2,C)",
      sp.expand(X.det() - (X.trace()**2 / 4 + kappa(I * X, I * X) / 8)) == 0)

y1, y2, y3 = sp.symbols("y1 y2 y3", real=True)
rot = I * (y1 * sx + y2 * sy + y3 * sz)
bst = x * sx + y * sy + z * sz
kr = lambda u, v: 2 * sp.re(sp.expand(kappa(u, v)))  # real Killing form = 2 Re kappa
check("L5", "real Killing form: rotations -16|y|^2, boosts +16|x|^2, orthogonal: signature (3,3)",
      sp.simplify(kr(rot, rot) + 16 * (y1**2 + y2**2 + y3**2)) == 0
      and sp.simplify(kr(bst, bst) - 16 * (x**2 + y**2 + z**2)) == 0
      and sp.simplify(kr(rot, bst)) == 0)

D = sp.diag(1, -1)
C = sp.diag(2, 1)
check("L6", "congruence keeps the signs of eigenvalues, not the eigenvalues; similarity keeps eigenvalues",
      (C * D * C.T).eigenvals() == {4: 1, -1: 1}
      and (C * D * C.inv()).eigenvals() == {1: 1, -1: 1})

rng_ok = True
for seed in range(4):
    gen = sp.randMatrix(8, 8, min=-5, max=5, seed=seed)
    U, V = gen[:, :4], gen[:, 4:]
    if sp.Matrix.hstack(U, V).rank() < 8:
        continue
    rng_ok &= inertia(U * V.T + V * U.T) == (4, 4)
check("L7", "the symmetric part of W_Q W_K^T (d = 8, head 4) has signature (4,4) for every full-rank draw",
      rng_ok)
sys.exit(1 if bad else 0)
