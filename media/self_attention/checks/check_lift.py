"""Exact SymPy checks for chapters 3 and 6 (what the dot product drops; the forced nonlinearity).

Exits non-zero on any failure. F7 and F8 solve the equivariance equations outright: for the action
J -> G J U^dagger (G in SL(2,C), U in U(2)) on M2(C) = R^8 and X -> G X G^dagger on Herm(2) = R^4,
the real-linear equivariant maps are only zero, and the real quadratic ones are the multiples of
the closure J J^dagger.
"""
import itertools
import sys
from typing import cast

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


def dag(m: sp.Matrix) -> sp.Matrix:
    return m.conjugate().T


# --- F1 transpose versus adjoint
J0 = sp.Matrix([[1, I], [0, 0]])
re = sp.symbols("r1:5", real=True)
im = sp.symbols("i1:5", real=True)
Jg = sp.Matrix(2, 2, [re[k] + I * im[k] for k in range(4)])
check("F1", "over C, tr(J J^T) = 0 for the nonzero J = [[1, i], [0, 0]], while tr(J J^dagger) = sum |J_ij|^2",
      (J0 * J0.T).trace() == 0 and J0 != sp.zeros(2)
      and sp.expand((Jg * dag(Jg)).trace() - sum(x**2 for x in re + im)) == 0)

# --- F2 the epsilon-transpose is the adjugate
eps = sp.Matrix([[0, 1], [-1, 0]])
check("F2", "eps J^T eps^T = adj J, and J adj J = det J 1 (the Lorentz form)",
      sp.expand(eps * Jg.T * eps.T - Jg.adjugate()) == sp.zeros(2)
      and sp.expand(Jg * Jg.adjugate() - Jg.det() * one) == sp.zeros(2))

# --- F3 geometric product of two vectors
a = sp.Matrix(sp.symbols("a1:4", real=True))
b = sp.Matrix(sp.symbols("b1:4", real=True))
dot_s = lambda v: v[0] * sx + v[1] * sy + v[2] * sz  # noqa: E731
check("F3", "(a.sigma)(b.sigma) = (a.b) 1 + i (a x b).sigma: dot product plus wedge",
      sp.expand(dot_s(a) * dot_s(b) - (a.dot(b) * one + I * dot_s(a.cross(b)))) == sp.zeros(2))

# --- F4 rotating the key about the query keeps the score, not the wedge
th = sp.symbols("theta", real=True)
q = sp.Matrix([0, 0, 1])
k = sp.Matrix(sp.symbols("k1:4", real=True))
Rz = sp.Matrix([[sp.cos(th), -sp.sin(th), 0], [sp.sin(th), sp.cos(th), 0], [0, 0, 1]])
check("F4", "keys rotated about the query score the same, while the wedge q x k turns",
      sp.simplify(q.dot(Rz * k) - q.dot(k)) == 0 and sp.simplify(q.cross(Rz * k) - q.cross(k)) != sp.zeros(3, 1))

# --- F5 cosine normalization forgets the scale
lam = sp.symbols("lambda", positive=True)
cos = lambda u, v: u.dot(v) / sp.sqrt(u.dot(u) * v.dot(v))  # noqa: E731
check("F5", "cosine(lambda a, b) = cosine(a, b) for lambda > 0, while the dot product scales by lambda",
      sp.simplify(cos(lam * a, b) - cos(a, b)) == 0 and sp.expand((lam * a).dot(b) - lam * a.dot(b)) == 0)

# --- F6 interference
D = sp.symbols("Delta", real=True)
J1 = sp.Matrix(2, 2, sp.symbols("u1:5"))
J2 = sp.Matrix(2, 2, sp.symbols("w1:5"))
tot = ((J1 + sp.exp(I * D) * J2) * dag(J1 + sp.exp(I * D) * J2)).trace()
cross = (J1 * dag(J2)).trace()
w = sp.symbols("w", real=True)
check("F6", "two paths: tr = n1 + n2 + 2 Re(e^{-i Delta} tr J1 J2^dagger); a real convex mix has no Delta",
      sp.expand(tot - (J1 * dag(J1)).trace() - (J2 * dag(J2)).trace()
                - (sp.exp(-I * D) * cross + sp.exp(I * D) * sp.conjugate(cross))) == 0
      and sp.diff(w * (J1 * dag(J1)).trace() + (1 - w) * (J2 * dag(J2)).trace(), D) == 0)

# --- F7, F8 equivariant maps M2(C) -> Herm(2)
v = sp.symbols("v1:9", real=True)
Jv = sp.Matrix(2, 2, [v[2 * n] + I * v[2 * n + 1] for n in range(4)])
herm_basis = [one, sx, sy, sz]
# infinitesimal generators: left sl(2,C) (6 real) and right u(2) (4 real)
left = [sx, sy, sz, I * sx, I * sy, I * sz]
right = [I * one, I * sx, I * sy, I * sz]


def coords_of(X: sp.Matrix) -> list[sp.Expr]:
    return [sp.expand((X * h).trace() / 2) for h in herm_basis]


def substitute(m: sp.Expr, M: sp.Matrix) -> sp.Expr:
    """Evaluate a map given in the real coordinates v at the matrix M."""
    sub: list[tuple[sp.Basic, sp.Basic]] = []
    for n, e in enumerate(list(sp.expand(M))):
        sub += [(v[2 * n], sp.re(e)), (v[2 * n + 1], sp.im(e))]
    return sp.expand(m.subs(sub, simultaneous=True))


def solve_dim(maps: list[sp.Expr], unknowns: list[sp.Symbol]) -> int:
    """Dimension of the solution space of the (infinitesimal) equivariance equations."""
    Xmap = sum((maps[n] * herm_basis[n] for n in range(4)), sp.zeros(2))
    t = sp.symbols("t", real=True)
    eqs: list[sp.Expr] = []
    for g in left:
        lhs = [sp.diff(substitute(m, Jv + t * g * Jv), t).subs(t, 0) for m in maps]
        rhs = coords_of(g * Xmap + Xmap * dag(g))
        eqs += [sp.expand(p - r) for p, r in zip(lhs, rhs)]
    for u in right:
        eqs += [sp.expand(sp.diff(substitute(m, Jv - t * Jv * u), t).subs(t, 0)) for m in maps]
    lin: list[sp.Expr] = []
    for e in eqs:
        if e != 0:
            lin += sp.Poly(e, *v).coeffs()
    (s,) = list(cast(sp.FiniteSet, sp.linsolve(lin, unknowns)))
    free: set[sp.Basic] = set()
    for x in cast(tuple[sp.Expr, ...], s):
        free |= x.free_symbols
    return len(free & set(unknowns))


L = sp.symbols("L0:32", real=True)
lin_maps: list[sp.Expr] = [sp.Add(*(L[8 * n + m] * v[m] for m in range(8))) for n in range(4)]
check("F7", "the real-linear equivariant maps M2(C) -> Herm(2) are only the zero map",
      solve_dim(lin_maps, list(L)) == 0)

pairs = list(itertools.combinations_with_replacement(range(8), 2))
Qs = sp.symbols(f"Q0:{4 * len(pairs)}", real=True)
quad_maps: list[sp.Expr] = [sp.Add(*(Qs[len(pairs) * n + p] * v[i] * v[j] for p, (i, j) in enumerate(pairs)))
                             for n in range(4)]
dim = solve_dim(quad_maps, list(Qs))
closure = coords_of(cast(sp.Matrix, sp.expand(Jv * dag(Jv))))
Xc = sum((closure[n] * herm_basis[n] for n in range(4)), sp.zeros(2))
G = sp.Matrix([[2, 1 + I], [0, sp.Rational(1, 2)]])
U = sp.Matrix([[0, 1], [-1, 0]])
equiv = sp.expand((G * Jv * dag(U)) * dag(G * Jv * dag(U)) - G * Xc * dag(G)) == sp.zeros(2)
check("F8", "the real quadratic equivariant maps form one line, and the closure J J^dagger lies on it",
      dim == 1 and equiv)

# --- F9 CHSH
local = max(abs(A * B - A * Bp + Ap * B + Ap * Bp) for A, Ap, B, Bp in itertools.product([1, -1], repeat=4))
E = lambda x, y: -sp.cos(x - y)  # noqa: E731  singlet correlation for coplanar settings
S = E(0, sp.pi / 4) - E(0, 3 * sp.pi / 4) + E(sp.pi / 2, sp.pi / 4) + E(sp.pi / 2, 3 * sp.pi / 4)
check("F9", "CHSH: local +-1 values give |S| <= 2; the singlet at 0, pi/2 vs pi/4, 3pi/4 gives |S| = 2 sqrt 2",
      local == 2 and sp.simplify(sp.Abs(S) - 2 * sp.sqrt(2)) == 0)
sys.exit(1 if bad else 0)
