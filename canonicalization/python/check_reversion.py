"""Independent check of CalChecks/Reversion.lean. Prints PASS/FAIL counts.

Part 1 checks the identities exactly with sympy.
Part 2 repeats them in floating point with numpy. Array shapes and dtypes are enforced at
runtime by jaxtyping with beartype.

Static checks: `mypy --strict` and `pyright` (strict mode, set by the comment below).
Run with: python3 -I check_reversion.py
"""
# pyright: strict, reportMissingTypeStubs=false, reportUnknownMemberType=false
# (sympy ships no stubs and leaves many members unannotated; every other strict rule stays on)
from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import sympy as sp
from beartype import beartype
from jaxtyping import Complex128, Float64, jaxtyped  # pyright: ignore[reportUnknownVariableType]
from sympy.matrices.dense import MutableDenseMatrix as Mat

Rev = Callable[[Mat], Mat]

I_ = cast(sp.Expr, sp.I)


def mat(rows: list[list[sp.Expr | int]]) -> Mat:
    return Mat(rows)


def same(x: object, y: object) -> bool:
    """Structural equality as a plain bool (sympy's __eq__ is unannotated)."""
    res: object = x == y
    return res is True


def mul(*ms: Mat) -> Mat:
    """Typed matrix product (sympy's operator overloads are untyped)."""
    out = cast(Mat, sp.eye(2))
    for m in ms:
        out = cast(Mat, out * m)
    return out


def sc(s: sp.Expr | int, m: Mat) -> Mat:
    """Typed scalar multiple."""
    return cast(Mat, m * s)


def add(*ms: Mat) -> Mat:
    out = cast(Mat, sp.zeros(2))
    for m in ms:
        out = cast(Mat, out + m)
    return out


def sub(m1: Mat, m2: Mat) -> Mat:
    return cast(Mat, m1 - m2)


ID: Mat = cast(Mat, sp.eye(2))
ZERO: Mat = cast(Mat, sp.zeros(2))
SX: Mat = mat([[0, 1], [1, 0]])
SY: Mat = mat([[0, -I_], [I_, 0]])
SZ: Mat = mat([[1, 0], [0, -1]])


@dataclass
class Tally:
    passed: int = 0
    failed: int = 0

    @beartype
    def check(self, name: str, cond: bool) -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
        print(("PASS " if cond else "FAIL ") + name)


T = Tally()


@beartype
def dag(m: Mat) -> Mat:
    return cast(Mat, m.conjugate().T)


@beartype
def is_zero(m: Mat) -> bool:
    e = cast(Mat, m.applyfunc(lambda u: sp.expand(sp.expand_complex(u))))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType, reportUnknownMemberType]
    return same(e, ZERO)


@beartype
def is_zero_hyp(m: Mat) -> bool:
    e = cast(Mat, m.applyfunc(lambda u: sp.simplify(sp.sympify(u).rewrite(sp.exp))))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType, reportUnknownMemberType]
    return same(e, ZERO)


@beartype
def rev12(m: Mat) -> Mat:
    """Reversion of Cl(1,2) on (σ1, iσ2, iσ3): X ↦ σ1 X† σ1."""
    return mul(SX, dag(m), SX)


@dataclass(frozen=True)
class Presentation:
    name: str
    gens: tuple[Mat, Mat, Mat]
    squares: tuple[int, int, int]
    rev: Rev

    @beartype
    def quad(self, v: Sequence[sp.Rational]) -> sp.Expr:
        return sp.Add(*[self.squares[i] * v[i] ** 2 for i in range(3)])

    @beartype
    def vec(self, v: Sequence[sp.Rational]) -> Mat:
        return add(*[sc(v[i], self.gens[i]) for i in range(3)])


CL30 = Presentation("Cl30", (SX, SY, SZ), (1, 1, 1), dag)
CL12 = Presentation("Cl12", (SX, sc(I_, SY), sc(I_, SZ)), (1, -1, -1), rev12)

rng = random.Random(1)


@beartype
def rat() -> sp.Rational:
    return cast(sp.Rational, sp.Rational(rng.randint(-9, 9), rng.randint(1, 5)))


@beartype
def rand_mat() -> Mat:
    return mat([[rat() + I_ * rat() for _ in range(2)] for _ in range(2)])


# ---------------------------------------------------------------- Part 1: exact (sympy)
for p in (CL30, CL12):
    g = p.gens
    T.check(f"{p.name}: generator relations",
            all(is_zero(sub(add(mul(g[i], g[j]), mul(g[j], g[i])),
                            sc(2 * (p.squares[i] if i == j else 0), ID)))
                for i in range(3) for j in range(3)))
    A, B = rand_mat(), rand_mat()
    T.check(f"{p.name}: rev anti-multiplicative", is_zero(sub(p.rev(mul(A, B)), mul(p.rev(B), p.rev(A)))))
    T.check(f"{p.name}: rev fixes vectors", all(is_zero(sub(p.rev(x), x)) for x in g))
    for k in range(1, 5):  # blade_mul_reverse with non-orthogonal vectors
        vs = [[rat() for _ in range(3)] for _ in range(k)]
        blade = mul(*[p.vec(v) for v in vs])
        norm = sp.Mul(*[p.quad(v) for v in vs])
        T.check(f"{p.name}: blade_mul_reverse k={k}", is_zero(sub(mul(blade, p.rev(blade)), sc(norm, ID))))

X = rand_mat()
tr_xx = cast(sp.Expr, mul(X, dag(X)).trace())
abs_sq = sp.Add(*[sp.Abs(X[i, j]) ** 2 for i in range(2) for j in range(2)])
T.check("Cl30: Re tr(X X^dag) = sum |X_ij|^2", same(sp.simplify(tr_xx - abs_sq), 0))
E2 = sc(I_, SY)
T.check("Cl12: e2 rev e2 = -1", is_zero(add(mul(E2, rev12(E2)), ID)))
a, b, c, d = (sp.Symbol(n, real=True) for n in "abcd")
H = mat([[a, c + I_ * d], [c - I_ * d, b]])
tr_hh = cast(sp.Expr, mul(H, dag(H)).trace())
T.check("Hermitian H: tr(H H^dag) = a^2+b^2+2c^2+2d^2",
        same(cast(sp.Expr, sp.expand(tr_hh - (a**2 + b**2 + 2 * c**2 + 2 * d**2))), 0))
t = sp.Symbol("t", real=True)
B31 = mul(sc(I_, SZ), SX)
T.check("Cl12: (e3 e1)^2 = 1", is_zero(sub(mul(B31, B31), ID)))
BT = add(sc(sp.cosh(t), ID), sc(sp.sinh(t), B31))
T.check("Cl12: B_t rev B_t = 1", is_zero_hyp(sub(mul(BT, rev12(BT)), ID)))
T.check("Cl12: (B_t)_00 = cosh t", same(sp.simplify(cast(sp.Expr, BT[0, 0]) - sp.cosh(t)), 0))
J = rand_mat()
JB = mul(J, BT)
T.check("Cl12: closure J rev J invariant under J -> J B_t",
        is_zero_hyp(sub(mul(JB, rev12(JB)), mul(J, rev12(J)))))

# ---------------------------------------------------------------- Part 2: numerical (jaxtyping)
C2 = Complex128[np.ndarray, "2 2"]
NSX: C2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
NSY: C2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
NSZ: C2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
nrng = np.random.default_rng(7)


@jaxtyped(typechecker=beartype)
def ndag(m: Complex128[np.ndarray, "n n"]) -> Complex128[np.ndarray, "n n"]:
    out: Complex128[np.ndarray, "n n"] = m.conj().T
    return out


@jaxtyped(typechecker=beartype)
def nrev12(m: Complex128[np.ndarray, "2 2"]) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = NSX @ ndag(m) @ NSX
    return out


@jaxtyped(typechecker=beartype)
def nvec(gens: Complex128[np.ndarray, "3 2 2"], v: Float64[np.ndarray, "3"]
         ) -> Complex128[np.ndarray, "2 2"]:
    out: Complex128[np.ndarray, "2 2"] = np.tensordot(v.astype(np.complex128), gens, axes=1)
    return out


@jaxtyped(typechecker=beartype)
def blade_residual(gens: Complex128[np.ndarray, "3 2 2"], squares: Float64[np.ndarray, "3"],
                   vs: Float64[np.ndarray, "k 3"], rev: Callable[[C2], C2]) -> float:
    blade: C2 = np.eye(2, dtype=np.complex128)
    for v in vs:
        blade = blade @ nvec(gens, v)
    norm = float(np.prod((vs**2) @ squares))
    return float(np.abs(blade @ rev(blade) - norm * np.eye(2)).max())


G30: Complex128[np.ndarray, "3 2 2"] = np.stack([NSX, NSY, NSZ])
G12: Complex128[np.ndarray, "3 2 2"] = np.stack([NSX, 1j * NSY, 1j * NSZ])
for name, gens, sq, rv in (("Cl30", G30, np.array([1.0, 1.0, 1.0]), ndag),
                           ("Cl12", G12, np.array([1.0, -1.0, -1.0]), nrev12)):
    worst = max(blade_residual(gens, sq, nrng.normal(size=(k, 3)), rv)
                for k in range(1, 6) for _ in range(200))
    T.check(f"{name} (numeric): blade_mul_reverse, 1000 samples, max residual < 1e-9", worst < 1e-9)

samples: Complex128[np.ndarray, "m 2 2"] = (nrng.normal(size=(500, 2, 2))
                                            + 1j * nrng.normal(size=(500, 2, 2)))
T.check("Cl30 (numeric): Re tr(X X^dag) > 0 on 500 samples",
        all(float(np.trace(x @ ndag(x)).real) > 0 for x in samples))
T.check("Cl12 (numeric): Re tr(X rev X) < 0 on some sample (indefinite)",
        any(float(np.trace(x @ nrev12(x)).real) < 0 for x in samples))


@jaxtyped(typechecker=beartype)
def nboost(tt: float) -> Complex128[np.ndarray, "2 2"]:
    b: C2 = (1j * NSZ) @ NSX
    out: Complex128[np.ndarray, "2 2"] = np.cosh(tt) * np.eye(2, dtype=np.complex128) + np.sinh(tt) * b
    return out


T.check("Cl12 (numeric): B_t rev B_t = 1 for t in [-5,5]",
        all(np.allclose(nboost(float(tt)) @ nrev12(nboost(float(tt))), np.eye(2))
            for tt in np.linspace(-5, 5, 41)))
T.check("Cl12 (numeric): |B_t[0,0]| = cosh t exceeds 1e4 at t = 10", bool(abs(nboost(10.0)[0, 0]) > 1e4))

print(f"\n{T.passed} PASS / {T.failed} FAIL")
