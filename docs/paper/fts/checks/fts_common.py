"""Shared helpers for the independent exact re-derivation of the computational claims of the two editions of
"Field Theoretic Self-Attention" (Matrix edition 5, Category edition 3).

Exact objects are sympy matrices over Q(i) or over polynomial rings in real symbols; random-instance checks use a
private numpy generator (np.random.default_rng(seed)) and jaxtyping-annotated arrays. Nothing here imports the
repository's canonicalization/python code: every identity is re-derived from the definitions printed in the papers.
"""
from __future__ import annotations

import io
import sys
from typing import TextIO, TypeAlias

import numpy as np
import sympy as sp
from jaxtyping import Complex
from sympy.logic.boolalg import Boolean


# sympy's type stubs give scalar * Matrix and sum(..., zeros) the static types Expr / int; at runtime they are matrices.
# Matrix helpers therefore accept MatLike and convert with as_mat, which raises TypeError on a non-matrix at runtime.
MatLike: TypeAlias = sp.MatrixBase | sp.Expr | sp.Basic | int
C22 = Complex[np.ndarray, "2 2"]

PASSES: list[int] = [0]
FAILS: list[int] = [0]


def record(cond: bool | Boolean, label: str, tally: list[int], out: io.TextIOBase | TextIO) -> None:
    """Count one claim in tally = [passes, fails] and print its PASS/FAIL line to out."""
    if bool(cond):
        tally[0] += 1
        print("PASS", label, file=out)
    else:
        tally[1] += 1
        print("FAIL", label, file=out)


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def harness_selftest() -> bool:
    """The bookkeeping on a scratch tally: two passes (one a sympy Boolean), two fails, the printed lines, the exit codes,
    and the negative-control test (a true wrong claim is not rejected)."""
    t = [0, 0]
    buf = io.StringIO()
    record(True, "a", t, buf)
    record(False, "b", t, buf)
    record(sp.true, "c", t, buf)
    record(sp.false, "d", t, buf)
    return ([t, buf.getvalue(), [exit_code(0), exit_code(1), exit_code(3)], [rejected(True), rejected(False), rejected(sp.true)]]
            == [[2, 2], "PASS a\nFAIL b\nPASS c\nFAIL d\n", [0, 1, 1], [False, True, False]])


def check(cond: bool | Boolean, label: str) -> None:
    """Record one claim; a FAIL line names the printed claim that did not survive. A sympy Boolean (BooleanTrue /
    BooleanFalse from an exact comparison) is accepted; an undecided Relational raises TypeError in bool()."""
    t = [PASSES[0], FAILS[0]]
    record(cond, label, t, sys.stdout)
    PASSES[0], FAILS[0] = t


def rejected(cond_of_wrong_claim: bool | Boolean) -> bool:
    return not bool(cond_of_wrong_claim)


def control(cond_of_wrong_claim: bool | Boolean, label: str) -> None:
    """Negative control: a deliberately perturbed claim must be rejected by the same test (cond must be False)."""
    check(rejected(cond_of_wrong_claim), "negative control rejected: " + label)


def finish(expected: int) -> None:
    """Last four checks: the harness, mzero and close self-tests, and the number of checks run (pinned by the script). Then the summary."""
    check(harness_selftest(), "harness self-test (counting, PASS/FAIL lines, exit codes)")
    check(mzero_selftest(), "exact zero test self-test (mzero / meq on known zero and non-zero matrices)")
    check(close_selftest(), "numerical comparison self-test (close: tolerance 1e-9)")
    check(PASSES[0] + FAILS[0] == expected, f"{expected} checks were run")
    print(f"PASS {PASSES[0]} / FAIL {FAILS[0]}")
    sys.exit(exit_code(FAILS[0]))


def as_mat(M: MatLike) -> sp.Matrix:
    if not isinstance(M, sp.MatrixBase):
        raise TypeError(f"expected a sympy matrix, got {type(M).__name__}")
    return sp.Matrix(M)


# ---------- exact matrices ----------
I = sp.I
ONE: sp.Matrix = sp.eye(2)
SX: sp.Matrix = sp.Matrix([[0, 1], [1, 0]])
SY: sp.Matrix = sp.Matrix([[0, -I], [I, 0]])
SZ: sp.Matrix = sp.Matrix([[1, 0], [0, -1]])
SIG: list[sp.Matrix] = [SX, SY, SZ]
SIG4: list[sp.Matrix] = [ONE, SX, SY, SZ]
EU: list[sp.Matrix] = [ONE, as_mat(SX * (-I)), as_mat(SY * (-I)), as_mat(SZ * (-I))]          # channel units e_0 = 1, e_j = -i sigma_j
EPS: sp.Matrix = sp.Matrix([[0, 1], [-1, 0]])                   # spinor form epsilon


def entry(M: MatLike, i: int, j: int) -> sp.Expr:
    e = as_mat(M)[i, j]
    if not isinstance(e, sp.Expr):
        raise TypeError("matrix entry is not an expression")
    return e


def block(M: MatLike, r0: int, r1: int, c0: int, c1: int) -> sp.Matrix:
    return as_mat(as_mat(M).extract(list(range(r0, r1)), list(range(c0, c1))))


def minv(M: MatLike) -> sp.Matrix:
    return as_mat(as_mat(M).inv())


def esum(es: list[sp.Expr]) -> sp.Expr:
    return sp.Add(*es)


def msum(ms: list[MatLike], n: int = 2) -> sp.Matrix:
    out = sp.zeros(n, n)
    for m in ms:
        out = out + as_mat(m)
    return out


def mzero(M: MatLike) -> bool:
    """Exact test M == 0 (entries expanded; complex parts separated)."""
    m = as_mat(M)
    xs = [entry(m, i, j) for i in range(m.rows) for j in range(m.cols)]
    return all(sp.expand(x) == 0 or sp.simplify(sp.expand(x)) == 0 or sp.simplify(x) == 0
               or sp.simplify(sp.expand(x.rewrite(sp.exp))) == 0 for x in xs)


def mzero_selftest() -> bool:
    """mzero on known cases: 1 and x are not 0; 0 is; sin^2 + cos^2 - 1 needs simplify; cos x - (e^{ix} + e^{-ix})/2
    is 0; and every fallback of mzero rejects the entry 1 (a test against a fallback that accepts a non-zero entry)."""
    x = sp.symbols("x", real=True)
    return ([mzero(ONE), mzero(sp.Matrix([[x]])), mzero(sp.zeros(2, 2)),
             mzero(sp.Matrix([[sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1]])),
             mzero(sp.Matrix([[sp.cos(x) - (sp.exp(I * x) + sp.exp(-I * x)) / 2]])), meq(ONE, SX), meq(ONE, sp.eye(3))]
            == [False, False, True, True, True, False, False])


def close_selftest() -> bool:
    """close on known cases: equal matrices, a 1e-12 perturbation (inside the 1e-9 tolerance) and 1e-6 (outside)."""
    e = np.eye(2, dtype=complex)
    d = np.array([[0, 1], [0, 0]], dtype=complex)
    return [close(e, e), close(e, e + 1e-12 * d), close(e, e + 1e-6 * d), close(e, e + 1e-6j * d)] == [True, True, False, False]


def meq(A: MatLike, B: MatLike) -> bool:
    a, b = as_mat(A), as_mat(B)
    return a.shape == b.shape and mzero(a - b)


def szero(e: sp.Expr | sp.Basic | int) -> bool:
    return bool(sp.simplify(sp.expand(e)) == 0)


def dag(M: MatLike) -> sp.Matrix:
    return as_mat(as_mat(M).H)


def adj(M: MatLike) -> sp.Matrix:
    return as_mat(as_mat(M).adjugate())


def tr(M: MatLike) -> sp.Expr:
    return sp.expand(as_mat(M).trace())


def det(M: MatLike) -> sp.Expr:
    return sp.expand(as_mat(M).det())


def kron(A: MatLike, B: MatLike) -> sp.Matrix:
    return as_mat(sp.kronecker_product(as_mat(A), as_mat(B)))


def herm(t: sp.Expr | int, x: sp.Expr | int, y: sp.Expr | int, z: sp.Expr | int) -> sp.Matrix:
    """X = t 1 + x.sigma."""
    return as_mat(ONE * t + SX * x + SY * y + SZ * z)


def coords(X: MatLike) -> list[sp.Expr]:
    """(t, x, y, z) of a Hermitian X = t 1 + x.sigma, t = tr(X)/2, x_j = tr(sigma_j X)/2."""
    return [sp.expand(sp.re((S * as_mat(X)).trace()) / 2) for S in SIG4]


def mink(X: MatLike, Y: MatLike) -> sp.Expr:
    """<X, Y> = (1/2) tr(X adj Y)."""
    return sp.expand((as_mat(X) * adj(Y)).trace() / 2)


def cvar(name: str) -> sp.Expr:
    """A complex variable a + i b with a, b real symbols."""
    a, b = sp.symbols(name + "_r " + name + "_i", real=True)
    return a + I * b


def generic(name: str) -> sp.Matrix:
    return sp.Matrix(2, 2, [cvar(f"{name}{k}") for k in range(4)])


def gauss_rat(rng: np.random.Generator, lo: int = -5, hi: int = 6) -> sp.Expr:
    """A random Gaussian rational (exact), drawn from a private generator."""
    a, b, c, d = (int(v) for v in rng.integers(lo, hi, size=4))
    return sp.Rational(a, 1 + abs(c)) + I * sp.Rational(b, 1 + abs(d))


def rand_sl2_exact(rng: np.random.Generator) -> sp.Matrix:
    """Exact element of SL(2, Q(i)): [[a, b], [c, (1 + b c)/a]] with a != 0."""
    a = sp.Integer(0)
    while a == 0:
        a = gauss_rat(rng)
    b, c = gauss_rat(rng), gauss_rat(rng)
    return sp.Matrix([[a, b], [c, sp.expand((1 + b * c) / a)]])


def lorentz_matrix(G: MatLike) -> sp.Matrix:
    """Lambda(G)_{mu nu} = (1/2) tr(sigma_mu G sigma_nu G^dagger): the action X -> G X G^dagger on (t, x, y, z)."""
    g = as_mat(G)
    return sp.Matrix(4, 4, lambda m, n: sp.expand((SIG4[m] * g * SIG4[n] * dag(g)).trace() / 2))


ETA: sp.Matrix = sp.diag(1, -1, -1, -1)


# ---------- numerics (random instances only) ----------
def rand_c22(rng: np.random.Generator) -> C22:
    out: C22 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    return out


def rand_unitary(rng: np.random.Generator) -> C22:
    q, r = np.linalg.qr(rand_c22(rng))
    d = np.diag(r)
    out: C22 = q * (d / np.abs(d))
    return out


def ndag(M: C22) -> C22:
    out: C22 = M.conj().T
    return out


def psd_sqrt(P: C22) -> C22:
    """Positive square root of a positive semidefinite Hermitian matrix."""
    w, v = np.linalg.eigh(P)
    out: C22 = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.conj().T
    return out


def close(A: C22, B: C22, tol: float = 1e-9) -> bool:
    return bool(np.max(np.abs(A - B)) < tol)
