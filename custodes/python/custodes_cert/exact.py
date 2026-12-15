"""Exact producers (untrusted). ℚ via python-flint when available, else Fraction; ℚ(i) as pairs."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction as F
from typing import TYPE_CHECKING, Generic, TypeVar, cast

if TYPE_CHECKING:
    from flint import fmpq as _Fmpq, fmpq_mat as _FmpqMat
else:  # at run time the hints below must still name a class (flint is optional), so they accept any object
    _Fmpq = _FmpqMat = object

# python-flint is optional: the two classes it supplies, or None when it is not installed
_fmpq: type[_Fmpq] | None
_fmpq_mat: type[_FmpqMat] | None
try:
    from flint import fmpq as _fmpq, fmpq_mat as _fmpq_mat
except ImportError:  # pragma: no cover
    _fmpq = _fmpq_mat = None

T = TypeVar("T")
GI = tuple[F, F]          # a Gaussian rational re + i im
Mat = Sequence[Sequence[T]]


# ---------- ℚ(i) arithmetic on pairs ----------
def gadd(a: GI, b: GI) -> GI: return (a[0] + b[0], a[1] + b[1])
def gsub(a: GI, b: GI) -> GI: return (a[0] - b[0], a[1] - b[1])
def gmul(a: GI, b: GI) -> GI: return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def gconj(a: GI) -> GI: return (a[0], -a[1])
def ginv(a: GI) -> GI:
    n = a[0] * a[0] + a[1] * a[1]
    return (a[0] / n, -a[1] / n)


class Ring(Generic[T]):
    def __init__(self, zero: T, one: T, add: Callable[[T, T], T], sub: Callable[[T, T], T],
                 mul: Callable[[T, T], T], inv: Callable[[T], T], conj: Callable[[T], T]) -> None:
        self.zero, self.one, self.add, self.sub, self.mul, self.inv, self.conj = \
            zero, one, add, sub, mul, inv, conj


def _qadd(a: F, b: F) -> F: return a + b
def _qsub(a: F, b: F) -> F: return a - b
def _qmul(a: F, b: F) -> F: return a * b
def _qinv(a: F) -> F: return 1 / a
def _qconj(a: F) -> F: return a


QR: Ring[F] = Ring(F(0), F(1), _qadd, _qsub, _qmul, _qinv, _qconj)
GR: Ring[GI] = Ring((F(0), F(0)), (F(1), F(0)), gadd, gsub, gmul, ginv, gconj)


def matmul(R: Ring[T], A: Mat[T], B: Mat[T]) -> list[list[T]]:
    n, m, p = len(A), len(B), len(B[0]) if B else 0
    out: list[list[T]] = []
    for i in range(n):
        row: list[T] = []
        for j in range(p):
            s = R.zero
            for k in range(m):
                s = R.add(s, R.mul(A[i][k], B[k][j]))
            row.append(s)
        out.append(row)
    return out


def ident(R: Ring[T], n: int) -> list[list[T]]:
    return [[R.one if i == j else R.zero for j in range(n)] for i in range(n)]


def ctrans(R: Ring[T], A: Mat[T]) -> list[list[T]]:
    return [[R.conj(A[i][j]) for i in range(len(A))] for j in range(len(A[0]))]


def _flint_inverse(A: Mat[F], fmpq: type[_Fmpq], fmpq_mat: type[_FmpqMat]) -> list[list[F]]:
    M = fmpq_mat([[fmpq(x.numerator, x.denominator) for x in r] for r in A])
    Mi = M.inv()
    return [[F(int(Mi[i, j].p), int(Mi[i, j].q)) for j in range(Mi.ncols())] for i in range(Mi.nrows())]


def inverse(R: Ring[T], A: Mat[T]) -> list[list[T]]:
    """Gauss-Jordan; raises ZeroDivisionError if singular."""
    if R is QR and _fmpq is not None and _fmpq_mat is not None:
        # R is QR, so T is Fraction here
        return cast("list[list[T]]", _flint_inverse(cast("Mat[F]", A), _fmpq, _fmpq_mat))
    n = len(A)
    M = [list(A[i]) + ident(R, n)[i] for i in range(n)]
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != R.zero), None)
        if p is None:
            raise ZeroDivisionError("singular")
        M[c], M[p] = M[p], M[c]
        iv = R.inv(M[c][c])
        M[c] = [R.mul(iv, x) for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != R.zero:
                f = M[r][c]
                M[r] = [R.sub(x, R.mul(f, y)) for x, y in zip(M[r], M[c])]
    return [row[n:] for row in M]


def lu(R: Ring[T], A: Mat[T]) -> tuple[list[list[T]], list[list[T]], T]:
    """Doolittle LU without pivoting: A = L U, L unit lower. Raises on a zero pivot."""
    n = len(A)
    L, U = ident(R, n), [list(r) for r in A]
    for c in range(n):
        if U[c][c] == R.zero:
            raise ZeroDivisionError(f"zero pivot at {c}; LU certificate needs pivoting")
        iv = R.inv(U[c][c])
        for r in range(c + 1, n):
            f = R.mul(U[r][c], iv)
            L[r][c] = f
            U[r] = [R.sub(x, R.mul(f, y)) for x, y in zip(U[r], U[c])]
    d = R.one
    for i in range(n):
        d = R.mul(d, U[i][i])
    return L, U, d


def plu(R: Ring[T], A: Mat[T]) -> tuple[list[tuple[int, int]], list[list[T]], list[list[T]], T]:
    """LU with row swaps: P A = L U, L unit lower. When the pivot in column c is zero, the first row
    below with a nonzero entry is swapped in. Returns (swaps, L, U, det A); `swaps` lists the
    nontrivial row swaps (c, r) in the order made. Raises only if A is singular."""
    n = len(A)
    L, U = ident(R, n), [list(r) for r in A]
    swaps: list[tuple[int, int]] = []
    for c in range(n):
        if U[c][c] == R.zero:
            r = next((r for r in range(c + 1, n) if U[r][c] != R.zero), None)
            if r is None:
                raise ZeroDivisionError(f"singular: no pivot in column {c}")
            U[c], U[r] = U[r], U[c]
            for j in range(c):                      # the multipliers already made move with the rows
                L[c][j], L[r][j] = L[r][j], L[c][j]
            swaps.append((c, r))
        iv = R.inv(U[c][c])
        for r in range(c + 1, n):
            f = R.mul(U[r][c], iv)
            L[r][c] = f
            U[r] = [R.sub(x, R.mul(f, y)) for x, y in zip(U[r], U[c])]
    d = R.one if len(swaps) % 2 == 0 else R.sub(R.zero, R.one)
    for i in range(n):
        d = R.mul(d, U[i][i])
    return swaps, L, U, d


def ldl(R: Ring[T], A: Mat[T]) -> tuple[list[list[T]], list[T]]:
    """A = L diag(d) L†, L unit lower (A Hermitian). Raises on a zero pivot."""
    n = len(A)
    L, d = ident(R, n), [R.zero] * n
    for j in range(n):
        s = A[j][j]
        for k in range(j):
            s = R.sub(s, R.mul(R.mul(L[j][k], d[k]), R.conj(L[j][k])))
        if s == R.zero:
            raise ZeroDivisionError(f"zero pivot at {j}")
        d[j] = s
        for i in range(j + 1, n):
            t = A[i][j]
            for k in range(j):
                t = R.sub(t, R.mul(R.mul(L[i][k], d[k]), R.conj(L[j][k])))
            L[i][j] = R.mul(t, R.inv(s))
    return L, d


def kernel_vector(A: Mat[F]) -> list[F] | None:
    """A nonzero x with A x = 0 for a singular square ℚ matrix (None if A is nonsingular). The vector
    is scaled to coprime integers, so the certificate stays small."""
    from math import gcd, lcm
    n = len(A)
    M = [list(r) for r in A]
    pivots: list[int] = []
    row = 0
    for c in range(n):
        p = next((r for r in range(row, n) if M[r][c] != 0), None)
        if p is None:
            continue
        M[row], M[p] = M[p], M[row]
        iv = 1 / M[row][c]
        M[row] = [iv * x for x in M[row]]
        for r in range(n):
            if r != row and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[row])]
        pivots.append(c)
        row += 1
    free = [c for c in range(n) if c not in pivots]
    if not free:
        return None
    fc = free[0]
    x = [F(0)] * n
    x[fc] = F(1)
    for i, pc in enumerate(pivots):
        x[pc] = -M[i][fc]
    den = 1
    for v in x:
        den = lcm(den, v.denominator)
    z = [int(v * den) for v in x]
    g = 0
    for w in z:
        g = gcd(g, w)
    return [F(w // g) for w in z]


def nullity_witness(A: Mat[F]) -> tuple[list[list[F]], list[list[F]], list[list[F]], list[list[F]], int, int]:
    """For square ℚ matrix A: N (kernel basis, n×k), P (k×n, P N = 1), Q (n×r), R (r×n, R A Q = 1)."""
    n = len(A)
    M = [list(r) for r in A]
    pivots: list[int] = []
    row = 0
    for c in range(n):
        p = next((r for r in range(row, n) if M[r][c] != 0), None)
        if p is None:
            continue
        M[row], M[p] = M[p], M[row]
        iv = 1 / M[row][c]
        M[row] = [iv * x for x in M[row]]
        for r in range(n):
            if r != row and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[row])]
        pivots.append(c)
        row += 1
    free = [c for c in range(n) if c not in pivots]
    k, r = len(free), len(pivots)
    N = [[F(0)] * k for _ in range(n)]
    for j, fc in enumerate(free):
        N[fc][j] = F(1)
        for i, pc in enumerate(pivots):
            N[pc][j] = -M[i][fc]
    P = [[F(1) if c == fc else F(0) for c in range(n)] for fc in free]
    # range: columns A e_{pivot}; independent. Left inverse via a full-rank row selection.
    Q = [[F(1) if i == pc else F(0) for pc in pivots] for i in range(n)]
    AQ = matmul(QR, A, Q)                        # n × r, rank r
    T = [list(x) for x in zip(*AQ)]              # r × n, rank r: pick r independent columns of T
    rows_sel: list[int] = []
    Mt, rr = [list(x) for x in T], 0
    for c in range(n):
        p = next((i for i in range(rr, r) if Mt[i][c] != 0), None)
        if p is None:
            continue
        Mt[rr], Mt[p] = Mt[p], Mt[rr]
        iv = 1 / Mt[rr][c]
        Mt[rr] = [iv * x for x in Mt[rr]]
        for i in range(r):
            if i != rr and Mt[i][c] != 0:
                f = Mt[i][c]
                Mt[i] = [x - f * y for x, y in zip(Mt[i], Mt[rr])]
        rows_sel.append(c)
        rr += 1
    S = [[AQ[i][j] for j in range(r)] for i in rows_sel]  # r × r invertible
    Si = inverse(QR, S) if r else []
    R = [[F(0)] * n for _ in range(r)]
    for a in range(r):
        for b, i in enumerate(rows_sel):
            R[a][i] = Si[a][b]
    return N, P, Q, R, k, r


# ---------- spinor map ----------
SIG: list[list[list[GI]]] = [
    [[(F(1), F(0)), (F(0), F(0))], [(F(0), F(0)), (F(1), F(0))]],
    [[(F(0), F(0)), (F(1), F(0))], [(F(1), F(0)), (F(0), F(0))]],
    [[(F(0), F(0)), (F(0), F(-1))], [(F(0), F(1)), (F(0), F(0))]],
    [[(F(1), F(0)), (F(0), F(0))], [(F(0), F(0)), (F(-1), F(0))]],
]


def lorentz_of(M: Mat[GI]) -> list[list[F]]:
    """Λ_{μν} = ½ tr(σ_μ M σ_ν M†); returns rationals (raises if not real)."""
    Md = ctrans(GR, M)
    out: list[list[F]] = []
    for mu in range(4):
        row: list[F] = []
        for nu in range(4):
            X = matmul(GR, matmul(GR, matmul(GR, SIG[mu], M), SIG[nu]), Md)
            t = gadd(X[0][0], X[1][1])
            if t[1] != 0:
                raise ValueError("non-real Lorentz entry")
            row.append(t[0] / 2)
        out.append(row)
    return out
