"""Exact producers (untrusted). ℚ via python-flint when available, else Fraction; ℚ(i) as pairs."""
from __future__ import annotations

from fractions import Fraction as F

try:
    import flint  # type: ignore
except ImportError:  # pragma: no cover
    flint = None


# ---------- ℚ(i) arithmetic on pairs ----------
def gadd(a, b): return (a[0] + b[0], a[1] + b[1])
def gsub(a, b): return (a[0] - b[0], a[1] - b[1])
def gmul(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def gconj(a): return (a[0], -a[1])
def ginv(a):
    n = a[0] * a[0] + a[1] * a[1]
    return (a[0] / n, -a[1] / n)


class Ring:
    def __init__(self, zero, one, add, sub, mul, inv, conj):
        self.zero, self.one, self.add, self.sub, self.mul, self.inv, self.conj = \
            zero, one, add, sub, mul, inv, conj


QR = Ring(F(0), F(1), lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b,
          lambda a: 1 / a, lambda a: a)
GR = Ring((F(0), F(0)), (F(1), F(0)), gadd, gsub, gmul, ginv, gconj)


def matmul(R, A, B):
    n, m, p = len(A), len(B), len(B[0]) if B else 0
    out = []
    for i in range(n):
        row = []
        for j in range(p):
            s = R.zero
            for k in range(m):
                s = R.add(s, R.mul(A[i][k], B[k][j]))
            row.append(s)
        out.append(row)
    return out


def ident(R, n):
    return [[R.one if i == j else R.zero for j in range(n)] for i in range(n)]


def ctrans(R, A):
    return [[R.conj(A[i][j]) for i in range(len(A))] for j in range(len(A[0]))]


def inverse(R, A):
    """Gauss-Jordan; raises ZeroDivisionError if singular."""
    if R is QR and flint is not None:
        M = flint.fmpq_mat([[flint.fmpq(x.numerator, x.denominator) for x in r] for r in A])
        Mi = M.inv()
        return [[F(int(Mi[i, j].p), int(Mi[i, j].q)) for j in range(Mi.ncols())] for i in range(Mi.nrows())]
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


def lu(R, A):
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


def plu(R, A):
    """LU with row swaps: P A = L U, L unit lower. When the pivot in column c is zero, the first row
    below with a nonzero entry is swapped in. Returns (swaps, L, U, det A); `swaps` lists the
    nontrivial row swaps (c, r) in the order made. Raises only if A is singular."""
    n = len(A)
    L, U = ident(R, n), [list(r) for r in A]
    swaps = []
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


def ldl(R, A):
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


def kernel_vector(A):
    """A nonzero x with A x = 0 for a singular square ℚ matrix (None if A is nonsingular). The vector
    is scaled to coprime integers, so the certificate stays small."""
    from math import gcd, lcm
    n = len(A)
    M = [list(r) for r in A]
    pivots, row = [], 0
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
    f = free[0]
    x = [F(0)] * n
    x[f] = F(1)
    for i, pc in enumerate(pivots):
        x[pc] = -M[i][f]
    den = 1
    for v in x:
        den = lcm(den, v.denominator)
    z = [int(v * den) for v in x]
    g = 0
    for v in z:
        g = gcd(g, v)
    return [F(v // g) for v in z]


def nullity_witness(A):
    """For square ℚ matrix A: N (kernel basis, n×k), P (k×n, P N = 1), Q (n×r), R (r×n, R A Q = 1)."""
    n = len(A)
    M = [list(r) for r in A]
    pivots, row = [], 0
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
    for j, f in enumerate(free):
        N[f][j] = F(1)
        for i, pc in enumerate(pivots):
            N[pc][j] = -M[i][f]
    P = [[F(1) if c == f else F(0) for c in range(n)] for f in free]
    # range: columns A e_{pivot}; independent. Left inverse via a full-rank row selection.
    Q = [[F(1) if i == pc else F(0) for pc in pivots] for i in range(n)]
    AQ = matmul(QR, A, Q)                        # n × r, rank r
    T = [list(x) for x in zip(*AQ)]              # r × n, rank r: pick r independent columns of T
    rows_sel, Mt, rr = [], [list(x) for x in T], 0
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
SIG = [
    [[(F(1), F(0)), (F(0), F(0))], [(F(0), F(0)), (F(1), F(0))]],
    [[(F(0), F(0)), (F(1), F(0))], [(F(1), F(0)), (F(0), F(0))]],
    [[(F(0), F(0)), (F(0), F(-1))], [(F(0), F(1)), (F(0), F(0))]],
    [[(F(1), F(0)), (F(0), F(0))], [(F(0), F(0)), (F(-1), F(0))]],
]


def lorentz_of(M):
    """Λ_{μν} = ½ tr(σ_μ M σ_ν M†); returns rationals (raises if not real)."""
    Md = ctrans(GR, M)
    out = []
    for mu in range(4):
        row = []
        for nu in range(4):
            X = matmul(GR, matmul(GR, matmul(GR, SIG[mu], M), SIG[nu]), Md)
            t = gadd(X[0][0], X[1][1])
            if t[1] != 0:
                raise ValueError("non-real Lorentz entry")
            row.append(t[0] / 2)
        out.append(row)
    return out
