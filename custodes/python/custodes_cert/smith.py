"""Smith normal form over ℤ with unimodular transforms (untrusted producer; pure Python ints).

`smith(A)` returns `(U, Uinv, V, Vinv, d)` with `U A V = diag(d)` (m×n, zeros past `len(d)`),
`U Uinv = Uinv U = 1`, `V Vinv = Vinv V = 1`, every `d_i > 0` and `d_i | d_{i+1}`. This is the
witness format of `Custodes.Cert.checkSmith` (lean/Custodes/Matrix/Smith.lean); nothing here is
trusted, the Lean kernel re-checks the products."""
from __future__ import annotations

from collections.abc import Sequence

IMat = list[list[int]]


def eye(n: int) -> IMat:
    return [[int(i == j) for j in range(n)] for i in range(n)]


def matmul(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]], inner: int | None = None) -> IMat:
    if not A:
        return []
    k = len(B) if inner is None else inner
    p = len(B[0]) if B else 0
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(p)] for i in range(len(A))]


def diag(d: Sequence[int], m: int, n: int) -> IMat:
    return [[d[i] if i == j and i < len(d) else 0 for j in range(n)] for i in range(m)]


def smith(A: Sequence[Sequence[int]]) -> tuple[IMat, IMat, IMat, IMat, list[int]]:
    """Return (U, Uinv, V, Vinv, d) for the integer m×n matrix A (list of rows)."""
    m = len(A)
    n = len(A[0]) if m else 0
    M = [list(map(int, r)) for r in A]
    U, Ui, V, Vi = eye(m), eye(m), eye(n), eye(n)

    # elementary operations, each applied to M and recorded in the transforms
    def rswap(i: int, j: int) -> None:
        M[i], M[j] = M[j], M[i]
        U[i], U[j] = U[j], U[i]
        for r in Ui:                      # Ui <- Ui E^-1 : swap columns
            r[i], r[j] = r[j], r[i]

    def radd(i: int, j: int, k: int) -> None:                    # row_i += k row_j
        if k == 0:
            return
        M[i] = [a + k * b for a, b in zip(M[i], M[j])]
        U[i] = [a + k * b for a, b in zip(U[i], U[j])]
        for r in Ui:                      # Ui <- Ui E^-1 : col_j -= k col_i
            r[j] -= k * r[i]

    def rneg(i: int) -> None:
        M[i] = [-a for a in M[i]]
        U[i] = [-a for a in U[i]]
        for r in Ui:
            r[i] = -r[i]

    def cswap(i: int, j: int) -> None:
        for r in M:
            r[i], r[j] = r[j], r[i]
        for r in V:
            r[i], r[j] = r[j], r[i]
        Vi[i], Vi[j] = Vi[j], Vi[i]       # Vi <- F^-1 Vi : swap rows

    def cadd(i: int, j: int, k: int) -> None:                    # col_i += k col_j
        if k == 0:
            return
        for r in M:
            r[i] += k * r[j]
        for r in V:
            r[i] += k * r[j]
        Vi[j] = [a - k * b for a, b in zip(Vi[j], Vi[i])]   # row_j -= k row_i

    d: list[int] = []
    t = 0
    while t < min(m, n):
        nz = [(abs(M[i][j]), i, j) for i in range(t, m) for j in range(t, n) if M[i][j] != 0]
        if not nz:
            break
        _, i, j = min(nz)
        rswap(t, i)
        cswap(t, j)
        while True:
            p = M[t][t]
            done = True
            for i in range(t + 1, m):
                q = M[i][t] // p
                radd(i, t, -q)
                if M[i][t] != 0:
                    done = False
            for j in range(t + 1, n):
                q = M[t][j] // p
                cadd(j, t, -q)
                if M[t][j] != 0:
                    done = False
            if not done:
                # bring the smallest nonzero entry of row/column t to the pivot and repeat
                cand = [(abs(M[i][t]), i, 'r') for i in range(t, m) if M[i][t] != 0] + \
                       [(abs(M[t][j]), j, 'c') for j in range(t, n) if M[t][j] != 0]
                _, k, kind = min(cand)
                if kind == 'r':
                    rswap(t, k)
                else:
                    cswap(t, k)
                continue
            # row and column t are clear; enforce p | every remaining entry
            bad = next(((i, j) for i in range(t + 1, m) for j in range(t + 1, n)
                        if M[i][j] % p != 0), None)
            if bad is None:
                break
            radd(t, bad[0], 1)
        if M[t][t] < 0:
            rneg(t)
        d.append(M[t][t])
        t += 1
    assert matmul(matmul(U, [list(map(int, r)) for r in A], m), V, n) == diag(d, m, n)
    return U, Ui, V, Vi, d
