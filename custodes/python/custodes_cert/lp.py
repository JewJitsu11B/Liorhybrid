"""Exact linear programming (untrusted producer for the F1 certificate kinds).

    maximize c.x  subject to  A x <= b,  x >= 0        (A rational, m rows, n columns)

`solve` returns one of
    ("optimal", x, y, v)    x primal optimal, y dual optimal (y >= 0, y^T A >= c), v = c.x = b.y
    ("infeasible", y)       a Farkas vector: y >= 0, y^T A >= 0, b.y < 0
    ("unbounded", x, r)     x feasible, r >= 0, A r <= 0, c.r > 0

Dense tableau simplex over Fraction with Bland's rule (no cycling, including on degenerate problems).
Initialisation is the auxiliary problem  maximize -t  subject to  A x + s - t 1 = b,  x, s, t >= 0,
which is feasible from the slack basis after one pivot on t; the original program is feasible exactly
when its optimum is 0, and when it is not, the auxiliary problem's dual is the Farkas vector.

Nothing here is trusted: every certificate it produces is checked by the Lean kernel and re-checked by
code that shares nothing with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction as F
from typing import Literal

QMat = list[list[F]]
Optimal = tuple[Literal["optimal"], list[F], list[F], F]
Infeasible = tuple[Literal["infeasible"], list[F]]
Unbounded = tuple[Literal["unbounded"], list[F], list[F]]
Result = Optimal | Infeasible | Unbounded


class _Tableau:
    """Rows of an equality system M z = rhs in canonical form for `basis` (basic columns are unit)."""

    def __init__(self, rows: QMat, rhs: list[F], basis: list[int]) -> None:
        self.rows, self.rhs, self.basis = rows, rhs, basis

    def pivot(self, r: int, col: int) -> None:
        p = self.rows[r][col]
        self.rows[r] = [v / p for v in self.rows[r]]
        self.rhs[r] /= p
        for i, row in enumerate(self.rows):
            if i != r and row[col] != 0:
                f = row[col]
                self.rows[i] = [a - f * b for a, b in zip(row, self.rows[r])]
                self.rhs[i] -= f * self.rhs[r]
        self.basis[r] = col

    def reduced(self, cost: Sequence[F], j: int) -> F:
        r = cost[j]
        for b, row in zip(self.basis, self.rows):
            r -= cost[b] * row[j]
        return r

    def maximize(self, cost: Sequence[F], allowed: Sequence[int]) -> int | None:
        """Bland's rule to optimality. Returns None at an optimum, or the entering column of an
        unbounded direction."""
        while True:
            enter = next((j for j in sorted(allowed) if j not in self.basis and self.reduced(cost, j) > 0), None)
            if enter is None:
                return None
            ratios = [(self.rhs[i] / row[enter], self.basis[i], i) for i, row in enumerate(self.rows) if row[enter] > 0]
            if not ratios:
                return enter
            _, _, r = min(ratios)
            self.pivot(r, enter)

    def point(self) -> list[F]:
        z = [F(0)] * len(self.rows[0])
        for b, v in zip(self.basis, self.rhs):
            z[b] = v
        return z


def _solve_transpose(B: QMat, rhs: list[F]) -> list[F]:
    """y with B^T y = rhs (B square, nonsingular), by Gauss-Jordan elimination."""
    m = len(B)
    M = [[B[j][i] for j in range(m)] + [rhs[i]] for i in range(m)]
    for c in range(m):
        p = next(r for r in range(c, m) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(m):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][m] for i in range(m)]


def _duals(M: QMat, basis: list[int], cost: Sequence[F]) -> list[F]:
    """y = c_B^T B^{-1} for the basis columns of M."""
    B = [[M[i][j] for j in basis] for i in range(len(M))]
    return _solve_transpose(B, [cost[j] for j in basis])


def solve(A: Sequence[Sequence[F]], b: Sequence[F], c: Sequence[F]) -> Result:
    m, n = len(A), len(c)
    if m == 0 or n == 0 or any(len(r) != n for r in A) or len(b) != m:
        raise ValueError("A must be m x n with m, n >= 1, b of length m, c of length n")
    t = n + m                                  # columns: x (0..n-1), slacks (n..n+m-1), t (n+m)
    M: QMat = [[F(v) for v in A[i]] + [F(int(i == k)) for k in range(m)] + [F(-1)] for i in range(m)]
    tab = _Tableau([list(r) for r in M], [F(v) for v in b], [n + i for i in range(m)])
    k = min(range(m), key=lambda i: (tab.rhs[i], i))
    if tab.rhs[k] < 0:
        tab.pivot(k, t)
    aux_cost = [F(0)] * t + [F(-1)]
    tab.maximize(aux_cost, range(t + 1))      # bounded above by 0, so never unbounded
    if tab.point()[t] > 0:
        y = _duals(M, tab.basis, aux_cost)
        return ("infeasible", y)
    if t in tab.basis:                         # t is basic at level 0: pivot it out (degenerate pivot)
        r = tab.basis.index(t)
        col = next(j for j in range(t) if tab.rows[r][j] != 0)
        tab.pivot(r, col)
    cost = [F(v) for v in c] + [F(0)] * m      # phase 2 never uses column t: it is not allowed to enter
    enter = tab.maximize(cost, range(t))
    x = tab.point()[:n]
    if enter is not None:
        d = [F(0)] * len(tab.rows[0])
        d[enter] = F(1)
        for bi, row in zip(tab.basis, tab.rows):
            d[bi] = -row[enter]
        return ("unbounded", x, d[:n])
    y = _duals([row[:t] for row in M], tab.basis, cost)
    v = F(0)
    for ci, xi in zip(c, x):
        v += ci * xi
    return ("optimal", x, y, v)
