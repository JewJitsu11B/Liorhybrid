"""Random square systems over ℚ, singular and nonsingular, for property tests (check_generated.py,
via Hypothesis) and for G5's generated certificates (seeded `random.Random`). The generator only
needs a `random.Random`-like object, so both callers share it.

kinds
  nonsingular        det A != 0
  nonsingular_pivot  det A != 0 and A[0][0] = 0, so LU needs a row swap
  singular           one row is a rational combination of the others, at a random position
                     (n = 1: the zero matrix)
"""
from __future__ import annotations

from fractions import Fraction as F

KINDS = ("nonsingular", "nonsingular_pivot", "singular")


def _entry(rng):
    if rng.random() < 0.4:
        return F(0)
    return F(rng.randint(-9, 9), rng.randint(1, 4))


def _det(A):
    """Exact determinant by fraction elimination (local, so the generator does not use the producer)."""
    M = [list(r) for r in A]
    n, d = len(M), F(1)
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None:
            return F(0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return d


def rand_matrix(rng, n: int, kind: str) -> list[list[F]]:
    if kind not in KINDS:
        raise ValueError(kind)
    if kind == "singular":
        if n == 1:
            return [[F(0)]]
        rows = [[_entry(rng) for _ in range(n)] for _ in range(n - 1)]
        coef = [F(rng.randint(-3, 3), rng.randint(1, 3)) for _ in range(n - 1)]
        dep = [sum((c * r[j] for c, r in zip(coef, rows)), F(0)) for j in range(n)]
        rows.insert(rng.randrange(n), dep)
        return rows
    while True:
        A = [[_entry(rng) for _ in range(n)] for _ in range(n)]
        if kind == "nonsingular_pivot":
            if n == 1:
                continue                      # a 1×1 matrix with A[0][0] = 0 is singular
            A[0][0] = F(0)
        if _det(A) != 0:
            return A


def rand_vector(rng, n: int) -> list[F]:
    return [F(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(n)]
