"""Linear causal models as integer arrays: total effects as sums over directed paths."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from beartype import beartype
from jaxtyping import Int64, jaxtyped


@jaxtyped(typechecker=beartype)
def total_effects(a: Int64[np.ndarray, "n n"]) -> Int64[np.ndarray, "n n"]:
    """I + A + A^2 + ... for a strictly lower triangular A; entry (i, j) is the total effect of j on i."""
    n = a.shape[0]
    out = np.eye(n, dtype=np.int64)
    term = np.eye(n, dtype=np.int64)
    for _ in range(n - 1):
        term = term @ a
        out = out + term
    return out


@jaxtyped(typechecker=beartype)
def effect_by_paths(a: Int64[np.ndarray, "n n"], j: int, i: int) -> int:
    """The same entry, by listing every increasing route from j to i and multiplying along it."""
    if i == j:
        return 1
    if i < j:
        return 0
    total = 0
    for r in range(i - j):
        for middle in combinations(range(j + 1, i), r):
            stops = (j, *middle, i)
            weight = 1
            for s, t in zip(stops, stops[1:]):
                weight *= int(a[t, s])
            total += weight
    return total


@jaxtyped(typechecker=beartype)
def cut_row(a: Int64[np.ndarray, "n n"], i: int) -> Int64[np.ndarray, "n n"]:
    """Intervene on variable i: its equation no longer listens to anything."""
    out = a.copy()
    out[i, :] = 0
    return out
