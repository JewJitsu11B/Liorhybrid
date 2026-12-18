"""Transferable-utility games: the core (untrusted producer for the coalition certificates, on F1).

A game with n players is a table v of 2^n exact rationals indexed by bitmask (bit i set when player i is in
the coalition), with v[0] = 0. An allocation x is in the core when sum(x) = v[2^n - 1] and x(S) >= v[S] for
every coalition S.

Both answers come from one linear program, solved by the F1 simplex (custodes_cert.lp):

    maximize  sum_S lam_S v[S]  subject to  sum_{S contains i} lam_S = 1 for every player i,  lam >= 0

over the nonempty coalitions S (the balancedness LP; each equality is written as two inequalities). Its
optimum is at least v[N] (lam_N = 1 is feasible) and it is bounded (every lam_S <= 1). By LP duality
(Bondareva 1963, Shapley 1967) the core is nonempty exactly when the optimum equals v[N]; then the dual
y = (y_plus, y_minus) gives a core point x = y_plus - y_minus. When the optimum exceeds v[N], the optimal
lam is a balanced family with a strict gap: the empty-core witness.

Nothing here is trusted: every certificate it produces is checked by the Lean kernel
(lean/Custodes/Games/Core.lean) and re-checked by python/check_core.py, which shares no code with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction as F

from . import lp

MAX_PLAYERS = 8


def popcount(m: int) -> int:
    return bin(m).count("1")


def members(m: int, n: int) -> list[int]:
    return [i for i in range(n) if m >> i & 1]


def coalition_sum(x: Sequence[F], m: int) -> F:
    return sum((x[i] for i in members(m, len(x))), F(0))


def in_core(v: Sequence[F], x: Sequence[F]) -> bool:
    n = len(x)
    if len(v) != 1 << n or v[0] != 0:
        return False
    return sum(x, F(0)) == v[-1] and all(v[m] <= coalition_sum(x, m) for m in range(1 << n))


def is_balanced_gap(v: Sequence[F], lam: Sequence[tuple[int, F]], n: int) -> bool:
    if len(v) != 1 << n or v[0] != 0 or any(w < 0 or not 0 < m < 1 << n for m, w in lam):
        return False
    if len({m for m, _ in lam}) != len(lam):
        return False
    cover = all(sum((w for m, w in lam if m >> i & 1), F(0)) == 1 for i in range(n))
    return cover and sum((w * v[m] for m, w in lam), F(0)) > v[-1]


def balancedness(v: Sequence[F], n: int) -> tuple[F, list[tuple[int, F]], list[F]]:
    """(optimum, the optimal lam as sorted (mask, weight) pairs with nonzero weight, the dual point x)."""
    if not 1 <= n <= MAX_PLAYERS or len(v) != 1 << n:
        raise ValueError(f"need 1 <= n <= {MAX_PLAYERS} and 2^n values")
    if v[0] != 0:
        raise ValueError("v of the empty coalition must be 0")
    cols = list(range(1, 1 << n))
    rows = [[F(m >> i & 1) for m in cols] for i in range(n)]
    A = rows + [[-a for a in r] for r in rows]
    b = [F(1)] * n + [F(-1)] * n
    c = [F(v[m]) for m in cols]
    res = lp.solve(A, b, c)
    if res[0] != "optimal":   # cannot happen: the LP is feasible and bounded
        raise ValueError(f"the balancedness LP is {res[0]}")
    _, lam, y, opt = res
    x = [y[i] - y[n + i] for i in range(n)]
    return opt, [(m, w) for m, w in zip(cols, lam) if w != 0], x


def core_point(v: Sequence[F], n: int) -> list[F]:
    """A core allocation; ValueError when the core is empty."""
    opt, _, x = balancedness(v, n)
    if opt != v[-1] or not in_core(v, x):
        raise ValueError("the core is empty")
    return x


def balanced_weights(v: Sequence[F], n: int) -> list[tuple[int, F]]:
    """A balanced family with sum lam_S v[S] > v[N]; ValueError when the core is nonempty."""
    opt, lam, _ = balancedness(v, n)
    if opt <= v[-1] or not is_balanced_gap(v, lam, n):
        raise ValueError("the core is nonempty")
    return lam
