"""Marginal problems (untrusted producer for the Q.marg_* certificate kinds).

Variables 0 .. n-1 with arities `ar`; a joint cell is an index g < prod(ar), read in mixed radix with
variable 0 fastest. A scope is a list of distinct variables; its cells are read in mixed radix in the
listed order, first variable fastest. The marginal data are one table per scope; the marginalization matrix
M has one row per (scope, cell) pair, scopes in order, and one column per joint cell, as
`margM` in lean/Custodes/Inference/MarginalBounds.lean.

The Frechet class is { p >= 0 : M p = q } (total mass one follows from any table summing to one). Bounds on
cf . p over it are linear programs, solved exactly by the F1 simplex (custodes_cert.lp):

    upper     max cf.p  s.t. [M; -M] p <= [q; -q], p >= 0   -> (u, y, p*) with M^T y >= cf, q.y = u
    lower     the same on -cf                               -> (l, y, p*) with M^T y <= cf, q.y = l
    no_joint  the Farkas vector of the same system          -> y with M^T y >= 0, q.y < 0

The free dual y is the difference of the two halves of the simplex dual. Nothing here is trusted: every
certificate is checked by the Lean kernel and re-checked by python/check_marginal.py, which shares no code
with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction as F
from math import prod

from . import lp

QMat = list[list[F]]


def cells(ar: Sequence[int]) -> int:
    return prod(ar)


def value(ar: Sequence[int], g: int, i: int) -> int:
    return g // prod(ar[:i]) % ar[i]


def loc(ar: Sequence[int], scope: Sequence[int], g: int) -> int:
    o, w = 0, 1
    for v in scope:
        o += value(ar, g, v) * w
        w *= ar[v]
    return o


def scope_cells(ar: Sequence[int], scope: Sequence[int]) -> int:
    return prod(ar[v] for v in scope)


def rows(ar: Sequence[int], scopes: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """(scope index, cell) per row, scopes in order."""
    return [(s, o) for s, S in enumerate(scopes) for o in range(scope_cells(ar, S))]


def matrix(ar: Sequence[int], scopes: Sequence[Sequence[int]]) -> QMat:
    return [[F(int(loc(ar, scopes[s], g) == o)) for g in range(cells(ar))] for s, o in rows(ar, scopes)]


def flat(tables: Sequence[Sequence[F]]) -> list[F]:
    return [x for t in tables for x in t]


def _system(ar: Sequence[int], scopes: Sequence[Sequence[int]],
            tables: Sequence[Sequence[F]]) -> tuple[QMat, list[F], int]:
    M = matrix(ar, scopes)
    q = flat(tables)
    return M + [[-v for v in r] for r in M], q + [-v for v in q], len(M)


class NoJoint(ValueError):
    """The tables admit no joint distribution; carries a Farkas vector."""

    def __init__(self, y: list[F]) -> None:
        super().__init__("the tables admit no joint distribution")
        self.y = y


def bound(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]],
          cf: Sequence[F], side: str) -> tuple[F, list[F], list[F]]:
    """(value, y, p_star) for side "upper" or "lower"; raises NoJoint on inconsistent tables."""
    A, b, k = _system(ar, scopes, tables)
    sign = 1 if side == "upper" else -1
    res = lp.solve(A, b, [sign * v for v in cf])
    if res[0] == "infeasible":
        y2 = res[1]
        raise NoJoint([y2[i] - y2[k + i] for i in range(k)])
    if res[0] != "optimal":
        raise ValueError("unbounded: impossible over a bounded class")   # p >= 0 with mass one is bounded
    _, x, y2, v = res
    y = [sign * (y2[i] - y2[k + i]) for i in range(k)]
    return sign * v, y, list(x)


def no_joint(ar: Sequence[int], scopes: Sequence[Sequence[int]], tables: Sequence[Sequence[F]]) -> list[F]:
    """A Farkas vector y (M^T y >= 0, q.y < 0); ValueError if a joint exists."""
    try:
        bound(ar, scopes, tables, [F(0)] * cells(ar), "upper")
    except NoJoint as e:
        return e.y
    raise ValueError("the tables admit a joint distribution: no Farkas vector exists")


def verdict(lo: F, up: F, tau: F) -> str:
    """accept iff tau < L, reject iff U < tau, abstain otherwise (equality abstains)."""
    return "accept" if tau < lo else "reject" if up < tau else "abstain"
