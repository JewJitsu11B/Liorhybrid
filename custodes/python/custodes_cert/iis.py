"""Irreducible infeasible subsystems of an F1 system (untrusted producer for Q.lp_iis).

    A x <= b,  x >= 0        (A rational, m rows, n columns; x >= 0 is a fixed background, never removed)

`deletion_filter` finds an IIS by the deletion filter (Chinneck and Dravnieks 1991, unvalidated): start
from every row (or from a given infeasible set), and for each row in turn drop it for good when the rest is
still infeasible. What remains is infeasible, and dropping any one of its rows makes it feasible, because
each kept row was tested against a superset of the final set.

`witness` builds the certificate for a set of rows: the F1 Farkas vector of the subsystem (lifted to all
m rows, zero outside the set) and one feasible point per deleted row. Every feasibility question goes to
the F1 simplex `custodes_cert.lp.solve` with a zero objective.

Nothing here is trusted: the certificate is checked by the Lean kernel (`Custodes.IIS.checkIIS`) and
re-checked by python/check_lp.py, which shares no code with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction as F

from . import lp

QMat = list[list[F]]


def _sub(A: Sequence[Sequence[F]], b: Sequence[F], rows: Sequence[int]) -> tuple[QMat, list[F]]:
    return [[F(v) for v in A[i]] for i in rows], [F(b[i]) for i in rows]


def point(A: Sequence[Sequence[F]], b: Sequence[F], rows: Sequence[int], n: int) -> list[F] | None:
    """A point x >= 0 satisfying the listed rows, or None when they are infeasible. No rows: x = 0."""
    if not rows:
        return [F(0)] * n
    As, bs = _sub(A, b, rows)
    res = lp.solve(As, bs, [F(0)] * n)
    return res[1] if res[0] == "optimal" else None


def farkas(A: Sequence[Sequence[F]], b: Sequence[F], rows: Sequence[int], n: int) -> list[F] | None:
    """A Farkas vector of the listed rows, lifted to all rows (zero outside), or None when feasible."""
    if not rows:
        return None
    As, bs = _sub(A, b, rows)
    res = lp.solve(As, bs, [F(0)] * n)
    if res[0] != "infeasible":
        return None
    y = [F(0)] * len(A)
    for i, t in zip(rows, res[1], strict=True):
        y[i] = t
    return y


def deletion_filter(A: Sequence[Sequence[F]], b: Sequence[F], start: Sequence[int] | None = None) -> list[int]:
    """An IIS inside `start` (default: every row). Raises ValueError when `start` is feasible."""
    n = len(A[0])
    keep = sorted(set(range(len(A)) if start is None else start))
    if point(A, b, keep, n) is not None:
        raise ValueError("the system is feasible: it has no infeasible subsystem")
    for r in list(keep):
        trial = [i for i in keep if i != r]
        if point(A, b, trial, n) is None:
            keep = trial
    return keep


def witness(A: Sequence[Sequence[F]], b: Sequence[F], rows: Sequence[int]) -> tuple[list[F], list[list[F]]]:
    """The Farkas vector and the deletion points for `rows`. Raises ValueError when `rows` is not an IIS."""
    n = len(A[0])
    rs = list(rows)
    y = farkas(A, b, rs, n)
    if y is None:
        raise ValueError("the rows are feasible: not an infeasible subsystem")
    pts: list[list[F]] = []
    for r in rs:
        x = point(A, b, [i for i in rs if i != r], n)
        if x is None:
            raise ValueError(f"row {r} is redundant: the set without it is still infeasible (not minimal)")
        pts.append(x)
    return y, pts


def all_iis(A: Sequence[Sequence[F]], b: Sequence[F]) -> list[list[int]]:
    """Every IIS, by brute force over all row subsets (small m only; for tests and sidecars)."""
    m, n = len(A), len(A[0])
    if m > 12:
        raise ValueError("all_iis is exponential; m <= 12 only")
    inf = {s for s in range(1 << m) if point(A, b, [i for i in range(m) if s >> i & 1], n) is None}
    out = [s for s in inf if all(s & ~(1 << i) not in inf for i in range(m) if s >> i & 1)]
    return sorted([i for i in range(m) if s >> i & 1] for s in out)
