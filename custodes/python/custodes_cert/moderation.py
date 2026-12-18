"""Moderation by strata (untrusted producer for the F4 certificate kinds).

A stratum is a finite Lawvere space on points 0 .. n-1, given by its distance table `d` (an exact rational,
or None for infinity), and observations: the value `vals[a]` at the point `pts[a]`. The Kan bounds at a
point x are

    L(x) = max_a  vals[a] - d(x, pts[a])     (truncated at 0; minus infinity gives 0)
    U(x) = min_a  vals[a] + d(pts[a], x)     (None when every term is infinite)

as in lean/Custodes/Inference/KanBounds.lean. The verdicts follow lean/Custodes/Inference/Moderation.lean:

    conditional effect  accept iff tau < L(x), reject iff U(x) < tau, abstain otherwise
    contrast            accept iff U2(x) + tau < L1(x), reject iff U1(x) < L2(x) + tau, abstain otherwise

Strict inequalities only, so a bound exactly at the threshold abstains.

Producers:
    metric_ok      zero diagonal, nonnegative, triangle inequality in [0, inf]
    consistent     vals[a] <= vals[b] + d(pts[b], pts[a]) for every pair
    bounds         (L(x), U(x)) exactly
    cond_verdict   "accept" / "reject" / "abstain" from the bounds
    contrast_verdict

Nothing here is trusted: every certificate it produces is checked by the Lean kernel and re-checked by
python/check_kan_bounds.py, which shares no code with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction as F

Ext = F | None            # a value in [0, inf]: None is infinity
Dist = list[list[Ext]]


def ext_add(a: Ext, b: Ext) -> Ext:
    return None if a is None or b is None else a + b


def ext_le(a: Ext, b: Ext) -> bool:
    if b is None:
        return True
    return a is not None and a <= b


def ext_lt(a: Ext, b: Ext) -> bool:
    if a is None:
        return False
    return b is None or a < b


def metric_ok(d: Dist) -> bool:
    n = len(d)
    if any(len(r) != n for r in d):
        return False
    if any(d[x][x] != 0 for x in range(n)):
        return False
    if any(v is not None and v < 0 for r in d for v in r):
        return False
    return all(ext_le(d[x][z], ext_add(d[x][y], d[y][z])) for x in range(n) for y in range(n) for z in range(n))


def consistent(d: Dist, pts: Sequence[int], vals: Sequence[F]) -> bool:
    return all(ext_le(vals[a], ext_add(vals[b], d[pts[b]][pts[a]]))
               for a in range(len(pts)) for b in range(len(pts)))


def low_term(v: F, dist: Ext) -> F:
    return F(0) if dist is None else max(v - dist, F(0))


def bounds(d: Dist, pts: Sequence[int], vals: Sequence[F], x: int) -> tuple[F, Ext]:
    lo = max(low_term(vals[a], d[x][pts[a]]) for a in range(len(pts)))
    ups = [ext_add(vals[a], d[pts[a]][x]) for a in range(len(pts))]
    fin = [u for u in ups if u is not None]
    return lo, (min(fin) if fin else None)


def cond_verdict(lo: F, up: Ext, tau: F) -> str:
    if tau < lo:
        return "accept"
    if ext_lt(up, tau):
        return "reject"
    return "abstain"


def contrast_verdict(l1: F, u1: Ext, l2: F, u2: Ext, tau: F) -> str:
    if ext_lt(ext_add(u2, tau), l1):
        return "accept"
    if ext_lt(u1, l2 + tau):
        return "reject"
    return "abstain"
