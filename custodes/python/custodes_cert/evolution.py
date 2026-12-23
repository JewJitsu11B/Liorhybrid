"""Evolutionary stability and exact potentials (untrusted producer for the F2-evo certificate kinds).

Stability is about a symmetric game: `A[a][b]` is what strategy `a` earns against `b`, for both players. A mixture `x` is
evolutionarily stable if every other mixture `y` earns less against `x`, or as much against `x` and less than `x` against `y`
itself (Custodes.Games.IsESS, lean/Custodes/Games/Evolution.lean). With `z = y - x` the second comparison is

    earn(x, y) - earn(y, y) = - z A z ,

so it depends on the direction `z` alone. On the best replies `B = [o, r_1, ..]` the numbers `- z A z` are the quadratic form of
`tangent(A, B)` in the directions `e_(r_i) - e_o`. If that matrix is `L diag(d) L^T` with positive `d`, then `x` is stable; the
converse fails, because a population that plays `x` can only be left towards strategies it does not use, not away from them.

Potentials are about any finite game with the payoff tables of custodes_cert.games: a function of the profile that changes by
exactly what the deviating player gains (Custodes.Games.IsExactPotential, lean/Custodes/Games/Potential.lean).

Producers:
    stability   Stable (with the witness), Refuted (with a mixture that enters) or Undecided (with the reason)
    potential   the potential with a given value at the first profile, or None
    bad_loop    two players' changes there and back whose gains do not add up to 0, or None

Nothing here is trusted: every certificate it produces is checked by the Lean kernel and re-checked by
python/check_evolution.py, which shares no code with this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as F

from . import games

Mat = list[list[F]]
UNDECIDED = "x is a best reply, the tangent matrix is not positive definite"


@dataclass(frozen=True)
class Stable:
    B: list[int]        # the best replies to x, in increasing order
    L: Mat              # tangent(A, B) = L diag(dv) L^T
    dv: list[F]


@dataclass(frozen=True)
class Refuted:
    y: list[F]


@dataclass(frozen=True)
class Undecided:
    why: str


@dataclass(frozen=True)
class Loop:
    p: list[int]
    i: int
    a: int
    j: int
    b: int


def is_dist(x: Sequence[F]) -> bool:
    return min(x) >= 0 and sum(x) == 1


def replies(A: Mat, x: Sequence[F]) -> list[F]:
    """What each strategy earns against x."""
    return [F(sum(a * t for a, t in zip(row, x, strict=True))) for row in A]


def earn(A: Mat, x: Sequence[F], y: Sequence[F]) -> F:
    """What x earns against y."""
    return F(sum(s * t for s, t in zip(x, replies(A, y), strict=True)))


def refutes(A: Mat, x: Sequence[F], y: Sequence[F]) -> bool:
    """y earns more than x against x, or as much against x and at least as much against y itself."""
    there, own = earn(A, y, x), earn(A, x, x)
    return there > own or (there == own and earn(A, y, y) >= earn(A, x, y))


def tangent(A: Mat, B: Sequence[int]) -> Mat:
    """Minus the symmetric part of A in the directions e_(B[k + 1]) - e_(B[0])."""
    o = B[0]

    def form(i: int, j: int) -> F:
        return A[i][j] - A[i][o] - A[o][j] + A[o][o]
    return [[-(form(i, j) + form(j, i)) / 2 for j in B[1:]] for i in B[1:]]


def factor(M: Mat) -> tuple[Mat, list[F]] | list[F]:
    """(L, d) with M = L diag(d) L^T, L unit lower triangular and d positive; or a direction w that is not 0 with
    w M w <= 0, so that M is not positive definite."""
    n = len(M)
    L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    d: list[F] = []
    for j in range(n):
        pivot = M[j][j] - sum(L[j][k] ** 2 * d[k] for k in range(j))
        if pivot <= 0:      # w with L^T w = e_j on the first j + 1 rows: then w M w = pivot
            w = [F(int(i == j)) for i in range(n)]
            for i in reversed(range(j)):
                w[i] -= sum(L[k][i] * w[k] for k in range(i + 1, j + 1))
            return w
        d.append(pivot)
        for i in range(j + 1, n):
            L[i][j] = (M[i][j] - sum(L[i][k] * d[k] * L[j][k] for k in range(j))) / pivot
    return L, d


def moved(x: Sequence[F], z: Sequence[F]) -> list[F]:
    """x + t z for the largest t up to 1 with no negative entry; x itself if z leaves a 0 of x at once. z adds up to 0."""
    t = min([F(1), *(-a / b for a, b in zip(x, z, strict=True) if b < 0)])
    return [a + t * b for a, b in zip(x, z)]


def pure(n: int, a: int) -> list[F]:
    return [F(int(i == a)) for i in range(n)]


def stability(A: Mat, x: Sequence[F]) -> Stable | Refuted | Undecided:
    """Whether the mixture x is stable. It is undecided only if x is a best reply to itself that uses fewer strategies than
    earn as much, the tangent matrix is not positive definite, and neither a single strategy nor the direction that shows
    this gives a mixture that enters: such a direction may point away from a strategy that x does not use."""
    n, against = len(A), replies(A, x)
    best = max(against)
    if best > earn(A, x, x):
        return Refuted(pure(n, against.index(best)))
    B = [a for a in range(n) if against[a] == best]
    found = factor(tangent(A, B))
    if isinstance(found, tuple):
        return Stable(B, *found)
    z = [F(0)] * n
    for i, t in zip(B[1:], found):
        z[i], z[B[0]] = t, z[B[0]] - t
    for y in [*(pure(n, a) for a in B), moved(x, z), moved(x, [-t for t in z])]:
        if y != list(x) and refutes(A, x, y):
            return Refuted(y)
    return Undecided(UNDECIDED)


def gain(s: Sequence[int], u: Mat, p: Sequence[int], i: int, a: int) -> F:
    """What player i gains by changing from p[i] to a."""
    return games.pay(s, u, i, games.update(p, i, a)) - games.pay(s, u, i, p)


def is_potential(s: Sequence[int], u: Mat, pot: Sequence[F]) -> bool:
    """Whether every single change to strategy 0 agrees. Any other change is the difference of two of these."""
    return all(gain(s, u, p, i, 0) == pot[games.index(s, games.update(p, i, 0))] - pot[games.index(s, p)]
               for p in games.profiles(s) for i in range(len(s)))


def potential(s: Sequence[int], u: Mat, first: F = F(0)) -> list[F] | None:
    """The exact potential whose value at profile 0 is `first` (it is fixed up to a constant), or None. It is built along
    single changes: the last player who does not play strategy 0 went there from strategy 0."""
    pot: list[F] = []
    for p in games.profiles(s):
        mover = max((i for i in range(len(s)) if p[i]), default=None)
        if mover is None:
            pot.append(first)
        else:
            before = games.update(p, mover, 0)
            pot.append(pot[games.index(s, before)] + gain(s, u, before, mover, p[mover]))
    return pot if is_potential(s, u, pot) else None


def loop_sum(s: Sequence[int], u: Mat, loop: Loop) -> F:
    """The movers' gains on the way: i to a, j to b, i back, j back."""
    p, i, a, j, b = loop.p, loop.i, loop.a, loop.j, loop.b
    p1 = games.update(p, i, a)
    p2 = games.update(p1, j, b)
    p3 = games.update(p2, i, p[i])
    return gain(s, u, p, i, a) + gain(s, u, p1, j, b) + gain(s, u, p2, i, p[i]) + gain(s, u, p3, j, p[j])


def bad_loop(s: Sequence[int], u: Mat) -> Loop | None:
    """The first loop of two players whose gains do not add up to 0, or None. A game without a potential has one, and one that
    starts where both play strategy 0: the sum of any other loop is made of the sums of four of these."""
    for p in games.profiles(s):
        for j in range(len(s)):
            for i in range(j):
                if p[i] == p[j] == 0:
                    for a, b in games.profiles([s[i], s[j]]):
                        loop = Loop(list(p), i, a, j, b)
                        if loop_sum(s, u, loop) != 0:
                            return loop
    return None
