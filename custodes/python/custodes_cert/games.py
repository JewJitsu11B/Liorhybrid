"""Finite strategic games (untrusted producer for the F2 certificate kinds).

A game is `s` (player i has s[i] >= 1 pure strategies) and `u` (one flat payoff table per player, indexed
by the mixed-radix index of a profile: player 0 most significant, the last player fastest, the order of
`itertools.product`). Payoffs are exact rationals. This matches `Custodes.Games.ofTable` in
lean/Custodes/Games/Normal.lean.

Producers:
    pure_nash          the first pure equilibrium in index order, or None
    is_pure_nash       a profile has no profitable unilateral deviation
    mixed_nash_2p      a rational mixed equilibrium of a two-player game, by support enumeration, each
                       support pair decided exactly by custodes_cert.lp (so degenerate games are covered)
    regret             the largest gain any player gets from a pure deviation (the least epsilon)
    margin             the best margin by which a mixture beats a strategy everywhere (LP max delta)
    dominating_mixture a mixture strictly dominating a strategy (margin > 0), or None
    best_response_belief  Pearce's dual: a belief over the others' profiles to which a strategy is a
                       best response, or None (then the strategy is strictly dominated)
    pareto_dominator   a pure outcome Pareto-dominating a profile, or None
    welfare            the sum of all payoffs at a profile
    correlated_eq      a correlated equilibrium maximizing total payoff (an LP over joint distributions)
    zero_sum_value     the value of a two-player zero-sum game and an optimal pair
    interval_verdict   accept / reject / abstain for a pure profile of an interval game, with witnesses

Nothing here is trusted: every certificate it produces is checked by the Lean kernel and re-checked by
code that shares nothing with this module.
"""
from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from fractions import Fraction as F

from . import lp

Profile = tuple[int, ...]
Table = list[list[F]]


def index(s: Sequence[int], p: Sequence[int]) -> int:
    acc = 0
    for k, x in zip(s, p, strict=True):
        acc = acc * k + x
    return acc


def profiles(s: Sequence[int]) -> Iterator[Profile]:
    return itertools.product(*(range(k) for k in s))


def update(p: Sequence[int], i: int, a: int) -> Profile:
    q = list(p)
    q[i] = a
    return tuple(q)


def pay(s: Sequence[int], u: Table, i: int, p: Sequence[int]) -> F:
    return u[i][index(s, p)]


def is_pure_nash(s: Sequence[int], u: Table, p: Sequence[int]) -> bool:
    return all(pay(s, u, i, update(p, i, a)) <= pay(s, u, i, p) for i in range(len(s)) for a in range(s[i]))


def pure_nash(s: Sequence[int], u: Table) -> Profile | None:
    return next((p for p in profiles(s) if is_pure_nash(s, u, p)), None)


def expected(s: Sequence[int], u: Table, sigma: Sequence[Sequence[F]], i: int) -> F:
    total = F(0)
    for p in profiles(s):
        w = F(1)
        for j, x in enumerate(p):
            w *= sigma[j][x]
        total += w * pay(s, u, i, p)
    return total


def dirac(n: int, a: int) -> list[F]:
    return [F(1) if b == a else F(0) for b in range(n)]


def regret(s: Sequence[int], u: Table, sigma: Sequence[Sequence[F]]) -> F:
    worst = F(0)
    for i in range(len(s)):
        base = expected(s, u, sigma, i)
        for a in range(s[i]):
            dev = [list(r) for r in sigma]
            dev[i] = dirac(s[i], a)
            worst = max(worst, expected(s, u, dev, i) - base)
    return worst


def _others(s: Sequence[int], i: int) -> list[Profile]:
    """One full profile per profile of the others, with player i's coordinate set to 0."""
    return [p for p in profiles(s) if p[i] == 0]


def margin(s: Sequence[int], u: Table, i: int, a: int) -> tuple[F, list[F]]:
    """The largest delta >= 0 for which some mixture mu of player i's strategies earns at least
    u_i(a, q) + delta against every profile q of the others, with such a mu. Strategy `a` is strictly
    dominated exactly when delta > 0. The LP: variables (mu_0 .. mu_{k-1}, delta) >= 0, maximize delta
    subject to u_i(a, q) + delta - sum_b mu_b u_i(b, q) <= 0 for every q, and sum mu = 1. The point
    mu = a, delta = 0 is feasible, and delta is at most the largest payoff gap, so it is optimal."""
    k = s[i]
    A: list[list[F]] = []
    b: list[F] = []
    for q in _others(s, i):
        A.append([-pay(s, u, i, update(q, i, c)) for c in range(k)] + [F(1)])
        b.append(-pay(s, u, i, update(q, i, a)))
    A.append([F(1)] * k + [F(0)])
    b.append(F(1))
    A.append([F(-1)] * k + [F(0)])
    b.append(F(-1))
    res = lp.solve(A, b, [F(0)] * k + [F(1)])
    assert res[0] == "optimal"
    return res[3], res[1][:k]


def dominating_mixture(s: Sequence[int], u: Table, i: int, a: int) -> list[F] | None:
    """A mixture strictly dominating strategy `a` of player i, or None."""
    delta, mu = margin(s, u, i, a)
    return mu if delta > 0 else None


def _cone_point(G: Sequence[Sequence[F]], n: int) -> list[F] | None:
    """A point x >= 0 with sum x = 1 and G x <= 0, or None. The cone {x >= 0, G x <= 0} contains a nonzero
    point exactly when  max sum x  subject to  G x <= 0, sum x <= 1  is 1 (scale any nonzero point to sum 1),
    and otherwise that maximum is 0."""
    A = [list(r) for r in G] + [[F(1)] * n]
    b = [F(0)] * len(G) + [F(1)]
    res = lp.solve(A, b, [F(1)] * n)
    assert res[0] == "optimal"
    return res[1] if res[3] == 1 else None


def best_response_belief(s: Sequence[int], u: Table, i: int, a: int) -> list[F] | None:
    """A belief over the others' profiles (as a full-profile list, zero off player i's coordinate 0) under
    which `a` earns at least as much as every other strategy of player i."""
    qs = _others(s, i)
    G = [[pay(s, u, i, update(q, i, c)) - pay(s, u, i, update(q, i, a)) for q in qs] for c in range(s[i])]
    w = _cone_point(G, len(qs))
    if w is None:
        return None
    beta = [F(0)] * len(list(profiles(s)))
    for t, q in enumerate(qs):
        beta[index(s, q)] = w[t]
    return beta


def indifferent(s: Sequence[int], u: Table, me: int, S_me: Sequence[int], S_other: Sequence[int]) -> list[F] | None:
    """Two players. A mixture of the other player, supported in S_other, under which every strategy of `me`
    in S_me earns the same payoff and none earns more, or None. S_me must be nonempty."""
    n = s[1 - me]
    top = S_me[0]

    def gain(a: int, c: int) -> list[F]:
        """payoff(a) - payoff(c) against each pure strategy of S_other."""
        return [pay(s, u, me, (a, j) if me == 0 else (j, a)) - pay(s, u, me, (c, j) if me == 0 else (j, c))
                for j in S_other]

    G = [gain(a, top) for a in range(s[me]) if a != top] + [gain(top, a) for a in S_me if a != top]
    w = _cone_point(G, len(S_other))
    if w is None:
        return None
    y = [F(0)] * n
    for t, j in enumerate(S_other):
        y[j] = w[t]
    return y


def mixed_nash_2p(s: Sequence[int], u: Table) -> list[list[F]] | None:
    """A rational mixed equilibrium of a two-player game: smallest supports first."""
    if len(s) != 2:
        raise ValueError("the mixed-equilibrium producer handles two players only (with three or more, every "
                         "equilibrium may be irrational; certify an epsilon-equilibrium instead)")

    def supports(k: int) -> list[tuple[int, ...]]:
        return [c for r in range(1, k + 1) for c in itertools.combinations(range(k), r)]

    pairs = sorted(itertools.product(supports(s[0]), supports(s[1])), key=lambda t: (len(t[0]) + len(t[1]), t))
    for S0, S1 in pairs:
        y = indifferent(s, u, 0, S0, S1)       # player 1's mixture, making player 0 indifferent on S0
        if y is None:
            continue
        x = indifferent(s, u, 1, S1, S0)       # player 0's mixture, making player 1 indifferent on S1
        if x is not None:
            return [x, y]
    return None


def pareto_dominates(s: Sequence[int], u: Table, q: Sequence[int], p: Sequence[int]) -> bool:
    n = len(s)
    return all(pay(s, u, i, p) <= pay(s, u, i, q) for i in range(n)) and \
        any(pay(s, u, i, p) < pay(s, u, i, q) for i in range(n))


def pareto_dominator(s: Sequence[int], u: Table, p: Sequence[int]) -> Profile | None:
    return next((q for q in profiles(s) if pareto_dominates(s, u, q, p)), None)


def welfare(s: Sequence[int], u: Table, p: Sequence[int]) -> F:
    """The sum of every player's payoff at profile p."""
    total = F(0)
    for i in range(len(s)):
        total += pay(s, u, i, p)
    return total


def incentive_gain(s: Sequence[int], u: Table, pi: Sequence[F], i: int, a: int, a2: int) -> F:
    """Player i, told to play a, switches to a2: the gain summed over the profiles the mediator can draw."""
    return sum((pi[index(s, p)] * (pay(s, u, i, update(p, i, a2)) - pay(s, u, i, p))
                for p in profiles(s) if p[i] == a), F(0))


def is_correlated(s: Sequence[int], u: Table, pi: Sequence[F]) -> bool:
    return all(x >= 0 for x in pi) and sum(pi, F(0)) == 1 and all(
        incentive_gain(s, u, pi, i, a, a2) <= 0 for i in range(len(s)) for a in range(s[i]) for a2 in range(s[i]))


def correlated_eq(s: Sequence[int], u: Table) -> list[F]:
    """A correlated equilibrium maximizing the sum of all payoffs. One always exists (every Nash
    equilibrium gives one), so the LP is feasible and, over a bounded simplex, optimal."""
    ps = list(profiles(s))
    A: list[list[F]] = []
    b: list[F] = []
    for i in range(len(s)):
        for a in range(s[i]):
            for a2 in range(s[i]):
                if a2 != a:
                    A.append([(pay(s, u, i, update(p, i, a2)) - pay(s, u, i, p)) if p[i] == a else F(0) for p in ps])
                    b.append(F(0))
    A.append([F(1)] * len(ps))
    b.append(F(1))
    A.append([F(-1)] * len(ps))
    b.append(F(-1))
    res = lp.solve(A, b, [welfare(s, u, p) for p in ps])
    assert res[0] == "optimal"
    return res[1]


def zero_sum_value(s: Sequence[int], u: Table) -> tuple[F, list[list[F]]]:
    """In a two-player zero-sum game every Nash equilibrium is an optimal pair, and the value is what it
    pays player 0."""
    if len(s) != 2 or any(u[1][k] != -u[0][k] for k in range(len(u[0]))):
        raise ValueError("not a two-player zero-sum game")
    sig = mixed_nash_2p(s, u)
    assert sig is not None
    return expected(s, u, sig, 0), sig


def interval_verdict(s: Sequence[int], lo: Table, hi: Table, p: Sequence[int]) \
        -> tuple[str, Table | None, Table | None]:
    """("accept", None, None), ("reject", None, None) or ("abstain", u_yes, u_no). Entries vary
    independently, so the extreme tables decide: u_yes puts p at hi and every deviation at lo, u_no puts p
    at lo and every deviation at hi."""
    k = index(s, p)
    devs = [(i, index(s, update(p, i, a))) for i in range(len(s)) for a in range(s[i]) if a != p[i]]
    if all(hi[i][d] <= lo[i][k] for i, d in devs):
        return "accept", None, None
    if any(lo[i][d] > hi[i][k] for i, d in devs):
        return "reject", None, None
    uy = [list(r) for r in lo]
    un = [list(r) for r in hi]
    for i in range(len(s)):
        uy[i][k] = hi[i][k]
        un[i][k] = lo[i][k]
    return "abstain", uy, un
