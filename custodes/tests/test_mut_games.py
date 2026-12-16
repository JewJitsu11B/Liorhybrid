"""Mutation-killing tests for custodes_cert/games.py, the untrusted producers behind the F2 certificates.

The producers are not trusted (the Lean kernel checks what they emit), but a producer that silently returns a
wrong witness makes F2 refuse correct claims, so its behaviour is pinned: exact results on textbook games, the
defining conditions of every result on seeded random games (checked here by code written for the test), and a
golden hash of everything the producers return on those games."""
from __future__ import annotations

import hashlib
import itertools
import random
import sys
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import games  # noqa: E402

Table = list[list[F]]
GOLDEN = "dc9e78c9648e4474b6d906d2bc736b31483939826f2a3b3b7a0484bfa67c0888"


def q(*v: object) -> list[F]:
    return [F(str(x)) for x in v]


PD: tuple[list[int], Table] = ([2, 2], [q(3, 0, 5, 1), q(3, 5, 0, 1)])
MP: tuple[list[int], Table] = ([2, 2], [q(1, -1, -1, 1), q(-1, 1, 1, -1)])
RPS: tuple[list[int], Table] = ([3, 3], [q(0, -1, 1, 1, 0, -1, -1, 1, 0), q(0, 1, -1, -1, 0, 1, 1, -1, 0)])
SH: tuple[list[int], Table] = ([2, 2], [q(4, 0, 3, 3), q(4, 3, 0, 3)])
BOS: tuple[list[int], Table] = ([2, 2], [q(2, 0, 0, 1), q(1, 0, 0, 2)])
MIXDOM: tuple[list[int], Table] = ([3, 2], [q(3, 0, 1, 1, 0, 3), q(0, 0, 0, 0, 0, 0)])
MIXUNDOM: tuple[list[int], Table] = ([3, 2], [q(3, 0, 2, 2, 0, 3), q(0, 0, 0, 0, 0, 0)])


# ---------- independent helpers (written for the test, not taken from games.py) ----------

def table_pay(s: Sequence[int], u: Table, i: int, p: Sequence[int]) -> F:
    k = 0
    for n, x in zip(s, p, strict=True):
        k = k * n + x
    return u[i][k]


def mix_value(s: Sequence[int], u: Table, sig: Sequence[Sequence[F]], i: int) -> F:
    tot = F(0)
    for p in itertools.product(*(range(n) for n in s)):
        w = F(1)
        for j, x in enumerate(p):
            w *= sig[j][x]
        tot += w * table_pay(s, u, i, p)
    return tot


def is_dist(v: Sequence[F]) -> bool:
    return all(x >= 0 for x in v) and sum(v, F(0)) == 1


def best_gain(s: Sequence[int], u: Table, sig: Sequence[Sequence[F]]) -> F:
    g = F(0)
    for i in range(len(s)):
        base = mix_value(s, u, sig, i)
        for a in range(s[i]):
            dev = [list(r) for r in sig]
            dev[i] = [F(int(b == a)) for b in range(s[i])]
            g = max(g, mix_value(s, u, dev, i) - base)
    return g


def others(s: Sequence[int], i: int) -> list[tuple[int, ...]]:
    return [p for p in itertools.product(*(range(n) for n in s)) if p[i] == 0]


def with_(p: Sequence[int], i: int, a: int) -> tuple[int, ...]:
    return tuple(a if j == i else x for j, x in enumerate(p))


def dominates(s: Sequence[int], u: Table, i: int, a: int, mu: Sequence[F]) -> bool:
    return len(mu) == s[i] and is_dist(mu) and all(
        table_pay(s, u, i, with_(o, i, a)) < sum((mu[b] * table_pay(s, u, i, with_(o, i, b)) for b in range(s[i])), F(0))
        for o in others(s, i))


def best_response_to(s: Sequence[int], u: Table, i: int, a: int, beta: Sequence[F]) -> bool:
    profs = list(itertools.product(*(range(n) for n in s)))
    if len(beta) != len(profs) or not is_dist(beta):
        return False
    def ev(b: int) -> F:
        return sum((w * table_pay(s, u, i, with_(p, i, b)) for p, w in zip(profs, beta)), F(0))
    return all(ev(b) <= ev(a) for b in range(s[i]))


def rand_game(rng: random.Random, s: list[int]) -> Table:
    n = 1
    for k in s:
        n *= k
    return [[F(rng.randint(-4, 4)) for _ in range(n)] for _ in s]


# ---------- exact results on textbook games ----------

def test_index_and_profiles() -> None:
    s = [2, 3, 2]
    assert [games.index(s, p) for p in games.profiles(s)] == list(range(12))
    assert games.index([2, 3], (1, 2)) == 5
    assert games.index([3], (2,)) == 2
    with pytest.raises(ValueError):
        games.index([2, 2], (1,))
    with pytest.raises(ValueError):
        games.index([2], (1, 0))
    assert list(games.profiles([1, 2])) == [(0, 0), (0, 1)]
    assert games.update((0, 1, 1), 1, 0) == (0, 0, 1)
    assert games.pay(*PD, 1, (0, 1)) == 5
    assert games.pay(*PD, 0, (1, 0)) == 5
    assert games.dirac(3, 1) == [0, 1, 0]


def test_pure_equilibria() -> None:
    assert games.pure_nash(*PD) == (1, 1)
    assert games.is_pure_nash(*PD, (1, 1))
    assert not games.is_pure_nash(*PD, (0, 0))
    assert not games.is_pure_nash(*PD, (0, 1))
    assert games.pure_nash(*MP) is None
    assert games.pure_nash(*SH) == (0, 0)        # the first in index order
    assert games.is_pure_nash(*SH, (1, 1))
    assert games.is_pure_nash([1], [q(7)], (0,))  # a one-strategy player is always at equilibrium
    # a tie is not a profitable deviation
    assert games.is_pure_nash([2], [q(1, 1)], (0,)) and games.is_pure_nash([2], [q(1, 1)], (1,))


def test_expected_and_regret() -> None:
    half = [q("1/2", "1/2"), q("1/2", "1/2")]
    assert games.expected(*MP, half, 0) == 0
    assert games.expected(*PD, [q(1, 0), q("1/2", "1/2")], 0) == F(3, 2)
    assert games.expected(*PD, [q(1, 0), q("1/2", "1/2")], 1) == 4
    assert games.regret(*MP, half) == 0
    assert games.regret(*MP, [q("2/3", "1/3"), q("1/2", "1/2")]) == F(1, 3)
    skew = [q("1/2", "1/4", "1/4"), q("1/2", "1/4", "1/4")]
    assert games.regret(*RPS, skew) == F(1, 4)
    assert games.regret(*PD, [q(0, 1), q(0, 1)]) == 0
    assert games.regret(*PD, [q(1, 0), q(1, 0)]) == 2


def test_dominance() -> None:
    mu = games.dominating_mixture(*PD, 0, 0)
    assert mu is not None and dominates(*PD, 0, 0, mu)
    assert games.dominating_mixture(*PD, 0, 1) is None
    assert games.dominating_mixture(*PD, 1, 0) is not None
    mm = games.dominating_mixture(*MIXDOM, 0, 1)
    assert mm == q("1/2", 0, "1/2")
    assert games.dominating_mixture(*MIXUNDOM, 0, 1) is None
    assert games.dominating_mixture(*MIXDOM, 0, 0) is None
    # weak dominance is not strict: a duplicated strategy is not strictly dominated
    assert games.dominating_mixture([2, 1], [q(1, 1), q(0, 0)], 0, 0) is None


def test_margin() -> None:
    # the best margin is pinned exactly: a rescaled row or objective of the LP changes it
    assert games.margin(*PD, 0, 0) == (F(1), q(0, 1))
    assert games.margin(*PD, 1, 0) == (F(1), q(0, 1))
    assert games.margin(*PD, 0, 1) == (F(0), q(0, 1))          # undominated: the strategy itself, margin 0
    assert games.margin(*MIXDOM, 0, 1) == (F(1, 2), q("1/2", 0, "1/2"))
    assert games.margin(*MIXUNDOM, 0, 1) == (F(0), q(0, 1, 0))
    assert games.margin(*MIXDOM, 0, 0) == (F(0), q(1, 0, 0))
    big = ([2, 1], [q(10, 3), q(0, 0)])
    assert games.margin(*big, 0, 1) == (F(7), q(1, 0))


def test_indifference() -> None:
    assert games.indifferent(*BOS, 0, (0, 1), (0, 1)) == q("1/3", "2/3")
    assert games.indifferent(*BOS, 1, (0, 1), (0, 1)) == q("2/3", "1/3")
    assert games.indifferent(*BOS, 0, (0,), (0,)) == q(1, 0)
    assert games.indifferent(*BOS, 0, (0,), (1,)) is None      # against player 1's 1, player 0 prefers 1
    assert games.indifferent(*BOS, 0, (1,), (1,)) == q(0, 1)
    assert games.indifferent(*RPS, 1, (0, 1, 2), (0, 1, 2)) == q("1/3", "1/3", "1/3")
    assert games.indifferent(*PD, 0, (0,), (0, 1)) is None     # cooperating is never a best reply
    with pytest.raises(IndexError):
        games.indifferent(*BOS, 0, (), (0, 1))


def test_beliefs() -> None:
    b = games.best_response_belief(*PD, 0, 1)
    assert b is not None and best_response_to(*PD, 0, 1, b)
    assert b == q(1, 0, 0, 0)                           # zero off player 0's coordinate 0
    assert games.best_response_belief(*PD, 0, 0) is None
    bu = games.best_response_belief(*MIXUNDOM, 0, 1)
    assert bu is not None and best_response_to(*MIXUNDOM, 0, 1, bu)
    assert bu == q("2/3", "1/3", 0, 0, 0, 0)          # a vertex of the belief polytope, pinned
    assert games.best_response_belief(*MIXDOM, 0, 1) is None
    bc = games.best_response_belief(*PD, 1, 1)
    assert bc is not None and best_response_to(*PD, 1, 1, bc)
    assert bc == q(1, 0, 0, 0)                          # zero off player 1's coordinate 0


def test_mixed() -> None:
    assert games.mixed_nash_2p(*MP) == [q("1/2", "1/2"), q("1/2", "1/2")]
    assert games.mixed_nash_2p(*RPS) == [q("1/3", "1/3", "1/3")] * 2
    assert games.mixed_nash_2p(*BOS) == [q(1, 0), q(1, 0)]        # smallest supports first
    assert games.mixed_nash_2p(*PD) == [q(0, 1), q(0, 1)]
    with pytest.raises(ValueError) as e:
        games.mixed_nash_2p([2, 2, 2], [q(*[0] * 8)] * 3)
    assert str(e.value) == ("the mixed-equilibrium producer handles two players only (with three or more, every "
                            "equilibrium may be irrational; certify an epsilon-equilibrium instead)")


def test_pareto() -> None:
    assert games.pareto_dominates(*PD, (0, 0), (1, 1))
    assert not games.pareto_dominates(*PD, (1, 1), (0, 0))
    assert not games.pareto_dominates(*PD, (0, 0), (0, 0))       # strictly better for someone
    assert not games.pareto_dominates(*PD, (1, 0), (0, 0))       # worse for player 1
    assert games.pareto_dominator(*PD, (1, 1)) == (0, 0)
    assert games.pareto_dominator(*PD, (0, 0)) is None
    assert games.pareto_dominator(*PD, (0, 1)) is None
    assert games.pareto_dominates([2], [q(1, 1)], (1,), (0,)) is False   # a tie for the only player


# ---------- defining conditions on seeded random games, and a golden pin ----------

def test_random_games() -> None:
    rng = random.Random(11)
    log: list[str] = []
    for _ in range(120):
        s = [rng.randint(1, 3), rng.randint(1, 3)]
        u = rand_game(rng, s)
        p = games.pure_nash(s, u)
        brute = [x for x in itertools.product(*(range(k) for k in s))
                 if all(table_pay(s, u, i, with_(x, i, a)) <= table_pay(s, u, i, x) for i in range(2) for a in range(s[i]))]
        assert p == (brute[0] if brute else None)
        sig = games.mixed_nash_2p(s, u)
        assert sig is not None, "every finite two-player game has an equilibrium"
        assert all(is_dist(r) for r in sig) and best_gain(s, u, sig) == 0
        for i in range(2):
            for a in range(s[i]):
                mu = games.dominating_mixture(s, u, i, a)
                beta = games.best_response_belief(s, u, i, a)
                assert (mu is None) != (beta is None), "Pearce: exactly one of the two exists"
                assert mu is None or dominates(s, u, i, a, mu)
                assert beta is None or best_response_to(s, u, i, a, beta)
                log.append(f"{mu}|{beta}")
        for x in itertools.product(*(range(k) for k in s)):
            d = games.pareto_dominator(s, u, x)
            assert d is None or games.pareto_dominates(s, u, d, x)
            log.append(str(d))
        log.append(f"{p}|{sig}|{games.regret(s, u, [[F(1, k)] * k for k in s])}")
    h = hashlib.sha256("\n".join(log).encode()).hexdigest()
    assert h == GOLDEN, h


# ---------- F2, continued: correlated equilibria, zero-sum value, interval games ----------
CHICKEN: tuple[list[int], Table] = ([2, 2], [q(0, 7, 2, 6), q(0, 2, 7, 6)])
ZS: tuple[list[int], Table] = ([2, 2], [q(2, -1, -1, 1), q(-2, 1, 1, -1)])
PDI_LO: Table = [q(3, 0, 2, 1), q(3, 2, 0, 1)]
PDI_HI: Table = [q(3, 0, 4, 1), q(3, 4, 0, 1)]
PDJ_LO: Table = [q(3, 0, 4, 1), q(3, 4, 0, 1)]
PDJ_HI: Table = [q(3, 0, 5, 1), q(3, 5, 0, 1)]


def test_incentive_gain_exact() -> None:
    s, u = CHICKEN
    coin = [F(1, 2), F(0), F(0), F(1, 2)]
    # told to dare, player 0 knows the other dares: switching to chicken gains 1/2 * (2 - 0)
    assert games.incentive_gain(s, u, coin, 0, 0, 1) == F(1)
    assert games.incentive_gain(s, u, coin, 0, 1, 0) == F(1, 2) * (F(7) - F(6))
    assert games.incentive_gain(s, u, coin, 0, 0, 0) == 0
    # an action the player does not have is drawn with probability 0: the gain is the Fraction 0, as annotated
    got = games.incentive_gain(s, u, coin, 0, 2, 0)
    assert got == 0 and type(got) is F


def test_welfare_exact() -> None:
    s, u = CHICKEN
    assert [games.welfare(s, u, p) for p in games.profiles(s)] == [F(0), F(9), F(9), F(12)]
    assert type(games.welfare(s, u, [0, 0])) is F
    assert games.welfare(*PD, [0, 1]) == F(5)


def test_is_correlated() -> None:
    s, u = CHICKEN
    assert games.is_correlated(s, u, [F(0), F(1, 3), F(1, 3), F(1, 3)])
    assert not games.is_correlated(s, u, [F(1, 2), F(0), F(0), F(1, 2)])
    assert not games.is_correlated(s, u, [F(0), F(1, 3), F(1, 3), F(1, 2)])      # not a distribution
    assert not games.is_correlated(s, u, [F(-1), F(1), F(1), F(0)])              # negative mass
    # every pure Nash equilibrium is a correlated one
    assert games.is_correlated(s, u, [F(0), F(1), F(0), F(0)])


def test_correlated_eq_is_correlated_and_beats_aumann() -> None:
    s, u = CHICKEN
    pi = games.correlated_eq(s, u)
    assert games.is_correlated(s, u, pi)
    welfare = sum((x * (u[0][k] + u[1][k]) for k, x in enumerate(pi)), F(0))
    assert welfare >= F(10)       # Aumann's 1/3-1/3-1/3 distribution gives 10; the LP maximizes welfare
    for g in (PD, MP, RPS, BOS, SH):
        assert games.is_correlated(g[0], g[1], games.correlated_eq(*g))


def test_zero_sum_value_exact() -> None:
    v, sig = games.zero_sum_value(*ZS)
    assert v == F(1, 5)
    assert sig == [[F(2, 5), F(3, 5)], [F(2, 5), F(3, 5)]]
    v, sig = games.zero_sum_value(*MP)
    assert v == 0 and sig == [[F(1, 2), F(1, 2)], [F(1, 2), F(1, 2)]]
    v, _ = games.zero_sum_value(*RPS)
    assert v == 0
    with pytest.raises(ValueError, match="^not a two-player zero-sum game$"):
        games.zero_sum_value(*PD)
    with pytest.raises(ValueError, match="^not a two-player zero-sum game$"):
        games.zero_sum_value([2, 2, 2], [q(*[0] * 8)] * 3)


def test_interval_verdict_exact() -> None:
    s = [2, 2]
    assert games.interval_verdict(s, PDI_LO, PDI_HI, [1, 1]) == ("accept", None, None)
    assert games.interval_verdict(s, PDJ_LO, PDJ_HI, [0, 0]) == ("reject", None, None)
    got, uy, un = games.interval_verdict(s, PDI_LO, PDI_HI, [0, 0])
    assert got == "abstain"
    assert uy == [q(3, 0, 2, 1), q(3, 2, 0, 1)]
    assert un == [q(3, 0, 4, 1), q(3, 4, 0, 1)]
    # the witnesses lie in the box and go each way
    for t, eq in ((uy, True), (un, False)):
        assert t is not None
        assert all(lo <= x <= hi for tr, lr, hr in zip(t, PDI_LO, PDI_HI) for x, lo, hi in zip(tr, lr, hr))
        assert games.is_pure_nash(s, t, [0, 0]) == eq


def test_interval_ties_accept() -> None:
    # a deviation that pays exactly as much is not profitable: a point box at a tie is ACCEPT
    s = [2, 2]
    tie = [q(3, 0, 3, 1), q(3, 3, 0, 1)]
    assert games.interval_verdict(s, tie, tie, [0, 0]) == ("accept", None, None)
    # widening the tie upward by any amount leaves the box undecided
    up = [q(3, 0, 4, 1), q(3, 4, 0, 1)]
    assert games.interval_verdict(s, tie, up, [0, 0])[0] == "abstain"
