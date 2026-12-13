"""Core objects of the institutional stag-hunt paper, typed and runtime-checked.

Every function is pure, uses exact rationals, and carries pre/postconditions in CrossHair's
docstring syntax (``pre:`` / ``post:``).
"""
from __future__ import annotations

from fractions import Fraction
from collections.abc import Callable, Sequence

import numpy as np
from beartype import beartype
from jaxtyping import Shaped, jaxtyped

Q = Fraction
Table = Shaped[np.ndarray, "2 2"]  # payoff table indexed [own action][other action], 0 = C, 1 = D


@jaxtyped(typechecker=beartype)
def stage_table(R: Q, S: Q, T: Q, P: Q) -> Table:
    """Own-payoff table of the stag hunt."""
    return np.array([[R, S], [T, P]], dtype=object)


@jaxtyped(typechecker=beartype)
def taxed(table: Table, tau: Q) -> Table:
    """Cooperation tax: subtract tau in every cell where the player cooperates."""
    out = table.copy()
    out[0, 0] = table[0, 0] - tau
    out[0, 1] = table[0, 1] - tau
    return out


@jaxtyped(typechecker=beartype)
def uniform(table: Table, kappa: Q) -> Table:
    """Uniform participation cost."""
    return np.array([[table[a, b] - kappa for b in (0, 1)] for a in (0, 1)], dtype=object)


@jaxtyped(typechecker=beartype)
def d_strictly_dominant(table: Table) -> bool:
    """D strictly better than C against both actions of the other player."""
    return bool(table[1, 0] > table[0, 0] and table[1, 1] > table[0, 1])


@jaxtyped(typechecker=beartype)
def pure_equilibria(t1: Table, t2: Table) -> list[str]:
    """Pure Nash equilibria; t_i indexed [own][other]."""
    out: list[str] = []
    for a1 in (0, 1):
        for a2 in (0, 1):
            if t1[a1, a2] >= t1[1 - a1, a2] and t2[a2, a1] >= t2[1 - a2, a1]:
                out.append("CD"[a1] + "CD"[a2])
    return out


@beartype
def threshold(R: Q, S: Q, T: Q, P: Q, delta: Q) -> Q:
    """q_1(delta) = (P - S + delta) / M with M = R - S - T + P.

    pre: R > T >= P > S
    post: (__return__ < 1) == (delta < R - T)
    """
    return (P - S + delta) / (R - S - T + P)


@beartype
def coop_is_best_response(R: Q, S: Q, T: Q, P: Q, delta: Q, q: Q) -> bool:
    """Burdened player's C is a weak best response to cooperation probability q.

    pre: R > T >= P > S
    post: __return__ == (q >= (P - S + delta) / (R - S - T + P))
    """
    return q * (R - delta) + (1 - q) * (S - delta) >= q * T + (1 - q) * P


@beartype
def ruin_round(W: Q, per_round: Q) -> int:
    """First n >= 1 with W + n * per_round <= 0.

    pre: W > 0 and per_round < 0
    post: W + __return__ * per_round <= 0 and W + (__return__ - 1) * per_round > 0
    """
    n = 0
    w = W
    while w > 0:
        w += per_round
        n += 1
    return n


@beartype
def legibility_expectation(x0: Q, eta: Q, r: Q, steps: int) -> Q:
    """Exact E[x_steps] by enumerating the accept/reject Markov chain."""
    dist: dict[Q, Q] = {x0: Q(1)}
    for _ in range(steps):
        nd: dict[Q, Q] = {}
        for x, p in dist.items():
            pa = r * x
            for nx, pp in ((x + eta * (1 - x), pa), ((1 - eta) * x, 1 - pa)):
                if pp:
                    nd[nx] = nd.get(nx, Q(0)) + p * pp
        dist = nd
    return sum((x * p for x, p in dist.items()), Q(0))


@beartype
def gifted_rule(theta_g: Q, s: Q) -> bool:
    """Forced s-measurable ability rule (Proposition 5.3(a)).

    post: __return__ == (s >= theta_g)
    """
    return s >= theta_g


@beartype
def accommodation_rule(theta_d: Q, s: Q) -> bool:
    """Forced s-measurable disability rule (Proposition 5.3(b)).

    post: __return__ == (s <= -theta_d)
    """
    return s <= -theta_d


@beartype
def masked(theta_g: Q, theta_d: Q, a: Q, d: Q) -> bool:
    """Type receives neither service under the forced rules.

    pre: theta_g > 0 and theta_d > 0 and a >= 0 and d >= 0
    post: __return__ == (-theta_d < a - d < theta_g)
    """
    s = a - d
    return not gifted_rule(theta_g, s) and not accommodation_rule(theta_d, s)


@beartype
def residual(w: Callable[[int], Q], K: Sequence[int], t: int) -> Q:
    """Belief gap eps_t = sum_{s in K, s < t} w(t - s) / sum_{j=1}^{t-1} w(j)."""
    Wt = sum((w(j) for j in range(1, t)), Q(0))
    return sum((w(t - s) for s in K if s < t), Q(0)) / Wt


@beartype
def run_dynamics(
    m: int,
    weights: Sequence[Q],
    q1_at: Callable[[int], Q],
    q2: Q,
    hist1: Sequence[int],
    hist2: Sequence[int],
    rounds: int,
    false_report: Callable[[int], bool] = lambda t: False,
) -> tuple[list[int], list[int]]:
    """Finite-memory best response (Definition 6.1); rounds are 1-based; 1 = C, 0 = D."""
    a1, a2 = list(hist1), list(hist2)
    o1 = [0 if false_report(t + 1) else a2[t] for t in range(len(a2))]
    wbar = sum(weights, Q(0))
    for t in range(len(a1) + 1, len(a1) + rounds + 1):  # t is the 1-based round number
        b1 = sum((weights[j - 1] * o1[t - 1 - j] for j in range(1, m + 1)), Q(0)) / wbar
        b2 = sum((weights[j - 1] * a1[t - 1 - j] for j in range(1, m + 1)), Q(0)) / wbar
        a1.append(1 if b1 >= q1_at(t) else 0)
        a2.append(1 if b2 >= q2 else 0)
        o1.append(0 if false_report(t) else a2[-1])
    return a1, a2


@jaxtyped(typechecker=beartype)
def _strict_ne(t1: Table, t2: Table, a1: int, a2: int) -> bool:
    """(a1, a2) is a strict pure Nash equilibrium; t_i indexed [own][other]."""
    return bool(t1[a1, a2] > t1[1 - a1, a2] and t2[a2, a1] > t2[1 - a2, a1])


@beartype
def classify_burden(R: Q, S: Q, T: Q, P: Q, delta: Q) -> str:
    """Class of the burdened stag hunt (Proposition 7.2), computed from the payoff tables.

    pre: R > T >= P > S
    post: __return__ in ("C dominant", "coordination", "dilemma", "exclusion", "boundary")
    """
    t2 = stage_table(R, S, T, P)
    t1 = taxed(t2, delta)
    c_dom = bool(t1[0, 0] > t1[1, 0] and t1[0, 1] > t1[1, 1])
    pareto = bool(t1[0, 0] > t1[1, 1] and t2[0, 0] > t2[1, 1])  # (C,C) over (D,D) for both
    if c_dom:
        return "C dominant"
    if d_strictly_dominant(t1):
        return "dilemma" if pareto else "exclusion"
    if _strict_ne(t1, t2, 0, 0) and _strict_ne(t1, t2, 1, 1) and pareto:
        return "coordination"
    return "boundary"


@beartype
def member_payoff(R: Q, P: Q, a_star: Q, x: Sequence[Q], j: int) -> Q:
    """Member j's payoff in the contribution game (Definition 7.4): R - x_j if sum(x) >= a_star, else P - x_j."""
    return (R if sum(x, Q(0)) >= a_star else P) - x[j]


@beartype
def contribution_ne(R: Q, P: Q, a_star: Q, x: Sequence[Q]) -> bool:
    """Nash equilibrium of the contribution game.

    Against the others' total s, member j's payoff is P - y for y < a_star - s and R - y for
    y >= a_star - s, so the best deviations are y = 0 and y = max(0, a_star - s); both are compared.

    pre: a_star > 0 and R > P and all(v >= 0 for v in x)
    """
    total = sum(x, Q(0))
    for j in range(len(x)):
        s = total - x[j]
        here = member_payoff(R, P, a_star, x, j)
        for y in (Q(0), max(Q(0), a_star - s)):
            dev = list(x)
            dev[j] = y
            if member_payoff(R, P, a_star, dev, j) > here:
                return False
    return True
