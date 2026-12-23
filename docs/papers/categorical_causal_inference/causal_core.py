"""Exact finite models behind the paper: kernels, interventions, path sums, memory and gates.

Everything is a table of exact rationals. A joint law is a dict from outcome tuples to probabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from fractions import Fraction
from itertools import product
from typing import Any

from beartype import beartype

Kernel = tuple[tuple[Fraction, ...], ...]
Law = dict[tuple[int, ...], Fraction]
Mechanism = Callable[[tuple[int, ...], int], Fraction]

ZERO, ONE = Fraction(0), Fraction(1)


@beartype
def is_stochastic(f: Kernel) -> bool:
    """Every row is a probability distribution."""
    return all(sum(row) == 1 and min(row) >= 0 for row in f)


@beartype
def compose(f: Kernel, g: Kernel) -> Kernel:
    """(f ; g)(z | x) = sum over y of f(y | x) g(z | y)."""
    return tuple(tuple(sum((row[y] * g[y][z] for y in range(len(g))), ZERO) for z in range(len(g[0]))) for row in f)


@beartype
def commutes_with_copy(f: Kernel) -> bool:
    """f ; copy = copy ; (f, f): running f once and copying equals running f twice."""
    return all(
        (row[y] if y == z else ZERO) == row[y] * row[z] for row in f for y in range(len(row)) for z in range(len(row))
    )


@beartype
def joint(mechanisms: Sequence[Mechanism], sizes: Sequence[int]) -> Law:
    """Product of the mechanisms; mechanism i sees the values of the earlier nodes only."""
    law: Law = {}
    for w in product(*(range(s) for s in sizes)):
        p = ONE
        for i, k in enumerate(mechanisms):
            p *= k(w[:i], w[i])
        law[w] = p
    return law


@beartype
def do(mechanisms: Sequence[Mechanism], node: int, value: int) -> list[Mechanism]:
    """Replace one mechanism by the constant `value`; leave the others alone."""
    cut: Mechanism = lambda past, v: ONE if v == value else ZERO
    return [cut if i == node else k for i, k in enumerate(mechanisms)]


@beartype
def prob(law: Law, event: Callable[[tuple[int, ...]], bool]) -> Fraction:
    return sum((p for w, p in law.items() if event(w)), ZERO)


@beartype
def marginal(law: Law, keep: Sequence[int]) -> Law:
    out: Law = {}
    for w, p in law.items():
        key = tuple(w[i] for i in keep)
        out[key] = out.get(key, ZERO) + p
    return out


@beartype
def conditional(law: Law, target: dict[int, int], given: dict[int, int]) -> Fraction:
    """P(target | given); 0 when the condition has probability 0."""
    base = prob(law, lambda w: all(w[i] == v for i, v in given.items()))
    both = {**given, **target}
    return prob(law, lambda w: all(w[i] == v for i, v in both.items())) / base if base else ZERO


@beartype
def backdoor(law: Law, x: int, y: int) -> Fraction:
    """Sum over z of p(z) p(y | z, x), read from the law of (Z, X, Y)."""
    pz = marginal(law, [0])
    return sum((p * conditional(law, {2: y}, {0: z, 1: x}) for (z,), p in pz.items()), ZERO)


@beartype
def frontdoor(law: Law, x: int, y: int) -> Fraction:
    """Sum over m of p(m | x) sum over x' of p(x') p(y | x', m), read from the law of (X, M, Y)."""
    px, pm = marginal(law, [0]), marginal(law, [1])
    return sum(
        (
            conditional(law, {1: m}, {0: x}) * sum((p * conditional(law, {2: y}, {0: t, 1: m}) for (t,), p in px.items()), ZERO)
            for (m,) in pm
        ),
        ZERO,
    )


@beartype
def g_formula(law: Law, a0: int, a1: int, y: int) -> Fraction:
    """Sum over l of p(l | a0) p(y | a0, l, a1), read from the law of (A0, L, A1, Y)."""
    ls = {w[1] for w in law}
    return sum((conditional(law, {1: l}, {0: a0}) * conditional(law, {3: y}, {0: a0, 1: l, 2: a1}) for l in ls), ZERO)


@beartype
def path_sum(
    mats: Sequence[Sequence[Sequence[Any]]],
    x: int,
    y: int,
    add: Callable[[Any, Any], Any],
    mul: Callable[[Any, Any], Any],
    zero: Any,
    one: Any,
) -> Any:
    """Add, over every route x = s0, s1, ..., sn = y, the product of the weights along the route."""
    size, n = len(mats[0]), len(mats)
    total = zero
    for middle in product(range(size), repeat=n - 1):
        s = (x, *middle, y)
        weight = one
        for i, a in enumerate(mats):
            weight = mul(weight, a[s[i]][s[i + 1]])
        total = add(total, weight)
    return total


@beartype
def chain_product(
    mats: Sequence[Sequence[Sequence[Any]]], add: Callable[[Any, Any], Any], mul: Callable[[Any, Any], Any], zero: Any
) -> list[list[Any]]:
    """Matrix product over the semiring (add, mul)."""
    out = [list(row) for row in mats[0]]
    for a in mats[1:]:
        out = [[_fold((mul(r[k], a[k][j]) for k in range(len(a))), add, zero) for j in range(len(a[0]))] for r in out]
    return out


@beartype
def _fold(items: Iterable[Any], add: Callable[[Any, Any], Any], zero: Any) -> Any:
    total = zero
    for item in items:
        total = add(total, item)
    return total


@beartype
def frechet(p: Fraction, q: Fraction) -> tuple[Fraction, Fraction]:
    """Range of P(both) over all joint laws of two yes/no variables with P(first) = p, P(second) = q.

    pre: 0 <= p <= 1 and 0 <= q <= 1
    post: 0 <= __return__[0] <= __return__[1] <= 1
    """
    return max(ZERO, p + q - 1), min(p, q)


@beartype
def false_share(alpha: Fraction, beta: Fraction, rho: Fraction) -> Fraction:
    """Share of false claims among those passed, when a share rho of claims is true.

    pre: 0 < alpha <= 1 and 0 < beta <= 1 and 0 < rho <= 1
    post: 0 <= __return__ < 1
    """
    return alpha * (1 - rho) / (alpha * (1 - rho) + beta * rho)


@beartype
def mixed_difference(m: Callable[[Any, Any], Any], a: Any, b: Any, c: Any, d: Any) -> Any:
    """Signed sum of m over the corners of the rectangle from (a, c) to (b, d)."""
    return m(b, d) - m(b, c) - m(a, d) + m(a, c)


@beartype
def observed_means(untreated: dict[tuple[int, int], Any], treated: Any) -> dict[tuple[int, int], Any]:
    """What is seen in (group, period) when only group 1 in period 1 is treated and has mean `treated`."""
    return {**untreated, (1, 1): treated}


@beartype
def fibers(models: Iterable[Any], observe: Callable[[Any], Hashable], target: Callable[[Any], Any]) -> dict[Hashable, set[Any]]:
    """For each possible data set, every value the target takes over the models that produce that data set."""
    out: dict[Hashable, set[Any]] = {}
    for m in models:
        out.setdefault(observe(m), set()).add(target(m))
    return out
