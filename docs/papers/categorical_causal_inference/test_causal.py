"""Property-based tests (Hypothesis), refutations (Z3) and certified intervals (Arb) for the paper's claims."""

from __future__ import annotations

import inspect
import os
from fractions import Fraction as Fr
from itertools import product
from typing import Any

import numpy as np
import pytest
import z3
from beartype.roar import BeartypeCallHintParamViolation
from flint import acb, arb, ctx
from hypothesis import given, settings
from hypothesis import strategies as st
from jaxtyping import TypeCheckError

import causal_core as cc
import legal as lg
import linear_paths as lp

N = max(5, 200 // int(os.environ.get("BATTERY_HYP_DIVISOR", "1")))
ctx.prec = 256  # bits; the limit test subtracts numbers that agree to 29 digits
B, ONE = (0, 1), Fr(1)
unit = st.fractions(min_value=0, max_value=1, max_denominator=12)
inner = st.fractions(min_value=Fr(1, 12), max_value=Fr(11, 12), max_denominator=12)


def rows(n: int, low: int = 0) -> st.SearchStrategy[tuple[Fr, ...]]:
    ints = st.lists(st.integers(low, 9), min_size=n, max_size=n).filter(lambda v: sum(v) > 0)
    return ints.map(lambda v: tuple(Fr(x, sum(v)) for x in v))


def kernels(m: int, n: int, low: int = 0) -> st.SearchStrategy[cc.Kernel]:
    return st.lists(rows(n, low), min_size=m, max_size=m).map(tuple)


def pick(q: Fr, v: int) -> Fr:
    return q if v else 1 - q


# ---------- kernels ----------
@settings(max_examples=N, deadline=None)
@given(kernels(2, 3), kernels(3, 2), kernels(2, 4))
def test_kernels_compose(f: cc.Kernel, g: cc.Kernel, h: cc.Kernel) -> None:
    assert cc.is_stochastic(cc.compose(f, g))
    assert cc.compose(cc.compose(f, g), h) == cc.compose(f, cc.compose(g, h))
    assert cc.compose(f, g)[0][0] == f[0][0] * g[0][0] + f[0][1] * g[1][0] + f[0][2] * g[2][0]


@settings(max_examples=N, deadline=None)
@given(kernels(2, 3))
def test_copy_detects_chance(f: cc.Kernel) -> None:
    assert cc.commutes_with_copy(f) == all(max(r) == 1 for r in f)


def test_stochastic_rejects() -> None:
    assert not cc.is_stochastic(((Fr(1, 2), Fr(1, 3)),))
    assert not cc.is_stochastic(((Fr(3, 2), Fr(-1, 2)),))
    assert not cc.is_stochastic(((Fr(1), Fr(0)), (Fr(1, 2), Fr(1, 3))))
    assert cc.is_stochastic(((Fr(1), Fr(0)),))
    assert cc.commutes_with_copy(((Fr(0), Fr(1)), (Fr(1), Fr(0))))


# ---------- interventions ----------
@settings(max_examples=N, deadline=None)
@given(inner, st.lists(inner, min_size=2, max_size=2), st.lists(unit, min_size=4, max_size=4))
def test_backdoor(pz: Fr, px: list[Fr], py: list[Fr]) -> None:
    ks: list[cc.Mechanism] = [
        lambda _, v: pick(pz, v), lambda w, v: pick(px[w[0]], v), lambda w, v: pick(py[2 * w[0] + w[1]], v)]
    seen = cc.joint(ks, (2, 2, 2))
    assert sum(seen.values()) == 1
    for x in B:
        cut = cc.joint(cc.do(ks, 1, x), (2, 2, 2))
        assert cc.prob(cut, lambda w: w[2] == 1) == cc.backdoor(seen, x, 1) == (1 - pz) * py[x] + pz * py[2 + x]
        assert cc.marginal(cut, [0]) == cc.marginal(seen, [0])
        assert all(cut[w] == (seen[w] / pick(px[w[0]], x) if w[1] == x else 0) for w in seen)


@settings(max_examples=N, deadline=None)
@given(inner, st.lists(inner, min_size=2, max_size=2), st.lists(inner, min_size=2, max_size=2),
       st.lists(unit, min_size=4, max_size=4))
def test_frontdoor(pu: Fr, px: list[Fr], pm: list[Fr], py: list[Fr]) -> None:
    ks: list[cc.Mechanism] = [
        lambda _, v: pick(pu, v), lambda w, v: pick(px[w[0]], v), lambda w, v: pick(pm[w[1]], v),
        lambda w, v: pick(py[2 * w[2] + w[0]], v)]
    law = cc.joint(ks, (2,) * 4)
    seen = cc.marginal(law, (1, 2, 3))
    for x in B:
        cut = cc.joint(cc.do(ks, 1, x), (2,) * 4)
        assert cc.prob(cut, lambda w: w[3] == 1) == cc.frontdoor(seen, x, 1)
        twice = sum((cc.conditional(seen, {1: m}, {0: x}) * cc.backdoor(seen, m, 1) for m in B), Fr(0))
        assert twice == cc.frontdoor(seen, x, 1)


def test_bow_two_worlds() -> None:
    copies: list[cc.Mechanism] = [lambda _, v: Fr(1, 2), lambda w, v: Fr(v == w[0]), lambda w, v: Fr(v == w[1])]
    hidden: list[cc.Mechanism] = [copies[0], copies[1], lambda w, v: Fr(v == w[0])]

    def see(ks: list[cc.Mechanism]) -> cc.Law:
        return cc.marginal(cc.joint(ks, (2, 2, 2)), (1, 2))

    def act(ks: list[cc.Mechanism]) -> Fr:
        return cc.prob(cc.joint(cc.do(ks, 1, 1), (2, 2, 2)), lambda w: w[2] == 1)

    assert see(copies) == see(hidden)
    assert (act(copies), act(hidden)) == (Fr(1), Fr(1, 2))
    out = cc.fibers([copies, hidden], lambda ks: tuple(sorted(see(ks).items())), act)
    assert list(out.values()) == [{Fr(1), Fr(1, 2)}]


def test_conditional_on_nothing_is_zero() -> None:
    law: cc.Law = {(0, 0): Fr(1, 2), (0, 1): Fr(1, 2), (1, 0): Fr(0), (1, 1): Fr(0)}
    assert cc.conditional(law, {1: 1}, {0: 1}) == 0
    assert cc.conditional(law, {1: 1}, {0: 0}) == Fr(1, 2)


@settings(max_examples=N, deadline=None)
@given(inner, inner, st.lists(inner, min_size=4, max_size=4), st.lists(inner, min_size=2, max_size=2),
       st.lists(unit, min_size=2, max_size=2))
def test_history_formula(pu: Fr, e0: Fr, ell: list[Fr], e1: list[Fr], py: list[Fr]) -> None:
    ks: list[cc.Mechanism] = [
        lambda _, v: pick(pu, v), lambda _, v: pick(e0, v), lambda w, v: pick(ell[2 * w[0] + w[1]], v),
        lambda w, v: pick(e1[w[2]], v), lambda w, v: pick(py[w[0]], v)]
    seen = cc.marginal(cc.joint(ks, (2,) * 5), (1, 2, 3, 4))
    for a, b in product(B, B):
        assert cc.g_formula(seen, a, b, 1) == (1 - pu) * py[0] + pu * py[1]


# ---------- paths ----------
small = st.integers(-3, 3)


@settings(max_examples=N, deadline=None)
@given(st.lists(st.lists(st.lists(small, min_size=3, max_size=3), min_size=3, max_size=3), min_size=1, max_size=4))
def test_sum_over_paths(ms: list[list[list[int]]]) -> None:
    plus, times = (lambda a, b: a + b), (lambda a, b: a * b)
    prod = cc.chain_product(ms, plus, times, 0)
    cost = [[[abs(v) for v in r] for r in m] for m in ms]
    cheapest = cc.chain_product(cost, min, plus, 10**6)
    for x, y in product(range(3), range(3)):
        assert cc.path_sum(ms, x, y, plus, times, 0, 1) == prod[x][y]
        assert cc.path_sum(cost, x, y, min, plus, 10**6, 0) == cheapest[x][y]


@settings(max_examples=N, deadline=None)
@given(st.lists(small, min_size=10, max_size=10), st.integers(0, 4), st.integers(0, 4))
def test_linear_paths(w: list[int], i: int, j: int) -> None:
    a = np.zeros((5, 5), dtype=np.int64)
    a[np.tril_indices(5, -1)] = w
    t = lp.total_effects(a)
    assert int(t[i, j]) == lp.effect_by_paths(a, j, i)
    assert ((np.eye(5, dtype=np.int64) - a) @ t == np.eye(5, dtype=np.int64)).all()
    k = lp.cut_row(a, i)
    assert (k[i] == 0).all() and (np.delete(k, i, 0) == np.delete(a, i, 0)).all()
    assert (lp.total_effects(k)[:, i] == t[:, i]).all()


def test_every_route_counts() -> None:
    a = np.tril(np.arange(1, 26, dtype=np.int64).reshape(5, 5), -1)
    t = lp.total_effects(a)
    assert [[lp.effect_by_paths(a, j, i) for j in range(5)] for i in range(5)] == t.tolist()
    assert int(t[2, 0]) == int(a[2, 0] + a[2, 1] * a[1, 0])


def test_one_row_and_wide_shapes() -> None:
    third, half = Fr(1, 3), Fr(1, 2)
    assert cc.compose(((ONE,),), ((third, 1 - third),)) == ((third, 1 - third),)
    assert cc.chain_product([[[1], [2]], [[3, 4]]], lambda p, q: p + q, lambda p, q: p * q, 0) == [[3, 4], [6, 8]]
    # a middle variable with more values than the outcome: the last value must not be dropped
    law: cc.Law = {(x, m, y): half * Fr(m + 1, 6) * pick(Fr(m + 1, 4), y) for x in B for m in range(3) for y in B}
    assert cc.frontdoor(law, 0, 1) == sum(Fr(m + 1, 6) * Fr(m + 1, 4) for m in range(3)) == Fr(7, 12)
    timed: cc.Law = {(*w[:2], z, w[2]): half * p for w, p in law.items() for z in B}
    assert cc.g_formula(timed, 0, 1, 1) == Fr(7, 12)


def public(module: Any) -> list[Any]:
    return [f for f in vars(module).values() if inspect.isfunction(f) and f.__module__ == module.__name__]


@pytest.mark.parametrize("function", public(cc) + public(lp) + public(lg), ids=lambda f: f.__name__)
def test_types_are_enforced(function: Any) -> None:
    if function in (cc.mixed_difference, cc.observed_means, cc.fibers, cc._fold):
        first: Any = 7  # one wrong argument is enough: these accept anything elsewhere
        rest: list[Any] = [lambda *_: 0] * (len(inspect.signature(function).parameters) - 1)
    else:
        first, rest = object(), [object()] * (len(inspect.signature(function).parameters) - 1)
    with pytest.raises((BeartypeCallHintParamViolation, TypeCheckError)) as caught:
        function(first, *rest)
    assert function.__name__ in str(caught.value)  # the function itself objects, not one that it calls


def test_shapes_are_enforced() -> None:
    with pytest.raises(Exception):
        lp.total_effects(np.zeros((2, 3), dtype=np.int64))


# ---------- bounds and gates ----------
@settings(max_examples=N, deadline=None)
@given(rows(4))
def test_frechet(c: tuple[Fr, ...]) -> None:
    lo, hi = cc.frechet(c[0] + c[1], c[0] + c[2])
    assert lo <= c[0] <= hi
    assert (lo, hi) == (max(Fr(0), c[0] - c[3]), c[0] + min(c[1], c[2]))


def test_false_share_values() -> None:
    assert cc.false_share(Fr(1, 20), Fr(4, 5), Fr(1, 100)) == Fr(99, 115)
    assert cc.false_share(Fr(1, 20), Fr(4, 5), Fr(1)) == 0


# ---------- legal causation ----------
@settings(max_examples=N, deadline=None)
@given(rows(4), unit)
def test_one_case(c: tuple[Fr, ...], t: Fr) -> None:
    both, only_with, only_without, _ = c
    p1, p0 = both + only_with, both + only_without
    if p1 == 0:
        return
    share = only_with / p1
    lo, hi = lg.necessity_range(p1, p0)
    assert lo <= share <= hi
    assert (lo, hi) == (max(Fr(0), only_with - only_without) / p1, min(p1, 1 - p0) / p1)
    if t < 1:
        assert lg.verdict(p1, p0, t) == ("shown" if lo > t else "refuted" if hi <= t else "open")


def test_verdict_values() -> None:
    half = Fr(1, 2)
    assert [lg.verdict(Fr(a, 10), Fr(b, 10), half) for a, b in ((3, 1), (2, 1), (1, 3), (9, 6), (10, 5))] == [
        "shown", "open", "open", "refuted", "refuted"]
    assert lg.verdict(Fr(4, 10), Fr(1, 10), Fr(3, 4)) == "open" != lg.verdict(Fr(41, 100), Fr(1, 10), Fr(3, 4))


@settings(max_examples=N, deadline=None)
@given(rows(8))
def test_trial_and_records(w: tuple[Fr, ...]) -> None:
    cells = dict(zip(product(B, repeat=3), w))  # conduct, outcome with it, outcome without it
    a11, a10 = cells[1, 1, 0] + cells[1, 1, 1], cells[1, 0, 0] + cells[1, 0, 1]
    a01, a00 = cells[0, 0, 1] + cells[0, 1, 1], cells[0, 0, 0] + cells[0, 1, 0]
    q0 = sum((p for (_, _, b), p in cells.items() if b), Fr(0))
    if a11:
        lo, hi = lg.records_range(a11, a10, a01, a00, q0)
        assert lo <= cells[1, 1, 0] / a11 <= hi


def test_trial_and_records_values() -> None:
    assert lg.records_range(Fr(1, 1000), Fr(499, 1000), Fr(14, 1000), Fr(486, 1000), Fr(14, 1000)) == (ONE, ONE)
    assert lg.records_range(Fr(2, 10), Fr(3, 10), Fr(1, 10), Fr(4, 10), Fr(2, 10)) == (Fr(1, 2), ONE)
    assert lg.records_range(Fr(2, 10), Fr(3, 10), Fr(1, 10), Fr(4, 10), Fr(5, 10)) == (Fr(0), Fr(1, 2))


def test_acts_values() -> None:
    a, b, c = (frozenset({i}) for i in range(3))
    all3 = a | b | c
    assert lg.subsets((2, 0)) == [frozenset(), a, c, a | c]
    needs_first: lg.Harm = lambda s: 0 in s and len(s) >= 2  # the first act with any other
    assert lg.but_for(needs_first, all3) == a
    assert lg.ness(needs_first, all3) == all3
    assert lg.minimal_sufficient(needs_first, all3) == [a | b, a | c]
    assert lg.but_for(needs_first, b | c) == lg.ness(needs_first, b | c) == frozenset()
    assert lg.minimal_sufficient(lambda s: True, all3) == [frozenset()]


@settings(max_examples=N, deadline=None)
@given(rows(8))
def test_elements(w: tuple[Fr, ...]) -> None:
    cells = dict(zip(product(B, repeat=3), w))
    each = [sum((p for a, p in cells.items() if a[i]), Fr(0)) for i in range(3)]
    lo, hi = lg.claim_range(each)
    assert lo <= cells[1, 1, 1] <= hi


def test_elements_values() -> None:
    assert lg.claim_range([Fr(9, 10), Fr(8, 10)]) == (Fr(7, 10), Fr(8, 10))
    assert lg.claim_range([Fr(6, 10)] * 5) == (Fr(0), Fr(6, 10))
    assert lg.enough_each(5, Fr(1, 2)) == Fr(9, 10)
    assert lg.enough_each(4, Fr(1, 2)) == Fr(7, 8)
    assert lg.guaranteed(5, Fr(1, 2)) == (Fr(1, 2), Fr(1, 32), Fr(0))
    assert lg.guaranteed(2, Fr(3, 4)) == (Fr(3, 4), Fr(9, 16), Fr(1, 2))
    assert lg.guaranteed(3, ONE) == (ONE, ONE, ONE)


# ---------- Z3: each claim is proved by refuting its negation ----------
def refuted(*claims: Any) -> bool:
    s = z3.Solver()
    s.set("timeout", 40000)
    s.add(*claims)
    return bool(s.check() == z3.unsat)


def test_z3_frechet_iff() -> None:
    names: Any = z3.Reals("p q s")
    p, q, s = names
    cells: list[Any] = [s, p - s, q - s, 1 - p - q + s]
    exists = z3.And(*(c >= 0 for c in cells))
    bounds = z3.And(0 <= s, p + q - 1 <= s, s <= p, s <= q)
    assert refuted(exists != bounds)


def test_z3_triangle_has_no_law() -> None:
    w = {t: z3.Real("w%d%d%d" % t) for t in product(B, repeat=3)}
    law = [v >= 0 for v in w.values()] + [z3.Sum(*w.values()) == 1]
    differ = [z3.Sum(*(v for t, v in w.items() if t[i] != t[j])) == 1 for i, j in ((0, 1), (1, 2), (0, 2))]
    assert refuted(*law, *differ)
    assert not refuted(*law, *differ[:2])


def test_z3_noisy_gate_falls() -> None:
    names: Any = z3.Reals("a b r s")
    a, b, r, s = names
    dom = [0 < a, 0 < b, 0 < r, r < s, s <= 1]
    n1, n2 = a * (1 - r), a * (1 - s)
    d1, d2 = n1 + b * r, n2 + b * s
    assert refuted(*dom, d1 > 0, d2 > 0, n1 * d2 <= n2 * d1)


def z3_double(m: dict[tuple[int, int], Any]) -> Any:
    return cc.mixed_difference(lambda g, t: m[g, t], 0, 1, 0, 1)


def test_z3_double_difference() -> None:
    a, b, c, d, y1 = z3.Reals("a b c d y1")
    untreated = {(0, 0): a, (0, 1): b, (1, 0): c, (1, 1): d}
    did = z3_double(cc.observed_means(untreated, y1))
    assert refuted(did != (y1 - d) + z3_double(untreated))
    assert refuted(did == y1 - d, d - c != b - a) and refuted(did != y1 - d, d - c == b - a)


def near(value: Any, printed: str) -> list[Any]:
    half = z3.Q(1, 200)
    return [value - z3.RealVal(printed) <= half, z3.RealVal(printed) - value <= half]


def test_z3_wage_table_is_rounding() -> None:
    m = {(g, t): z3.Real(f"m{g}{t}") for g in B for t in B}
    means = near(m[0, 0], "23.33") + near(m[0, 1], "21.17") + near(m[1, 0], "20.44") + near(m[1, 1], "21.03")
    changes = near(m[0, 1] - m[0, 0], "-2.16") + near(m[1, 1] - m[1, 0], "0.59")
    gaps = near(m[1, 0] - m[0, 0], "-2.89") + near(m[1, 1] - m[0, 1], "-0.14")
    assert not refuted(*means, *changes, *gaps, *near(z3_double(m), "2.76"))
    assert refuted(*means, *near(z3_double(m), "2.78"))
    assert refuted(z3.Real("e") == z3.Q(463, 1260), *near(z3.Real("e"), "0.38"))


def test_z3_replay() -> None:
    v = z3.Reals("a b c")
    law = [x >= 0 for x in v] + [z3.Sum(*v) == 1]
    assert refuted(*law, z3.Sum(*(x * x for x in v)) == 1, *(z3.Or(x < 1, x > 1) for x in v))


# ---------- double differences ----------
corner_values = st.fractions(min_value=-9, max_value=9, max_denominator=8)


@settings(max_examples=N, deadline=None)
@given(st.lists(corner_values, min_size=9, max_size=9), corner_values)
def test_rectangles_paste(v: list[Fr], extra: Fr) -> None:
    def m(x: int, y: int) -> Fr:
        return v[3 * x + y]

    whole = cc.mixed_difference(m, 0, 2, 0, 2)
    assert whole == sum(cc.mixed_difference(m, i, i + 1, j, j + 1) for i in B for j in B)
    assert whole == v[8] - v[6] - v[2] + v[0]
    assert cc.mixed_difference(lambda x, y: v[x] + v[3 + y] * extra, 0, 2, 0, 2) == 0


def test_observed_means_values() -> None:
    seen = cc.observed_means({(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4}, 9)
    assert seen == {(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 9}


# ---------- Arb: limits and amplitudes, with certified error bounds ----------
def test_arb_false_share_limit() -> None:
    for k in range(1, 30):
        rho = arb(1) / arb(10) ** k
        share = arb(1) / 20 * (1 - rho) / (arb(1) / 20 * (1 - rho) + arb(4) / 5 * rho)
        assert abs(share - 1) < 17 * rho


def test_arb_sobel_size() -> None:
    """With both effects zero the statistic is half a standard normal; how often it passes the nominal 5 percent cutoff q."""
    low, high = arb(1959963) / 10**6, arb(1959965) / 10**6
    root = arb(2).sqrt()
    assert (low / root).erfc() > arb(1) / 20 > (high / root).erfc()
    size = (2 * high / root).erfc(), (2 * low / root).erfc()
    assert arb(88) / 10**6 < size[0] < size[1] < arb(89) / 10**6


def test_arb_amplitudes_interfere() -> None:
    h = 1 / arb(2).sqrt()
    top, bottom = acb(h) * acb(h), acb(h) * acb(-h)
    assert abs(top + bottom).contains(0) and abs(top + bottom) < arb(10) ** -12
    assert (abs(top) ** 2 + abs(bottom) ** 2).contains(arb(1) / 2)


# ---------- Z3 on legal causation ----------
def pair_law() -> tuple[list[Any], Any, Any, Any, Any]:
    names: Any = z3.Reals("both only_with only_without neither")
    both, only_with, only_without, neither = names
    law = [v >= 0 for v in names] + [both + only_with + only_without + neither == 1, both + only_with > 0]
    return law, both + only_with, both + only_without, only_with, only_without


def test_z3_standard_of_proof() -> None:
    law, p1, p0, w, protected = pair_law()
    t = z3.Real("t")
    assert refuted(*law, t >= 0, p0 < (1 - t) * p1, w <= t * p1)
    assert refuted(*law, t < 1, 1 - p0 <= t * p1, w > t * p1)
    assert refuted(*law, protected == 0, w != p1 - p0)
    assert not refuted(*law, p1 <= 2 * p0, 2 * w > p1)  # a ratio of at most two leaves room for either answer
    assert not refuted(*law, p1 <= 2 * p0, 2 * w <= p1)
    # and neither condition can be dropped: the extreme laws are laws
    names: Any = z3.Reals("r1 r0")
    r1, r0 = names
    ends: tuple[Any, Any] = (z3.If(r1 > r0, r1 - r0, 0), z3.If(1 - r0 < r1, 1 - r0, r1))
    low, high = ends
    risks = [r1 > 0, r1 <= 1, r0 >= 0, r0 <= 1]
    for share, fails in ((low, [t >= 0, r0 >= (1 - t) * r1, low > t * r1]), (high, [t < 1, 1 - r0 > t * r1, high <= t * r1])):
        assert refuted(*risks, z3.Or(share < 0, r1 - share < 0, r0 - r1 + share < 0, 1 - r0 - share < 0))
        assert refuted(*risks, *fails)


def test_z3_five_elements() -> None:
    m = [z3.Real(f"m{i}") for i in range(32)]
    law = [v >= 0 for v in m] + [z3.Sum(m) == 1]
    each: list[Any] = [z3.Sum([m[i] for i in range(32) if i >> k & 1]) for k in range(5)]
    assert refuted(*law, *(q > z3.Q(9, 10) for q in each), m[31] <= z3.Q(1, 2))
    assert not refuted(*law, *(q == z3.Q(9, 10) for q in each), m[31] == z3.Q(1, 2))
    assert not refuted(*law, *(q == z3.Q(4, 5) for q in each), m[31] == 0)
