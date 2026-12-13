"""Verification battery for the institutional stag-hunt paper.

pytest test_battery.py  (Hypothesis property tests, Z3 refutations, Arb enclosures).
"""
from __future__ import annotations

import os
from collections.abc import Callable
from fractions import Fraction as Q

import flint
import numpy as np
import pytest
from beartype.roar import BeartypeException
from jaxtyping import TypeCheckError
import z3
from hypothesis import given, settings
from hypothesis import strategies as st

import igames as g

R0, S0, T0, P0 = Q(5), Q(-2), Q(3), Q(2)
rat = st.fractions(min_value=-20, max_value=20, max_denominator=12)
nonneg = st.fractions(min_value=0, max_value=20, max_denominator=12)
prob = st.fractions(min_value=0, max_value=1, max_denominator=24)


def _n(k: int) -> int:
    """Hypothesis sample count; BATTERY_HYP_DIVISOR scales it down for mutation runs only."""
    return max(25, k // int(os.environ.get("BATTERY_HYP_DIVISOR", "1")))


@st.composite
def stag(draw: st.DrawFn) -> tuple[Q, Q, Q, Q]:
    """Random stag hunt R > T >= P > S."""
    S = draw(rat)
    P = S + draw(st.fractions(min_value=Q(1, 12), max_value=10, max_denominator=12))
    T = P + draw(st.fractions(min_value=0, max_value=10, max_denominator=12))
    R = T + draw(st.fractions(min_value=Q(1, 12), max_value=10, max_denominator=12))
    return R, S, T, P


# ---------------------------------------------------------------- Example 2.3
def test_example_tables() -> None:
    base = g.stage_table(R0, S0, T0, P0)
    assert g.pure_equilibria(base, base) == ["CC", "DD"]
    u = g.uniform(base, Q(4))
    assert g.pure_equilibria(u, u) == ["CC", "DD"]
    c = g.taxed(base, Q(4))
    assert g.pure_equilibria(c, c) == ["DD"]
    assert g.pure_equilibria(g.taxed(base, Q(3)), base) == ["DD"]


# ---------------------------------------------------------------- exact values and boundaries
# These pin each definition entry by entry and at every equality boundary (ties), where the
# paper's strict/weak inequalities matter. Added after mutation testing showed the property
# tests above never hit exact ties.
def test_cost_schedules_entrywise() -> None:
    """Definition 2.2 (def:schedules): tax only on C cells; uniform cost on every cell."""
    base = g.stage_table(R0, S0, T0, P0)
    tau, kappa = Q(7, 3), Q(4)
    assert g.taxed(base, tau).tolist() == [[R0 - tau, S0 - tau], [T0, P0]]
    assert g.uniform(base, kappa).tolist() == [[R0 - kappa, S0 - kappa], [T0 - kappa, P0 - kappa]]


def test_dominance_boundaries() -> None:
    """Strict dominance fails at a tie in either column (tau = R - T is the boundary case)."""
    base = g.stage_table(R0, S0, T0, P0)
    assert not g.d_strictly_dominant(g.taxed(base, R0 - T0))  # tie against C
    tie_d = np.array([[Q(0), Q(1)], [Q(1), Q(1)]], dtype=object)
    assert not g.d_strictly_dominant(tie_d)  # tie against D
    assert g.d_strictly_dominant(g.taxed(base, R0 - T0 + Q(1, 100)))


def test_equilibria_with_ties() -> None:
    """Nash equilibrium uses weak inequalities: a constant game has all four profiles."""
    z = np.array([[Q(0), Q(0)], [Q(0), Q(0)]], dtype=object)
    assert g.pure_equilibria(z, z) == ["CC", "CD", "DC", "DD"]


def test_best_response_at_threshold() -> None:
    """Proposition 3.6(b) (prop:burden): at q = q1(delta) the burdened player is indifferent, so C is a weak best response."""
    for delta in (Q(0), Q(1), Q(3, 2)):
        q = g.threshold(R0, S0, T0, P0, delta)
        assert g.coop_is_best_response(R0, S0, T0, P0, delta, q)
        assert not g.coop_is_best_response(R0, S0, T0, P0, delta, q - Q(1, 1000))


def test_rule_boundaries() -> None:
    """Proposition 5.3: both forced rules include their boundary."""
    assert g.gifted_rule(Q(2), Q(2))
    assert g.accommodation_rule(Q(2), Q(-2))
    assert not g.accommodation_rule(Q(2), Q(-2) + Q(1, 1000))


def test_ruin_round_values() -> None:
    """Proposition 3.2 (prop:ruin): ruin round, including the instance W0 = 20, kappa - P = 2."""
    assert g.ruin_round(Q(20), Q(-2)) == 10
    assert g.ruin_round(Q(1), Q(-1)) == 1
    assert g.ruin_round(Q(5, 2), Q(-1)) == 3


def test_residual_exact() -> None:
    """Proposition 6.2 definition: w(j) = j + 1, K = {3, 4, 7, 10}, t = 10 (s = t is excluded).

    W_10 = sum_{j=1}^{9} (j+1) = 54; numerator w(7) + w(6) + w(3) = 8 + 7 + 4 = 19.
    """
    assert g.residual(lambda j: Q(j + 1), [3, 4, 7, 10], 10) == Q(19, 54)
    assert g.residual(lambda j: Q(1), [3, 4, 7], 10) == Q(3, 9)


def test_dynamics_round_indexing() -> None:
    """Definition 6.1: rounds are 1-based, a false report in a history round is seen, length is exact."""
    q = g.threshold(R0, S0, T0, P0, Q(0))
    a1, a2 = g.run_dynamics(1, [Q(1)], lambda t: q, q, [1], [1], 5, false_report=lambda t: t == 1)
    assert len(a1) == len(a2) == 6
    assert (a1[1], a2[1]) == (0, 1)  # player 1 saw a false D in round 1
    b1, b2 = g.run_dynamics(1, [Q(1)], lambda t: q, q, [1], [1], 5)
    assert b1 == b2 == [1] * 6


def test_dynamics_weighted_beliefs() -> None:
    """Definition 6.1 with unequal weights (w_1 on the most recent round) and an exact tie.

    m = 2, weights (3, 1), q = 2/3: history (D, C) gives belief (3*1 + 1*0)/4 = 3/4 >= q, so C;
    history (C, D) gives (3*0 + 1*1)/4 = 1/4 < q, so D. m = 3, equal weights, history (D, C, C)
    gives belief exactly 2/3 = q, and the weak inequality makes C the response.
    """
    q = g.threshold(R0, S0, T0, P0, Q(0))
    w = [Q(3), Q(1)]
    a1, a2 = g.run_dynamics(2, w, lambda t: q, q, [0, 1], [0, 1], 1)
    assert (a1[2], a2[2]) == (1, 1)
    a1, a2 = g.run_dynamics(2, w, lambda t: q, q, [1, 0], [1, 0], 1)
    assert (a1[2], a2[2]) == (0, 0)
    a1, a2 = g.run_dynamics(3, [Q(1)] * 3, lambda t: q, q, [0, 1, 1], [0, 1, 1], 1)
    assert (a1[3], a2[3]) == (1, 1)


def test_runtime_type_enforcement() -> None:
    """beartype / jaxtyping reject ill-typed and ill-shaped inputs on every public function."""
    base = g.stage_table(R0, S0, T0, P0)
    bad = np.zeros((3, 3), dtype=object)
    f = 1.0  # a float where an exact rational is required
    calls: list[Callable[[], object]] = [
        lambda: g.stage_table(f, S0, T0, P0),  # type: ignore[arg-type]
        lambda: g.taxed(bad, Q(1)),
        lambda: g.taxed(base, f),  # type: ignore[arg-type]
        lambda: g.uniform(bad, Q(1)),
        lambda: g.uniform(base, f),  # type: ignore[arg-type]
        lambda: g.d_strictly_dominant(bad),
        lambda: g._strict_ne(bad, base, 0, 0),
        lambda: g.classify_burden(R0, S0, T0, P0, f),  # type: ignore[arg-type]
        lambda: g.member_payoff(R0, P0, Q(6), [Q(1)], f),  # type: ignore[arg-type]
        lambda: g.contribution_ne(R0, P0, f, [Q(1)]),  # type: ignore[arg-type]
        lambda: g.pure_equilibria(bad, base),
        lambda: g.threshold(R0, S0, T0, P0, f),  # type: ignore[arg-type]
        lambda: g.coop_is_best_response(R0, S0, T0, P0, Q(0), f),  # type: ignore[arg-type]
        lambda: g.ruin_round(Q(20), f),  # type: ignore[arg-type]
        lambda: g.legibility_expectation(Q(1, 2), Q(1, 2), Q(1, 2), f),  # type: ignore[arg-type]
        lambda: g.gifted_rule(f, Q(0)),  # type: ignore[arg-type]
        lambda: g.accommodation_rule(f, Q(0)),  # type: ignore[arg-type]
        lambda: g.masked(Q(1), Q(1), f, Q(0)),  # type: ignore[arg-type]
        lambda: g.residual(lambda j: Q(1), [3], f),  # type: ignore[arg-type]
        lambda: g.run_dynamics(f, [Q(1)], lambda t: Q(0), Q(0), [1], [1], 1),  # type: ignore[arg-type]
    ]
    for call in calls:
        with pytest.raises((BeartypeException, TypeCheckError)):
            call()


# ---------------------------------------------------------------- Hypothesis
@settings(max_examples=_n(2000))
@given(stag(), rat)
def test_uniform_cost_same_equilibria(rstp: tuple[Q, Q, Q, Q], k: Q) -> None:
    t = g.stage_table(*rstp)
    u = g.uniform(t, k)
    assert g.pure_equilibria(t, t) == g.pure_equilibria(u, u) == ["CC", "DD"]


@settings(max_examples=_n(2000))
@given(stag(), nonneg)
def test_tax_dominance_iff(rstp: tuple[Q, Q, Q, Q], tau: Q) -> None:
    R, S, T, P = rstp
    tt = g.taxed(g.stage_table(*rstp), tau)
    assert g.d_strictly_dominant(tt) == (tau > R - T)
    if tau > R - T:
        assert g.pure_equilibria(tt, tt) == ["DD"]


@settings(max_examples=_n(2000))
@given(stag(), nonneg, prob)
def test_burden_threshold(rstp: tuple[Q, Q, Q, Q], delta: Q, q: Q) -> None:
    R, S, T, P = rstp
    th = g.threshold(R, S, T, P, delta)
    assert g.coop_is_best_response(R, S, T, P, delta, q) == (q >= th)
    assert (th < 1) == (delta < R - T)
    t1 = g.taxed(g.stage_table(*rstp), delta)
    t2 = g.stage_table(*rstp)
    assert g.pure_equilibria(t1, t2) == (["DD"] if delta > R - T else ["CC", "DD"])


@settings(max_examples=_n(300))
@given(
    st.fractions(min_value=Q(1, 10), max_value=1, max_denominator=10),
    st.fractions(min_value=0, max_value=1, max_denominator=10),
    prob,
    st.integers(min_value=0, max_value=7),
)
def test_legibility_closed_form(eta: Q, r: Q, x0: Q, t: int) -> None:
    lam = 1 - eta * (1 - r)
    assert g.legibility_expectation(x0, eta, r, t) == lam**t * x0


@settings(max_examples=_n(3000))
@given(
    st.fractions(min_value=Q(1, 12), max_value=10, max_denominator=12),
    st.fractions(min_value=Q(1, 12), max_value=10, max_denominator=12),
    nonneg,
    nonneg,
    st.fractions(min_value=-50, max_value=50, max_denominator=12),
)
def test_masking(tg: Q, td: Q, a: Q, d: Q, k: Q) -> None:
    assert g.masked(tg, td, a, d) == (-td < a - d < tg)
    if a + k >= 0 and d + k >= 0:  # Lemma 5.2
        assert g.masked(tg, td, a + k, d + k) == g.masked(tg, td, a, d)
    if a >= max(tg, td):  # Corollary 5.5
        assert g.masked(tg, td, a, a)


@settings(max_examples=_n(400))
@given(st.integers(1, 6), st.data())
def test_accommodation_dichotomy(m: int, data: st.DataObject) -> None:
    """Theorem 6.6 with random positive integer weights."""
    weights = [Q(data.draw(st.integers(1, 9))) for _ in range(m)]
    delta = data.draw(st.fractions(min_value=-1, max_value=5, max_denominator=4))
    k = data.draw(st.integers(1, 3 * m + 1))
    t0 = m + 1 + data.draw(st.integers(0, 3))
    q1 = g.threshold(R0, S0, T0, P0, delta)
    q2 = g.threshold(R0, S0, T0, P0, Q(0))

    def q1_at(t: int) -> Q:
        return Q(-1) if t0 <= t < t0 + k else q1

    a1, a2 = g.run_dynamics(m, weights, q1_at, q2, [0] * m, [0] * m, t0 + k + 3 * m + 10)
    if delta > R0 - T0:
        assert not any(a1[t0 + k - 1:]) and not any(a2[t0 + k + m - 1:])
    elif k >= 2 * m:
        assert all(a1[t0 + m - 1:]) and all(a2[t0 + m - 1:])


@settings(max_examples=_n(400))
@given(st.integers(1, 8), st.data())
def test_robustness(m: int, data: st.DataObject) -> None:
    """Proposition 6.4."""
    delta = data.draw(st.fractions(min_value=0, max_value=2, max_denominator=4))
    q1 = g.threshold(R0, S0, T0, P0, delta)
    q2 = g.threshold(R0, S0, T0, P0, Q(0))
    kmax = int(m * (1 - q1))
    if kmax < 1:
        return
    k = data.draw(st.integers(1, kmax))
    t0 = m + 1 + data.draw(st.integers(0, 3))
    a1, a2 = g.run_dynamics(m, [Q(1)] * m, lambda t: q1, q2, [1] * m, [1] * m, 40,
                            false_report=lambda t: t0 <= t < t0 + k)
    assert all(a1) and all(a2)


def test_cycle_example() -> None:
    """Example 6.5."""
    q = g.threshold(R0, S0, T0, P0, Q(0))
    a1, a2 = g.run_dynamics(1, [Q(1)], lambda t: q, q, [1], [1], 40, false_report=lambda t: t == 2)
    assert (a1[1], a2[1]) == (1, 1)
    assert all(a1[t - 1] != a2[t - 1] for t in range(3, 42))
    assert (a1[2], a2[2]) == (0, 1)


# ---------------------------------------------------------------- Section 7
def _predicted_class(R: Q, S: Q, T: Q, P: Q, d: Q) -> str:
    """Proposition 7.2 as stated in the paper."""
    if d < -(P - S):
        return "C dominant"
    if -(P - S) < d < R - T:
        return "coordination"
    if R - T < d < R - P:
        return "dilemma"
    if d > R - T and d >= R - P:
        return "exclusion"
    return "boundary"


@settings(max_examples=_n(3000))
@given(stag(), st.data())
def test_classification(rstp: tuple[Q, Q, Q, Q], data: st.DataObject) -> None:
    """Proposition 7.2 (prop:classify), with the boundaries drawn on purpose."""
    R, S, T, P = rstp
    pts = [-(P - S), R - T, R - P, 2 * (R - P)]
    eps = st.fractions(min_value=-1, max_value=1, max_denominator=12)
    d = data.draw(st.one_of(rat, st.sampled_from(pts), st.builds(lambda p, e: p + e, st.sampled_from(pts), eps)))
    kind = g.classify_burden(R, S, T, P, d)
    assert kind == _predicted_class(R, S, T, P, d)
    t1, t2 = g.taxed(g.stage_table(*rstp), d), g.stage_table(*rstp)
    if kind == "dilemma":
        assert g.pure_equilibria(t1, t2) == ["DD"] and R - d > P
    if kind == "coordination":
        assert g.pure_equilibria(t1, t2) == ["CC", "DD"] and R - d > P
    if kind == "C dominant":
        assert g.pure_equilibria(t1, t2) == ["CC"]


def test_classification_example() -> None:
    """Example 7.6 (ex:collective): the classes at (5,-2,3,2)."""
    got = [g.classify_burden(R0, S0, T0, P0, Q(v)) for v in (-5, -4, -1, 2, Q(5, 2), 3, 8)]
    assert got == ["C dominant", "boundary", "coordination", "boundary", "dilemma", "exclusion", "exclusion"]


def _theorem_ne(x: list[Q], a: Q, b: Q) -> bool:
    """Theorem 7.5(a)-(c) (thm:collective)."""
    tot = sum(x, Q(0))
    if tot == 0:
        return a >= b
    if tot == a:
        return all(v <= b for v in x)
    return False


@settings(max_examples=_n(3000))
@given(stag(), st.integers(min_value=1, max_value=4), st.data())
def test_contribution_equilibria(rstp: tuple[Q, Q, Q, Q], n: int, data: st.DataObject) -> None:
    """Theorem 7.5: the equilibria are exactly the zero profile (iff a >= b) and the exact profiles
    with every x_j <= b; a random deviation never beats an equilibrium."""
    R, _, _, P = rstp
    b = R - P
    a = data.draw(st.one_of(st.fractions(min_value=Q(1, 12), max_value=20, max_denominator=12), st.just(b)))
    w = data.draw(st.lists(st.fractions(min_value=0, max_value=10, max_denominator=6), min_size=n, max_size=n))
    mode = data.draw(st.sampled_from(["zero", "exact", "free"]))
    if mode == "zero" or sum(w, Q(0)) == 0:
        x = [Q(0)] * n
    elif mode == "exact":
        x = [a * v / sum(w, Q(0)) for v in w]
    else:
        x = list(w)
    ne = g.contribution_ne(R, P, a, x)
    assert ne == _theorem_ne(x, a, b)
    if ne:
        j = data.draw(st.integers(min_value=0, max_value=n - 1))
        y = data.draw(st.fractions(min_value=0, max_value=30, max_denominator=12))
        dev = list(x)
        dev[j] = y
        assert g.member_payoff(R, P, a, dev, j) <= g.member_payoff(R, P, a, x, j)
    assert (R - a / n > P) == (a < n * b)


def test_contribution_boundaries() -> None:
    """Ties: a = b makes the zero profile an equilibrium; x_j = b is allowed, b + 1/100 is not."""
    b = R0 - P0
    assert g.contribution_ne(R0, P0, b, [Q(0), Q(0)])
    assert not g.contribution_ne(R0, P0, b - Q(1, 100), [Q(0), Q(0)])
    assert g.contribution_ne(R0, P0, Q(6), [b, Q(6) - b])
    assert not g.contribution_ne(R0, P0, Q(6), [b + Q(1, 100), Q(6) - b - Q(1, 100)])
    assert not g.contribution_ne(R0, P0, Q(6), [Q(2), Q(2), Q(1)])  # undershoot
    assert not g.contribution_ne(R0, P0, Q(6), [Q(2), Q(2), Q(3)])  # overshoot
    assert not g.contribution_ne(R0, P0, Q(2), [Q(3, 4), Q(3, 4), Q(3, 4)])  # overshoot, gap h - s < 1
    assert g.member_payoff(R0, P0, Q(6), [Q(2), Q(2), Q(2)], 0) == R0 - 2
    assert g.member_payoff(R0, P0, Q(6), [Q(2), Q(2), Q(1)], 0) == P0 - 2


# ---------------------------------------------------------------- Z3 (prove by refuting negation)
def _real(name: str) -> z3.ArithRef:
    """A Z3 real variable, typed as an arithmetic term."""
    v: z3.ArithRef = z3.Real(name)
    return v


def _unsat(*fs: z3.BoolRef) -> bool:
    s = z3.Solver()
    s.add(*fs)
    return bool(s.check() == z3.unsat)


def test_z3_claims() -> None:
    R, S, T, P, k, q, d, a, tg, td, x, eta, r = (_real(v) for v in "R S T P k q d a tg td x eta r".split())
    stagh = z3.And(R > T, T >= P, P > S)
    M = R - S - T + P
    # Prop 3.5 (prop:tax) / 3.6(a)
    assert _unsat(stagh, k >= 0, z3.Not((z3.And(R - k < T, S - k < P)) == (k > R - T)))
    # Prop 3.6(b): C best response iff q*M >= P - S + d
    assert _unsat(stagh, z3.Not((q * (R - d) + (1 - q) * (S - d) >= q * T + (1 - q) * P) == (q * M >= P - S + d)))
    # Prop 3.6(c)
    assert _unsat(stagh, z3.Not((P - S + d < M) == (d < R - T)))
    # Lemma 4.3 (lem:step, polynomial identity)
    assert _unsat(z3.Not((r * x) * (x + eta * (1 - x)) + (1 - r * x) * ((1 - eta) * x) == (1 - eta * (1 - r)) * x))
    # lambda in [0,1)
    assert _unsat(eta > 0, eta <= 1, r >= 0, r < 1, z3.Not(z3.And(1 - eta * (1 - r) >= 0, 1 - eta * (1 - r) < 1)))
    # Theorem 5.4 under the forced rules
    s = a - d
    assert _unsat(tg > 0, td > 0, a >= 0, d >= 0, -td < s, s < tg, z3.Or(s >= tg, s <= -td))
    # Corollary 5.5
    assert _unsat(tg > 0, td > 0, z3.Not(z3.And(-td < a - a, a - a < tg)))
    # Prop 3.2 (prop:ruin) ruin: W - n(kappa-P) <= 0 at n = ceil(W/(kappa-P)), checked at the instance
    n: z3.ArithRef = z3.Int("n")
    assert _unsat(n == 10, z3.Not(z3.And(20 - n * 2 <= 0, 20 - (n - 1) * 2 > 0)))
    # Proposition 7.2 (prop:classify) (a)-(c), (e); Theorem 7.5 (thm:collective) (a), (b)
    assert _unsat(stagh, d < -(P - S), z3.Not(z3.And(T < R - d, P < S - d)))
    assert _unsat(stagh, -(P - S) < d, d < R - T, z3.Not(z3.And(T < R - d, S - d < P, P < R - d)))
    assert _unsat(stagh, R - T < d, d < R - P, z3.Not(z3.And(R - d < T, S - d < P, P < R - d)))
    assert _unsat(stagh, T == P, R - T < d, d < R - P)
    A, B, y, xx, sm = (_real(v) for v in ("A", "B", "y", "xx", "sm"))
    assert _unsat(A > 0, B <= A, y >= 0, z3.If(A <= y, B, 0) - y > 0)
    assert _unsat(A > 0, B > A, z3.Not(z3.If(A <= A, B, 0) - A > 0))
    assert _unsat(B > 0, sm + xx == A, xx <= B, y >= 0, z3.If(A <= sm + y, B, 0) - y > B - xx)
    assert _unsat(B > 0, sm + xx == A, xx > B, z3.Not(z3.If(A <= sm, B, 0) > B - xx))


# ---------------------------------------------------------------- Arb certified enclosures
def test_arb_residual_limit() -> None:
    """Proposition 6.2(c): eps_t -> (rho-1) sum rho^{-s}; certified |eps_t - L| for rho=2, K={3,4,7}."""
    flint.ctx.prec = 200
    rho = flint.arb(2)
    K = [3, 4, 7]
    L = (rho - 1) * sum((rho ** (-s) for s in K), flint.arb(0))
    for t in (50, 100, 200):
        Wt = rho * (rho ** (t - 1) - 1) / (rho - 1)
        eps = sum((rho ** (t - s) for s in K), flint.arb(0)) / Wt
        err = abs(eps - L)
        assert err < flint.arb(2) ** (-(t - 10))  # gap shrinks like rho^{-t}
        assert eps > 0
    # exact rational agreement for a nonincreasing weight (Prop 6.2(b)), certified decreasing bound
    e = g.residual(lambda j: Q(1, j), K, 400)
    assert flint.arb(e.numerator) / e.denominator < flint.arb(1) / 20
