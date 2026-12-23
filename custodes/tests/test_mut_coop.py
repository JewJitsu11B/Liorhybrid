"""Mutation-killing tests for custodes_cert/coop.py (the untrusted core producer of the coalition certificates).

In-process only, so tools/mutmut_run.sh can stage this file: every assertion pins an exact value or an exact
refusal of the producer. Known answers: the 3-player majority game (empty core, balanced family of the three
pairs at weight 1/2, optimum 3/2) and a convex game (core point (3, 3, 3))."""
from __future__ import annotations

import sys
from collections.abc import Callable
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import coop, lp  # noqa: E402

MAJ = [F(0), F(0), F(0), F(1), F(0), F(1), F(1), F(1)]
CONV = [F(0), F(1), F(2), F(4), F(3), F(5), F(6), F(9)]
PAIRS = [(3, F(1, 2)), (5, F(1, 2)), (6, F(1, 2))]


def test_popcount_and_members() -> None:
    assert [coop.popcount(m) for m in (0, 1, 5, 6, 7, 255)] == [0, 1, 2, 2, 3, 8]
    assert coop.members(0b101, 3) == [0, 2]
    assert coop.members(0b110, 3) == [1, 2]
    assert coop.members(0b110, 2) == [1]
    assert coop.members(0, 4) == []


def test_coalition_sum() -> None:
    x = [F(1), F(2), F(4)]
    assert coop.coalition_sum(x, 0) == 0
    assert coop.coalition_sum(x, 0b101) == 5
    assert coop.coalition_sum(x, 0b110) == 6
    assert coop.coalition_sum(x, 0b111) == 7


def test_in_core_exact_boundaries() -> None:
    assert coop.in_core(CONV, [F(3), F(3), F(3)])
    # tight on {2} (v = 3 = x2) and on {0,2} (v = 5 = x0 + x2): equality is in the core
    assert coop.in_core(CONV, [F(2), F(4), F(3)])
    assert not coop.in_core(CONV, [F(3), F(3), F(4)])          # total 10 != 9
    assert not coop.in_core(CONV, [F(3), F(4), F(2)])          # x2 = 2 < v[{2}] = 3
    assert not coop.in_core(CONV, [F(0), F(4), F(5)])          # x0 = 0 < v[{0}] = 1
    assert not coop.in_core(CONV[:4], [F(3), F(3), F(3)])      # wrong table length
    assert not coop.in_core([F(1)] + CONV[1:], [F(3), F(3), F(3)])   # v[empty] != 0
    assert not coop.in_core(MAJ, [F(1, 3)] * 3)
    assert coop.in_core([F(0), F(5)], [F(5)])
    assert coop.in_core([F(0), F(0), F(0), F(0)], [F(0), F(0)])


def test_is_balanced_gap_accepts_and_refuses_each_condition() -> None:
    assert coop.is_balanced_gap(MAJ, PAIRS, 3)
    assert coop.is_balanced_gap(MAJ, PAIRS + [(1, F(0))], 3)            # a zero weight is allowed
    assert not coop.is_balanced_gap(MAJ[:4], PAIRS, 3)                   # wrong length
    assert not coop.is_balanced_gap([F(1)] + MAJ[1:], PAIRS, 3)          # v[empty] != 0
    assert not coop.is_balanced_gap(MAJ, [(3, F(-1, 2)), (5, F(1, 2)), (6, F(1, 2))], 3)   # negative
    assert not coop.is_balanced_gap(MAJ, PAIRS + [(0, F(0))], 3)         # the empty coalition
    assert not coop.is_balanced_gap(MAJ, PAIRS + [(8, F(0))], 3)         # mask out of range
    assert not coop.is_balanced_gap(MAJ, PAIRS + [(3, F(0))], 3)         # a repeated mask
    assert not coop.is_balanced_gap(MAJ, [(3, F(1, 2)), (5, F(1, 2))], 3)   # does not cover player 1 once
    assert not coop.is_balanced_gap(MAJ, [(7, F(1))], 3)                 # sum = v[N]: no strict gap
    assert not coop.is_balanced_gap(CONV, [(1, F(1)), (2, F(1)), (4, F(1))], 3)   # 6 < 9
    # weights summing to 1 per player but gap exactly zero: 1/2 (v{01} + v{02} + v{12}) = 1/2 * 15 = 15/2 < 9
    assert not coop.is_balanced_gap(CONV, PAIRS, 3)
    # gap strictly positive on a game where it is exactly v[N] + 1/2
    g = [F(0), F(0), F(0), F(2), F(0), F(2), F(2), F(5, 2)]
    assert coop.is_balanced_gap(g, PAIRS, 3)
    g2 = [F(0), F(0), F(0), F(2), F(0), F(2), F(2), F(3)]
    assert not coop.is_balanced_gap(g2, PAIRS, 3)                        # 3 == 3: equality is no gap


def test_balancedness_known_answers() -> None:
    assert coop.balancedness(MAJ, 3) == (F(3, 2), PAIRS, [F(1, 2), F(1, 2), F(1, 2)])
    assert coop.balancedness(CONV, 3) == (F(9), [(7, F(1))], [F(3), F(3), F(3)])
    assert coop.balancedness([F(0), F(5)], 1) == (F(5), [(1, F(1))], [F(5)])
    assert coop.balancedness([F(0), F(1), F(1), F(3)], 2) == (F(3), [(3, F(1))], [F(2), F(1)])


def test_balancedness_refuses_bad_input() -> None:
    msg = r"^need 1 <= n <= 8 and 2\^n values$"
    with pytest.raises(ValueError, match=msg):
        coop.balancedness([F(0)], 0)
    with pytest.raises(ValueError, match=msg):
        coop.balancedness([F(0)] * 512, 9)
    with pytest.raises(ValueError, match=msg):
        coop.balancedness(MAJ[:4], 3)
    with pytest.raises(ValueError, match="^v of the empty coalition must be 0$"):
        coop.balancedness([F(1)] + MAJ[1:], 3)


def test_balancedness_refuses_a_non_optimal_lp(monkeypatch: pytest.MonkeyPatch) -> None:
    def infeasible(A: list[list[F]], b: list[F], c: list[F]) -> object:
        return "infeasible", [F(0)] * len(b)

    monkeypatch.setattr(lp, "solve", infeasible)
    with pytest.raises(ValueError, match="^the balancedness LP is infeasible$"):
        coop.balancedness(MAJ, 3)


def test_balancedness_passes_the_lp_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[object, object, object]] = []
    real = lp.solve

    def spy(A: list[list[F]], b: list[F], c: list[F]) -> object:
        seen.append((A, b, c))
        return real(A, b, c)

    monkeypatch.setattr(lp, "solve", spy)
    coop.balancedness([F(0), F(1), F(2), F(4)], 2)
    A, b, c = seen[0]
    assert A == [[F(1), F(0), F(1)], [F(0), F(1), F(1)], [F(-1), F(0), F(-1)], [F(0), F(-1), F(-1)]]
    assert b == [F(1), F(1), F(-1), F(-1)]
    assert c == [F(1), F(2), F(4)]


def test_core_point_and_balanced_weights() -> None:
    assert coop.core_point(CONV, 3) == [F(3), F(3), F(3)]
    with pytest.raises(ValueError, match="^the core is empty$"):
        coop.core_point(MAJ, 3)
    assert coop.balanced_weights(MAJ, 3) == PAIRS
    with pytest.raises(ValueError, match="^the core is nonempty$"):
        coop.balanced_weights(CONV, 3)


def _balancedness_giving(result: object) -> Callable[[object, object], object]:
    """A stand-in for coop.balancedness with its two parameters and a fixed result."""
    def stand_in(v: object, n: object) -> object:
        return result

    return stand_in


def test_core_point_refuses_a_dual_outside_the_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """The producer double-checks the LP: an optimum equal to v[N] with a dual point outside the core is refused,
    and so is a dual point in the core reported with a wrong optimum."""
    monkeypatch.setattr(coop, "balancedness", _balancedness_giving((F(9), [(7, F(1))], [F(9), F(0), F(0)])))
    with pytest.raises(ValueError, match="^the core is empty$"):
        coop.core_point(CONV, 3)
    monkeypatch.setattr(coop, "balancedness", _balancedness_giving((F(10), [(7, F(1))], [F(3), F(3), F(3)])))
    with pytest.raises(ValueError, match="^the core is empty$"):
        coop.core_point(CONV, 3)


def test_balanced_weights_refuses_a_lam_without_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coop, "balancedness", _balancedness_giving((F(3, 2), [(7, F(1))], [F(0)] * 3)))
    with pytest.raises(ValueError, match="^the core is nonempty$"):
        coop.balanced_weights(MAJ, 3)
    monkeypatch.setattr(coop, "balancedness", _balancedness_giving((F(1), PAIRS, [F(0)] * 3)))
    with pytest.raises(ValueError, match="^the core is nonempty$"):
        coop.balanced_weights(MAJ, 3)


def test_edges_of_the_producer() -> None:
    # eight players is the largest game accepted
    v8 = [F(bin(m).count("1")) for m in range(256)]
    opt, lam, x = coop.balancedness(v8, 8)
    assert opt == 8 and lam[:3] == [(1, F(1)), (2, F(1)), (4, F(1))] and x == [F(1)] * 8
    # a negative game: the core point comes from the minus half of the dual (x = y_plus - y_minus)
    assert coop.balancedness([F(0), F(-1), F(-1), F(-3)], 2) == (F(-2), [(1, F(1)), (2, F(1))], [F(-1), F(-1)])
    assert coop.core_point([F(0), F(-2), F(-1), F(-2)], 2) == [F(-1), F(-1)]
    # the optimum of an empty-core game may equal the value of a smaller coalition (here v[{1,2}] = 5)
    g = [F(0), F(0), F(0), F(1), F(0), F(1), F(5), F(1)]
    assert coop.balanced_weights(g, 3) == [(1, F(1)), (6, F(1))]


def test_types_and_long_tables() -> None:
    assert isinstance(coop.coalition_sum([F(1), F(2)], 0), F)
    assert isinstance(coop.coalition_sum([F(1), F(2)], 3), F)
    # a table longer than 2^n is refused even when its first 2^n entries and its last entry fit
    assert not coop.in_core(CONV + [F(0)] * 7 + [F(9)], [F(3), F(3), F(3)])
