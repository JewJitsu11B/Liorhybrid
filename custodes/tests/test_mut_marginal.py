"""Mutation-killing tests for custodes_cert/marginal.py (the untrusted producer of the Q.marg_* certificates).

In-process only, so tools/mutmut_run.sh can stage this file. Each producer answer is pinned on a worked case
and, independently, checked against the certificate conditions it must meet (dual feasibility, strong duality,
a primal point in the Frechet class), so a sign or index change in the producer breaks one or the other."""
from __future__ import annotations

import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import lp  # noqa: E402
from custodes_cert import marginal as m  # noqa: E402

AR2, SC2 = [2, 2], [[0], [1]]
T64 = [[F(2, 5), F(3, 5)], [F(3, 5), F(2, 5)]]
BOTH = [F(0), F(0), F(0), F(1)]
NOT_BOTH = [F(1), F(1), F(1), F(0)]
U23 = [[F(1, 2), F(1, 2)], [F(1, 3), F(1, 3), F(1, 3)]]
CF23 = [F(1), F(0), F(0), F(0), F(0), F(1)]
BAD = [[F(1, 2), F(1, 2)], [F(1), F(1)]]


def dot(a: list[F], b: list[F]) -> F:
    return sum((x * y for x, y in zip(a, b)), F(0))


def check_bound(ar: list[int], scopes: list[list[int]], tables: list[list[F]], cf: list[F], side: str,
                want: F) -> None:
    val, y, p = m.bound(ar, scopes, tables, cf, side)
    M, q = m.matrix(ar, scopes), m.flat(tables)
    assert val == want
    assert dot(q, y) == val                                      # strong duality
    assert dot(cf, p) == val                                     # the primal point attains it
    assert all(x >= 0 for x in p)
    assert [dot(r, p) for r in M] == q                           # p is in the Frechet class
    col = [sum((M[r][g] * y[r] for r in range(len(M))), F(0)) for g in range(m.cells(ar))]
    if side == "upper":
        assert all(c >= f for c, f in zip(col, cf))
    else:
        assert all(c <= f for c, f in zip(col, cf))


def test_mixed_radix_helpers() -> None:
    assert m.cells([2, 3, 2]) == 12
    assert m.cells([]) == 1
    assert m.scope_cells([2, 3, 2], [1, 2]) == 6
    assert m.scope_cells([2, 3, 2], [1]) == 3
    assert [m.value([2, 3, 2], g, i) for g in range(12) for i in range(3)] == [
        0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 2, 0, 1, 2, 0,
        0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 2, 1, 1, 2, 1]
    assert [m.loc([2, 3, 2], [2, 1], g) for g in range(12)] == [0, 0, 2, 2, 4, 4, 1, 1, 3, 3, 5, 5]
    assert [m.loc([2, 3, 2], [0], g) for g in range(4)] == [0, 1, 0, 1]
    assert m.rows([2, 3], [[1, 0], [0]]) == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 0), (1, 1)]
    assert m.flat([[F(1), F(2)], [], [F(3)]]) == [F(1), F(2), F(3)]


def test_matrix_layout() -> None:
    one, zero = F(1), F(0)
    assert m.matrix([2, 3], [[1, 0], [0]]) == [
        [one, zero, zero, zero, zero, zero],
        [zero, zero, one, zero, zero, zero],
        [zero, zero, zero, zero, one, zero],
        [zero, one, zero, zero, zero, zero],
        [zero, zero, zero, one, zero, zero],
        [zero, zero, zero, zero, zero, one],
        [one, zero, one, zero, one, zero],
        [zero, one, zero, one, zero, one]]


def test_bounds_pinned() -> None:
    assert m.bound(AR2, SC2, T64, BOTH, "upper") == (
        F(2, 5), [F(0), F(0), F(0), F(1)], [F(2, 5), F(1, 5), F(0), F(2, 5)])
    assert m.bound(AR2, SC2, T64, BOTH, "lower") == (
        F(0), [F(0), F(0), F(0), F(0)], [F(0), F(3, 5), F(2, 5), F(0)])
    assert m.bound([2, 3], SC2, U23, CF23, "upper") == (
        F(2, 3), [F(1), F(1), F(0), F(-1), F(0)], [F(1, 3), F(0), F(1, 6), F(1, 6), F(0), F(1, 3)])


@pytest.mark.parametrize("side", ["upper", "lower"])
def test_bounds_meet_the_certificate_conditions(side: str) -> None:
    check_bound(AR2, SC2, T64, BOTH, side, F(2, 5) if side == "upper" else F(0))
    check_bound(AR2, SC2, T64, NOT_BOTH, side, F(1) if side == "upper" else F(3, 5))
    check_bound([2, 3], SC2, U23, CF23, side, F(2, 3) if side == "upper" else F(0))
    check_bound([2, 3], SC2, U23, [F(0), F(1), F(1), F(1), F(1), F(0)], side,
                F(1) if side == "upper" else F(1, 3))


def test_no_joint() -> None:
    with pytest.raises(m.NoJoint, match="^the tables admit no joint distribution$") as ei:
        m.bound(AR2, SC2, BAD, BOTH, "upper")
    assert ei.value.y == [F(1, 4), F(1, 4), F(-1, 4), F(-1, 4)]
    assert isinstance(ei.value, ValueError)
    y = m.no_joint(AR2, SC2, BAD)
    assert y == [F(1, 4), F(1, 4), F(-1, 4), F(-1, 4)]
    M, q = m.matrix(AR2, SC2), m.flat(BAD)
    assert dot(q, y) < 0
    assert all(sum((M[r][g] * y[r] for r in range(4)), F(0)) >= 0 for g in range(4))
    with pytest.raises(ValueError, match="^the tables admit a joint distribution: no Farkas vector exists$"):
        m.no_joint(AR2, SC2, T64)


def test_no_joint_lower_side_also_raises() -> None:
    with pytest.raises(m.NoJoint) as ei:
        m.bound(AR2, SC2, BAD, BOTH, "lower")
    assert ei.value.y == [F(1, 4), F(1, 4), F(-1, 4), F(-1, 4)]


def test_unbounded_lp_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def unbounded(A: object, b: object, c: object) -> object:
        return "unbounded", [F(0)] * 4, [F(0)] * 4

    monkeypatch.setattr(lp, "solve", unbounded)
    with pytest.raises(ValueError, match=r"^unbounded: impossible over a bounded class$"):
        m.bound(AR2, SC2, T64, BOTH, "upper")


def test_bound_passes_the_system(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[object, object, object]] = []
    real = lp.solve

    def spy(A: list[list[F]], b: list[F], c: list[F]) -> object:
        seen.append((A, b, c))
        return real(A, b, c)

    monkeypatch.setattr(lp, "solve", spy)
    m.bound(AR2, SC2, T64, BOTH, "lower")
    A, b, c = seen[0]
    M = m.matrix(AR2, SC2)
    assert A == M + [[-v for v in r] for r in M]
    assert b == [F(2, 5), F(3, 5), F(3, 5), F(2, 5), F(-2, 5), F(-3, 5), F(-3, 5), F(-2, 5)]
    assert c == [F(0), F(0), F(0), F(-1)]


def test_verdict_strict_inequalities() -> None:
    assert m.verdict(F(1, 2), F(1), F(1, 4)) == "accept"
    assert m.verdict(F(1, 2), F(1), F(1, 2)) == "abstain"
    assert m.verdict(F(0), F(1, 2), F(3, 4)) == "reject"
    assert m.verdict(F(0), F(1, 2), F(1, 2)) == "abstain"
    assert m.verdict(F(0), F(1), F(1, 2)) == "abstain"


def test_loc_weights_accumulate() -> None:
    assert [m.loc([2, 3, 2], [0, 1, 2], g) for g in range(12)] == list(range(12))
    assert [m.loc([2, 3, 2], [2, 0, 1], g) for g in range(12)] == [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]


def test_no_joint_asks_a_pure_feasibility_question(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[F]] = []
    real = lp.solve

    def spy(A: list[list[F]], b: list[F], c: list[F]) -> object:
        seen.append(list(c))
        return real(A, b, c)

    monkeypatch.setattr(lp, "solve", spy)
    m.no_joint(AR2, SC2, BAD)
    assert seen == [[F(0)] * 4]
