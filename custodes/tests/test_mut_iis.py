"""Mutation-killing tests for custodes_cert/iis.py (the untrusted producer of the Q.lp_iis certificates).

In-process only, so tools/mutmut_run.sh can stage this file. System: rows 0..2 are x + y >= 3, x <= 1, y <= 1
(an IIS of three rows), row 3 is the redundant x <= 5, row 4 is x + y <= -1 (an IIS alone, with x, y >= 0)."""
from __future__ import annotations

import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import iis, lp  # noqa: E402

A = [[F(-1), F(-1)], [F(1), F(0)], [F(0), F(1)], [F(1), F(0)], [F(1), F(1)]]
b = [F(-3), F(1), F(1), F(5), F(-1)]
ONE_A, ONE_b = [[F(1)]], [F(-1)]


def test_point_and_farkas() -> None:
    assert iis.point(A, b, [0, 3], 2) == [F(3), F(0)]
    assert iis.point(A, b, [], 2) == [F(0), F(0)]
    assert iis.point(A, b, [], 3) == [F(0), F(0), F(0)]
    assert iis.point(A, b, [4], 2) is None
    assert iis.point(A, b, [0, 1, 2], 2) is None
    assert iis.farkas(A, b, [0, 1, 2], 2) == [F(1, 3), F(1, 3), F(1, 3), F(0), F(0)]
    assert iis.farkas(A, b, [4], 2) == [F(0), F(0), F(0), F(0), F(1)]
    assert iis.farkas(A, b, [], 2) is None
    assert iis.farkas(A, b, [1], 2) is None
    assert iis.farkas(A, b, [0, 3], 2) is None


def test_deletion_filter() -> None:
    assert iis.deletion_filter(A, b) == [4]
    assert iis.deletion_filter(A, b, [0, 1, 2, 3]) == [0, 1, 2]
    assert iis.deletion_filter(A, b, [3, 2, 1, 0, 0]) == [0, 1, 2]
    assert iis.deletion_filter(A, b, [4, 0, 1, 2]) == [4]
    assert iis.deletion_filter(ONE_A, ONE_b) == [0]
    with pytest.raises(ValueError, match="^the system is feasible: it has no infeasible subsystem$"):
        iis.deletion_filter(A, b, [0, 1, 3])
    with pytest.raises(ValueError, match="^the system is feasible: it has no infeasible subsystem$"):
        iis.deletion_filter(A[:4], b[:4], [1, 2, 3])


def test_witness() -> None:
    assert iis.witness(A, b, [0, 1, 2]) == (
        [F(1, 3), F(1, 3), F(1, 3), F(0), F(0)],
        [[F(0), F(0)], [F(3), F(0)], [F(1), F(2)]])
    assert iis.witness(A, b, [4]) == ([F(0), F(0), F(0), F(0), F(1)], [[F(0), F(0)]])
    assert iis.witness(ONE_A, ONE_b, [0]) == ([F(1)], [[F(0)]])
    assert iis.witness(A, b, (2, 0, 1))[1] == [[F(1), F(2)], [F(0), F(0)], [F(3), F(0)]]
    with pytest.raises(ValueError, match="^the rows are feasible: not an infeasible subsystem$"):
        iis.witness(A, b, [0, 1])
    with pytest.raises(ValueError, match=r"^row 3 is redundant: the set without it is still infeasible "
                                         r"\(not minimal\)$"):
        iis.witness(A, b, [0, 1, 2, 3])
    with pytest.raises(ValueError, match=r"^row 0 is redundant"):
        iis.witness(A, b, [0, 4])


def test_all_iis() -> None:
    assert iis.all_iis(A, b) == [[0, 1, 2], [4]]
    assert iis.all_iis(ONE_A, ONE_b) == [[0]]
    assert iis.all_iis(A[:4], b[:4]) == [[0, 1, 2]]
    assert iis.all_iis([[F(1)], [F(-1)]], [F(1), F(-2)]) == [[0, 1]]
    assert iis.all_iis(A[1:4], b[1:4]) == []


def test_all_iis_size_limit() -> None:
    rows12 = [[F(1)]] * 11 + [[F(1)]]
    assert iis.all_iis(rows12, [F(1)] * 11 + [F(-1)]) == [[11]]
    with pytest.raises(ValueError, match="^all_iis is exponential; m <= 12 only$"):
        iis.all_iis([[F(1)]] * 13, [F(1)] * 13)


def test_farkas_asks_a_pure_feasibility_question(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[F]] = []
    real = lp.solve

    def spy(A: list[list[F]], b: list[F], c: list[F]) -> object:
        seen.append(list(c))
        return real(A, b, c)

    monkeypatch.setattr(lp, "solve", spy)
    iis.farkas(A, b, [0, 1, 2], 2)
    iis.point(A, b, [0, 3], 2)
    assert seen == [[F(0), F(0)], [F(0), F(0)]]


def test_farkas_refuses_a_dual_of_the_wrong_length(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lift zips the rows with the solver's dual strictly: a dual one entry short is an error, not a
    silently truncated certificate."""
    def short_dual(A_: list[list[F]], b_: list[F], c_: list[F]) -> object:
        return "infeasible", [F(1)] * (len(b_) - 1)

    monkeypatch.setattr(lp, "solve", short_dual)
    with pytest.raises(ValueError):
        iis.farkas(A, b, [0, 1, 2], 2)
