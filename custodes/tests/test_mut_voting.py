"""Mutation-killing tests for custodes_cert/voting.py (the untrusted producer of the F3 certificates).

In-process only, so tools/mutmut_run.sh can stage this file. Worked profiles: the 3-cycle (no Condorcet
winner, every margin +-1), a profile with Condorcet winner 0, one with winner 1, and a 2-voter tie (margin 0).
Manipulations are pinned on profiles where they exist and where they do not, and checked against the
definition (the misreport strictly helps the voter's sincere ballot)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import voting as v  # noqa: E402

CYC = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
W0 = [[0, 1, 2], [0, 2, 1], [1, 0, 2]]
W1 = [[1, 0, 2], [1, 2, 0], [0, 1, 2]]
TIE = [[0, 1], [1, 0]]
P5 = [[0, 1, 2], [1, 0, 2], [1, 0, 2], [0, 1, 2], [2, 0, 1]]
P4 = [[2, 0, 1], [1, 2, 0], [1, 2, 0], [0, 2, 1]]


def test_expand() -> None:
    assert v.expand([[0, 1], [1, 0]]) == [[0, 1], [1, 0]]
    assert v.expand([(0, 1), (1, 0)], [2, 0]) == [[0, 1], [0, 1]]
    assert v.expand([(0, 1), (1, 0)], [1, 3]) == [[0, 1], [1, 0], [1, 0], [1, 0]]
    out = v.expand([(0, 1)])
    assert out == [[0, 1]] and isinstance(out[0], list)
    out = v.expand([(1, 0)], [1])
    assert isinstance(out[0], list)
    with pytest.raises(ValueError, match="^counts must give one multiplicity per ballot$"):
        v.expand([[0, 1], [1, 0]], [1])


def test_ballots_positions_and_margins() -> None:
    assert v.valid_ballot([1, 0, 2], 3)
    assert not v.valid_ballot([0, 0, 1], 3)
    assert not v.valid_ballot([0, 1], 3)
    assert not v.valid_ballot([0, 1, 2, 3], 3)
    assert v.pos([2, 0, 1], 2) == 0 and v.pos([2, 0, 1], 1) == 2
    assert v.pos([2, 0], 1) == 2            # absent: len(b)
    assert v.prefers([2, 0, 1], 2, 1) and not v.prefers([2, 0, 1], 1, 2)
    assert not v.prefers([2, 0, 1], 0, 0)
    assert v.prefers([2, 0], 0, 1) and not v.prefers([2, 0], 1, 0)
    assert [v.margin(CYC, 0, 1), v.margin(CYC, 1, 2), v.margin(CYC, 2, 0), v.margin(CYC, 0, 2)] == [1, 1, 1, -1]
    assert v.margin(W0, 0, 2) == 3 and v.margin(W0, 2, 0) == -3
    assert v.margin(TIE, 0, 1) == 0


def test_condorcet_and_defeaters() -> None:
    assert v.condorcet_winner(CYC, 3) is None
    assert v.condorcet_winner(W0, 3) == 0
    assert v.condorcet_winner(W1, 3) == 1
    assert v.condorcet_winner(TIE, 2) is None
    assert v.defeaters(CYC, 3) == [(0, 2), (1, 0), (2, 1)]
    assert v.defeaters(TIE, 2) == [(0, 1), (1, 0)]
    with pytest.raises(ValueError, match="^alternative 0 is a Condorcet winner: it has no defeater$"):
        v.defeaters(W0, 3)
    with pytest.raises(ValueError, match="^alternative 1 is a Condorcet winner: it has no defeater$"):
        v.defeaters(W1, 3)


def test_scores() -> None:
    assert v.plurality(CYC, 3) == [1, 1, 1]
    assert v.plurality(W0, 3) == [2, 1, 0]
    assert v.plurality([[], [1, 0]], 2) == [0, 1]
    assert v.borda(W0, 3) == [5, 3, 1]
    assert v.borda([[1, 0, 2]], 3) == [1, 2, 0]
    assert v.borda([[5, 6, 7, 0]], 2) == [0, 0]      # truncated at 0, as Nat subtraction
    assert v.copeland(W0, 3) == [2, 0, -2]
    assert v.copeland(CYC, 3) == [0, 0, 0]
    assert v.copeland(TIE, 2) == [0, 0]
    assert v.scores(("plurality", 0), W0, 3) == [2, 1, 0]
    assert v.scores(("borda", 0), W0, 3) == [5, 3, 1]
    assert v.scores(("copeland", 0), W0, 3) == [2, 0, -2]
    assert v.scores(("dictator", 1), W0, 3) == [1, 0, 0]
    assert v.scores(("dictator", 2), W0, 3) == [0, 1, 0]
    assert v.scores(("dictator", 3), W0, 3) == [0, 0, 0]
    assert v.scores(("dictator", 0), [[], [1, 0]], 2) == [0, 0]
    with pytest.raises(ValueError, match="^unknown rule 'approval'$"):
        v.scores(("approval", 0), W0, 3)


def test_winners_and_outcome() -> None:
    assert v.winners([1, 3, 3, 0]) == [1, 2]
    assert v.winners([4]) == [0]
    assert v.outcome(("plurality", 0), [2, 1, 0], CYC, 3) == 2
    assert v.outcome(("plurality", 0), [1, 0, 2], CYC, 3) == 1
    assert v.outcome(("plurality", 0), [], CYC, 3) is None
    assert v.outcome(("plurality", 0), [1, 2], W0, 3) is None
    assert v.outcome(("borda", 0), [2, 1, 0], P4, 3) == 2
    assert v.outcome(("dictator", 1), [0, 1, 2], P4, 3) == 1


def test_gain() -> None:
    # CYC, plurality, tie-break 0 first: voter 1 (1 > 2 > 0) gets 2 instead of 0 by ranking 2 first
    assert v.gain(("plurality", 0), [0, 1, 2], CYC, 3, 1, [2, 0, 1])
    assert not v.gain(("plurality", 0), [0, 1, 2], CYC, 3, 1, [1, 2, 0])     # sincere: no change
    assert not v.gain(("plurality", 0), [0, 1, 2], CYC, 3, 0, [2, 0, 1])     # voter 0 would lose 0
    assert not v.gain(("plurality", 0), [], CYC, 3, 1, [2, 0, 1])            # no outcome at all
    assert not v.gain(("plurality", 0), [1, 2], W0, 3, 2, [1, 0, 2])         # sincere outcome None
    # the misreport must not leak into the input profile
    P = [list(b) for b in CYC]
    v.gain(("plurality", 0), [0, 1, 2], P, 3, 1, [2, 0, 1])
    assert P == CYC


def test_manipulation_pinned() -> None:
    assert [v.manipulation(("plurality", 0), [0, 1, 2], CYC, 3, i) for i in range(3)] == [None, [2, 0, 1], None]
    assert [v.manipulation(("plurality", 0), [2, 1, 0], CYC, 3, i) for i in range(3)] == [[1, 0, 2], None, None]
    assert [v.manipulation(("borda", 0), [0, 1, 2], CYC, 3, i) for i in range(3)] == [None, [2, 1, 0], None]
    assert [v.manipulation(("copeland", 0), [2, 1, 0], CYC, 3, i) for i in range(3)] == [[1, 0, 2], None, None]
    assert [v.manipulation(("borda", 0), [2, 1, 0], P5, 3, i) for i in range(5)] == \
        [None, [1, 2, 0], [1, 2, 0], None, None]
    assert [v.manipulation(("plurality", 0), [2, 1, 0], P5, 3, i) for i in range(5)] == \
        [None, None, None, None, [0, 1, 2]]
    assert [v.manipulation(("plurality", 0), [0, 1, 2], P4, 3, i) for i in range(4)] == \
        [[0, 1, 2], None, None, None]
    assert all(v.manipulation(("dictator", 0), [0, 1, 2], CYC, 3, i) is None for i in range(3))
    for i in range(3):
        assert v.manipulation(("borda", 0), [0, 1, 2], W0, 3, i) is None


def test_manipulation_refuses_voter_out_of_range() -> None:
    for i in (-1, 3, 4):
        with pytest.raises(ValueError, match="^voter out of range$"):
            v.manipulation(("plurality", 0), [0, 1, 2], CYC, 3, i)
    assert v.manipulation(("plurality", 0), [0, 1, 2], CYC, 3, 2) is None
