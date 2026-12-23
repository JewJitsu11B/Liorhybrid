"""Mutation-killing tests for custodes_cert/moderation.py (the untrusted producer of the F4 certificates).

In-process only, so tools/mutmut_run.sh can stage this file. Each helper is pinned at its boundaries:
infinity (None) on either side, equality at the threshold (strict inequalities abstain), truncation at 0."""
from __future__ import annotations

import sys
from fractions import Fraction as F
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import moderation as md  # noqa: E402

Ext = F | None
LINE: list[list[Ext]] = [[F(abs(u - v)) for v in range(3)] for u in range(3)]
MONO: list[list[Ext]] = [[F(0) if u >= v else None for v in range(3)] for u in range(3)]


def test_ext_arithmetic() -> None:
    assert md.ext_add(F(1), F(2)) == F(3)
    assert md.ext_add(None, F(2)) is None
    assert md.ext_add(F(2), None) is None
    assert md.ext_add(None, None) is None
    assert md.ext_le(F(1), F(1)) and md.ext_le(F(1), F(2)) and not md.ext_le(F(2), F(1))
    assert md.ext_le(F(5), None) and md.ext_le(None, None)
    assert not md.ext_le(None, F(5))
    assert md.ext_lt(F(1), F(2)) and not md.ext_lt(F(1), F(1)) and not md.ext_lt(F(2), F(1))
    assert md.ext_lt(F(1), None)
    assert not md.ext_lt(None, None) and not md.ext_lt(None, F(1))


def test_metric_ok() -> None:
    assert md.metric_ok(LINE)
    assert md.metric_ok(MONO)
    assert md.metric_ok([])
    assert not md.metric_ok([[F(0), F(1)], [F(1)]])                          # ragged
    assert not md.metric_ok([[F(0), F(1)], [F(1), F(1, 2)]])                 # nonzero diagonal
    assert not md.metric_ok([[F(0), F(-1)], [F(1), F(0)]])                   # negative
    assert not md.metric_ok([[F(0), F(1), F(3)], [F(1), F(0), F(1)], [F(3), F(1), F(0)]])   # 3 > 1 + 1
    assert md.metric_ok([[F(0), F(1), F(2)], [F(1), F(0), F(1)], [F(2), F(1), F(0)]])      # 2 = 1 + 1
    assert not md.metric_ok([[F(0), None, F(1)], [F(1), F(0), F(1)], [F(1), F(1), F(0)]])  # inf > 1 + 1
    assert not md.metric_ok([[None]])                                        # infinite diagonal


def test_consistent() -> None:
    assert md.consistent(LINE, [0, 2], [F(0), F(2)])                  # 2 - 0 = d(0, 2): equality holds
    assert not md.consistent(LINE, [0, 2], [F(0), F(5, 2)])
    assert not md.consistent(LINE, [0, 2], [F(5, 2), F(0)])
    assert md.consistent(MONO, [0, 2], [F(0), F(7)])                  # d(0, 2) infinite, d(2, 0) = 0
    assert not md.consistent(MONO, [0, 2], [F(7), F(0)])              # 7 > 0 + d(2, 0)
    assert md.consistent(LINE, [1], [F(9)])


def test_low_term_and_bounds() -> None:
    assert md.low_term(F(3), F(1)) == F(2)
    assert md.low_term(F(1), F(3)) == F(0)
    assert md.low_term(F(1), F(1)) == F(0)
    assert md.low_term(F(3), None) == F(0)
    assert md.bounds(LINE, [0, 2], [F(1), F(3)], 1) == (F(2), F(2))
    assert md.bounds(LINE, [0, 2], [F(1), F(3)], 0) == (F(1), F(1))
    assert md.bounds(LINE, [0], [F(1)], 2) == (F(0), F(3))
    assert md.bounds(MONO, [0], [F(5)], 2) == (F(5), None)
    assert md.bounds(MONO, [2], [F(5)], 0) == (F(0), F(5))
    assert md.bounds(MONO, [0, 2], [F(5), F(1)], 1) == (F(5), F(1))


def test_cond_verdict() -> None:
    assert md.cond_verdict(F(2), F(3), F(1)) == "accept"
    assert md.cond_verdict(F(2), F(3), F(2)) == "abstain"
    assert md.cond_verdict(F(0), F(1), F(2)) == "reject"
    assert md.cond_verdict(F(0), F(1), F(1)) == "abstain"
    assert md.cond_verdict(F(0), None, F(9)) == "abstain"
    assert md.cond_verdict(F(1), None, F(0)) == "accept"


def test_contrast_verdict() -> None:
    # accept iff U2 + tau < L1
    assert md.contrast_verdict(F(5), F(6), F(0), F(1), F(1)) == "accept"
    assert md.contrast_verdict(F(5), F(6), F(0), F(1), F(4)) == "abstain"     # 1 + 4 = 5: tie abstains
    assert md.contrast_verdict(F(5), F(6), F(0), None, F(1)) == "abstain"     # U2 infinite
    # reject iff U1 < L2 + tau
    assert md.contrast_verdict(F(0), F(1), F(3), F(4), F(1)) == "reject"
    assert md.contrast_verdict(F(0), F(1), F(0), F(4), F(1)) == "abstain"     # 1 = 0 + 1: tie abstains
    assert md.contrast_verdict(F(0), None, F(3), F(4), F(1)) == "abstain"     # U1 infinite
    assert md.contrast_verdict(F(0), F(1), F(3), None, F(1)) == "reject"


def test_contrast_reject_adds_tau_to_the_lower_bound() -> None:
    assert md.contrast_verdict(F(0), F(2), F(1), F(5), F(2)) == "reject"      # 2 < 1 + 2
    assert md.contrast_verdict(F(0), F(2), F(1), F(5), F(1)) == "abstain"     # 2 = 1 + 1
