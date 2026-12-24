"""Mutation-killing tests for custodes_cert/imaging_rules.py (step 13c of v0.1.9).

In-process only and without a read of a file, so tools/mutmut_run.sh can stage this file. tests/test_imaging_rules.py holds
the reasons: the bound computed a second time, the weakened copies and the Lean statements. Here the exact numbers, words and
sentences of every function are pinned at its boundaries."""
from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import fields
from fractions import Fraction as F
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import imaging_rules as ir  # noqa: E402
from custodes_cert.imaging_rules import Chain, Refused, Stage, Violation  # noqa: E402

H = F(1, 2)
Words = dict[str, Any]      # Any: also words of a wrong type, which the module has to refuse


def stencil(*kernel: F | int, **more: Any) -> Stage:
    values: Words = {"name": "s", "kind": "stencil", "kernel": kernel, "border": "ring", "clamp": False, "e": F(0), **more}
    return Stage(**values)


def other(**more: Any) -> Stage:
    values: Words = {"name": "o", "kind": "other", "factor": F(1), "e": F(0), **more}
    return Stage(**values)


def table(*entries: F | int, **more: Any) -> Stage:
    values: Words = {"name": "t", "kind": "table", "table": entries, "e": F(0), **more}
    return Stage(**values)


def blocks(**more: Any) -> Stage:
    values: Words = {"name": "b", "kind": "blocks", "factor": F(1), "e": F(0), **more}
    return Stage(**values)


def chain(*stages: Stage, **more: Any) -> Chain:
    values: Words = {"d0": F(1), "stages": stages, "width": 8, **more}
    return Chain(**values)


def read_again(thing: Stage | Chain, more: Words) -> None:
    """The module's own checks on `thing` with other values. The runtime type checks of the test run, which would refuse a value
    of a wrong type before the module does, see the constructor and not this."""
    changed = object.__new__(type(thing))
    for f in fields(thing):
        object.__setattr__(changed, f.name, more.get(f.name, getattr(thing, f.name)))
    changed.__post_init__()


def said(call: Callable[[], object], kind: type[Exception]) -> str:
    with pytest.raises(kind) as e:
        call()
    assert type(e.value) is kind
    return str(e.value)


BLUR = (F(1, 4), H, F(1, 4))
SHARPEN = (-H, 2, -H)


# ------------------------------------------------------------------------------------------- what cannot be read

def test_a_refusal_holds_its_reason() -> None:
    e = Refused("why", "the text")
    assert (e.reason, str(e)) == ("why", "why: the text")


STAGE_REFUSED: list[tuple[Words, type[Exception], str]] = [
    ({"kind": "gauss"}, ValueError, "kind: 'gauss' is not one of ('stencil', 'blocks', 'table', 'other')"),
    ({"border": "mirror"}, ValueError, "border: 'mirror' is not one of ('ring', 'edge', None)"),
    ({"axis": "z"}, ValueError, "axis: 'z' is not one of ('x', 'y')"),
    ({"encode": "jpeg"}, ValueError, "encode: 'jpeg' is not one of ('none', 'lossless', 'lossy')"),
    ({"e_source": "guess"}, ValueError, "e_source: 'guess' is not one of ('proved', 'declared', 'measured', None)"),
    ({"rounded": 1}, TypeError, "rounded: 1 is not True or False"),
    ({"clamp": 0}, TypeError, "clamp: 0 is not True or False"),
    ({"kernel": None}, ValueError, "s: a stage of kind stencil, and no other, has the numbers of a stencil"),
    ({"kernel": ()}, ValueError, "s: a stage of kind stencil, and no other, has the numbers of a stencil"),
    ({"kind": "other"}, ValueError, "s: a stage of kind stencil, and no other, has the numbers of a stencil"),
    ({"table": (0, 1)}, ValueError, "s: a stage of kind table, and no other, has the numbers of a table"),
    ({"kind": "table", "kernel": None}, ValueError, "s: a stage of kind table, and no other, has the numbers of a table"),
    ({"kernel": (1, 0.5)}, TypeError, "s: 0.5 is not an exact fraction"),
    ({"kernel": (1, True)}, TypeError, "s: True is not an exact fraction"),
    ({"factor": 1.0}, TypeError, "s: 1.0 is not an exact fraction"),
    ({"e": "1/2"}, TypeError, "s: '1/2' is not an exact fraction"),
    ({"factor": F(-1, 9)}, ValueError, "s: a factor or an error below 0"),
    ({"e": F(-1, 9)}, ValueError, "s: a factor or an error below 0"),
]


@pytest.mark.parametrize("more,kind,text", STAGE_REFUSED)
def test_the_words_of_a_refused_stage(more: Words, kind: type[Exception], text: str) -> None:
    assert said(lambda: read_again(stencil(1), more), kind) == text


CHAIN_REFUSED: list[tuple[Words, type[Exception], str]] = [
    ({"d0": 0.5}, TypeError, "d0: 0.5 is not an exact fraction"),
    ({"d0": F(-1, 9)}, ValueError, "d0: an error below 0"),
    ({"level_source": "two"}, ValueError, "level_source: 'two' is not one of ('base', 'previous_level', None)"),
    ({"bound": 2.5}, TypeError, "bound: 2.5 is not an exact fraction"),
    ({"width": 0}, ValueError, "width: the number of samples in a row, at least 1"),
    ({"width": F(8)}, ValueError, "width: the number of samples in a row, at least 1"),
    ({"width": True}, ValueError, "width: the number of samples in a row, at least 1"),
]


@pytest.mark.parametrize("more,kind,text", CHAIN_REFUSED)
def test_the_words_of_a_refused_chain(more: Words, kind: type[Exception], text: str) -> None:
    assert said(lambda: read_again(chain(stencil(1)), more), kind) == text


def test_the_constructors_ask_the_checks() -> None:
    read_again(stencil(1), {})
    read_again(chain(), {})
    assert said(lambda: stencil(1, factor=F(-1)), ValueError) == "s: a factor or an error below 0"
    assert said(lambda: chain(width=0), ValueError) == "width: the number of samples in a row, at least 1"


def test_the_smallest_values_that_are_read() -> None:
    s = stencil(1, factor=0, e=0, rounded=True, clamp=True, border="edge", axis="y", encode="lossless", e_source="proved")
    assert (s.factor, s.e, s.rounded, s.clamp) == (0, 0, True, True)
    c = chain(s, d0=0, width=1, level_source="base", bound=0)
    assert (c.d0, c.width, c.level_source, c.bound) == (0, 1, "base", 0)


# ------------------------------------------------------------------------------------------- factors

RINGS = stencil(*SHARPEN), stencil(*BLUR)
# on 1, 2, 3 and more samples these three have the factors 0, 20, 16
KERNELS: tuple[tuple[int, ...], ...] = ((0, 1, -1), (-1, -2, -1), (1, 2, -1, 2))
THREE = [stencil(*k, border="edge") for k in KERNELS]
COLUMN = [stencil(*k, border="edge", axis="y") for k in KERNELS]
BOUNDS: list[tuple[str, Chain, F]] = [
    ("no stage", chain(d0=F(3)), F(3)),
    ("composed", chain(*RINGS), F(3, 2)),
    ("the error before the first and each own error", chain(stencil(*SHARPEN, e=F(1, 3)), stencil(*BLUR, e=F(1, 5)), d0=F(2)),
     2 * F(3, 2) + F(1, 3) + F(1, 5)),
    ("an own error before a larger factor", chain(other(e=F(1)), other(factor=3)), F(6)),
    ("a clamp between", chain(stencil(*BLUR, clamp=True), stencil(*SHARPEN)), F(3)),
    ("a clamp after the last changes nothing", chain(stencil(*BLUR), stencil(*SHARPEN, clamp=True)), F(3, 2)),
    ("clamp not stated", chain(stencil(*BLUR, clamp=None), stencil(*SHARPEN)), F(3)),
    ("two borders", chain(stencil(*BLUR, border="edge"), stencil(*SHARPEN)), F(3)),
    ("no border twice", chain(stencil(*BLUR, border=None), stencil(*SHARPEN, border=None)), F(3)),
    ("two axes", chain(stencil(*BLUR, axis="y"), stencil(*SHARPEN)), F(3)),
    ("the axis of the stage between", chain(stencil(*BLUR), stencil(*SHARPEN, axis="y"), stencil(1)), F(3)),
    ("both along y", chain(stencil(*BLUR, axis="y"), stencil(*SHARPEN, axis="y")), F(3, 2)),
    ("no width", chain(*RINGS, width=None), F(3)),
    ("signs, no width", chain(stencil(1, -2, 4), width=None), F(7)),
    ("one sample, border stated", chain(stencil(*SHARPEN), width=1), F(1)),
    ("one sample, border not stated", chain(stencil(*SHARPEN, border=None), width=1), F(3)),
    ("three on 1", chain(*THREE, width=1), F(0)),
    ("three on 2", chain(*THREE, width=2), F(20)),
    ("three on 3", chain(*THREE, width=3), F(16)),
    ("three on 100", chain(*THREE, width=100), F(16)),
    ("blocks, then three on at most 1", chain(blocks(), *THREE, width=1), F(0)),
    ("blocks, then three on at most 2", chain(blocks(), *THREE, width=2), F(20)),
    ("blocks, then three", chain(blocks(), *THREE, width=12), F(20)),
    ("three, then blocks", chain(*THREE, blocks(), width=12), F(16)),
    ("another stage, then three", chain(other(), *THREE, width=12), F(16)),
    ("three along y on 1", chain(*COLUMN, width=1), F(20)),
    ("two weights along y", chain(stencil(1, -1, axis="y")), F(2)),
    ("a ring of two samples", chain(stencil(1, 0, -1), width=2), F(0)),
    ("three along y on a ring", chain(*(stencil(*k, axis="y") for k in KERNELS)), F(10)),
    ("table", chain(table(9, 5, 5, 4, 7)), F(4)),
    ("table with one entry", chain(table(3, e=F(1))), F(1)),
    ("other", chain(other(factor=F(5, 2)), other(factor=3)), F(15, 2)),
    ("runs on both sides", chain(*RINGS, other(factor=2), *RINGS, other(e=F(7))), F(9, 2) + 7),
]


@pytest.mark.parametrize("c,want", [b[1:] for b in BOUNDS], ids=[b[0] for b in BOUNDS])
def test_the_composed_bound(c: Chain, want: F) -> None:
    got = ir.composed_bound(c)
    assert got == want and type(got) is F
    ir.check_composed(c, want)
    for wrong in (want + F(1, 7), want - F(1, 7)):
        assert said(lambda: ir.check_composed(c, wrong), Refused) == f"composed_bound_mismatch: stated {wrong}, computed {want}"


def test_a_bound_that_cannot_be_computed() -> None:
    missing = Stage("last", "other", e=F(0))
    assert said(lambda: ir.composed_bound(chain(other(), missing)), Refused) == "factor_missing: stage 1 (last) states no factor"
    assert said(lambda: ir.composed_bound(chain(other(), other(e=None))), Refused) == "own_error_missing: stage 1 (o) states no own error"
    assert said(lambda: ir.check_composed(chain(other()), True), Refused) == "composed_bound_mismatch: stated True, computed 1"
    ir.check_composed(chain(other()), 1)


# ------------------------------------------------------------------------------------------- the four rules

ROUND: Words = {"rounded": True, "e": H, "e_source": "proved"}
LOSSY: Words = {"encode": "lossy", "e": F(3), "e_source": "measured"}
BOTH: Words = {**ROUND, "encode": "lossy"}
CHAINED = (2, "chained_level_without_bound", None, "the level is made from the previous one: take it from level 0, or state a bound")
ROUNDED = (1, "rounded_more_than_once", None, "2 stages round: compose exactly and round once, or state a bound")
LOST = (3, "second_lossy_encode", None, "2 stages encode with loss: encode with loss once, or state a bound")
UNDERSTATED = "rounds: its own error is at least 1/2 unless it was measured, stated"
RULES: list[tuple[str, Chain, list[tuple[int, str, int | None, str]]]] = [
    ("nothing", chain(), []),
    ("one rounded, one lossy", chain(other(**ROUND), other(**LOSSY)), []),
    ("two rounded", chain(other(**ROUND), other(**ROUND)), [ROUNDED]),
    ("two rounded, the bound", chain(other(**ROUND), other(**ROUND), d0=F(0), bound=F(1)), []),
    ("two rounded, a smaller bound", chain(other(**ROUND), other(**ROUND), d0=F(0), bound=F(3, 4)),
     [(1, "bound_understated", None, "stated 3/4, needed 1")]),
    ("two lossy", chain(other(**LOSSY), other(**LOSSY)), [LOST]),
    ("two lossy, a smaller bound", chain(other(**LOSSY), other(**LOSSY), d0=F(0), bound=F(5)),
     [(3, "bound_understated", None, "stated 5, needed 6")]),
    ("a level of the previous one", chain(other(**ROUND), level_source="previous_level"), [CHAINED]),
    ("that rule before the first", chain(other(**ROUND), other(**ROUND), level_source="previous_level"), [CHAINED]),
    ("a level of the previous one, a smaller bound", chain(other(), level_source="previous_level", bound=F(0)),
     [(2, "bound_understated", None, "stated 0, needed 1")]),
    ("rounded and lossy twice", chain(other(**BOTH), other(**BOTH)), [ROUNDED, LOST]),
    ("rounded and lossy twice, a smaller bound", chain(other(**BOTH), other(**BOTH), bound=H),
     [(1, "bound_understated", None, "stated 1/2, needed 2")]),
    ("a smaller bound and no other rule", chain(other(), bound=F(1, 3)), [(1, "bound_understated", None, "stated 1/3, needed 1")]),
    ("no own error, no loss, no bound", chain(other(e=None)), []),
    ("no own error, lossless, no bound", chain(other(e=None, encode="lossless")), []),
    ("no own error and loss", chain(other(), other(e=None, encode="lossy")), [(3, "own_error_missing", 1, "stage 1 (o) states no own error e")]),
    ("no own error and a bound", chain(other(e=None), bound=F(9)), [(1, "own_error_missing", 0, "stage 0 (o) states no own error e")]),
    ("no own error, loss and a bound", chain(other(e=None, encode="lossy"), bound=F(9)),
     [(3, "own_error_missing", 0, "stage 0 (o) states no own error e")]),
    ("rounded without an own error", chain(other(e=None, rounded=True)), []),
    ("rounded, 49/100 declared", chain(other(rounded=True, e=F(49, 100), e_source="declared")),
     [(1, "rounding_error_understated", 0, f"stage 0 (o) {UNDERSTATED} 49/100")]),
    ("rounded, no source", chain(other(rounded=True)), [(1, "rounding_error_understated", 0, f"stage 0 (o) {UNDERSTATED} 0")]),
    ("rounded, 0 measured", chain(other(rounded=True, e_source="measured")), []),
    ("not rounded, 0 declared", chain(other(e_source="declared")), []),
    ("no factor", chain(other(factor=None)), [(4, "factor_missing", 0, "stage 0 (o) states no factor")]),
    ("no factor and a bound", chain(other(factor=None), bound=F(9)), [(4, "factor_missing", 0, "stage 0 (o) states no factor")]),
    ("a factor too small", chain(other(), stencil(*SHARPEN, factor=F(5, 2))),
     [(4, "factor_understated", 1, "stage 1 (s) states the factor 5/2, computed 3")]),
    ("each factor right, larger or for its stage alone", chain(stencil(*SHARPEN, factor=3), stencil(*BLUR, factor=2), table(0, 4, factor=4)), []),
    ("a table and blocks too small", chain(table(0, 4, factor=3), blocks(factor=H)),
     [(4, "factor_understated", 0, "stage 0 (t) states the factor 3, computed 4"),
      (4, "factor_understated", 1, "stage 1 (b) states the factor 1/2, computed 1")]),
    ("three faults of two stages", chain(other(rounded=True, factor=None), other(e=None), bound=F(9)),
     [(1, "rounding_error_understated", 0, f"stage 0 (o) {UNDERSTATED} 0"), (4, "factor_missing", 0, "stage 0 (o) states no factor"),
      (1, "own_error_missing", 1, "stage 1 (o) states no own error e")]),
]


@pytest.mark.parametrize("c,want", [r[1:] for r in RULES], ids=[r[0] for r in RULES])
def test_the_rules(c: Chain, want: list[tuple[int, str, int | None, str]]) -> None:
    assert ir.violations(c) == [Violation(*w) for w in want]
