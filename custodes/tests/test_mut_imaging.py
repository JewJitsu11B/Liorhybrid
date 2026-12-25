"""Mutation-killing tests for custodes_cert/imaging.py and custodes_cert/specs_imaging.py (step 8 of v0.1.9).

In-process only and without a read of a file, so tools/mutmut_run.sh can stage this file. The producer is pinned at its
boundaries (weights equal to the factor, rounding error of exactly 1/2, budget equal to the bound or to the measured
error, first of two equal summands, a last cell that is shorter), the decoder at every limit and with its exact words."""
from __future__ import annotations

import sys
from collections.abc import Sequence
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import imaging, specs, specs_imaging  # noqa: E402
from custodes_cert.imaging import Stage  # noqa: E402
from custodes_cert.schema import SchemaError  # noqa: E402
from custodes_cert.specs_imaging import QImgGrid, QImgStack  # noqa: E402

BLUR = (F(1, 4), F(1, 2), F(1, 4))
SHARPEN = (F(-1, 2), F(2), F(-1, 2))
READ = Stage("other", "declared", F(1), F(1), (F(1),))
CHAIN = [READ, Stage("round", "proved", F(1, 2), F(3), SHARPEN), Stage("round", "proved", F(1, 2), F(1), BLUR)]


# ------------------------------------------------------------------------------------------- the producer

def test_terms_and_bound() -> None:
    assert imaging.terms([]) == [] and imaging.bound(F(7), []) == F(7)
    assert imaging.terms(CHAIN) == [F(3), F(1, 2), F(1, 2)]
    assert imaging.bound(F(0), CHAIN) == F(4) and imaging.bound(F(1, 3), CHAIN) == F(5)
    uneven = [Stage("other", "declared", F(e), F(factor)) for e, factor in ((1, 2), (10, 3), (100, 5))]
    assert imaging.terms(uneven) == [F(15), F(50), F(100)]
    assert imaging.bound(F(1), uneven) == F(30 + 165)


def test_a_stage_lists_no_weights_unless_told() -> None:
    assert Stage("exact", "proved", F(0), F(1)).weights == ()


def test_verdict_is_strict_on_both_sides() -> None:
    assert [imaging.verdict(F(4), F(2), F(t)) for t in (5, 4, 3, 2, 1)] == ["pass", "abstain", "abstain", "abstain", "fail"]
    assert imaging.verdict(F(2), F(2), F(2)) == "abstain"
    assert imaging.verdict(F(2), F(3), F(5, 2)) == "pass"       # the bound is asked first


def one(kind: str, source: str, e: F, factor: F, weights: Sequence[F] = ()) -> list[Stage]:
    return [Stage("exact", "proved", F(0), F(1)), Stage(kind, source, e, factor, tuple(weights))]


@pytest.mark.parametrize("stages,measured,scope,said", [
    (CHAIN, F(4), "all_inputs", None),                                                  # M = U is still a run
    (CHAIN, F(17, 4), "all_inputs", "measured_exceeds_bound"),
    (one("round", "proved", F(1, 2), F(3), SHARPEN), F(0), "all_inputs", None),         # weights add up to L
    (one("round", "proved", F(1, 2), F(5, 2), SHARPEN), F(0), "all_inputs", "factor_understated"),
    (one("round", "proved", F(1, 2), F(0)), F(0), "all_inputs", None),                  # none listed: L is taken as given
    (one("round", "proved", F(1, 3), F(1)), F(0), "all_inputs", "rounding_error_understated"),
    (one("round", "measured", F(1, 3), F(1)), F(0), "listed_inputs", None),
    (one("round", "measured", F(1, 3), F(1)), F(0), "all_inputs", "scope_exceeds_evidence"),
    (one("other", "declared", F(1, 3), F(1)), F(0), "all_inputs", None),
    (one("other", "proved", F(1), F(1)), F(0), "all_inputs", "source_not_supported"),
    (one("round", "declared", F(1), F(1)), F(0), "all_inputs", "source_not_supported"),
    (one("exact", "declared", F(1), F(1)), F(0), "all_inputs", "source_not_supported"),
    (one("exact", "measured", F(1), F(1)), F(0), "listed_inputs", "source_not_supported"),
    (one("sharpen", "proved", F(1), F(1)), F(0), "all_inputs", "source_not_supported"),
    # two faults at once: the first of the fixed order is named
    (one("round", "proved", F(0), F(1), SHARPEN), F(9), "all_inputs", "factor_understated"),
    (one("round", "proved", F(0), F(1)) + one("exact", "measured", F(0), F(1)), F(9), "all_inputs", "rounding_error_understated"),
    (one("exact", "measured", F(0), F(1)), F(9), "all_inputs", "scope_exceeds_evidence"),
    (one("exact", "measured", F(0), F(1)), F(9), "listed_inputs", "source_not_supported"),
])
def test_obstacle(stages: list[Stage], measured: F, scope: str, said: str | None) -> None:
    assert imaging.obstacle(stages, measured, F(0), scope) == said


def test_the_start_error_counts_for_the_measured_one() -> None:
    assert imaging.obstacle(CHAIN, F(7), F(1), "all_inputs") is None
    assert imaging.obstacle(CHAIN, F(8), F(1), "all_inputs") == "measured_exceeds_bound"


def test_cells() -> None:
    assert imaging.cells(10, 4) == ([0, 4, 8], [4, 8, 10])
    assert imaging.cells(8, 4) == ([0, 4], [4, 8])
    assert imaging.cells(3, 4) == ([0], [3]) and imaging.cells(1, 1) == ([0], [1])


# ------------------------------------------------------------------------------------------- the specs

STACK: dict[str, object] = {
    "n": 3, "d0": "0", "kind": ["other", "round", "round"], "e_source": ["declared", "proved", "proved"],
    "e": ["1", "1/2", "1/2"], "L": ["1", "3", "1"], "kernel": [["1"], ["-1/2", "2", "-1/2"], ["1/4", "1/2", "1/4"]],
    "U": "4", "M": "2", "t": "5", "dominant": 0, "scope": "all_inputs", "verdict": "pass"}
GRID: dict[str, object] = {
    "W": 10, "H": 7, "x0": [0, 4, 8], "x1": [4, 8, 10], "y0": [0, 4], "y1": [4, 7], "lw": [5, 3], "lh": [4, 2],
    "fx": ["2", "10/3"], "fy": ["7/4", "7/2"]}


def test_produce_a_chain() -> None:
    assert QImgStack.produce(CHAIN, F(2), F(5)) == STACK
    other = QImgStack.produce([*CHAIN[::-1], Stage("exact", "proved", F(0), F(2))], F(1), F(4), F(1, 2), "listed_inputs")
    assert other == {
        "n": 4, "d0": "1/2", "kind": ["round", "round", "other", "exact"], "e_source": ["proved", "proved", "declared", "proved"],
        "e": ["1/2", "1/2", "1", "0"], "L": ["1", "3", "1", "2"],
        "kernel": [["1/4", "1/2", "1/4"], ["-1/2", "2", "-1/2"], ["1"], []],
        "U": "9", "M": "1", "t": "4", "dominant": 0, "scope": "listed_inputs", "verdict": "abstain"}
    later = [Stage("other", "declared", F(e), F(1)) for e in (1, 2, 2)]
    assert QImgStack.produce(later, F(0), F(0))["dominant"] == 1           # the first of the two largest summands


@pytest.mark.parametrize("stages,measured,why", [
    ([], F(0), "no stage"), (CHAIN, F(5), "measured_exceeds_bound"),
    (one("other", "measured", F(0), F(1)), F(0), "scope_exceeds_evidence")])
def test_no_certificate_for_a_wrong_chain(stages: list[Stage], measured: F, why: str) -> None:
    with pytest.raises(SchemaError) as e:
        QImgStack.produce(stages, measured, F(9))
    assert str(e.value) == f"no certificate for this chain: {why}"


def test_produce_a_grid() -> None:
    assert QImgGrid.produce(10, 7, 4, [(5, 4), (3, 2)]) == GRID
    assert QImgGrid.produce(1, 1, 1) == {"W": 1, "H": 1, "x0": [0], "x1": [1], "y0": [0], "y1": [1], "lw": [], "lh": [],
                                         "fx": [], "fy": []}


@pytest.mark.parametrize("sizes,levels", [((0, 7, 4), []), ((10, 0, 4), []), ((10, 7, 0), []), ((10, 7, 4), [(5, 0)]),
                                          ((10, 7, 4), [(5, 4), (0, 2)])])
def test_no_grid_without_pixels(sizes: tuple[int, int, int], levels: list[tuple[int, int]]) -> None:
    with pytest.raises(SchemaError) as e:
        QImgGrid.produce(*sizes, levels)
    assert str(e.value) == "every size must be at least 1"


def test_the_texts_for_lean() -> None:
    chain, grid = specs.get("Q.img_stack"), specs.get("Q.img_grid")
    assert type(chain) is QImgStack and type(grid) is QImgGrid
    assert (chain.field, chain.check, chain.sound, chain.statement) == (
        "Q", "Custodes.Imaging.checkStack c", "Custodes.Imaging.checkStack_sound", "Custodes.Imaging.StackClaim c")
    assert (grid.field, grid.check, grid.sound, grid.statement) == (
        "Q", "Custodes.Imaging.checkGrid c", "Custodes.Imaging.checkGrid_sound", "Custodes.Imaging.GridClaim c")
    assert specs.PRODUCERS["Q.img_stack"] is QImgStack.produce and specs.PRODUCERS["Q.img_grid"] is QImgGrid.produce
    data = {**STACK, "kind": ["other", "exact", "round"], "e_source": ["measured", "proved", "proved"], "kernel": [[], [], ["1/4"]],
            "d0": "1/3", "scope": "listed_inputs", "verdict": "abstain", "dominant": 2}
    assert chain.render(data, None, "auto").split("\n\n")[0] == (
        "def c : Custodes.Imaging.StackCert := ⟨1/3, [⟨.otherStage, .measured, 1, 1, []⟩, ⟨.exactStage, .proved, 1/2, 3, []⟩, "
        "⟨.roundStage, .proved, 1/2, 1, [(1/4 : ℚ)]⟩], 4, 2, 5, 2, .listedInputs, .abstain⟩")
    assert "[(1 : ℚ)]⟩, ⟨" in chain.render(STACK, None, "auto") and ".allInputs, .pass⟩" in chain.render(STACK, None, "auto")
    assert ".fail⟩" in chain.render({**STACK, "verdict": "fail"}, None, "auto")
    assert grid.render(GRID, None, "auto").split("\n\n")[0] == (
        "def c : Custodes.Imaging.GridCert := ⟨10, 7, [(0, 4), (4, 8), (8, 10)], [(0, 4), (4, 7)], [⟨5, 4, 2, 7/4⟩, "
        "⟨3, 2, 10/3, 7/2⟩]⟩")


def refusal(spec_id: str, data: dict[str, object]) -> str | None:
    try:
        specs.get(spec_id).render(data, None, "auto")
    except SchemaError as e:
        return str(e)
    return None


def chain(n: int, weights: Sequence[int]) -> dict[str, object]:
    return {**STACK, "n": n, "kind": ["exact"] * n, "e_source": ["proved"] * n, "e": ["0"] * n, "L": ["1"] * n,
            "kernel": [["0"] * w for w in weights] + [[]] * (n - len(weights))}


def cut(columns: int, rows: int, levels: int) -> dict[str, object]:
    return {**GRID, "x0": [0] * columns, "x1": [1] * columns, "y0": [0] * rows, "y1": [1] * rows, "lw": [1] * levels,
            "lh": [1] * levels, "fx": ["1"] * levels, "fy": ["1"] * levels}


BIG = 9_007_199_254_740_991


@pytest.mark.parametrize("data", [
    STACK, chain(1, [0]), chain(64, []), chain(1, [400]), chain(3, [398, 1, 1]), {**STACK, "dominant": 63},
    {**STACK, "d0": "0", "U": "0", "M": "0", "t": "0", "e": ["0", "0", "0"], "L": ["0", "0", "0"]}])
def test_the_limits_of_a_chain_are_accepted(data: dict[str, object]) -> None:
    assert refusal("Q.img_stack", data) is None


@pytest.mark.parametrize("data", [
    GRID, cut(1, 1, 0), cut(4096, 4096, 32), {**GRID, "W": 1, "H": 1}, {**GRID, "W": BIG, "H": BIG},
    {**GRID, "x1": [0, 8, BIG], "y0": [BIG, 0], "lw": [BIG, 1], "lh": [1, BIG]}, {**GRID, "fx": ["-2", "0"]}])
def test_the_limits_of_a_grid_are_accepted(data: dict[str, object]) -> None:
    assert refusal("Q.img_grid", data) is None


STACK_KEY_TEXT = "the data keys must be exactly n, d0, kind, e_source, e, L, kernel, U, M, t, dominant, scope, verdict"
GRID_KEY_TEXT = "the data keys must be exactly W, H, x0, x1, y0, y1, lw, lh, fx, fy"


REFUSED_CHAINS: list[tuple[dict[str, object], str]] = [
    ({"note": 1}, f"Q.img_stack: unknown data key 'note'; {STACK_KEY_TEXT}"),
    ({"n": 0}, "n must be an integer in [1, 64], got 0"),
    ({"n": 65}, "n must be an integer in [1, 64], got 65"),
    ({"n": "3"}, "n must be an integer in [1, 64], got '3'"),
    ({"n": True}, "n must be an integer in [1, 64], got True"),
    ({"n": 2}, "kind must be a list of 2 entries"),
    ({"kind": "other"}, "kind must be a list of 3 entries"),
    ({"e_source": ["proved"] * 2}, "e_source must be a list of 3 entries"),
    ({"e": ["0"] * 4}, "e must be a list of 3 entries"),
    ({"L": []}, "L must be a list of 3 entries"),
    ({"kernel": [[], []]}, "kernel must be a list of 3 entries"),
    ({"kernel": [[], "1", []]}, "kernel[1] must be a list of 0 to 400 entries"),
    ({"kernel": [[], [], ["0"] * 401]}, "kernel holds more than 400 weights"),
    ({"kernel": [["0"] * 200, ["0"] * 201, []]}, "kernel holds more than 400 weights"),
    ({"kind": ["other", "Round", "round"]}, "kind[1] must be one of exact, round, other, got 'Round'"),
    ({"kind": [0, "round", "round"]}, "kind[0] must be one of exact, round, other, got 0"),
    ({"e_source": ["declared", "proved", "known"]}, "e_source[2] must be one of proved, declared, measured, got 'known'"),
    ({"e": ["1", "-1/2", "1/2"]}, "e[1] must be nonnegative, got -1/2"),
    ({"L": ["1", "3", "-1"]}, "L[2] must be nonnegative, got -1"),
    ({"d0": "-1"}, "d0 must be nonnegative, got -1"),
    ({"U": "-4"}, "U must be nonnegative, got -4"),
    ({"M": "-1/3"}, "M must be nonnegative, got -1/3"),
    ({"t": "-5"}, "t must be nonnegative, got -5"),
    ({"dominant": 64}, "dominant must be an integer in [0, 63], got 64"),
    ({"dominant": -1}, "dominant must be an integer in [0, 63], got -1"),
    ({"scope": "some"}, "scope must be one of all_inputs, listed_inputs, got 'some'"),
    ({"verdict": None}, "verdict must be one of pass, fail, abstain, got None"),
]


@pytest.mark.parametrize("change,said", REFUSED_CHAINS)
def test_the_words_of_a_refused_chain(change: dict[str, object], said: str) -> None:
    assert refusal("Q.img_stack", {**STACK, **change}) == said


REFUSED_GRIDS: list[tuple[dict[str, object], str]] = [
    ({"note": 1}, f"Q.img_grid: unknown data key 'note'; {GRID_KEY_TEXT}"),
    ({"W": 0}, f"W must be an integer in [1, {BIG}], got 0"),
    ({"W": BIG + 1}, f"W must be an integer in [1, {BIG}], got {BIG + 1}"),
    ({"H": 0}, f"H must be an integer in [1, {BIG}], got 0"),
    ({"H": BIG + 1}, f"H must be an integer in [1, {BIG}], got {BIG + 1}"),
    ({"x0": [], "x1": []}, "x0 must be a list of 1 to 4096 entries"),
    ({"y0": [0] * 4097}, "y0 must be a list of 1 to 4096 entries"),
    ({"x1": [4, 8]}, "x1 must be a list of 3 entries"),
    ({"y1": [4, 7, 7]}, "y1 must be a list of 2 entries"),
    ({"x0": [0, -4, 8]}, f"x0[1] must be an integer in [0, {BIG}], got -4"),
    ({"x1": [4, 8, BIG + 1]}, f"x1[2] must be an integer in [0, {BIG}], got {BIG + 1}"),
    ({"y0": ["0", 4]}, f"y0[0] must be an integer in [0, {BIG}], got '0'"),
    ({"y1": [4, 7.0]}, f"y1[1] must be an integer in [0, {BIG}], got 7.0"),
    ({"lw": [1] * 33}, "lw must be a list of 0 to 32 entries"),
    ({"lh": [4]}, "lh must be a list of 2 entries"),
    ({"fx": ["2"]}, "fx must be a list of 2 entries"),
    ({"fy": ["2"]}, "fy must be a list of 2 entries"),
    ({"lw": [5, 0]}, f"lw[1] must be an integer in [1, {BIG}], got 0"),
    ({"lh": [0, 2]}, f"lh[0] must be an integer in [1, {BIG}], got 0"),
    ({"lw": [BIG + 1, 3]}, f"lw[0] must be an integer in [1, {BIG}], got {BIG + 1}"),
    ({"lh": [4, BIG + 1]}, f"lh[1] must be an integer in [1, {BIG}], got {BIG + 1}"),
]


@pytest.mark.parametrize("change,said", REFUSED_GRIDS)
def test_the_words_of_a_refused_grid(change: dict[str, object], said: str) -> None:
    assert refusal("Q.img_grid", {**GRID, **change}) == said


@pytest.mark.parametrize("key", STACK)
def test_a_chain_needs_every_key(key: str) -> None:
    assert refusal("Q.img_stack", {k: v for k, v in STACK.items() if k != key}) == f"Q.img_stack: missing data key {key!r}; {STACK_KEY_TEXT}"


@pytest.mark.parametrize("key", GRID)
def test_a_grid_needs_every_key(key: str) -> None:
    assert refusal("Q.img_grid", {k: v for k, v in GRID.items() if k != key}) == f"Q.img_grid: missing data key {key!r}; {GRID_KEY_TEXT}"


@pytest.mark.parametrize("spec_id,data", [
    ("Q.img_stack", {**STACK, "e": ["1", "2/4", "1/2"]}), ("Q.img_stack", {**STACK, "kernel": [["1.0"], [], []]}),
    ("Q.img_grid", {**GRID, "fx": ["4/2", "10/3"]}), ("Q.img_grid", {**GRID, "fy": ["7/4", 3.5]})])
def test_every_number_is_read_as_an_exact_one(spec_id: str, data: dict[str, object]) -> None:
    assert refusal(spec_id, data) is not None


def test_the_tables_of_words() -> None:
    assert specs_imaging.KINDS == {"exact": "exactStage", "round": "roundStage", "other": "otherStage"}
    assert specs_imaging.SOURCES == {"proved": "proved", "declared": "declared", "measured": "measured"}
    assert specs_imaging.SCOPES == {"all_inputs": "allInputs", "listed_inputs": "listedInputs"}
    assert specs_imaging.VERDICTS == {"pass": "pass", "fail": "fail", "abstain": "abstain"}
    assert imaging.SOURCES == {"exact": ("proved",), "round": ("proved", "measured"), "other": ("declared", "measured")}
