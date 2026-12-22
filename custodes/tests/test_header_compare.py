"""The plan of the header comparison (tools/header_compare.py), without Lean: which certificates are loaded together.

The case behind it is run-7c1dae6480: all modules were loaded at once, `det` emitted under two engines defines the same
names, and Lean said so only after 181 s of compiling. The comparison itself needs Lean:
tests/test_emit_imports.py::test_same_declarations_as_under_the_whole_library."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from tools import header_compare as hc  # noqa: E402

DET = REPO / "python" / "examples" / "det.json"


def det_pair() -> dict[str, str]:
    return hc.with_modules([hc.certificate(DET), hc.certificate(DET, None, "matrix")])


def no_lean(*args: str) -> tuple[int, str]:
    raise AssertionError(f"Lean was started: {args}")


def test_one_certificate_under_two_engines_in_one_group_is_refused_by_name(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The way of run-7c1dae6480, one group for everything, is refused before Lean starts and before a file is
    written."""
    monkeypatch.setattr(hc, "lean", no_lean)
    src = det_pair()
    a, b = src
    with pytest.raises(hc.PlanError) as e:
        hc.compare({m: (s, hc.whole_library(s)) for m, s in src.items()}, tmp_path, plan=[[a, b]])
    assert str(e.value) == (f"{a} and {b} both define CustodesRun.C84868f9381f77a1b.A: "
                            "they cannot be loaded together")
    assert list(tmp_path.iterdir()) == []


def test_the_grouping_separates_them() -> None:
    src = det_pair()
    a, b = src
    assert hc.groups(src) == [[a], [b]]


def test_a_clash_only_in_the_second_side_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hc, "lean", no_lean)
    pairs = {"M": ("def a := 1\n", "def a := 1\n"), "N": ("def b := 1\n", "def a := 1\n")}
    with pytest.raises(hc.PlanError, match="^M and N both define a: "):
        hc.compare(pairs, tmp_path)


def test_equal_file_names_stay_apart() -> None:
    """The refused fixtures of G5 are all called bad.json; 12 of them once shared one file."""
    refused = hc.labeled_sources("refused")
    assert len(refused) >= 12
    assert len(hc.with_modules(refused)) == len(refused)
    same = hc.with_modules([("d bad", "def a := 1\n"), ("d bad", "def b := 1\n"), ("d_bad", "def c := 1\n")])
    assert list(same.values()) == ["def a := 1\n", "def b := 1\n", "def c := 1\n"]


def test_a_repeated_text_is_compared_once() -> None:
    assert hc.distinct([("a", "x"), ("b", "y"), ("c", "x"), ("a", "z")]) == [("a", "x"), ("b", "y"), ("a", "z")]


def test_every_source_lands_in_exactly_one_group() -> None:
    labeled = [s for name in hc.SETS for s in hc.labeled_sources(name)]
    src = hc.with_modules(labeled)
    assert len(src) == len(labeled) > 150
    plan = hc.groups(src)
    assert sorted(m for g in plan for m in g) == sorted(src)
    for g in plan:                                   # counted here, not by check_plan
        names = [n for m in g for n in hc.defined_names(src[m])]
        assert names and len(names) == len(set(names))
    hc.check_plan(plan, src)
    for s in src.values():
        assert hc.defined_names(hc.whole_library(s)) == hc.defined_names(s)


@pytest.mark.parametrize("plan,wrong", [([["M"]], "N"), ([["M", "N"], ["M"]], "M"), ([["M", "N", "X"]], "X")],
                         ids=["missing", "twice", "unknown"])
def test_a_plan_without_every_source_once_is_refused(plan: list[list[str]], wrong: str) -> None:
    with pytest.raises(hc.PlanError, match=f"^not in exactly one group: {wrong}$"):
        hc.check_plan(plan, {"M": "def a := 1\n", "N": "def b := 1\n"})


def test_names_are_read_with_their_namespace_and_without_comments() -> None:
    text = ("import A\n/-- def no -/\nnamespace N.M\nnoncomputable section\ndef x : Nat := 1 -- def no\n/- a\ndef no\n-/\n"
            "theorem t: True := trivial\nend\nend N.M\nnoncomputable def y := 1\n")
    assert hc.defined_names(text) == {"N.M.x", "N.M.t", "y"}


@pytest.mark.parametrize("text", ["instance : Inhabited Nat := ⟨1⟩\n", "def «a b» := 1\n", "def _root_.a := 1\n",
                                  "namespace N\ndef a := 1\n", "end\n", "@[simp] theorem a : True := trivial\n"])
def test_a_source_that_cannot_be_read_is_refused_by_name(text: str) -> None:
    with pytest.raises(hc.PlanError, match="^M: "):
        hc.groups({"M": text})


def test_the_whole_library_replaces_the_import_lines_only() -> None:
    _, src = hc.certificate(DET)
    wide = hc.whole_library(src)
    assert wide.startswith("import Custodes\n\n/-! GENERATED")
    assert wide.split("\n\n", 1)[1] == src.split("\n\n", 1)[1]
    with pytest.raises(hc.PlanError):
        hc.whole_library(wide)


def test_the_plan_command_starts_no_lean(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(hc, "lean", no_lean)
    assert hc.main(["--plan", "examples", "engines"]) == 0
    assert capsys.readouterr().out.startswith("group 0: ")
    assert hc.main(["--plan", "nothing"]) == 2
    assert capsys.readouterr().err == "refused: no such set: nothing\n"
