"""The plan of the header comparison (tools/header_compare.py), without Lean: which certificates are loaded together.

The case behind it is run-7c1dae6480: all modules were loaded at once, `det` emitted under two engines defines the same
names, and Lean said so only after 181 s of compiling. The comparison itself needs Lean:
tests/test_emit_imports.py::test_same_declarations_as_under_the_whole_library."""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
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
                                  "namespace N\ndef a := 1\n", "end\n", "@[simp] theorem a : True := trivial\n",
                                  "noncomputable instance : Inhabited Nat := ⟨1⟩\n",
                                  "open Nat in lemma a : True := trivial\n", "def b := 1\n  instance : A := b\n",
                                  "/- c\n-/ private theorem a : True := trivial\n"])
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


# ------------------------------------------------------------------------- nothing that was not compared is called equal

Lean = Callable[..., tuple[int, str]]
PAIRS = {"M": ("def a := 1\n", "def a := 1\n"), "N": ("def b := 1\n", "def b := 1\n")}


def fake_lean(compiled: tuple[int, str] = (0, ""), told: str = "same 1", writes: bool = True) -> Lean:
    """Every source compiles as `compiled`; the comparison says `told` of each module."""
    def lean(*args: str) -> tuple[int, str]:
        if args[0] == "--run":
            return 0, "".join(f"{m} {told}\n" for m in args[4:])
        if writes and compiled[0] == 0:
            Path(args[-1]).write_bytes(b"")
        return compiled
    return lean


def compared(tmp: Path, mp: pytest.MonkeyPatch, lean: Lean, want: dict[str, str] | None = None) -> list[str]:
    mp.setattr(hc, "lean", lean)
    return hc.compare(PAIRS, tmp, say=lambda _: None, want=want)


def test_equal_needs_an_accepted_source_and_a_word_for_each_module(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    assert compared(tmp_path / "a", monkeypatch, fake_lean()) == []
    assert compared(tmp_path / "b", monkeypatch, fake_lean(told="DIFFERENT 1")) == [
        "M: declarations differ", "N: declarations differ"]
    with pytest.raises(RuntimeError, match="^comparing the declarations failed"):
        compared(tmp_path / "c", monkeypatch, fake_lean(told="skipped"))


@pytest.mark.parametrize("rc,log", [(1, "x.lean:1:0: error: unknown module prefix 'Custodes'\n"), (137, ""), (1, "")],
                         ids=["library not built", "killed", "silent"])
def test_a_failure_without_a_verdict_on_both_sides_is_not_equal(rc: int, log: str, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    out = compared(tmp_path, monkeypatch, fake_lean((rc, log)))
    assert [ln.split(",")[0] for ln in out] == ["M: not compared", "N: not compared"]


def test_a_verdict_other_than_the_wanted_one_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rejected = fake_lean((1, "x.lean:9:0: error: Tactic `decide` proved that the proposition\n"))
    assert compared(tmp_path / "a", monkeypatch, rejected, {"M": "ACCEPT"}) == ["M: REJECT under both headers, not ACCEPT"]
    assert compared(tmp_path / "b", monkeypatch, fake_lean(), {"N": "REJECT"}) == [
        "N: ACCEPT under both headers, not REJECT"]
    stuck = fake_lean((1, "x.lean:9:0: error: Tactic `decide` failed to reduce to true or false\n"))
    assert compared(tmp_path / "c", monkeypatch, stuck, {"M": "REJECT", "N": "REJECT"}) == []


def test_messages_are_compared_without_their_line_number() -> None:
    a = "M.lean:27:93: error: Tactic `decide` proved that the proposition\n  2 = 3\n"
    assert hc.outcome(1, a) == hc.outcome(1, a.replace(":27:", ":26:"))
    assert hc.outcome(1, a) != hc.outcome(1, a.replace("2 = 3", "2 = 4"))
    assert hc.outcome(1, a) != hc.outcome(1, a.replace(":93:", ":94:"))


def test_no_source_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(hc, "lean", no_lean)
    with pytest.raises(hc.PlanError, match="^no source to compare$"):
        hc.compare({}, tmp_path)

    def none(name: str) -> list[tuple[str, str]]:
        return [] if name == "corpus" else [("x", "def a := 1\n")]

    monkeypatch.setattr(hc, "labeled_sources", none)
    assert hc.main(["--plan", "examples", "corpus"]) == 2
    assert capsys.readouterr().err == "refused: no source in: corpus\n"


def test_a_folder_with_files_of_an_earlier_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "0").mkdir()
    with pytest.raises(hc.PlanError, match="is not empty$"):
        compared(tmp_path, monkeypatch, no_lean)


def test_an_accepted_source_without_a_compiled_file_is_a_failure(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="^M: Lean ended with 0 and wrote no .olean file"):
        compared(tmp_path, monkeypatch, fake_lean(writes=False))


def test_a_run_that_does_not_finish_is_not_a_difference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    def slow(*args: str) -> tuple[int, str]:
        raise subprocess.TimeoutExpired(list(args)[:1], 3000)

    monkeypatch.setattr(hc, "lean", slow)
    assert hc.main(["--work", str(tmp_path), "examples"]) == 2
    assert capsys.readouterr().err.startswith("not finished: ")


def test_each_set_has_its_wanted_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    """Rejected under both headers is what the refused fixtures must be, and what an example must not be."""
    monkeypatch.setattr(hc, "lean", fake_lean((1, "x.lean:9:0: error: Tactic `decide` proved that the proposition\n")))
    assert hc.main(["--work", str(tmp_path / "a"), "refused"]) == 0
    assert capsys.readouterr().out.endswith("\nno difference\n")
    assert hc.main(["--work", str(tmp_path / "b"), "examples"]) == 1
    assert capsys.readouterr().out.count("REJECT under both headers, not ACCEPT") == 11


# ------------------------------------------------------------------------------------------------ the Lean program

@pytest.mark.lean_kernel
def test_a_theorem_name_in_two_modules_does_not_hide_a_difference(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Lean loads two modules that prove one name with the same type, and keeps one of the proofs. Such a clash is
    refused by check_plan; here it is let through, and each module is still judged by its own declarations."""
    one, two = "theorem t : True := trivial\n", "theorem t : True := True.intro\n"

    def passes(plan: object, sources: object) -> None:
        del plan, sources

    monkeypatch.setattr(hc, "check_plan", passes)
    for name, pairs in {"first": {"M": (one, two), "N": (one, one)}, "second": {"M": (one, one), "N": (one, two)}}.items():
        wrong = "M" if name == "first" else "N"
        assert hc.compare(pairs, tmp_path / name, [["M", "N"]], lambda _: None) == [f"{wrong}: declarations differ"]


@pytest.mark.lean_kernel
def test_planted_differences_are_found(tmp_path: Path) -> None:
    inst = "def D := Nat\ndef x : D := (3 : Nat)\n"
    pairs = {"Value": ("def v : Nat := 1\n", "def v : Nat := 2\n"),
             "Type": ("theorem ty : 1 = 1 := rfl\n", "theorem ty : 2 = 2 := rfl\n"),
             "Kind": ("set_option linter.defProp false\ntheorem k : True := trivial\n",
                      "set_option linter.defProp false\ndef k : True := trivial\n"),
             "More": ("def m : Nat := 1\n", "def m : Nat := 1\ndef m2 : Nat := 1\n"),
             "Less": ("def l : Nat := 1\ndef l2 : Nat := 1\n", "def l : Nat := 1\n"),
             "Used": (inst + "def u : D := x\n", inst + "def u : D := (3 : Nat)\n"),
             "Equal": ("def e : Nat := 1\n", "def e : Nat := 1\n")}
    assert hc.compare(pairs, tmp_path, say=lambda _: None) == [f"{m}: declarations differ" for m in pairs if m != "Equal"]
