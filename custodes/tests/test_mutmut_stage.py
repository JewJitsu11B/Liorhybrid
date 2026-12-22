"""The mutmut step's stage (v0.1.8.2): private per run, deleted afterwards, and ERROR (not FAIL) when the run checked
almost nothing.

On 19 Dec 2026 the release's mutmut result was 452 killed of 2,276 mutants, most "not checked", with the planted
fault missed (2,407 killed on 18 Dec). Every run staged into one shared ~/.cache/custodes-mutmut/stage, so two runs
at once overwrote each other's tree and results, and a run that checked almost nothing read as surviving mutants.
These tests run no mutmut: the stage is filled by hand."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies


def load(path: Path, name: str) -> ModuleType:
    """tools/mutmut_step.py (or a copy) by file path, under a name the claw does not cover."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def results(stage: Path, statuses: list[str]) -> None:
    """A stage as mutmut leaves it: results.txt, the staged schema.py (identical to the checkout's) and its .meta."""
    (stage / "custodes_cert").mkdir(parents=True, exist_ok=True)
    (stage / "mutants" / "custodes_cert").mkdir(parents=True, exist_ok=True)
    src = (REPO / "python" / "custodes_cert" / "schema.py").read_bytes()
    (stage / "custodes_cert" / "schema.py").write_bytes(src)
    (stage / "mutants" / "custodes_cert" / "schema.py.meta").write_text("{}", encoding="utf-8")
    (stage / "results.txt").write_text(
        "".join(f"    custodes_cert.schema.x_f__mutmut_{i}: {s}\n" for i, s in enumerate(statuses, 1)),
        encoding="utf-8")


def fake_run(mod: ModuleType, statuses: list[str], seen: list[Path]) -> Callable[..., tuple[list[str], int, str]]:
    def run_stage(stage: Path, jobs: int, fresh: bool, globs: list[str], plant: str | None,
                  mutate: list[str] | None = None) -> tuple[list[str], int, str]:
        seen.append(stage)
        results(stage, statuses)
        return ["mutmut_run.sh", "--stage", str(stage)], 0, "wall_s=1"
    return run_stage


def fake_version(py: str) -> str:
    return "test"


def fake_gil_off(py: str) -> bool:
    return True


def patch(mp: pytest.MonkeyPatch, mod: ModuleType, statuses: list[str], seen: list[Path]) -> None:
    mp.setattr(mod, "run_stage", fake_run(mod, statuses, seen))
    mp.setattr(mod, "version", fake_version)
    mp.setattr(mod, "gil_off_in_mutmut", fake_gil_off)


def test_two_runs_get_different_private_stages(tmp_path: Path) -> None:
    code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('m', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); sys.modules['m'] = m; s.loader.exec_module(m); "
            "from pathlib import Path; print(m.private_stage(Path(sys.argv[2])))")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(REPO / "tools" / "mutmut_step.py"),
                               str(tmp_path / "results" / "mutmut.result.json")], stdout=subprocess.PIPE, text=True)
             for _ in range(2)]
    a, b = (p.communicate(timeout=60)[0].strip() for p in procs)
    assert a != b and Path(a).is_dir() and Path(b).is_dir()
    assert Path(a).parent == Path(b).parent == tmp_path / "results"
    assert Path.home() / ".cache" not in Path(a).parents


def test_private_stage_is_deleted_after_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    seen: list[Path] = []
    patch(monkeypatch, m, ["killed"] * 10, seen)
    rc = m.main(["--result", str(tmp_path / "r" / "mutmut.result.json"), "--no-fault"])
    assert rc == 1   # --no-fault: the planted check is reported not caught, so the step fails; the run itself counted
    assert (tmp_path / "r" / "mutmut.result.json").is_file()
    assert seen and all(not s.exists() for s in seen)
    assert not list((tmp_path / "r").glob("mutmut-stage-*"))


def test_mostly_not_checked_is_an_error_not_a_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    seen: list[Path] = []
    patch(monkeypatch, m, ["killed"] * 4 + ["not checked"] * 6, seen)
    rc = m.main(["--result", str(tmp_path / "r" / "mutmut.result.json"), "--no-fault"])
    assert rc == 2 and "6 of 10 mutants not checked" in capsys.readouterr().err
    assert all(not s.exists() for s in seen)
    # sabotage: the check removed; the same run then reads as a test verdict (exit 1), not as unusable
    text = (REPO / "tools" / "mutmut_step.py").read_text(encoding="utf-8")
    old = '        unusable(st, "mutation run")\n'
    assert text.count(old) == 1
    copy = tmp_path / f"mutmut_step_{SBT}_sabotage_tmp.py"   # a stub: its ROOT is still the checkout
    copy.write_text(sbt.stub(text.replace(old, ""), REPO / "tools" / "mutmut_step.py"), encoding="utf-8")
    try:
        sab = load(copy, "mutmut_step_sabotage_for_tests")
        patch(monkeypatch, sab, ["killed"] * 4 + ["not checked"] * 6, [])
        assert sab.main(["--result", str(tmp_path / "s" / "mutmut.result.json"), "--no-fault"]) != 2
    finally:
        copy.unlink(missing_ok=True)
        sys.modules.pop("mutmut_step_sabotage_for_tests", None)


def test_incremental_needs_a_kept_stage(tmp_path: Path) -> None:
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    assert m.main(["--result", str(tmp_path / "r.json"), "--incremental"]) == 2


GOOD = '[[mutant]]\nid = "a.b.x_f__mutmut_1"\ndiff = "- a\\n+ b"\nreason = "it cannot change any output"\n'
MUTANT = "a.b.x_f__mutmut_1"


def list_module(tmp: Path, monkeypatch: pytest.MonkeyPatch, show: str) -> tuple[ModuleType, Path, str]:
    """(mutmut_step reading the list tmp/mutmut_equivalent.toml, that list, a stand-in for the interpreter whose
    `mutmut show` is the shell text `show`); the one module a.b has the one mutant MUTANT."""
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    equiv = tmp / "mutmut_equivalent.toml"
    monkeypatch.setattr(m, "EQUIV", equiv)

    def generate(stage: Path, py: str, module: str) -> set[str]:
        return {MUTANT}
    monkeypatch.setattr(m, "generate", generate)
    py = tmp / "py"
    py.write_text(f"#!/bin/sh\n{show}\n", encoding="utf-8")
    py.chmod(0o755)
    return m, equiv, str(py)


@pytest.mark.parametrize(("text", "why"), [
    (None, "is missing"),
    (b"[[mutant]\n", "cannot be read: "),
    (b'x = "\xff"\n', "cannot be read: "),
    (b'[[mutants]]\nid = "a"\n', "has no [[mutant]] entry"),
    (b'mutant = "a.b.x_f__mutmut_1"\n', "`mutant` is of type str, not a list of [[mutant]] tables"),
    (b'[mutant]\nid = "a"\n', "`mutant` is of type dict, not a list of [[mutant]] tables"),
    (b'mutant = ["a.b.x_f__mutmut_1"]\n', "entry 1 is of type str, not a table"),
    (GOOD.replace('"a.b.x_f__mutmut_1"', "7").encode(), "entry 1 (7): id is of type int, not text"),
    (GOOD.replace('"- a\\n+ b"', '["- a", "+ b"]').encode(), f"entry 1 ({MUTANT}): diff is of type list, not text")])
def test_a_broken_equivalence_list_is_named_never_read_as_empty(text: bytes | None, why: str, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Both users of the list, the static check and the step: "0 of 0 entries match" was a pass."""
    m, equiv, py = list_module(tmp_path, monkeypatch, "printf -- '- a\\n+ b\\n'")
    equiv.write_text(GOOD, encoding="utf-8")
    assert m.stale_equivalents(tmp_path, py, ["a.b.*"], 1)[0] == []
    assert m.equivalents(tmp_path, py, {MUTANT}, []) == ({MUTANT}, [])
    if text is None:
        equiv.unlink()
    else:
        equiv.write_bytes(text)
    for problems in (m.stale_equivalents(tmp_path, py, ["a.b.*"], 1)[0], m.equivalents(tmp_path, py, {MUTANT}, [])[1]):
        assert len(problems) == 1 and problems[0].startswith("equivalence list tools/mutmut_equivalent.toml"), problems
        assert why in problems[0], problems


@pytest.mark.parametrize(("show", "why"), [
    ("echo boom >&2; exit 3", "`mutmut show` failed (exit 3): boom"),
    ("printf -- '- a\\n+ b\\n'; exit 1", "`mutmut show` failed (exit 1): + b"),
    ("echo nothing here", "`mutmut show` showed no change (exit 0): nothing here"),
    ("exec sleep 30", "`mutmut show` did not end within 0.5 s")])
def test_a_failing_show_is_not_reported_as_shifted_ids(show: str, why: str, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    m, equiv, py = list_module(tmp_path, monkeypatch, show)
    equiv.write_text(GOOD, encoding="utf-8")
    monkeypatch.setattr(m, "SHOW_TIMEOUT_S", 0.5)
    good, problems = m.equivalents(tmp_path, py, {MUTANT}, [])
    assert good == set() and problems == [f"equivalent entry {MUTANT} could not be compared: {why}"]


REDUCED = ["--side-by-side", "--mutate-selected"]


@pytest.mark.parametrize("options", [[], REDUCED])
@pytest.mark.parametrize(("planted", "code"), [("survived", 0), ("killed", 1), ("not checked", 2), (None, 2)])
def test_the_planted_check_decides_the_same_beside_the_main_run(options: list[str], planted: str | None, code: int, tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """The step in order and the lane's arrangement give the same verdict: caught (0), missed (1), a planted run that
    checked nothing or died (2, never a pass). With --side-by-side both runs are under way at once, in two stages."""
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    names = [m.PLANT_GLOB.replace("*", str(i)) for i in (1, 2)]
    calls: dict[bool, tuple[Path, list[str] | None]] = {}
    both = threading.Barrier(2 if options else 1)

    def run_stage(stage: Path, jobs: int, fresh: bool, globs: list[str], plant: str | None,
                  mutate: list[str] | None = None) -> tuple[list[str], int, str]:
        assert globs == [m.PLANT_GLOB]
        calls[plant is not None] = (stage, mutate)
        both.wait(timeout=20)   # in order, the second run starts after the first: a barrier of one
        if plant is not None and planted is None:
            raise m.StepError("the planted run died")
        for base in (stage / "gates", stage / "mutants" / "gates"):
            base.mkdir(parents=True)
        (stage / "gates" / "g8_scope.py").write_bytes((REPO / "gates" / "g8_scope.py").read_bytes())
        (stage / "mutants" / "gates" / "g8_scope.py.meta").write_text("{}", encoding="utf-8")
        said = ["killed", "killed"] if plant is None else [planted, planted if planted == "not checked" else "killed"]
        (stage / "results.txt").write_text("".join(f"    {n}: {s}\n" for n, s in zip(names, said)), encoding="utf-8")
        return [], 0, "wall_s=1"
    monkeypatch.setattr(m, "run_stage", run_stage)
    monkeypatch.setattr(m, "version", fake_version)
    monkeypatch.setattr(m, "gil_off_in_mutmut", fake_gil_off)
    monkeypatch.setattr(m, "EQUIV", tmp_path / "list.toml")
    (tmp_path / "list.toml").write_text("mutant = []\n", encoding="utf-8")
    work, result = tmp_path / "work", tmp_path / "r" / "result.json"
    work.mkdir()
    assert m.main(["--result", str(result), "--work", str(work), *options, "--only", m.PLANT_GLOB]) == code
    assert calls[False][0] != calls[True][0] and calls[False][0].parent.parent == calls[True][0].parent.parent == work
    assert list(work.iterdir()) == []   # the stages are deleted
    assert {c[1] == ["gates/g8_scope.py"] for c in calls.values()} == {bool(options)}
    assert result.is_file() == (code != 2)
    if code != 2:
        assert json.loads(result.read_text(encoding="utf-8"))["faults"][0]["caught"] is (code == 0)


def test_the_files_of_the_globs() -> None:
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    assert m.files_of([m.PLANT_GLOB, "a.b.*", "a.c.x\u01c1Q\u01c1f__mutmut_1"]) == ["a/b.py", "a/c.py", "gates/g8_scope.py"]
    for bad in ([], ["*"], ["gates.*.x_f"], ["g*.b.*"]):
        with pytest.raises(m.StepError):
            m.files_of(bad)


def test_a_private_folder_and_a_kept_stage_exclude_each_other(tmp_path: Path) -> None:
    m = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_for_tests")
    assert m.main(["--result", str(tmp_path / "r.json"), "--stage", str(tmp_path / "s"), "--work", str(tmp_path)]) == 2
