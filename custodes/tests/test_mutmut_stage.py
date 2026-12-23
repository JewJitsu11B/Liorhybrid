"""The mutmut step's stage (v0.1.8.2): private per run, deleted afterwards, and ERROR (not FAIL) when the run checked
almost nothing.

On 19 Dec 2026 the release's mutmut result was 452 killed of 2,276 mutants, most "not checked", with the planted
fault missed (2,407 killed on 18 Dec). Every run staged into one shared ~/.cache/custodes-mutmut/stage, so two runs
at once overwrote each other's tree and results, and a run that checked almost nothing read as surviving mutants.
These tests run no mutmut: the stage is filled by hand."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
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
    def run_stage(stage: Path, jobs: int, fresh: bool, globs: list[str],
                  plant: str | None) -> tuple[list[str], int, str]:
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
