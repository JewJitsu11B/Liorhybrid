"""One pytest test per python/check_*.py, pinned to tests/baseline_counts.json.

test_run:       runs the script as gates/g6_python.py does and asserts the exact baseline summary line
                (and the exit code).
test_stdout:    asserts the full stdout and stderr are byte-identical to the baseline (sha256).
test_import:    imports the script as a module and asserts it printed nothing and ran no checks
                (every PASS/FAIL counter still 0).
test_planted_*: prove the tests above can fail: a planted extra check in a tmp copy changes the summary
                and is rejected; a planted print at import time is caught.

Baseline recorded before the __main__ guards were added (see the file's _about field).
Run: ~/.venvs/custodes/bin/python -m pytest tests/ -q
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, TypedDict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the repo root: tests.conftest, gates.g6_python
from tests.conftest import PY_SRC, REPO, SLOW_SECONDS, copy_python  # noqa: E402
from gates.g6_python import SUMMARIES, is_transient_copy  # noqa: E402  (the same rules G6 uses)

# tests/baseline_counts.json: script name -> its recorded run (json gives Any for the values)
BASELINE: dict[str, dict[str, Any]] = json.loads((Path(__file__).parent / "baseline_counts.json").read_text())["scripts"]
COUNTERS = ("PASS", "FAIL", "npass", "nfail", "P", "F")
TIMEOUT_S = 900   # targets/custodes.toml [python] timeout_s


def _params() -> list[pytest.ParameterSet]:
    return [pytest.param(name, id=name.removesuffix(".py"),
                         marks=[pytest.mark.slow] if BASELINE[name]["wall_s"] > SLOW_SECONDS else [])
            for name in sorted(BASELINE)]


def summary_line(out: str) -> str | None:
    """The LAST line G6 recognises as a summary, as gates/g6_python.py:parse_summary picks it."""
    found = None
    for line in out.splitlines():
        if any(rx.match(line) for rx, _ in SUMMARIES):
            found = line
    return found


class ScriptRun(TypedDict):
    returncode: int
    summary: str | None
    stdout_sha256: str
    stderr_sha256: str
    tail: str


def run_script(workdir: Path, name: str) -> ScriptRun:
    env = dict(os.environ, CUSTODES_TARGET_ROOT=str(REPO))
    r = subprocess.run([sys.executable, name], cwd=workdir, capture_output=True, timeout=TIMEOUT_S, env=env)
    return {"returncode": r.returncode,
            "summary": summary_line(r.stdout.decode() + r.stderr.decode()),
            "stdout_sha256": hashlib.sha256(r.stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(r.stderr).hexdigest(),
            "tail": (r.stdout + r.stderr).decode()[-400:]}


def assert_summary(name: str, got: ScriptRun) -> None:
    want = BASELINE[name]
    assert got["summary"] == want["summary"], f"{name}: summary {got['summary']!r} != baseline {want['summary']!r}"
    assert got["returncode"] == want["returncode"], f"{name}: exit {got['returncode']}; tail {got['tail']!r}"


def assert_bytes(name: str, got: ScriptRun) -> None:
    want = BASELINE[name]
    assert got["stdout_sha256"] == want["stdout_sha256"], f"{name}: stdout differs from baseline"
    assert got["stderr_sha256"] == want["stderr_sha256"], f"{name}: stderr differs from baseline"


_RESULTS: dict[str, ScriptRun] = {}


def result(py_copy: Path, name: str) -> ScriptRun:
    if name not in _RESULTS:
        _RESULTS[name] = run_script(py_copy, name)
    return _RESULTS[name]


def import_script(path: Path, modname: str) -> ModuleType:
    """Execute the file as a module named `modname` (so __name__ != '__main__'), without bytecode."""
    spec = importlib.util.spec_from_file_location(modname, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def test_every_script_has_a_baseline() -> None:
    """A sabotage copy of a test running beside this one is no script; a tracked file of any name is one."""
    assert sorted(p.name for p in PY_SRC.glob("check_*.py") if not is_transient_copy(p)) == sorted(BASELINE)


@pytest.mark.parametrize("name", _params())
def test_run(py_copy: Path, name: str) -> None:
    assert_summary(name, result(py_copy, name))


@pytest.mark.parametrize("name", _params())
def test_stdout(py_copy: Path, name: str) -> None:
    assert_bytes(name, result(py_copy, name))


def _syspath_prepend(mp: pytest.MonkeyPatch, path: str) -> None:
    """mp.syspath_prepend(path). pytest leaves its `path` parameter unannotated, so the bound method is
    reached through getattr (Any) and given its real signature here."""
    prepend: Callable[[str], None] = getattr(mp, "syspath_prepend")
    prepend(path)


def assert_silent_import(path: Path, modname: str, capfd: pytest.CaptureFixture[str]) -> None:
    capfd.readouterr()
    mod = import_script(path, modname)
    out, err = capfd.readouterr()
    assert out == "" and err == "", f"{path.name}: import printed {out[:200]!r} {err[:200]!r}"
    counters = {k: getattr(mod, k) for k in COUNTERS if isinstance(getattr(mod, k, None), int)}
    assert counters and not any(counters.values()), f"{path.name}: checks ran at import: {counters}"
    assert callable(getattr(mod, "main", None)), f"{path.name}: no main()"
    if sys.version_info >= (3, 13):   # sys._is_gil_enabled exists from 3.13 on
        assert not sys._is_gil_enabled(), f"{path.name}: importing it re-enabled the GIL"


@pytest.mark.parametrize("name", [pytest.param(n, id=n.removesuffix(".py")) for n in sorted(BASELINE)])
def test_import(name: str, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_TARGET_ROOT", str(REPO))
    monkeypatch.setattr(sys, "argv", [name])
    _syspath_prepend(monkeypatch, str(PY_SRC))
    assert_silent_import(PY_SRC / name, name.removesuffix(".py"), capfd)


# ---- the tests above can fail ------------------------------------------------------------------------

PLANT = "check_kan_bounds.py"     # ok(cond, msg) signature, PASS/FAIL counters


def test_planted_extra_check_is_rejected(tmp_path: Path) -> None:
    work = tmp_path / "py"
    copy_python(work)
    f = work / PLANT
    src = f.read_text()
    assert src.count("\ndef main() -> None:\n") == 1
    f.write_text(src.replace("\ndef main() -> None:\n", "\ndef main() -> None:\n    ok(True, \"planted extra check\")\n"))
    got = run_script(work, PLANT)
    n = int(BASELINE[PLANT]["summary"].split()[0].split("=")[1])
    assert got["summary"] == f"PASS={n + 1} FAIL=0"
    with pytest.raises(AssertionError):
        assert_summary(PLANT, got)
    with pytest.raises(AssertionError):
        assert_bytes(PLANT, got)


@pytest.mark.parametrize("plant", ['print("planted output at import")', 'ok(True, "planted check at import")'],
                         ids=["print", "check"])
def test_planted_import_side_effect_is_caught(plant: str, tmp_path: Path, capfd: pytest.CaptureFixture[str],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    work = tmp_path / "py"
    copy_python(work)
    f = work / PLANT
    f.write_text(f.read_text() + "\n" + plant + "\n")
    monkeypatch.setenv("CUSTODES_TARGET_ROOT", str(REPO))
    _syspath_prepend(monkeypatch, str(work))
    with pytest.raises(AssertionError):
        assert_silent_import(f, "planted_" + PLANT.removesuffix(".py"), capfd)
