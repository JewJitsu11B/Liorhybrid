"""The suite in parts (v0.1.8.2, optimization F2): tools/pytest_parts.py splits tests/test_*.py by measured seconds,
four runner steps run the parts under the claw at once, and the beartype step merges them, refusing parts that
did not run exactly their files."""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner, smoke  # noqa: E402
sys.path.insert(0, str(REPO))
from tools import sabotage_tmp as sbt  # noqa: E402

PARTS = 4        # the number of steps beartype_partK
SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies


def load(path: Path, name: str) -> ModuleType:
    """A tool by file path, under a name the claw does not cover."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def not_once(parts: list[list[str]], suite: list[str]) -> list[str]:
    """Files of the suite that the parts together do not run exactly once, and files they run that are not in the suite."""
    ran = [f for p in parts for f in p]
    return sorted({f for f in {*ran, *suite} if ran.count(f) != 1 or f not in suite})


def test_partition_covers_the_suite_once_and_balances() -> None:
    pp = load(REPO / "tools" / "pytest_parts.py", "pytest_parts_for_tests")
    parts = pp.partition(PARTS)
    suite = sorted(f"tests/{p.name}" for p in (REPO / "tests").glob("test_*.py"))      # read here, not by the tool
    assert len(parts) == PARTS == 4 and all(parts) and not_once(parts, suite) == []
    gone = parts[1][0]      # one file left out, or run by two parts
    assert not_once([parts[0], parts[1][1:], *parts[2:]], suite) == [gone] == not_once([[*parts[0], gone], *parts[1:]], suite)
    assert not_once(parts, suite[1:]) == suite[:1]
    assert parts == pp.partition(PARTS)   # deterministic
    est = pp.estimate(PARTS)
    biggest = max(pp.durations().values())
    assert max(est) - min(est) <= biggest   # longest-first onto the least-loaded part
    assert max(est) <= 1.02 * sum(est) / PARTS      # on the seconds of the file: the longest part is what the lane waits for


def test_every_file_of_the_suite_has_a_measured_weight() -> None:
    pp = load(REPO / "tools" / "pytest_parts.py", "pytest_parts_for_tests")
    assert sorted(pp.durations()) == pp.test_files()


def write_parts(folder: Path, parts: list[list[str]]) -> None:
    for k, files in enumerate(parts, 1):
        (folder / f"beartype_part{k}.json").write_text(json.dumps(
            {"schema": "custodes.beartype-part/1", "part": k, "parts": len(parts), "files": files, "exit": 0,
             "command": ["py", "-m", "pytest", *files], "pass": 10, "fail": 0, "skipped": 1, "errors": 0,
             "records": []}), encoding="utf-8")


def test_merge_refuses_a_part_that_ran_other_files(tmp_path: Path) -> None:
    bt = load(REPO / "tools" / "beartype_step.py", "beartype_step_for_tests")
    pp = load(REPO / "tools" / "pytest_parts.py", "pytest_parts_for_tests")
    parts = pp.partition(PARTS)
    write_parts(tmp_path, parts)
    cmd, summary, rc, _, cmds = bt.merge_parts(tmp_path, PARTS)
    assert summary == "40 passed, 0 failed, 4 skipped, 0 errors" and rc == 0 and len(cmds) == PARTS
    assert cmd[cmd.index("pytest") + 1:] == [*bt.SUITE_ARGS, "-q"]   # pytest_verdict's suite check holds
    short = [parts[0][1:], *parts[1:]]   # part 1 skipped a file: the parts are not the suite
    write_parts(tmp_path, short)
    with pytest.raises(bt.StepError, match="ran other files"):
        bt.merge_parts(tmp_path, PARTS)
    # sabotage: the file check dropped; a merge of parts that skipped a file would then pass as the suite
    text = (REPO / "tools" / "beartype_step.py").read_text(encoding="utf-8")
    old = '''        if doc.get("files") != want[k - 1]:
            raise StepError(f"{p.name} ran other files than part {k}/{n} of the suite (the partition changed?)")
'''
    assert text.count(old) == 1
    copy = tmp_path / f"beartype_step_{SBT}_sabotage_tmp.py"
    copy.write_text(sbt.stub(text.replace(old, ""), REPO / "tools" / "beartype_step.py"), encoding="utf-8")
    try:
        sab = load(copy, "beartype_step_sabotage_for_tests")
        assert sab.merge_parts(tmp_path, PARTS)[2] == 0
    finally:
        copy.unlink(missing_ok=True)
        sys.modules.pop("beartype_step_sabotage_for_tests", None)


def test_registry_runs_the_parts_then_merges(capsys: pytest.CaptureFixture[str]) -> None:
    """Every place that names the number of parts names the same one: the steps, the lane, the tool and the merge."""
    reg = runner.load_registry(REPO)
    by = {s.id: s for s in reg.steps}
    steps = tuple(f"beartype_part{k}" for k in range(1, PARTS + 1))
    assert tuple(s for s in by if s.startswith("beartype_part")) == by["beartype"].after == steps
    assert tuple(s for s in smoke.RUNNER_STEPS if s.startswith("beartype_part")) == steps
    for k, name in enumerate(steps, 1):
        st = by[name]
        assert st.command[2:6] == ["--part", f"{k}/{PARTS}", "--part-out", f"{{results}}/{name}.json"]
        assert f"part {k} of {PARTS}" in st.title and f"part {k} of {PARTS} " in st.description and "the four parts" in st.description
        assert not st.exclusive and not st.is_tool_step
    assert by["beartype"].command[-2:] == ["--parts", str(PARTS)]
    assert load(REPO / "tools" / "pytest_parts.py", "pytest_parts_for_tests").PARTS == PARTS
    with pytest.raises(SystemExit):
        load(REPO / "tools" / "beartype_step.py", "beartype_step_for_tests").main(["--help"])
    assert f"number of parts (default {PARTS})" in capsys.readouterr().out
    assert by["pytest_scripts"].after == ("beartype",)
    assert "beartype_part" not in (REPO / ".github" / "workflows" / "verify.yml").read_text(encoding="utf-8")   # it runs the suite in one step


def test_the_merge_reads_as_many_parts_as_there_are(monkeypatch: pytest.MonkeyPatch) -> None:
    """A merge by hand names no number of parts, so the default itself is held, not only its help text."""
    seen: list[object] = []

    def parse(self: argparse.ArgumentParser, args: object = None, namespace: object = None) -> argparse.Namespace:
        seen.append(self.get_default("parts"))
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    with pytest.raises(SystemExit):
        load(REPO / "tools" / "beartype_step.py", "beartype_step_for_tests").main([])
    assert seen == [PARTS]


def test_the_parts_declare_the_same_time_and_space() -> None:
    """The lane plans with these numbers. A new measurement changes them here and in all four steps."""
    parts = [s for s in runner.load_registry(REPO).steps if s.id.startswith("beartype_part")]
    assert [(s.est_s, s.timeout_s, s.disk_gb) for s in parts] == [(510, 1620, 3)] * PARTS


def threads_at_once(steps: Sequence[runner.Step], jobs: int) -> int:
    """The most threads the lane can use at one moment, by the declared threads of its steps: the `jobs` largest steps side by
    side, and the reduced mutation run beside them with half as many processes."""
    return sum(sorted((s.threads for s in steps), reverse=True)[:jobs]) + max(1, jobs // 2)


def test_the_slots_of_the_lane_use_at_most_twelve_threads() -> None:
    steps = [s for s in runner.load_registry(REPO).steps if s.id in smoke.RUNNER_STEPS]
    assert smoke.DEFAULT_JOBS == PARTS + 1      # one slot is left for the other steps while the parts run
    assert smoke.THREADS == runner.MAX_JOBS == 12 and threads_at_once(steps, smoke.DEFAULT_JOBS) == 7
    greedy = [dataclasses.replace(s, threads=8) if s.id == "g0" else s for s in steps]
    assert threads_at_once(greedy, smoke.DEFAULT_JOBS) == 14 > smoke.THREADS


def test_the_suite_tests_this_checkout_whatever_file_comes_first(tmp_path: Path) -> None:
    """With tests/conftest.py loaded and nothing else, `import custodes_cert` finds this checkout's package, not another
    one that is already reachable (here a decoy; in a worktree, the copy installed in the environment)."""
    (tmp_path / "custodes_cert").mkdir()
    (tmp_path / "custodes_cert" / "__init__.py").write_text("", encoding="utf-8")
    code = "import sys; sys.path.insert(0, 'tests'); import conftest, custodes_cert; print(custodes_cert.__file__)"
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False,
                       env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip().splitlines()[-1]) == REPO / "python" / "custodes_cert" / "__init__.py"
