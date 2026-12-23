"""The suite in parts (v0.1.8.2, optimization F2): tools/pytest_parts.py splits tests/test_*.py by measured seconds,
three runner steps run the parts under the claw at once, and the beartype step merges them, refusing parts that
did not run exactly their files."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner  # noqa: E402
sys.path.insert(0, str(REPO))
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies


def load(path: Path, name: str) -> ModuleType:
    """A tool by file path, under a name the claw does not cover."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_partition_covers_the_suite_once_and_balances() -> None:
    pp = load(REPO / "tools" / "pytest_parts.py", "pytest_parts_for_tests")
    parts = pp.partition(3)
    every = [f for p in parts for f in p]
    assert sorted(every) == pp.test_files() and len(every) == len(set(every))
    assert parts == pp.partition(3)   # deterministic
    est = pp.estimate(3)
    biggest = max(pp.durations().values())
    assert max(est) - min(est) <= biggest   # longest-first onto the least-loaded part


def write_parts(folder: Path, parts: list[list[str]]) -> None:
    for k, files in enumerate(parts, 1):
        (folder / f"beartype_part{k}.json").write_text(json.dumps(
            {"schema": "custodes.beartype-part/1", "part": k, "parts": 3, "files": files, "exit": 0,
             "command": ["py", "-m", "pytest", *files], "pass": 10, "fail": 0, "skipped": 1, "errors": 0,
             "records": []}), encoding="utf-8")


def test_merge_refuses_a_part_that_ran_other_files(tmp_path: Path) -> None:
    bt = load(REPO / "tools" / "beartype_step.py", "beartype_step_for_tests")
    pp = load(REPO / "tools" / "pytest_parts.py", "pytest_parts_for_tests")
    parts = pp.partition(3)
    write_parts(tmp_path, parts)
    cmd, summary, rc, _, cmds = bt.merge_parts(tmp_path, 3)
    assert summary == "30 passed, 0 failed, 3 skipped, 0 errors" and rc == 0 and len(cmds) == 3
    assert cmd[cmd.index("pytest") + 1:] == [*bt.SUITE_ARGS, "-q"]   # pytest_verdict's suite check holds
    short = [parts[0][1:], parts[1], parts[2]]   # part 1 skipped a file: the parts are not the suite
    write_parts(tmp_path, short)
    with pytest.raises(bt.StepError, match="ran other files"):
        bt.merge_parts(tmp_path, 3)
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
        assert sab.merge_parts(tmp_path, 3)[2] == 0
    finally:
        copy.unlink(missing_ok=True)
        sys.modules.pop("beartype_step_sabotage_for_tests", None)


def test_registry_runs_three_parts_then_merges() -> None:
    by = {s.id: s for s in runner.load_registry(REPO).steps}
    assert by["beartype"].after == ("beartype_part1", "beartype_part2", "beartype_part3")
    for k in (1, 2, 3):
        st = by[f"beartype_part{k}"]
        assert st.command[2:6] == ["--part", f"{k}/3", "--part-out", f"{{results}}/beartype_part{k}.json"]
        assert not st.exclusive and not st.is_tool_step
    assert by["pytest_scripts"].after == ("beartype",)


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
