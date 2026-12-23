"""The CI job (.github/workflows/custodes-ci.yml running tools/ci_pytest.sh): mypy and Pyright as the battery runs
them, then pytest without the tests that need a Lean build, a GPU or a signing key (tests/ci_needs.toml, applied by
tests/conftest.py). The list names only real files and tests, with a reason and a declared marker; the job's marker
expression deselects exactly those markers. A test marked lean_kernel is listed or skips itself where lake is missing
(three that did neither failed the job of 23 Dec 2026 after 38 minutes). Sabotage: an unknown marker in the list is
refused, a listed file is no longer deselected once its entry is removed, and an unlisted Lean test is named."""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TOP = REPO.parent
sys.path.insert(0, str(REPO))   # the repo root: tests.conftest
from tests import conftest  # noqa: E402

SCRIPT = REPO / "tools" / "ci_pytest.sh"
WORKFLOW = TOP / ".github" / "workflows" / "custodes-ci.yml"
EXPR = "not lean and not gpu and not signing"


def test_markers_declared_and_expression_shared() -> None:
    py = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    for m in conftest.CI_MARKERS:
        assert re.search(rf'^\s*"{m}: ', py, re.M), m
    assert EXPR == " and ".join(f"not {m}" for m in conftest.CI_MARKERS)
    assert f'MARKERS="{EXPR}"' in SCRIPT.read_text(encoding="utf-8")
    for checker in ("mypy", "pyright"):
        assert f'tools/typecheck_step.py "$checker"' in SCRIPT.read_text(encoding="utf-8"), checker
    if WORKFLOW.is_file():   # not in the custodes mirror
        wf = WORKFLOW.read_text(encoding="utf-8")
        assert "on:\n  pull_request:\n" in wf
        assert "run: bash tools/ci_pytest.sh" in wf
        assert "--require-hashes --no-deps -r tools/requirements-lock.txt" in wf
        assert 'python-version: "3.14t"' in wf


def test_listed_files_and_tests_exist_with_reasons() -> None:
    needs = conftest.ci_needs()
    for name, (marker, why, only) in needs.items():
        path = REPO / "tests" / name
        assert path.is_file(), name
        assert marker in conftest.CI_MARKERS and why.strip(), name
        defined = {n.name for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                   if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
        funcs = {t.split("[", 1)[0] for t in only}
        assert funcs <= defined, (name, sorted(funcs - defined))


def lean_tests_the_job_would_run(source: str, listed: frozenset[str]) -> list[str]:
    """The tests of one file that are marked lean_kernel, are not listed and do not skip themselves without lake.
    A mark counts whether it stands on the test, in pytestmark, or behind a name the file gives it."""
    tree = ast.parse(source)
    named = {t.id: ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name)}

    def text(mark: ast.expr) -> list[str]:
        return [ast.unparse(mark), *(named[n.id] for n in ast.walk(mark) if isinstance(n, ast.Name) and n.id in named)]

    whole = [m for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets) for m in text(n.value)]
    out: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_") and n.name not in listed:
            marks = "\n".join(whole + [m for d in n.decorator_list for m in text(d)])
            if "mark.lean_kernel" in marks and not re.search(r"mark\.skipif\([^\n]*'lake'", marks):
                out.append(n.name)
    return sorted(out)


def test_no_lean_test_reaches_the_job() -> None:
    """The runner has no Lean toolchain: a test that starts it there fails after the whole suite has run."""
    needs = conftest.ci_needs()
    found: dict[str, list[str]] = {}
    for p in sorted((REPO / "tests").glob("test_*.py")):
        _, _, only = needs.get(p.name, ("", "", frozenset({"none"})))
        if only and (left := lean_tests_the_job_would_run(p.read_text(encoding="utf-8"), only)):
            found[p.name] = left
    assert found == {}


def test_sabotage_unlisted_lean_test_is_named() -> None:
    """Each way of marking: named when nothing keeps the test off the runner, silent when it skips itself."""
    skip = 'needs_lean = pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean")\n'
    other = 'needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="no ssh-keygen")\n'
    body = "def test_a() -> None:\n    pass\n"
    bare = "@pytest.mark.lean_kernel\n" + body
    for source, want in [(bare, ["test_a"]), (body, []), (skip + "@needs_lean\n" + bare, []),
                         (skip + bare, ["test_a"]), (other + "@needs_ssh\n" + bare, ["test_a"]),
                         ("pytestmark = pytest.mark.lean_kernel\n" + body, ["test_a"]),
                         (skip + "pytestmark = [pytest.mark.lean_kernel, needs_lean]\n" + body, []),
                         ("kernel = pytest.mark.lean_kernel\n@kernel\n" + body, ["test_a"])]:
        assert lean_tests_the_job_would_run(source, frozenset()) == want, source
        assert lean_tests_the_job_would_run(source, frozenset({"test_a"})) == [], source
    real = (REPO / "tests" / "test_header_compare.py").read_text(encoding="utf-8")
    assert lean_tests_the_job_would_run(real, frozenset()) == [
        "test_a_theorem_name_in_two_modules_does_not_hide_a_difference", "test_planted_differences_are_found"]


def test_lock_pins_the_battery_checkers() -> None:
    lock = (REPO / "tools" / "requirements-lock.txt").read_text(encoding="utf-8")
    assert "\nmypy==2.4.1 " in lock and "\npyright==1.1.414 " in lock


def test_sabotage_unknown_marker_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "ci_needs.toml"
    p.write_text('[[file]]\npath = "test_ci_job.py"\nmarker = "leen"\nwhy = "typo"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown marker 'leen'"):
        conftest.ci_needs(p)


def collect(tests: Path, expr: str) -> str:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO / "python"))
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", expr,
                        str(tests)], cwd=tests.parent, capture_output=True, text=True, env=env, timeout=300)
    return r.stdout


def test_listed_file_is_deselected_and_sabotage_is_caught(tmp_path: Path) -> None:
    """A scratch tests/ folder with this conftest, one plain test file and one listed file: the job's expression
    collects only the plain one. With the entry removed (sabotage), the listed file's test is collected again."""
    tests = tmp_path / "custodes" / "tests"
    tests.mkdir(parents=True)
    shutil.copy(REPO / "tests" / "conftest.py", tests / "conftest.py")
    (tmp_path / "custodes" / "tools").mkdir()
    for tool in ("beartype_step.py", "sabotage_tmp.py"):      # tests/conftest.py loads both
        shutil.copy(REPO / "tools" / tool, tmp_path / "custodes" / "tools" / tool)
    (tests / "test_plain.py").write_text("def test_plain() -> None:\n    pass\n", encoding="utf-8")
    (tests / "test_needs_lean.py").write_text("def test_a() -> None:\n    pass\n\n\ndef test_b() -> None:\n"
                                              "    pass\n", encoding="utf-8")
    entry = '[[file]]\npath = "test_needs_lean.py"\nmarker = "lean"\nwhy = "x"\n'
    (tests / "ci_needs.toml").write_text(entry, encoding="utf-8")
    out = collect(tests, EXPR)
    assert "test_plain.py::test_plain" in out and "test_needs_lean.py" not in out, out
    (tests / "ci_needs.toml").write_text(entry + 'tests = ["test_b"]\n', encoding="utf-8")
    out = collect(tests, EXPR)
    assert "test_needs_lean.py::test_a" in out and "test_needs_lean.py::test_b" not in out, out
    (tests / "ci_needs.toml").write_text("", encoding="utf-8")
    out = collect(tests, EXPR)
    assert "test_needs_lean.py::test_a" in out and "test_needs_lean.py::test_b" in out, \
        "sabotage (entry removed) not caught"
