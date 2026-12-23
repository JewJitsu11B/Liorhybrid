"""Regression tests for the repository defects the 19 Dec 2026 cold battery (log v0182_signed3.log, commit 569375b)
found, one test per defect. Each test fails on the tree before its fix; the sabotage that shows it is inside the test.

1. FAMSCOPE read a gitignored self-test report that quotes its own refusal text (G0 and ten suite tests).
3. G8 refused the beartype certificate: five files were decorated by the claw but not declared in its scope.
4. The three self-test compatibility tests failed under CUSTODES_COLD=1, which every release run sets.
5. The rev. 19 recap test named a draft PDF the later recaps no longer matched.
6. The planted mutation run was judged by every mutant of its stage instead of its own.
7. The paper said 358 re-checks for the marginal problem; the script says 423.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

if sys.version_info >= (3, 11):
    import tomllib

    def toml_load(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:
    def toml_load(text: str) -> dict[str, Any]:
        raise RuntimeError(f"tests/test_rehearsal_defects.py needs Python 3.11+ to read {len(text)} bytes of TOML")


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_famscope_does_not_read_the_self_tests_own_reports(tmp_path: Path) -> None:
    fc = load(REPO / "gates" / "famscope_check.py", "famscope_check_under_test")
    globbed = cast("Callable[[Path, list[str], list[str]], list[Path]]", getattr(fc, "_globbed"))
    decl = toml_load((REPO / "gates" / "g8_family_scope.toml").read_text(encoding="utf-8"))["scope_texts"]
    quoted = ("FAIL  FAMSCOPE: arrow-base-scope: a.md: paragraph 10 (line 21) cites a B.arrow_base certificate as "
              "Arrow's theorem without the cited reduction from the base case (Tang a\n")
    for name in ("custodiet-selftest-advanced-report.md", "custodiet-selftest-report.md"):
        (tmp_path / name).write_text(quoted, encoding="utf-8")
    (tmp_path / "README.md").write_text("A finite statement only.\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text(quoted, encoding="utf-8")   # a real document quoting it is still a finding

    def names() -> list[str]:
        return [p.name for p in globbed(tmp_path, decl["include"], decl["exclude"])]
    assert "notes.md" in names() and "README.md" in names()
    assert not [n for n in names() if n.startswith("custodiet-selftest")], names()   # fails before the fix


def test_the_files_the_claw_decorates_are_declared() -> None:
    reg = toml_load((REPO / "steps.toml").read_text(encoding="utf-8"))
    bear = next(s for s in reg["step"] if s["id"] == "beartype")
    five = ["gates/g7_pins.py", "python/custodes_cert/keycompat.py", "python/custodes_cert/lakepkgs.py",
            "python/custodes_cert/reuseforecast.py", "tools/key_screen.py",
            # joined with PRs 101 and 130, undeclared on main until this change
            "gates/famscope_check.py", "python/custodes_cert/launchcheck.py", "python/custodes_cert/releasegate.py"]
    declared = set(bear["scope"]["paths"])
    assert set(five) <= declared, sorted(set(five) - declared)
    for f in five:
        assert (REPO / f).is_file(), f   # a declared file that does not exist is scope_missing in G8


def test_the_suite_does_not_inherit_a_release_runs_cold_flag() -> None:
    env = {**os.environ, "CUSTODES_COLD": "1", "PYTHONPATH": str(REPO / "python")}
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_keycompat.py", "-k", "selftest_compat", "-q",
                        "-p", "no:cacheprovider", "-W", "ignore"], cwd=REPO, env=env, capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0, r.stdout[-1500:]
    assert "3 passed" in r.stdout, r.stdout[-400:]


def test_the_recap_test_reads_the_newest_draft() -> None:
    hk = load(REPO / "tests" / "test_docs_housekeeping.py", "housekeeping_under_test")
    newest = hk.newest_rev19_draft()
    assert newest.is_file()
    assert newest.name != "FM_3-21_LEAN_rev19_2026-12-18-2.pdf"


def test_the_planted_mutation_run_is_judged_by_its_own_mutants(tmp_path: Path) -> None:
    ms = load(REPO / "tools" / "mutmut_step.py", "mutmut_step_under_test")
    names = [ms.PLANT_GLOB.replace("*", str(i)) for i in range(1, 13)]
    other = [f"custodes_cert.emit.x_f{i}__mutmut_1" for i in range(500)]
    stage = tmp_path / "stage_fault"

    def fake_stage(st: Path, jobs: int, fresh: bool, globs: list[str], plant: str | None,
                   mutate: str | None) -> tuple[list[str], int, str]:
        st.mkdir(parents=True, exist_ok=True)
        lines = ["Mutants:"] + [f"    {n}: {'survived' if i == 0 else 'killed'}" for i, n in enumerate(names)]
        lines += [f"    {n}: not checked" for n in other]
        (st / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return [], 0, "wall_s=1"
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(ms, "run_stage", fake_stage)
        fault = ms.planted_fault(sys.executable, 4, {n: "killed" for n in names}, stage)
    finally:
        mp.undo()
    assert fault["caught"] is True, fault   # before the fix: StepError, 'not checked' for all the other mutants


def test_the_papers_marginal_count_is_the_scripts_count() -> None:
    r = subprocess.run([sys.executable, "python/check_marginal.py"], cwd=REPO, capture_output=True, text=True,
                       check=False, env={**os.environ, "PYTHONPATH": str(REPO / "python")})
    m = re.search(r"PASS=(\d+) FAIL=0", r.stdout)
    assert m, r.stdout[-500:]
    n = int(m.group(1))
    tex = (REPO / "docs" / "explainer" / "gluing_obstructions.tex").read_text(encoding="utf-8")
    assert f"A re-check ({n} checks) repeats each certificate" in tex
    assert f"Lean theorems; {n} re-checks" in tex
