"""The lean_kernel marker and the steps that split the suite on it (v0.1.8.2): the beartype step's run of the suite
(whose counts are also the pytest_scripts verdict) deselects the tests that run the Lean toolchain or a kernel, and
pytest_lean runs exactly those.

The v0.1.8.2 production battery timed pytest_scripts out at 960 s on its 108th test, the N2 property test
(tests/test_declledger_incremental.py: real G3, cold and incremental, over 8 edits; about 12 min alone). The scan
below finds every test file that calls the toolchain (lake, lean, the elan bin folder, an in-process G3 run) and
requires the marker in it, so a new Lean-running test cannot land in the fast suite unmarked."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))
from custodes_cert import runner  # noqa: E402

MARK = "pytest.mark.lean_kernel"
# a call of the Lean toolchain or a kernel in a test file: the elan bin folder, a `which` for lake or lean, an argv
# that starts with a toolchain binary, or G3 run in process
TOOLCHAIN_CALL = re.compile(r'ELAN_BIN|shutil\.which\(\s*"(?:lake|lean)"'
                            r'|\[\s*"(?:lake|lean|leanchecker|nanoda_bin|leanexport|elan)"\s*,|\bg3\.gate\(\)')
# files that match TOOLCHAIN_CALL but start nothing, each with the reason
NOT_A_CALL = {
    "test_workspace.py": "a fake command runner records the setup's lake argv; no Lean runs",
    "test_hotfix_acceptance.py": "g3.gate() with the build, the exporter, LEAN_PATH and both kernels replaced",
}
THIS = Path(__file__).name


def unmarked(files: dict[str, str]) -> list[str]:
    """Test files that call the toolchain and carry no lean_kernel marker."""
    return sorted(n for n, text in files.items()
                  if n != THIS and n not in NOT_A_CALL and TOOLCHAIN_CALL.search(text) and MARK not in text)


def sources() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted((REPO / "tests").glob("test_*.py"))}


def test_every_toolchain_calling_test_file_is_marked() -> None:
    assert unmarked(sources()) == []


def test_exemptions_still_match_and_stay_unmarked() -> None:
    """An exemption is for a file that matches the scan without running Lean; a stale one is removed."""
    src = sources()
    for name in NOT_A_CALL:
        assert TOOLCHAIN_CALL.search(src[name]), name
        assert MARK not in src[name], name


def test_sabotage_unmarking_n2_is_caught() -> None:
    """The marker removed from the N2 test file (as before v0.1.8.2): the scan must name that file."""
    src = sources()
    n2 = "test_declledger_incremental.py"
    assert src[n2].count(MARK) == 1
    sabotaged = dict(src, **{n2: src[n2].replace(f" {MARK},", "")})
    assert MARK not in sabotaged[n2]
    assert unmarked(sabotaged) == [n2]


def _step(sid: str) -> runner.Step:
    st = runner.load_registry(REPO).step(sid)
    assert st is not None, sid
    return st


def _marker_expr(argv: list[str]) -> str:
    assert argv.count("-m") == 2 and argv[argv.index("-m") + 1] == "pytest", argv   # python -m pytest ... -m EXPR
    i = len(argv) - 1 - argv[::-1].index("-m")
    return argv[i + 1]


def _suite_args(tool: str) -> list[list[str]]:
    """The SUITE_ARGS assignments of tools/<tool>.py, read from the source (importing it by name under the claw
    would decorate a file outside the beartype step's declared scope)."""
    tree = ast.parse((REPO / "tools" / f"{tool}.py").read_text(encoding="utf-8"))
    return [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "SUITE_ARGS" for t in n.targets)]


def test_pytest_scripts_deselects_and_pytest_lean_selects() -> None:
    fast, lean = _step("pytest_scripts"), _step("pytest_lean")
    # since v0.1.8.2 pytest_scripts reports the beartype step's run of the suite (tools/pytest_verdict.py), whose
    # fallback runs the same suite; both name the deselecting suite
    assert fast.command[:2] == ["{python}", "tools/pytest_verdict.py"] and fast.after == ("beartype",)
    assert _suite_args("pytest_verdict") == [["tests/", "-m", "not lean_kernel"]]
    assert _marker_expr(lean.command) == "lean_kernel"
    assert "tests/" in lean.command
    assert "lean" in lean.needs and "lean" in lean.builds
    # beside the other steps (no serial tail): every sabotage copy carries its run's tag, and its memory is declared
    assert not lean.exclusive and not fast.exclusive and lean.mem_gb == 8


def test_beartype_deselects_the_same_set() -> None:
    """Read from the source, not imported: importing tools/beartype_step.py by name under the claw would decorate a
    file outside the beartype step's declared scope (scope creep, as tools/doc_stats.py was in v0.1.8.1)."""
    assert _step("beartype").command[:2] == ["{python}", "tools/beartype_step.py"]
    tree = ast.parse((REPO / "tools" / "beartype_step.py").read_text(encoding="utf-8"))
    assert _suite_args("beartype_step") == [["tests/", "-m", "not lean_kernel"]]
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "run_pytest"]
    assert any(isinstance(a, ast.Name) and a.id == "SUITE_ARGS" for c in calls for a in c.args), "suite run"
