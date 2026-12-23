"""The partition check of the advanced self-test beside a fault tool that writes sabotage copies.

Until v0.1.9 tools/{coop,iis,sat,voting}_faults.py wrote python/check_<name>_<tag>_sabotage_tmp.py into the checkout
for a moment; they now write outside it, and the last section below holds them to that. When the suite's parts run side by side, test_voting.py in one part and test_smoke.py in
another, partition_check saw such a copy and reported it as an unassigned re-check script (smoke lanes smoke5 and
smoke6, 20 December 2026). A copy is not a script of the checkout; every other unlisted check_*.py must still be
refused by name. All files here are planted in a temporary tree passed as the root, never in the real python/ folder.

The second half covers the other readers of python/ that met the same race: tests/test_scripts.py, gate G6, the
self-test's overlay and the tests that copy python/. A dangling link stands for a copy that was listed and then
deleted before it could be read: copying it fails the same way, without a race.
"""
from __future__ import annotations

import os
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # tools.* as a namespace package, as tests/test_selftest_pins.py does

from tools import sabotage_tmp as sbt  # noqa: E402
from tools import selftest_advanced as sa  # noqa: E402
from tests import conftest, test_scripts  # noqa: E402
from gates import g6_python  # noqa: E402

MANIFEST: dict[str, Any] = {"count": [{"scripts": ["check_a", "cadabra"]}], "not_in_total": {"check_b": "a reason"}}


def tree(tmp: Path, *planted: str) -> Path:
    """A temporary checkout whose python/ holds the manifest's two scripts and the planted files."""
    (tmp / "python").mkdir()
    for f in ("check_a.py", "check_b.py", *planted):
        (tmp / "python" / f).write_text("", encoding="utf-8")
    return tmp


def test_the_manifests_own_scripts_pass(tmp_path: Path) -> None:
    assert sa.partition_check(tree(tmp_path), MANIFEST) == []


def test_a_planted_sabotage_copy_is_ignored(tmp_path: Path) -> None:
    assert sa.partition_check(tree(tmp_path, "check_zz_sabotage_tmp.py"), MANIFEST) == []


@pytest.mark.parametrize("tag", ["p2775629", "pX", "run_7"])
def test_the_names_the_fault_tools_write_are_ignored(tag: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The names come from tools/sabotage_tmp.py, so a change of the convention there fails here."""
    monkeypatch.setenv(sbt.ENV, tag)
    root = tree(tmp_path, *(sbt.name(b) for b in ("check_core", "check_lp", "check_sat", "check_voting")))
    assert sa.partition_check(root, MANIFEST) == []
    assert sa.scripts_of(root) == ["check_a", "check_b"]   # nor does the self-test run them


def test_a_genuine_unlisted_script_is_refused_by_name(tmp_path: Path) -> None:
    found = sa.partition_check(tree(tmp_path, "check_zz.py", "check_yy_p1_sabotage_tmp.py"), MANIFEST)
    assert len(found) == 1 and found[0].startswith("check_zz.py is assigned 0 times"), found


@pytest.mark.parametrize("name", [
    "check_sabotage_tmp.py",             # no tag
    "check_zzsabotage_tmp.py",           # the suffix is not a part of its own
    "check_zz_p1_sabotage_tmp_2.py",     # the suffix is not last in the stem
    "check_sabotage_tmp_zz.py",
    "check_zz_p1_sabotage_tmpx.py",
    "check_zz_p1_sabotage.py",
    "check_zz__sabotage_tmp.py",         # an empty tag
])
def test_a_name_that_only_resembles_a_copy_is_refused(name: str, tmp_path: Path) -> None:
    found = sa.partition_check(tree(tmp_path, name), MANIFEST)
    assert len(found) == 1 and found[0].startswith(f"{name} is assigned 0 times"), found


def test_a_copy_does_not_stand_in_for_a_missing_script(tmp_path: Path) -> None:
    root = tree(tmp_path, "check_a_p1_sabotage_tmp.py")
    (root / "python" / "check_a.py").unlink()
    assert sa.partition_check(root, MANIFEST) == ["check_a is in the manifest but python/check_a.py does not exist"]


# ---- the other readers of python/ ----------------------------------------------------------------------

COPY = "check_core_p1_sabotage_tmp.py"
GOOD = 'print("PASS=1 FAIL=0")\n'
WEAK = 'print("PASS=0 FAIL=1")\n'      # what a weakened copy prints when it is run


def git(root: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}   # not the repository of a calling hook
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)


def checkout(root: Path, *scripts: str) -> Path:
    """A git checkout with this project's ignore rule for sabotage copies, a G6 target, and `scripts` in python/."""
    rules = [l for l in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines() if "_sabotage_tmp" in l
             and not l.startswith("#")]
    assert rules, "the project no longer ignores sabotage copies"
    (root / "python").mkdir(parents=True)
    (root / ".gitignore").write_text("\n".join(rules) + "\n", encoding="utf-8")
    (root / "target.toml").write_text('name = "fx"\nroot = "."\n[python]\ndir = "python"\nchecks = ["check_*.py"]\n'
                                      "timeout_s = 60\n", encoding="utf-8")
    for s in scripts:
        (root / "python" / s).write_text(GOOD, encoding="utf-8")
    git(root, "init", "-q")
    return root


def g6(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(REPO / "gates" / "g6_python.py"), "--target", str(root / "target.toml")],
                          capture_output=True, text=True, timeout=300)


def test_g6_leaves_out_a_sabotage_copy_and_says_so(tmp_path: Path) -> None:
    root = checkout(tmp_path, "check_a.py")
    (root / "python" / COPY).write_text(WEAK, encoding="utf-8")
    r = g6(root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "check_a.py: 1/1 passed" in r.stdout and f"not run: {COPY}" in r.stdout, r.stdout


def test_g6_survives_a_copy_that_vanished_after_the_listing(tmp_path: Path) -> None:
    root = checkout(tmp_path, "check_a.py")
    (root / "python" / COPY).symlink_to(root / "gone.py")
    (root / "python" / "sub").mkdir()
    (root / "python" / "sub" / "api_p1_sabotage_tmp.py").symlink_to(root / "gone.py")
    r = g6(root)
    assert r.returncode == 0, r.stdout + r.stderr


def test_g6_still_runs_a_tracked_script_with_the_name_of_a_copy(tmp_path: Path) -> None:
    root = checkout(tmp_path, "check_a.py")
    (root / "python" / COPY).write_text(WEAK, encoding="utf-8")
    git(root, "add", "-f", f"python/{COPY}")
    r = g6(root)
    assert r.returncode == 1 and f"{COPY}: exit code" not in r.stdout, r.stdout + r.stderr
    assert f"{COPY}: passed=0 failed=1" in r.stdout, r.stdout


def test_g6_runs_the_copy_when_git_cannot_say_it_is_ignored(tmp_path: Path) -> None:
    root = checkout(tmp_path, "check_a.py")
    (root / ".gitignore").unlink()
    (root / "python" / COPY).write_text(WEAK, encoding="utf-8")
    r = g6(root)
    assert r.returncode == 1 and f"{COPY}: passed=0 failed=1" in r.stdout, r.stdout + r.stderr


def test_g6_with_copies_only_is_refused(tmp_path: Path) -> None:
    root = checkout(tmp_path)
    (root / "python" / COPY).write_text(GOOD, encoding="utf-8")
    r = g6(root)
    assert r.returncode == 1 and "no scripts match" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("name", ["check_zz.py", "check_zz_sabotage.py", "check_zz_p1_sabotage_tmp_2.py"])
def test_g6_runs_every_other_script(name: str, tmp_path: Path) -> None:
    root = checkout(tmp_path, "check_a.py")
    (root / "python" / name).write_text(WEAK, encoding="utf-8")
    r = g6(root)
    assert r.returncode == 1 and f"{name}: passed=0 failed=1" in r.stdout, r.stdout + r.stderr


def test_g6_and_the_self_test_hold_the_same_convention() -> None:
    assert g6_python.SABOTAGE_COPY.pattern == sa.SABOTAGE_COPY.pattern


def baseline_tree(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    checkout(root, *test_scripts.BASELINE)
    monkeypatch.setattr(test_scripts, "PY_SRC", root / "python")
    return root


def test_the_baseline_test_ignores_a_sabotage_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = baseline_tree(tmp_path, monkeypatch)
    test_scripts.test_every_script_has_a_baseline()
    (root / "python" / COPY).write_text(WEAK, encoding="utf-8")
    test_scripts.test_every_script_has_a_baseline()


@pytest.mark.parametrize("name", ["check_zz.py", COPY])
def test_the_baseline_test_refuses_a_tracked_unlisted_script(name: str, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    root = baseline_tree(tmp_path, monkeypatch)
    (root / "python" / name).write_text(GOOD, encoding="utf-8")
    git(root, "add", "-f", f"python/{name}")
    with pytest.raises(AssertionError):
        test_scripts.test_every_script_has_a_baseline()


def test_the_baseline_test_refuses_a_missing_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = baseline_tree(tmp_path, monkeypatch)
    (root / "python" / sorted(test_scripts.BASELINE)[0]).unlink()
    with pytest.raises(AssertionError):
        test_scripts.test_every_script_has_a_baseline()


def test_the_suites_copy_of_python_survives_a_vanished_copy(tmp_path: Path) -> None:
    src = tree(tmp_path) / "python"
    (src / COPY).symlink_to(tmp_path / "gone.py")
    conftest.copy_python(tmp_path / "work", src)
    assert sorted(p.name for p in (tmp_path / "work").iterdir()) == ["check_a.py", "check_b.py"]


def test_the_self_tests_overlay_survives_a_vanished_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tree(tmp_path)
    (root / "lean" / "Custodes").mkdir(parents=True)
    (root / "physcheck").mkdir()
    (root / "python" / COPY).symlink_to(root / "gone.py")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    o = sa.overlay(root, full=False)
    assert sorted(p.name for p in (o / "python").iterdir()) == ["check_a.py", "check_b.py"]


LIVE = re.compile(r'_PKG|PY_SRC|\bsrc\b|REPO / (d\b|"(python|gates|tests|tools)")')


def live_copies(text: str) -> list[str]:
    """The copytree calls in `text` that copy a folder the fault tools write into, without leaving their copies out."""
    calls = [c for c in ast.walk(ast.parse(text)) if isinstance(c, ast.Call) and ast.unparse(c.func) == "shutil.copytree"]
    found = [(ast.get_source_segment(text, c.args[0]) or "", ast.get_source_segment(text, c) or "") for c in calls]
    return [whole for first, whole in found
            if LIVE.search(first) and "fixtures" not in first and "*_sabotage_tmp*" not in whole]


def test_no_test_copies_a_live_folder_with_the_sabotage_copies() -> None:
    bad = {p.name: b for p in sorted((REPO / "tests").glob("*.py")) if (b := live_copies(p.read_text(encoding="utf-8")))}
    assert bad == {}, bad


@pytest.mark.parametrize("call", ['shutil.copytree(REPO / "python" / "custodes_cert", d)', "shutil.copytree(_PKG, d)",
                                  'shutil.copytree(REPO / "gates", d,\n    ignore=shutil.ignore_patterns("__pycache__"))'])
def test_the_guard_sees_each_spelling(call: str) -> None:
    assert live_copies(call) == [call]
    assert live_copies('shutil.copytree(REPO / "gates/fixtures/g3/pass_decide", case)') == []


# ---- no weakened copy is written into the checkout -----------------------------------------------------

def test_a_stub_runs_as_if_it_stood_in_the_originals_place(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "beside.py").write_text("WORD = 'beside'\n", encoding="utf-8")
    original = home / "script.py"
    text = ("from __future__ import annotations\nimport sys\nfrom pathlib import Path\nimport beside\n"
            "print(Path(__file__).name, beside.WORD, sys.argv[1:], Path(sys.argv[0]).name, __name__)\n")
    copy = tmp_path / "away" / "script_p1_sabotage_tmp.py"
    copy.parent.mkdir()
    copy.write_text(sbt.stub(text, original), encoding="utf-8")
    r = subprocess.run([sys.executable, str(copy), "a"], capture_output=True, text=True, timeout=60)
    assert r.stdout.split("\n")[0] == "script.py beside ['a'] script.py __main__", r.stdout + r.stderr


def test_a_stubs_failure_is_still_a_failure(tmp_path: Path) -> None:
    copy = tmp_path / "x_p1_sabotage_tmp.py"
    copy.write_text(sbt.stub("import sys\nsys.exit(3)\n", tmp_path / "x.py"), encoding="utf-8")
    assert subprocess.run([sys.executable, str(copy)], timeout=60).returncode == 3


def test_outside_is_outside_the_checkout() -> None:
    p = sbt.outside("check_core")
    assert p.parent.is_dir() and not p.resolve().is_relative_to(REPO.resolve()) and p.name == sbt.name("check_core")


@pytest.mark.parametrize("where", ["python", "tools", "gates", "."])
def test_this_process_cannot_write_a_copy_into_the_checkout(where: str) -> None:
    p = REPO / where / sbt.name("guard_probe")
    with pytest.raises(PermissionError, match="sabotage copy inside the checkout"):
        p.write_text("", encoding="utf-8")
    assert not p.exists()


def test_the_guard_leaves_other_writes_alone(tmp_path: Path) -> None:
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import sabotage_tmp as s; "
            "top = Path(sys.argv[2]); (top / 'in').mkdir(); s.refuse_in(top / 'in'); "
            "(top / 'in' / 'plain.py').write_text(''); (top / 'x_p1_sabotage_tmp.py').write_text(''); "
            "(top / 'in' / 'x_p1_sabotage_tmp.lean').write_text(''); print('fine'); "
            "(top / 'in' / 'x_p1_sabotage_tmp.py').write_text('')")
    r = subprocess.run([sys.executable, "-c", code, str(REPO / "tools"), str(tmp_path)], capture_output=True, text=True,
                       timeout=60)
    assert r.stdout.strip() == "fine" and r.returncode == 1 and "PermissionError" in r.stderr, r.stdout + r.stderr


def test_every_fault_tool_turns_the_guard_on() -> None:
    """A tool that writes copies runs in its own process, which conftest's guard does not reach."""
    users = sorted(p.name for p in (REPO / "tools").glob("*.py")
                   if re.search(r"^from tools import sabotage_tmp", p.read_text(encoding="utf-8"), re.M))
    assert {"coop_faults.py", "hb_faults.py", "iis_faults.py", "sat_faults.py", "voting_faults.py"} <= set(users)
    rust = {"rust_sat_sabotage.py", "rust_spec_sabotage.py"}      # copy the Rust crate, no Python file
    for name in set(users) - rust:
        assert "\nsbt.refuse_in(ROOT)\n" in (REPO / "tools" / name).read_text(encoding="utf-8"), name
