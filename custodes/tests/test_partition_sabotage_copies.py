"""The partition check of the advanced self-test beside a fault tool that writes sabotage copies.

tools/{coop,iis,sat,voting}_faults.py write python/check_<name>_<tag>_sabotage_tmp.py into the checkout for a moment
(tools/sabotage_tmp.py). When the suite's parts run side by side, test_voting.py in one part and test_smoke.py in
another, partition_check saw such a copy and reported it as an unassigned re-check script (smoke lanes smoke5 and
smoke6, 20 December 2026). A copy is not a script of the checkout; every other unlisted check_*.py must still be
refused by name. All files here are planted in a temporary tree passed as the root, never in the real python/ folder.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # tools.* as a namespace package, as tests/test_selftest_pins.py does

from tools import sabotage_tmp as sbt  # noqa: E402
from tools import selftest_advanced as sa  # noqa: E402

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
