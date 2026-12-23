"""Pinning audit items 1 and 6: tools/check_action_pins.py refuses any `uses:` not pinned by a 40-hex commit and
any `-latest` runner, and both repositories' workflow folders pass it.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_check_action_pins.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from tools import check_action_pins as cap  # noqa: E402

SHA = "11d5960a326750d5838078e36cf38b85af677262"


@pytest.mark.parametrize("ref", [f"actions/checkout@{SHA}", f"github/codeql-action/init@{SHA}",
                                 "./.github/workflows/custodes-release.yml",
                                 "docker://alpine@sha256:" + "a" * 64])
def test_pinned_refs_pass(ref: str) -> None:
    assert cap.check_ref(ref) is None


@pytest.mark.parametrize("ref", ["actions/checkout@v4", "ad-m/github-push-action@master", "actions/checkout",
                                 f"actions/checkout@{SHA[:7]}", "docker://alpine:3.20", f"actions/checkout@{SHA}x"])
def test_unpinned_refs_fail(ref: str) -> None:
    assert cap.check_ref(ref) is not None


def test_planted_workflow_is_refused(tmp_path: Path) -> None:
    (tmp_path / "w.yml").write_text(
        "jobs:\n  a:\n    runs-on: ubuntu-latest   # moves\n    steps:\n"
        f"      - uses: actions/checkout@{SHA} # v4.4.0\n"
        "      - name: push\n        uses: 'ad-m/github-push-action@master'\n"
        "      # - uses: some/thing@v1   (a comment, ignored)\n", encoding="utf-8")
    found = cap.check_file(tmp_path / "w.yml")
    assert len(found) == 2, found
    assert any(":3: runner ubuntu-latest" in f for f in found)
    assert any(":7: uses ad-m/github-push-action@master" in f for f in found)
    assert cap.main([str(tmp_path)]) == 1


@pytest.mark.parametrize("line,refused", [
    ("      - { name: push, uses: ad-m/github-push-action@master }", True),
    ('      - {"uses":"actions/checkout@v4"}', True),
    ('        "uses": actions/checkout@v4', True),
    ("        uses:", True),                          # the value is on the next line, where this reader does not look
    ("        uses: *checkout", True),                # an alias: what it names cannot be read here
    (f"      - {{ uses: actions/checkout@{SHA}, with: {{ fetch-depth: 0 }} }}", False),
    (f'        "uses": "actions/checkout@{SHA}"', False),
    ("        run: echo the job reuses: nothing", False),
])
def test_every_way_to_write_uses_is_read(line: str, refused: bool, tmp_path: Path) -> None:
    (tmp_path / "w.yml").write_text(line + "\n", encoding="utf-8")
    assert bool(cap.check_file(tmp_path / "w.yml")) is refused


def test_missing_folder_is_an_error(tmp_path: Path) -> None:
    assert cap.main([str(tmp_path / "nope")]) == 2


def test_this_repositorys_workflows_pass() -> None:
    dirs = [REPO / ".github" / "workflows"]
    root = REPO.parent / ".github" / "workflows"     # the Liorhybrid root, when this is its custodes/ folder
    if (REPO.parent / "custodes").resolve() == REPO and root.is_dir():
        dirs.append(root)
    for d in dirs:
        files = sorted(d.glob("*.y*ml"))
        assert files and [f for p in files for f in cap.check_file(p)] == [], d
        # and the check runs on GitHub, over every folder there is
        job = (d / "repo-map.yml").read_text(encoding="utf-8")
        folders = ".github/workflows custodes/.github/workflows" if d == root else ".github/workflows"
        assert f"tools/check_action_pins.py {folders}\n" in job
