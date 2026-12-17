"""custodes_cert.treehash: what changes the tree hash and what does not."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import treehash  # noqa: E402


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "r"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    (r / ".gitignore").write_text("build/\n")
    (r / "a.txt").write_text("a\n")
    (r / "src").mkdir()
    (r / "src" / "b.py").write_text("b = 1\n")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    return r


def test_stable_and_sensitive(repo: Path) -> None:
    h0 = treehash.tree_hash(repo)
    assert h0 == treehash.tree_hash(repo)
    (repo / "src" / "b.py").write_text("b = 2\n")                   # edit a tracked file
    h1 = treehash.tree_hash(repo)
    assert h1 != h0
    (repo / "new.txt").write_text("n\n")                            # untracked, not ignored
    h2 = treehash.tree_hash(repo)
    assert h2 != h1
    (repo / "a.txt").unlink()                                       # tracked file deleted
    assert treehash.tree_hash(repo) != h2


def test_ignored_and_excluded_paths_do_not_count(repo: Path) -> None:
    h0 = treehash.tree_hash(repo, exclude=("scratch",))
    (repo / "build").mkdir()
    (repo / "build" / "out.o").write_text("x")                      # ignored by .gitignore
    (repo / "scratch").mkdir()
    (repo / "scratch" / "tmp").write_text("x")                      # excluded by the caller
    assert treehash.tree_hash(repo, exclude=("scratch",)) == h0
    assert treehash.tree_hash(repo) != h0                           # not excluded: counts


def test_diff_names_changed_paths(repo: Path) -> None:
    before = treehash.entries(repo)
    (repo / "src" / "b.py").write_text("b = 3\n")
    (repo / "c.txt").write_text("c\n")
    assert treehash.diff(before, treehash.entries(repo)) == ["c.txt", "src/b.py"]


def test_not_a_repository(tmp_path: Path) -> None:
    with pytest.raises(treehash.TreeHashError):
        treehash.tree_hash(tmp_path)
