"""release_docs_check: passes on current documents, fails on each kind of stale document, accepts a release
edition that already belongs to the deployed version, and refuses any change to a released edition's files.

RELEASE_DOCS_CHECK_TOOL points the tests at another copy of the tool (used to run them against a sabotaged copy).
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

TOOL = Path(os.environ.get("RELEASE_DOCS_CHECK_TOOL",
                           Path(__file__).resolve().parents[1] / "tools" / "release_docs_check.py"))


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_docs_check", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rdc = _load()

V = "9.9.9"
REGISTRY = """
[[edition]]
paper = "fm17"
title = "FM 3-21.LEAN rev. 17"
src = "docs/manual/src/fm_rev17"
outputs = ["docs/manual/FM_3-21_LEAN_rev17.pdf", "docs/manual/FM_3-21_LEAN_rev17.md", "docs/manual/md_figs/fm17_fig_*.png"]
released_at = "0000000"
errata = "docs/manual/errata/fm17.toml"
pre_errata = "docs/manual/deprecated/fm17-pre-errata"
"""


def _tree(root: Path, *, draft: bool = False, readme_v: str = V, listed: bool = True, recorded: str = V,
          new_edition: bool = True, rev17_release: str = "9.9.8") -> Path:
    """A documents tree. With new_edition, rev. 18 is the (unregistered) release edition of V; without it,
    rev. 17 (registered as released, its text naming no version) is current and its row names rev17_release."""
    (root / "docs" / "status").mkdir(parents=True)
    (root / "docs" / "status" / "docs_version.txt").write_text(recorded + "\n", encoding="utf-8")
    (root / "README.md").write_text(f"| v{readme_v} | released |\n", encoding="utf-8")
    (root / "ELI15.md").write_text(f"Version {V} adds signing.\n", encoding="utf-8")
    m = root / "docs" / "manual"
    (m / "errata").mkdir(parents=True)
    (m / "errata" / "released.toml").write_text(REGISTRY, encoding="utf-8")
    (m / "FM_3-21_LEAN_rev16.md").write_text("old edition DRAFT\n", encoding="utf-8")
    (m / "FM_3-21_LEAN_rev17.md").write_text("frozen release edition, pending audits and checks\n", encoding="utf-8")
    rows = [f"| FM 3-21.LEAN | rev. 17 | {'previous' if new_edition else 'current'} release edition "
            f"(v{rev17_release}, 1 January 2030) | [PDF](FM_3-21_LEAN_rev17.pdf) | [MD](FM_3-21_LEAN_rev17.md) |"]
    if new_edition:
        (m / "FM_3-21_LEAN_rev18.md").write_text(f"release edition for {V}" + (" DRAFT" if draft else "") + "\n",
                                                 encoding="utf-8")
        if listed:
            rows.append(f"| FM 3-21.LEAN | rev. 18 | current release edition (v{V}, 2 January 2030) "
                        "| [PDF](FM_3-21_LEAN_rev18.pdf) | [MD](FM_3-21_LEAN_rev18.md) |")
    (m / "custodiet_novelty_review_v0.6.md").write_text(f"review for {V}\n", encoding="utf-8")
    rows.append(f"| Novelty review | v0.6 | current release edition (v{V}, 2 January 2030) "
                "| [PDF](custodiet_novelty_review_v0.6.pdf) | [MD](custodiet_novelty_review_v0.6.md) |")
    (m / "README.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


Check = Callable[..., list[str]]


@pytest.fixture
def at(monkeypatch: pytest.MonkeyPatch) -> Check:
    def go(root: Path, changed: list[str] | None = None) -> list[str]:
        monkeypatch.setattr(rdc, "MANUAL", root / "docs" / "manual")
        out: list[str] = rdc.problems(V, root, changed=[] if changed is None else changed)
        return out
    return go


def test_current_documents_pass(tmp_path: Path, at: Check) -> None:
    assert at(_tree(tmp_path)) == []


@pytest.mark.parametrize("kw,needle", [
    ({"draft": True}, "DRAFT"),
    ({"readme_v": "0.0.1"}, "README.md"),
    ({"readme_v": "9.9.9.1"}, "README.md"),
    ({"listed": False}, "does not list FM_3-21_LEAN_rev18.md"),
    ({"recorded": "0.0.1"}, "docs_version.txt"),
])
def test_each_stale_document_fails(tmp_path: Path, at: Check, kw: dict[str, object], needle: str) -> None:
    bad = at(_tree(tmp_path, **kw))  # type: ignore[arg-type]
    assert any(needle in b for b in bad), bad


def test_old_edition_draft_is_ignored(tmp_path: Path, at: Check) -> None:
    assert at(_tree(tmp_path)) == []  # rev16 says DRAFT, but rev18 is current


def test_release_edition_of_the_deployed_version_needs_no_new_edition(tmp_path: Path, at: Check) -> None:
    # rev. 17 is current, registered as released, and its index row names the deployed version: no rev. 18 is
    # required, and its frozen text (no version, an old pending line) is not re-read.
    assert at(_tree(tmp_path, new_edition=False, rev17_release=V)) == []


def test_draft_index_form_names_the_release_too(tmp_path: Path, at: Check) -> None:
    # The form a draft edition's row takes ("current edition, v<version>, <date>") also names its version: the
    # edition is not re-created; it still has to carry no DRAFT stamp to pass.
    root = _tree(tmp_path)
    idx = root / "docs" / "manual" / "README.md"
    idx.write_text(idx.read_text(encoding="utf-8").replace(
        f"| rev. 18 | current release edition (v{V}, 2 January 2030) |", f"| rev. 18 | current edition, v{V}, 2 January 2030 |"),
        encoding="utf-8")
    assert f"current edition, v{V}" in idx.read_text(encoding="utf-8")
    assert at(root) == []


def test_registered_edition_in_draft_index_form_needs_no_new_edition(tmp_path: Path, at: Check) -> None:
    # The rev. 18 case: registered as released, its row reading "current edition, v<version>, <date>", its frozen
    # text still stamped: no new edition is required and its text is not re-read.
    root = _tree(tmp_path, new_edition=False, rev17_release=V)
    idx = root / "docs" / "manual" / "README.md"
    idx.write_text(idx.read_text(encoding="utf-8").replace(
        f"current release edition (v{V}, 1 January 2030)", f"current edition, v{V}, 1 January 2030"), encoding="utf-8")
    assert f"| current edition, v{V}, 1 January 2030 | [PDF](FM_3-21_LEAN_rev17.pdf)" in idx.read_text(encoding="utf-8")
    assert at(root) == []


@pytest.mark.parametrize("release", ["9.9.8", "9.9", "9.9.9.1"])
def test_edition_of_an_earlier_version_requires_a_new_one(tmp_path: Path, at: Check, release: str) -> None:
    bad = at(_tree(tmp_path, new_edition=False, rev17_release=release))
    assert any("a new FM 3-21.LEAN edition for 9.9.9 is required" in b for b in bad), bad


def test_version_outside_the_status_cell_does_not_count(tmp_path: Path, at: Check) -> None:
    root = _tree(tmp_path, new_edition=False, rev17_release="9.9.8")
    idx = root / "docs" / "manual" / "README.md"
    idx.write_text(idx.read_text(encoding="utf-8").replace("| [PDF](FM_3-21_LEAN_rev17.pdf)",
                                                           f"| [PDF v{V}](FM_3-21_LEAN_rev17.pdf)"), encoding="utf-8")
    bad = at(root)
    assert any("a new FM 3-21.LEAN edition for 9.9.9 is required" in b for b in bad), bad


@pytest.mark.parametrize("path", [
    "docs/manual/src/fm_rev17/fm_rev17.tex",
    "docs/manual/src/fm_rev17/figs/new.tex",
    "docs/manual/FM_3-21_LEAN_rev17.md",
    "docs/manual/FM_3-21_LEAN_rev17.pdf",
    "docs/manual/md_figs/fm17_fig_flow.png",
    "docs/manual/errata/fm17.toml",
    "docs/manual/errata/fm17/fig.png",
    "docs/manual/deprecated/fm17-pre-errata/FM_3-21_LEAN_rev17.md",
])
def test_change_to_a_released_edition_is_refused(tmp_path: Path, at: Check, path: str) -> None:
    bad = at(_tree(tmp_path), changed=[path, "docs/manual/src/fm_rev18/fm_rev18.tex"])
    assert len(bad) == 1 and bad[0].startswith(path) and "errata SOP" in bad[0], bad


def test_new_edition_files_are_not_refused(tmp_path: Path, at: Check) -> None:
    changed = ["docs/manual/src/fm_rev18/fm_rev18.tex", "docs/manual/FM_3-21_LEAN_rev18.md",
               "docs/manual/md_figs/fm18_fig_flow.png", "docs/manual/README.md", "tools/tex2md.toml",
               "docs/manual/errata/released.toml", "README.md"]
    assert at(_tree(tmp_path), changed=changed) == []


def test_git_working_tree_change_to_released_edition_is_refused(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    root = _tree(tmp_path)
    src = root / "docs" / "manual" / "src" / "fm_rev17"
    src.mkdir(parents=True)
    (src / "fm_rev17.tex").write_text("as released\n", encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run(["git", *cmd], cwd=root, check=True, env=env)
    monkeypatch.setattr(rdc, "MANUAL", root / "docs" / "manual")
    assert rdc.problems(V, root) == []
    (src / "fm_rev17.tex").write_text("edited by hand\n", encoding="utf-8")
    (src / "added.tex").write_text("new\n", encoding="utf-8")
    bad = rdc.problems(V, root)
    assert sorted(b.split()[0] for b in bad) == ["docs/manual/src/fm_rev17/added.tex",
                                                 "docs/manual/src/fm_rev17/fm_rev17.tex"], bad
