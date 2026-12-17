"""release_docs_check: passes on current documents, fails on each kind of stale document."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "release_docs_check.py"
spec = importlib.util.spec_from_file_location("release_docs_check", TOOL)
assert spec and spec.loader
rdc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rdc)

V = "9.9.9"


def _tree(root: Path, *, draft: bool = False, readme_v: str = V, listed: bool = True, recorded: str = V) -> Path:
    (root / "docs" / "status").mkdir(parents=True)
    (root / "docs" / "status" / "docs_version.txt").write_text(recorded + "\n", encoding="utf-8")
    (root / "README.md").write_text(f"| v{readme_v} | released |\n", encoding="utf-8")
    (root / "ELI15.md").write_text(f"Version {V} adds signing.\n", encoding="utf-8")
    m = root / "docs" / "manual"
    m.mkdir(parents=True)
    (m / "FM_3-21_LEAN_rev16.md").write_text("old edition DRAFT\n", encoding="utf-8")
    (m / "FM_3-21_LEAN_rev17.md").write_text(f"release edition for {V}" + (" DRAFT" if draft else "") + "\n", encoding="utf-8")
    (m / "custodiet_novelty_review_v0.6.md").write_text(f"review for {V}\n", encoding="utf-8")
    idx = "FM_3-21_LEAN_rev17.md custodiet_novelty_review_v0.6.md" if listed else "FM_3-21_LEAN_rev16.md"
    (m / "README.md").write_text(idx + "\n", encoding="utf-8")
    return root


@pytest.fixture
def at(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    def go(root: Path) -> list[str]:
        monkeypatch.setattr(rdc, "MANUAL", root / "docs" / "manual")
        return rdc.problems(V, root)  # type: ignore[no-any-return]
    return go


def test_current_documents_pass(tmp_path: Path, at) -> None:  # type: ignore[no-untyped-def]
    assert at(_tree(tmp_path)) == []


@pytest.mark.parametrize("kw,needle", [
    ({"draft": True}, "DRAFT"),
    ({"readme_v": "0.0.1"}, "README.md"),
    ({"listed": False}, "does not list"),
    ({"recorded": "0.0.1"}, "docs_version.txt"),
])
def test_each_stale_document_fails(tmp_path: Path, at, kw: dict[str, object], needle: str) -> None:  # type: ignore[no-untyped-def]
    bad = at(_tree(tmp_path, **kw))  # type: ignore[arg-type]
    assert any(needle in b for b in bad), bad


def test_old_edition_draft_is_ignored(tmp_path: Path, at) -> None:  # type: ignore[no-untyped-def]
    assert at(_tree(tmp_path)) == []  # rev16 says DRAFT, but rev17 is current
