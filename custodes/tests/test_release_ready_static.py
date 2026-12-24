"""Two states of the repository that a release run refuses only after a long time, checked here in under a second.

Both were found by the release run of 0.1.9 on 24 December 2026:
  * a proof file in the folder of a Lean library that no file of the library imports is never built, and G2
    refuses the target ("unbuilt: ...");
  * a stale count of bundled certificates in the documents makes the step `docstats` rewrite tracked files, and a
    release run whose tree changes while it runs is refused.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT.parent
IMPORT = re.compile(r"^(?:public\s+)?import\s+([\w.]+)", re.MULTILINE)


def unbuilt(src: Path, lib: str) -> list[str]:
    """Modules below src/lib that cannot be reached by imports from src/lib.lean."""
    files = {".".join(p.relative_to(src).with_suffix("").parts): p for p in (src / lib).rglob("*.lean")}
    files[lib] = src / f"{lib}.lean"
    seen: set[str] = set()
    todo = [lib]
    while todo:
        m = todo.pop()
        if m in seen or m not in files:
            continue
        seen.add(m)
        todo += IMPORT.findall(files[m].read_text(encoding="utf-8"))
    return sorted(set(files) - seen)


def test_every_proof_file_of_the_host_library_is_imported() -> None:
    src = HOST / "canonicalization" / "lean"
    if not (src / "CalChecks.lean").is_file():
        pytest.skip("the host repository's Lean project is not part of this checkout")
    assert unbuilt(src, "CalChecks") == []


def test_a_file_that_nothing_imports_is_found(tmp_path: Path) -> None:
    (tmp_path / "Lib").mkdir()
    (tmp_path / "Lib.lean").write_text("import Lib.A\n", encoding="utf-8")
    (tmp_path / "Lib" / "A.lean").write_text("import Mathlib\nimport Lib.B\n", encoding="utf-8")
    (tmp_path / "Lib" / "B.lean").write_text("", encoding="utf-8")
    assert unbuilt(tmp_path, "Lib") == []
    (tmp_path / "Lib" / "C.lean").write_text("import Lib.A\n", encoding="utf-8")
    assert unbuilt(tmp_path, "Lib") == ["Lib.C"]


@pytest.mark.parametrize("doc, pattern", [
    ("README.md", r"it\s+takes\s+([\d,]+)\s+certificates\s+known\s+to\s+be\s+correct"),
    ("docs/SELFTEST.md", r"The\s+teacher\s+takes\s+([\d,]+)\s+answer\s+sheets"),
])
def test_documents_state_the_number_of_bundled_certificates(doc: str, pattern: str) -> None:
    path = ROOT / doc
    if not path.is_file():
        pytest.skip(f"{doc} is not part of this checkout")
    found = re.findall(pattern, path.read_text(encoding="utf-8"))
    bundled = len(list((ROOT / "python" / "custodes_cert" / "selftest_certs").glob("*.json")))
    assert [int(n.replace(",", "")) for n in found] == [bundled], \
        "stale: run the self-test, then `python tools/doc_stats.py --fix`, and commit the result"
