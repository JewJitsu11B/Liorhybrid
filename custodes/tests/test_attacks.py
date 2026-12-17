"""The attack-catalogue harness (gates/attacks.py): catalogue parsing, entry consistency, the generated
document, and the harness's own verdicts on the G0 meta cases (whose checks are the G0 dummy gate, so no Lean
is needed here; the real entries run in the `attacks` battery step)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gates import attacks  # noqa: E402

META = ROOT / "gates" / "fixtures" / "attacks_g0"


def test_catalogue_has_31_rows_with_strings() -> None:
    cat = attacks.read_catalogue()
    assert list(cat) == [f"A{i:02d}" for i in range(1, 32)]
    assert all(r.reason and r.reason in r.reason_cell for r in cat.values())


def test_every_id_implemented_or_pending_never_both() -> None:
    cat = attacks.read_catalogue()
    entries = [attacks.load_entry(f, cat) for f in attacks.entry_folders(attacks.ENTRIES)]
    ids = {e.id for e in entries}
    assert ids | set(attacks.PENDING) == set(cat)
    assert not ids & set(attacks.PENDING)


def test_entries_carry_the_catalogue_string_and_reuse_a_case() -> None:
    cat = attacks.read_catalogue()
    for f in attacks.entry_folders(attacks.ENTRIES):
        e = attacks.load_entry(f, cat)
        assert e.problems == [], (e.id, e.problems)
        assert e.reason == cat[e.id].reason
        assert not e.case.is_relative_to(attacks.ENTRIES), e.id   # reused, not copied
        assert {p.name for p in f.iterdir()} == attacks.ENTRY_FILES


def test_doc_is_current() -> None:
    cat = attacks.read_catalogue()
    entries = [attacks.load_entry(f, cat) for f in attacks.entry_folders(attacks.ENTRIES)]
    assert attacks.DOC.read_text(encoding="utf-8") == attacks.render_doc(cat, entries)


def test_meta_cases_behave_as_expected() -> None:
    cases = sorted(p for p in META.iterdir() if p.is_dir())
    assert {c.name.split("_", 1)[0] for c in cases} == {"pass", "fail"}
    for c in cases:
        exp = (c / "expect").read_text(encoding="utf-8").splitlines()
        r = subprocess.run([sys.executable, str(ROOT / "gates" / "attacks.py"), "--entries", str(c / "entries")],
                           capture_output=True, text=True, timeout=120, check=False)
        assert r.returncode == (0 if exp[0] == "pass" else 1), (c.name, r.stdout)
        for line in exp[1:]:
            assert line in r.stdout, (c.name, line, r.stdout)
