"""FAMSCOPE's [scope_texts] exclusions (gates/g8_family_scope.toml; narrowed after PR 98): an exclusion must not
hide a claim from the arrow-base-scope rule.

- The exclude list holds exactly the known entries: the plans (working notes), the deprecated manuals (frozen)
  and the generated inventory. The gate itself refuses any other entry (`scope_exclude`, KNOWN_EXCLUDES).
- The excluded inventory is byte-identical to its generator's output (tools/audit/feature_audit.py), so no
  hand-written text can enter it.
- Sabotage: an added exclusion and a hand edit of the inventory are both refused."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert import specs_sat  # noqa: E402
from gates import famscope_check as fc  # noqa: E402
from gates.common import Report, toml_loads  # noqa: E402

SHIPPED = ROOT / "gates" / "g8_family_scope.toml"
EXPECTED = ["docs/plans/**", "docs/manual/deprecated/**", "FEATURES_AND_FIXTURES.md"]
LAST = '"FEATURES_AND_FIXTURES.md"]'
HAND_TEXT = b"\nThe B.arrow_base certificate arrow_2x3 proves Arrow's theorem.\n"


def excludes_of(text: str) -> list[str]:
    return [str(x) for x in toml_loads(text).get("scope_texts", {}).get("exclude", [])]


def matches_generator(path: Path, generated: bytes) -> bool:
    """The byte-identity check: the file on disk is exactly what the generator writes."""
    return path.is_file() and path.read_bytes() == generated


def run_gate(case_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(ROOT / "gates" / "famscope_check.py"), "--case",
                           str(case_dir / "case.toml")], capture_output=True, text=True, env=env, timeout=300)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    """Each excluded generated file, freshly generated into a scratch folder (never over the committed file)."""
    out: dict[str, bytes] = {}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for rel, gen in fc.GENERATED_EXCLUDES.items():
        dst = tmp_path_factory.mktemp("generated") / Path(rel).name
        r = subprocess.run([sys.executable, str(ROOT / gen), "--root", str(ROOT), "--out", str(dst), "--no-pdf"],
                           capture_output=True, text=True, env=env, timeout=900)
        assert r.returncode == 0, r.stderr + r.stdout
        out[rel] = dst.read_bytes()
    return out


# ------------------------------------------------------------------------------------- the exclude list

def test_exclude_list_is_exactly_the_known_entries() -> None:
    assert excludes_of(SHIPPED.read_text(encoding="utf-8")) == EXPECTED
    assert list(fc.KNOWN_EXCLUDES) == EXPECTED
    assert all(fc.KNOWN_EXCLUDES[k].strip() for k in EXPECTED)          # each with its reason
    assert set(fc.GENERATED_EXCLUDES) == {"FEATURES_AND_FIXTURES.md"}
    assert fc.GENERATED_EXCLUDES["FEATURES_AND_FIXTURES.md"] == "tools/audit/feature_audit.py"


def test_gate_accepts_the_known_exclusions() -> None:
    rep = Report("FAMSCOPE")
    fc.check_excludes(list(EXPECTED), rep)
    assert rep.findings == [] and rep.notes == ["scope exclusions: 3, all known"]


def test_sabotage_added_exclusion_is_refused(tmp_path: Path) -> None:
    text = SHIPPED.read_text(encoding="utf-8")
    assert text.count(LAST) == 1
    added = text.replace(LAST, '"FEATURES_AND_FIXTURES.md", "README.md"]')
    # the exact-list test refuses it
    assert excludes_of(added) != EXPECTED
    # the gate's own check refuses it, in process ...
    rep = Report("FAMSCOPE")
    fc.check_excludes(excludes_of(added), rep)
    assert len(rep.findings) == 1 and rep.findings[0].startswith(
        "scope_exclude: README.md is not a known scope exclusion"), rep.findings
    # ... and the gate as the battery runs it, on a declarations copy
    case = tmp_path / "case"
    case.mkdir()
    (case / "decl.toml").write_text(added, encoding="utf-8")
    (case / "case.toml").write_text('[famscope]\ndeclarations = "decl.toml"\n', encoding="utf-8")
    r = run_gate(case)
    assert r.returncode == 1, r.stdout
    assert "scope_exclude: README.md is not a known scope exclusion" in r.stdout


# ------------------------------------------------------------------------------- the generated inventory

def test_excluded_inventory_is_byte_identical_to_its_generator(generated: dict[str, bytes], tmp_path: Path) -> None:
    """R039: the inventory is untracked build output (CI publishes it), so no committed copy exists to compare with.
    The generator must be deterministic: a second generation is byte-identical to the first."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for rel, data in generated.items():
        again = tmp_path / Path(rel).name
        r = subprocess.run([sys.executable, str(ROOT / fc.GENERATED_EXCLUDES[rel]), "--root", str(ROOT), "--out", str(again),
                            "--no-pdf"], capture_output=True, text=True, env=env, timeout=900)
        assert r.returncode == 0, r.stderr + r.stdout
        assert matches_generator(again, data), (
            f"{rel}: two generations by {fc.GENERATED_EXCLUDES[rel]} differ, so the generator is not deterministic")


def test_sabotage_hand_edit_of_the_inventory_is_refused(generated: dict[str, bytes], tmp_path: Path) -> None:
    for rel, data in generated.items():
        copy = tmp_path / Path(rel).name
        copy.write_bytes(data)
        assert matches_generator(copy, data)
        copy.write_bytes(data + HAND_TEXT)
        assert not matches_generator(copy, data)
        # the hand-written sentence is exactly what the exclusion would otherwise hide from the scope rule
        assert specs_sat.scope_violations(HAND_TEXT.decode()) != []
        copy.unlink()
        assert not matches_generator(copy, data)
