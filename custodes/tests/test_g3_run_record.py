"""G3 run records (custodes.g3run/1) for the Cert Library: one per unit after both kernels, written outside the
checkout, closure_sha256 equal to the sha256 of the export both kernels read, kernel verdicts as found (a failing
unit is recorded as FAIL, never PASS), and a write failure is a NOTE that leaves the verdict alone.

The two end-to-end tests run G3 in process on planted cases of gates/fixtures/g3 (about 10 s each; Lean core
only) and copy the export at the moment the cross-check reads it, which is the file both kernels then read."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from gates import g3_replay as g3  # noqa: E402
from gates.common import ELAN_BIN, Report  # noqa: E402
from tests.conftest import keep_g3  # noqa: E402

needs_lean = pytest.mark.skipif(not (Path(ELAN_BIN) / "lake").exists(), reason="no Lean toolchain (elan)")
Table = dict[str, object]


def run_case(case: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[int, list[Path], list[Table]]:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp / "alex"))
    seen: list[Path] = []
    orig = g3.cross_check

    def spy(label: str, export: Path, digests: Path, roots: list[g3.Name], rep: Report,
            got: g3.Digests | None = None) -> None:
        c = tmp / f"seen{len(seen)}.ndjson"
        shutil.copyfile(export, c)
        seen.append(c)
        orig(label, export, digests, roots, rep, got=got)

    keep_g3(g3, monkeypatch)
    monkeypatch.setattr(g3, "cross_check", spy)
    monkeypatch.setattr(sys, "argv", ["g3_replay.py", "--target", str(REPO / "gates/fixtures/g3" / case / "target.toml")])
    code = g3.gate()
    recs: list[Table] = [json.loads(p.read_text(encoding="utf-8"))
                         for p in sorted((tmp / "alex" / "g3_runs").glob("*.json"))]
    return code, seen, recs


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.lean_kernel
@needs_lean
def test_passing_unit_leaves_a_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, seen, recs = run_case("pass_decide", tmp_path, monkeypatch)
    assert code == 0 and len(seen) == 1 and len(recs) == 1
    r = recs[0]
    assert r["schema"] == "custodes.g3run/1" and r["unit"] == "X.lean"
    assert r["closure_sha256"] == sha(seen[0])
    assert r["leanchecker"] == "PASS" and r["nanoda"] == "PASS" and r["mode"] == "default"
    decls = r["decls"]
    assert isinstance(decls, list)
    assert r["decl_count"] == len(decls) > 0 and "result" in decls  # pyright: ignore[reportUnknownArgumentType]
    assert "result" in r["roots"]  # type: ignore[operator]
    assert r["toolchain"] == (REPO / "lean" / "lean-toolchain").read_text().strip()
    assert isinstance(r["nanoda_sha256"], str) and len(r["nanoda_sha256"]) == 64


@pytest.mark.lean_kernel
@needs_lean
def test_failing_unit_is_recorded_as_failing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, seen, recs = run_case("fail_export_altered", tmp_path, monkeypatch)
    assert code == 1 and len(recs) == 1
    r = recs[0]
    assert r["leanchecker"] == "FAIL" and r["nanoda"] == "FAIL"
    assert r["closure_sha256"] == sha(seen[0])   # the tampered export, as the kernels read it


def test_record_never_inside_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(REPO / "tmp-alexandria"))
    exp = tmp_path / "x.ndjson"
    exp.write_text("{}\n", encoding="utf-8")
    rep = Report("G3")
    g3.write_run_record(rep, label="u", export=exp, host=REPO / "lean", roots=[("a",)], decls=[("a",)],
                        leanchecker="PASS", nanoda="PASS", mode="default", seconds=1.0)
    assert not (REPO / "tmp-alexandria").exists()
    assert rep.findings == [] and any("inside the checkout" in n for n in rep.notes)


def test_write_failure_is_a_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocker = tmp_path / "afile"
    blocker.write_text("not a folder", encoding="utf-8")
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(blocker))
    fake = tmp_path / "nanoda_bin"
    fake.write_bytes(b"x")

    def tool(host: Path, name: str) -> str:
        return str(fake)

    monkeypatch.setattr(g3, "tool", tool)
    exp = tmp_path / "x.ndjson"
    exp.write_text("{}\n", encoding="utf-8")
    rep = Report("G3")
    g3.write_run_record(rep, label="u", export=exp, host=REPO / "lean", roots=[("a",)], decls=[("a",)],
                        leanchecker="FAIL", nanoda="PASS", mode="default", seconds=1.0)
    assert rep.findings == [] and any("run record not written" in n for n in rep.notes)
