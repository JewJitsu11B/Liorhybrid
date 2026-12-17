"""Operation Library Builder (python/custodes_cert/certbatch.py): work order, state, refusal without a key.

The checks themselves are G3's (tests/test_declcert.py, tests/test_g3_*); these tests pin the driver around
them: dependency order, aggregator files skipped, unsigned work redone once a key exists, state reset when a
package revision changes, a run refused without a signing key, and the first failing batch stopping the run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import pytest

from custodes_cert import api, certbatch as cb


def _tree(tmp: Path) -> Path:
    lean = tmp / "lean"
    (lean / "Custodes").mkdir(parents=True)
    (lean / "Custodes.lean").write_text("import Custodes.A\n")
    (lean / "Custodes" / "A.lean").write_text("import Mathlib.Top\nimport Custodes.B\n\ntheorem x : True := trivial\n")
    pk = lean / ".lake" / "packages" / "mathlib"
    (pk / "Mathlib").mkdir(parents=True)
    (pk / "Mathlib.lean").write_text("import Mathlib.Top\n")          # aggregator: skipped
    (pk / "Mathlib" / "Top.lean").write_text("/-\nCopyright (c) 2026.\n-/\nmodule\n\nimport Mathlib.Mid\npublic import Init.Core\n\ndef t := 1\nimport Mathlib.Other\n")
    (pk / "Mathlib" / "Mid.lean").write_text("import Mathlib.Low\n-- import Mathlib.Other\ndef m := 1\n")
    (pk / "Mathlib" / "Low.lean").write_text("def l := 1\n")
    (pk / "Mathlib" / "Other.lean").write_text("def o := 1\n")
    (pk / "Mathlib" / "Unbuilt.lean").write_text("def u := 1\n")            # no .olean: skipped
    for m in ("Top", "Mid", "Low", "Other"):
        o = pk / ".lake" / "build" / "lib" / "lean" / "Mathlib" / f"{m}.olean"
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes(b"")
    (lean / "lake-manifest.json").write_text(json.dumps({"packages": [{"name": "mathlib", "rev": "aaa"}]}))
    (lean / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n")
    return lean


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    lean = _tree(tmp_path)
    monkeypatch.setattr(cb, "lean_dir", lambda: lean)
    monkeypatch.setenv("CUSTODES_ALEXANDRIA", str(tmp_path / "store"))
    monkeypatch.setattr(api, "root", lambda: tmp_path / "checkout")
    return lean


def test_imports_header_only_and_modifiers(env: Path) -> None:
    src = env / ".lake" / "packages" / "mathlib" / "Mathlib"
    assert cb.imports_of(src / "Top.lean") == ["Mathlib.Mid", "Init.Core"]
    assert cb.imports_of(src / "Mid.lean") == ["Mathlib.Low"]      # a commented import is not an import


def test_work_order_dependencies_first_then_rest_no_aggregator(env: Path) -> None:
    order = cb.work_order(env)
    assert order == ["Mathlib.Low", "Mathlib.Mid", "Mathlib.Top", "Mathlib.Other"]
    assert "Mathlib" not in order and "Mathlib.Unbuilt" not in order
    assert not any(m.startswith("Init") for m in order)


def test_unsigned_done_is_redone_once_a_key_exists(env: Path) -> None:
    st = cb.load_state(env)
    st["modules"] = {"Mathlib.Low": {"signed": False}, "Mathlib.Mid": {"signed": True}}
    order = cb.work_order(env)
    assert cb.pending(order, st, signed_now=False) == ["Mathlib.Top", "Mathlib.Other"]
    assert cb.pending(order, st, signed_now=True) == ["Mathlib.Low", "Mathlib.Top", "Mathlib.Other"]


def test_state_resets_when_a_package_revision_changes(env: Path) -> None:
    st = cb.load_state(env)
    st["modules"] = {"Mathlib.Low": {"signed": True}}
    cb.save_state(st)
    assert cb.load_state(env)["modules"] == {"Mathlib.Low": {"signed": True}}
    (env / "lake-manifest.json").write_text(json.dumps({"packages": [{"name": "mathlib", "rev": "bbb"}]}))
    assert cb.load_state(env)["modules"] == {}


def _args(**kw: object) -> argparse.Namespace:
    d: dict[str, object] = {"batch": 1, "jobs": 1, "max_batches": 10, "max_minutes": 5.0, "allow_unsigned": False}
    d.update(kw)
    return argparse.Namespace(**d)


def test_run_refused_without_signing_key(env: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cb, "signing_available", lambda: False)
    called: list[list[str]] = []

    def fake(mods: list[str], run_id: str) -> dict[str, object]:
        called.append(mods)
        return {}
    monkeypatch.setattr(cb, "certify_batch", fake)
    assert cb.cmd_run(_args()) == 2
    assert "refused: no signing key" in capsys.readouterr().out and not called


def test_first_failure_stops_and_records_only_passes(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "signing_available", lambda: True)

    class G3:
        @staticmethod
        def digest_binary(host: Path, d: Path) -> Path:
            return d
    monkeypatch.setattr(cb, "_g3", lambda: G3)
    seen: list[list[str]] = []

    def fake(mods: list[str], run_id: str) -> dict[str, object]:
        seen.append(mods)
        ok = mods != ["Mathlib.Mid"]
        return {"verdict": "PASS" if ok else "FAIL", "bundle": "b" if ok else None, "signed": ok,
                "date": "d", "findings": [] if ok else ["nanoda rejects"], "declarations": 1, "seconds": 0.1}
    monkeypatch.setattr(cb, "certify_batch", fake)
    assert cb.cmd_run(_args()) == 1
    assert seen == [["Mathlib.Low"], ["Mathlib.Mid"]]               # nothing after the failure
    done = cb.load_state(env)["modules"]
    assert isinstance(done, dict) and sorted(cast(dict[str, object], done)) == ["Mathlib.Low"]
    log = [json.loads(x) for x in (cb.work_dir() / "log.jsonl").read_text().splitlines()]
    assert [x["verdict"] for x in log] == ["PASS", "FAIL"]
