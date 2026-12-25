"""The advanced self-test takes G0, G2, G4, G6 on the custodes target from the battery's verified receipt for the
same tree (v0.1.8.2, optimization F3; run_gates.py receipt_verdicts). Never from a receipt that does not verify,
speaks for another tree, or records another target; the rows say REUSED and name the receipt's run."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import receipt  # noqa: E402
sys.path.insert(0, str(REPO))
from tools import sabotage_tmp as sbt  # noqa: E402

SBT = os.environ.get("CUSTODES_SABOTAGE_TAG") or f"p{os.getpid()}"   # tools/sabotage_tmp.py: this run's sabotage copies


def load(path: Path, name: str) -> ModuleType:
    """run_gates.py (or a copy) by file path, under a name the claw does not cover."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def setup(tmp: Path, mp: pytest.MonkeyPatch, probs: list[str], target: str = "targets/custodes.toml") -> Path:
    root = tmp / "co"
    (root / ".custodiet").mkdir(parents=True)
    rec: dict[str, Any] = {"run_id": "r1", "tree_hash": "ab" * 32, "target": target, "release": False,
                           "steps": [{"step": "g0", "status": "PASS"}, {"step": "g2", "status": "PASS"},
                                     {"step": "g4", "status": "PASS"}, {"step": "g6", "status": "FAIL"}]}
    (root / ".custodiet" / "receipt.json").write_text(json.dumps(rec), encoding="utf-8")

    def fake_problems(path: Path, r: Path, **kw: object) -> list[str]:
        return probs

    def fake_load(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))
    mp.setattr(receipt, "problems", fake_problems)
    mp.setattr(receipt, "load", fake_load)
    mp.setenv("CUSTODES_RECEIPT_REUSE", "1")
    mp.delenv("CUSTODES_COLD", raising=False)          # a warm run (a --cold release sets it: see below)
    return root


def test_reuses_only_passes_of_a_verified_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rg = load(REPO / "run_gates.py", "run_gates_for_tests")
    root = setup(tmp_path, monkeypatch, [])
    got, note = rg.receipt_verdicts(root)
    assert sorted(got) == ["G0", "G2", "G4"]   # G6 FAILed in the receipt: it runs
    assert all(v.startswith(f"REUSED {g}:") and "run r1" in v for g, v in got.items()) and "run r1" in note


@pytest.mark.parametrize("probs,target,env", [
    (["receipt tree hash mismatch: the receipt speaks for abababababab, this checkout is cdcdcdcdcdcd"],
     "targets/custodes.toml", "1"),
    (["signature does not verify"], "targets/custodes.toml", "1"),
    ([], "targets/liorhybrid.toml", "1"),
    ([], "targets/custodes.toml", "0"),
])
def test_never_from_an_unverified_or_mismatched_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         probs: list[str], target: str, env: str) -> None:
    rg = load(REPO / "run_gates.py", "run_gates_for_tests")
    root = setup(tmp_path, monkeypatch, probs, target)
    monkeypatch.setenv("CUSTODES_RECEIPT_REUSE", env)
    assert rg.receipt_verdicts(root)[0] == {}


def test_cold_run_reuses_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A30 as amended 19 December 2026: G0 and a --release --cold run (CUSTODES_COLD=1) take nothing from the
    battery receipt, even a verified one; a warm release takes the same rule as any run."""
    rg = load(REPO / "run_gates.py", "run_gates_for_tests")
    root = setup(tmp_path, monkeypatch, [])
    monkeypatch.setenv("CUSTODES_COLD", "1")
    got, note = rg.receipt_verdicts(root)
    assert got == {} and "cold run" in note


def test_sabotage_reuse_without_verification_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = (REPO / "run_gates.py").read_text(encoding="utf-8")
    old = '''    if probs:
        return {}, f"receipt reuse refused, every gate runs: {probs[0]}"
'''
    assert text.count(old) == 1
    copy = tmp_path / f"run_gates_{SBT}_sabotage_tmp.py"
    copy.write_text(sbt.stub(text.replace(old, ""), REPO / "run_gates.py"), encoding="utf-8")
    try:
        sab = load(copy, "run_gates_sabotage_for_tests")
        root = setup(tmp_path, monkeypatch, ["receipt tree hash mismatch"])
        assert sab.receipt_verdicts(root)[0] != {}   # the test above would fail on this copy
    finally:
        copy.unlink(missing_ok=True)
        sys.modules.pop("run_gates_sabotage_for_tests", None)


def test_receipt_records_the_target() -> None:
    assert "target" in receipt.OPTIONAL_KEYS
    rec: dict[str, object] = {k: None for k in receipt.KEYS}
    rec.update({"schema": receipt.RECEIPT_SCHEMA, "steps": [], "target": "t"})
    assert receipt.structure_problems(rec) == []
