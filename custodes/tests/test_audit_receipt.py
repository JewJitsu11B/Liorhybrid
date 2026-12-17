"""Signed audit receipts in gates/common.py (v0.1.8 step 4, speed item 6; attacks A28 and A29). Keys are
throwaways made by the test in its own temporary folder."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
from gates import common  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="ssh-keygen not installed")

RESULT = {"mode": "file", "modules": ["M"], "decls": [{"name": "t", "axioms": ["propext"]}], "lean_errors": [],
          "returncode": 0, "ended": True, "raw_tail": ""}


@pytest.fixture
def signed_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    key = tmp_path / "battery"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "b", "-f", str(key)], check=True,
                   stdin=subprocess.DEVNULL)
    root = tmp_path / "checkout"
    (root / "keys").mkdir(parents=True)
    pub = " ".join(key.with_name("battery.pub").read_text().split()[:2])
    (root / "keys" / "allowed_signers").write_text(f'battery@test namespaces="custodes.receipt/1" {pub}\n')
    monkeypatch.setattr(common, "CUSTODES", root)
    monkeypatch.setattr(common, "AUDIT_STORE", tmp_path / "store")
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(key))
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
    return root


def test_reuse_only_through_a_verified_receipt(signed_root: Path) -> None:
    inputs = [["src:/x/A.lean", "a" * 64], ["bin:lean", "b" * 64]]
    key = common.audit_key(inputs)
    assert len(key) == 64                                   # the full digest, never truncated
    assert common.audit_receipt_lookup(key) is None         # nothing stored yet: cold
    common.audit_receipt_store(key, inputs, RESULT)
    assert common.audit_receipt_lookup(key) == RESULT
    assert common.audit_key(inputs[:1]) != key              # an input more or less is another key


def test_forged_receipt_is_an_error(signed_root: Path) -> None:      # A28
    key = common.audit_key([["src:x", "c" * 64]])
    store = common.AUDIT_STORE
    store.mkdir(parents=True)
    (store / f"audit-{key}.json").write_text('{"schema":"custodes.audit/1","key":"%s","result":{}}' % key)
    with pytest.raises(common.GateError, match="audit receipt signature invalid"):
        common.audit_receipt_lookup(key)


def test_receipt_for_another_key_is_a_miss(signed_root: Path) -> None:   # A29
    k1, k2 = common.audit_key([["src:x", "1" * 64]]), common.audit_key([["src:x", "2" * 64]])
    common.audit_receipt_store(k2, [["src:x", "2" * 64]], RESULT)
    store = common.AUDIT_STORE
    (store / f"audit-{k2}.json").rename(store / f"audit-{k1}.json")        # a validly signed receipt, wrong key
    (store / f"audit-{k2}.json.sig").rename(store / f"audit-{k1}.json.sig")
    assert common.audit_receipt_lookup(k1) is None


def test_cold_and_unsigned_runs_never_reuse(signed_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = common.audit_key([["src:x", "d" * 64]])
    common.audit_receipt_store(key, [["src:x", "d" * 64]], RESULT)
    monkeypatch.setenv("CUSTODES_COLD", "1")
    assert not common.reuse_possible() and common.audit_receipt_lookup(key) is None
    monkeypatch.delenv("CUSTODES_COLD")
    (signed_root / "keys" / "allowed_signers").unlink()
    assert not common.reuse_possible() and common.audit_receipt_lookup(key) is None
