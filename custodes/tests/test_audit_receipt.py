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
from tests.test_declseed import mutate  # noqa: E402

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


def audit_runs(root: Path, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """run_audit_file on one file with Lean replaced by a counter; returns the list the counter appends to."""
    calls: list[int] = []

    def run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        del cwd, timeout
        calls.append(1)
        return subprocess.CompletedProcess(cmd, 0, 'CUSTODES\t{"module": "M"}\nCUSTODES_END\n', "")

    def no_binary(cwd: Path) -> Path | None:
        del cwd
        return None

    monkeypatch.setattr(common, "run", run)
    monkeypatch.setattr(common, "_lean_binary", no_binary)
    (tmp / "A.lean").write_text("theorem t : True := trivial\n", encoding="utf-8")
    return calls


def test_cold_audit_writes_and_does_not_read(signed_root: Path, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    calls = audit_runs(signed_root, tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_COLD", "1")
    first = common.run_audit_file([tmp_path / "A.lean"], tmp_path)
    assert len(list(common.AUDIT_STORE.glob("audit-*.json"))) == 1
    assert common.run_audit_file([tmp_path / "A.lean"], tmp_path) == first and len(calls) == 2   # ran again
    monkeypatch.delenv("CUSTODES_COLD")
    assert common.run_audit_file([tmp_path / "A.lean"], tmp_path) == first and len(calls) == 2   # warm: reused


def project_target(root: Path) -> common.Target:
    """A Lake project of one library, L, for run_audit's project mode."""
    (root / "lean").mkdir(parents=True)
    (root / "lean" / "L.lean").write_text("theorem t : True := trivial\n", encoding="utf-8")
    lean = {"mode": "project", "project": "lean", "libs": [{"name": "L", "srcDir": "lean"}]}
    return common.Target(root / "target.toml", {"lean": lean}, root)


def test_cold_project_audit_writes_and_does_not_read(signed_root: Path, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The same for run_audit, the mode the project itself is audited in: a cold run stores its result, reads none."""
    calls = audit_runs(signed_root, tmp_path, monkeypatch)
    t = project_target(tmp_path / "proj")
    monkeypatch.setenv("CUSTODES_COLD", "1")
    first = common.run_audit(t)
    assert len(list(common.AUDIT_STORE.glob("audit-*.json"))) == 1
    one = len(calls)
    assert common.run_audit(t) == first and len(calls) == 2 * one          # cold: ran again
    monkeypatch.delenv("CUSTODES_COLD")
    assert common.run_audit(t) == first and len(calls) == 2 * one          # warm: reused


def test_sabotage_cold_project_audit_stores_nothing(signed_root: Path, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    audit_runs(signed_root, tmp_path, monkeypatch)
    mutate(monkeypatch, common, "run_audit", "if reuse_possible() or record_possible():", "if reuse_possible():")
    monkeypatch.setenv("CUSTODES_COLD", "1")
    common.run_audit(project_target(tmp_path / "proj"))
    assert not common.AUDIT_STORE.exists()                                 # the test above fails on this


def test_g0_audit_leaves_no_receipt(signed_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = audit_runs(signed_root, tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_COLD", "1")
    monkeypatch.setenv("CUSTODES_RECEIPT_WRITE", "0")
    common.run_audit_file([tmp_path / "A.lean"], tmp_path)
    assert calls == [1] and not common.AUDIT_STORE.exists()


def test_sabotage_cold_audit_reads_or_does_not_write(signed_root: Path, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    calls = audit_runs(signed_root, tmp_path, monkeypatch)
    monkeypatch.setenv("CUSTODES_COLD", "1")
    with monkeypatch.context() as m:
        m.setattr(common, "record_possible", common.reuse_possible)       # one switch for both, as before
        common.run_audit_file([tmp_path / "A.lean"], tmp_path)
        assert not common.AUDIT_STORE.exists()
    common.run_audit_file([tmp_path / "A.lean"], tmp_path)
    mutate(monkeypatch, common, "audit_receipt_lookup", 'os.environ.get("CUSTODES_COLD") == "1" or ', "")
    common.run_audit_file([tmp_path / "A.lean"], tmp_path)
    assert len(calls) == 2                                                # a cold run took the stored result
