"""Pinning audit item 8: the receipt's `environment` block (python/custodes_cert/receipt.py, environment) records
the interpreter's full version, the lock's sha256, the identity of the installed set, the ssh-keygen that signs
and the behavior-changing variables; it is signed with the receipt, so an edit to it breaks the signature.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_receipt_environment.py -q
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import receipt, release_pin, schema, sign  # noqa: E402


def test_block_records_what_no_pin_fixes() -> None:
    env = {"CUSTODES_COLD": "1", "LEAN_NUM_THREADS": "2", "HOME": "/nowhere", "CUSTODES_THREADS": "12"}
    e = receipt.environment(REPO, env)
    assert e["schema"] == receipt.ENV_SCHEMA
    assert e["python"] == sys.version
    assert e["lock_sha256"] == hashlib.sha256((REPO / receipt.LOCK_REL).read_bytes()).hexdigest()
    inst = receipt.installed_set()
    assert e["installed_count"] == len(inst) > 0
    assert e["installed_sha256"] == hashlib.sha256("\n".join(inst).encode()).hexdigest()
    assert inst == sorted(inst) and all("==" in x for x in inst)
    # only allow-listed variables, and only when set
    assert e["variables"] == {"CUSTODES_COLD": {"value": "1"}, "LEAN_NUM_THREADS": {"value": "2"}}
    # signed documents carry integers and strings only
    schema.canonical(e)


def test_installed_identity_changes_with_the_set(monkeypatch: pytest.MonkeyPatch) -> None:
    base = receipt.environment(REPO, {})
    real = receipt.installed_set()
    monkeypatch.setattr(receipt, "installed_set", lambda: sorted(["evil==6.6.6", *real]))
    assert receipt.environment(REPO, {})["installed_sha256"] != base["installed_sha256"]


def test_signing_key_is_recorded_by_fingerprint_only(tmp_path: Path) -> None:
    if shutil.which("ssh-keygen") is None:
        pytest.skip("no ssh-keygen")
    key = tmp_path / "battery"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(key)], check=True,
                   capture_output=True)
    v = receipt.environment(REPO, {"CUSTODES_SIGNING_KEY": str(key)})["variables"]["CUSTODES_SIGNING_KEY"]
    t, b64 = (tmp_path / "battery.pub").read_text(encoding="utf-8").split()[:2]
    assert v == {"fingerprint": release_pin.fingerprint(t, b64)}
    assert str(tmp_path) not in json.dumps(v)


def test_a_path_value_is_recorded_with_its_hash(tmp_path: Path) -> None:
    f = tmp_path / "sat"
    f.write_bytes(b"binary")
    v = receipt.environment(REPO, {"CUSTODES_SAT_BIN": str(f)})["variables"]["CUSTODES_SAT_BIN"]
    assert v == {"value": str(f), "sha256": hashlib.sha256(b"binary").hexdigest()}


def test_ssh_keygen_identity_is_recorded() -> None:
    try:
        sign.ssh_keygen_path.cache_clear()
        sign.ssh_keygen_path()
    except sign.SignError:
        pytest.skip("no trusted ssh-keygen on this machine")
    s = receipt.environment(REPO, {})["ssh_keygen"]
    assert s["path"] == str(sign.default_ssh_keygen().resolve())
    assert s["sha256"] == hashlib.sha256(Path(s["path"]).read_bytes()).hexdigest()
    assert s["version"].startswith("OpenSSH") or s["version"] == "unknown"


def test_structure_accepts_the_block_and_refuses_a_malformed_one() -> None:
    rec: dict[str, object] = {}
    for k in receipt.KEYS:
        rec[k] = None
    rec["schema"], rec["steps"] = receipt.RECEIPT_SCHEMA, list[object]()
    assert receipt.structure_problems(rec) == []
    assert receipt.structure_problems(rec | {"environment": receipt.environment(REPO, {})}) == []
    bad = receipt.structure_problems(rec | {"environment": {"python": "3"}})
    assert bad and "environment" in bad[0]


def test_build_puts_the_block_in_the_signed_receipt(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    report.write_text("{}", encoding="utf-8")
    rec = receipt.build(root=REPO, run_id="r", started="s", finished="f", release=False, exit_code=0,
                        tree_hash_start="t", exclude=(".custodiet",), report_json=report, steps=[], policy=None,
                        signer=None)
    assert rec["environment"]["schema"] == receipt.ENV_SCHEMA
    assert receipt.structure_problems(rec) == []


def test_the_block_is_signed_with_the_receipt(tmp_path: Path) -> None:
    """Editing the recorded environment after signing breaks the receipt's signature."""
    try:
        sign.ssh_keygen_path.cache_clear()
        sign.ssh_keygen_path()
    except sign.SignError:
        pytest.skip("no trusted ssh-keygen on this machine")
    root = tmp_path / "co"
    (root / "keys").mkdir(parents=True)
    key = tmp_path / "battery"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "t", "-f", str(key)], check=True,
                   capture_output=True)
    pub = " ".join((tmp_path / "battery.pub").read_text(encoding="utf-8").split()[:2])
    (root / "keys" / "allowed_signers").write_text(f'battery@test namespaces="{sign.NAMESPACES["receipt"]}" {pub}\n',
                                                   encoding="utf-8")
    path = tmp_path / "receipt.json"
    rec = {"environment": receipt.environment(REPO, {"LEAN_NUM_THREADS": "2"})}
    path.write_bytes(schema.canonical(rec).encode())
    sign.sign(path, key, "receipt")
    assert sign.verify(path, root, "receipt").ok
    rec["environment"]["variables"]["LEAN_NUM_THREADS"] = {"value": "12"}
    path.write_bytes(schema.canonical(rec).encode())
    assert not sign.verify(path, root, "receipt").ok
