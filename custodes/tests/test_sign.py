"""custodes_cert.sign: detached ssh-keygen -Y signatures. Every key here is a throwaway made by the test in its
own temporary folder; no real key is read or written."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import sign  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="ssh-keygen not installed")

BATTERY_NS = "custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1"
OWNER_NS = "custodes.challenge-lock/1"


def keygen(d: Path, name: str) -> Path:
    k = d / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(k)], check=True,
                   stdin=subprocess.DEVNULL)
    return k


def pub(k: Path) -> str:
    return " ".join(k.with_name(k.name + ".pub").read_text().split()[:2])


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    keys = tmp_path / "keys_outside"
    keys.mkdir()
    root = tmp_path / "checkout"
    (root / "keys").mkdir(parents=True)
    battery, owner, foreign = keygen(keys, "battery"), keygen(keys, "owner"), keygen(keys, "foreign")
    (root / "keys" / "allowed_signers").write_text(
        f'battery@test namespaces="{BATTERY_NS}" {pub(battery)}\n'
        f'owner@test namespaces="{OWNER_NS}" {pub(owner)}\n')
    doc = root / "toolcert.json"
    doc.write_text('{"result":{"pass":3}}\n')
    return {"root": root, "battery": battery, "owner": owner, "foreign": foreign, "doc": doc}


def test_sign_then_verify(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["battery"], "toolcert")
    v = sign.verify(world["doc"], world["root"], "toolcert")
    assert v.ok and v.principal == "battery@test" and v.reason == ""


def test_changed_byte_is_invalid(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["battery"], "toolcert")
    world["doc"].write_text('{"result":{"pass":4}}\n')
    v = sign.verify(world["doc"], world["root"], "toolcert")
    assert not v.ok and v.reason.startswith("signature invalid: toolcert")


def test_missing_signature(world: dict[str, Path]) -> None:
    v = sign.verify(world["doc"], world["root"], "toolcert")
    assert not v.ok and v.reason == "signature missing: toolcert.json.sig"


def test_foreign_key_is_invalid(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["foreign"], "toolcert")
    v = sign.verify(world["doc"], world["root"], "toolcert")
    assert not v.ok and v.reason.startswith("signature invalid: toolcert")


def test_namespace_mismatch(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["battery"], "receipt")
    v = sign.verify(world["doc"], world["root"], "toolcert")
    assert not v.ok and v.reason.startswith("signature namespace mismatch")
    assert "custodes.receipt/1" in v.reason


def test_principal_not_allowed_the_namespace(world: dict[str, Path]) -> None:
    # the owner key is in allowed_signers, but only for challenge locks
    sign.sign(world["doc"], world["owner"], "toolcert")
    assert not sign.verify(world["doc"], world["root"], "toolcert").ok
    sign.sign(world["doc"], world["battery"], "challenge-lock")
    assert not sign.verify(world["doc"], world["root"], "challenge-lock").ok
    sign.sign(world["doc"], world["owner"], "challenge-lock")
    v = sign.verify(world["doc"], world["root"], "challenge-lock")
    assert v.ok and v.principal == "owner@test"


def test_revoked_key(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["battery"], "toolcert")
    (world["root"] / "keys" / "revoked").write_text(pub(world["battery"]) + "\n")
    v = sign.verify(world["doc"], world["root"], "toolcert")
    assert not v.ok and v.reason.startswith("signature invalid")


def test_no_allowed_signers(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["battery"], "toolcert")
    (world["root"] / "keys" / "allowed_signers").unlink()
    assert not sign.enabled(world["root"])
    assert not sign.verify(world["doc"], world["root"], "toolcert").ok


def test_resign_overwrites(world: dict[str, Path]) -> None:
    sign.sign(world["doc"], world["foreign"], "toolcert")
    sign.sign(world["doc"], world["battery"], "toolcert")
    assert sign.verify(world["doc"], world["root"], "toolcert").ok


def test_signing_key_location(world: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    inside = world["root"] / "battery"
    shutil.copy(world["battery"], inside)
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(inside))
    with pytest.raises(sign.SignError, match="inside the checkout"):
        sign.signing_key(world["root"])
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(world["root"].parent / "nope"))
    with pytest.raises(sign.SignError, match="not found"):
        sign.signing_key(world["root"])
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(world["battery"]))
    assert sign.signing_key(world["root"]) == world["battery"].resolve()
