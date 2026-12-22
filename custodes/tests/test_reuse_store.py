"""The signed reuse store (python/custodes_cert/reuse.py, v0.1.8 step 5.7): a verdict is reused only from a
receipt signed by an allowed key for the full key; forged, revoked, cold, collided and unsigned cases never
reuse; the mutation stage key covers the tests (A31). Keys are throwaways made in the test's own folder."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from custodes_cert import reuse, sign
from custodes_cert.schema import canonical

REPO = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="ssh-keygen not installed")


def _key(d: Path, label: str) -> tuple[Path, str]:
    k = d / label
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", label, "-f", str(k)], check=True,
                   stdin=subprocess.DEVNULL)
    pub = k.with_suffix(".pub").read_text().split()
    return k, f"{pub[0]} {pub[1]}"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, str]:
    key, pub = _key(tmp_path, "battery")
    root = tmp_path / "checkout"
    (root / "keys").mkdir(parents=True)
    (root / "keys" / "allowed_signers").write_text(f'battery@test namespaces="custodes.receipt/1" {pub}\n')
    monkeypatch.setenv("CUSTODES_SIGNING_KEY", str(key))
    monkeypatch.setenv("CUSTODES_RECEIPT_STORE", str(tmp_path / "store"))
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
    return root, key, pub


K = "a" * 64


def test_record_then_lookup_hits(world: tuple[Path, Path, str]) -> None:
    root, _, _ = world
    assert reuse.lookup(root, "g3", K).status == "miss"
    assert reuse.record(root, "g3", K, {"unit": "u"}) is not None
    lk = reuse.lookup(root, "g3", K)
    assert lk.status == "hit" and lk.record is not None and lk.record["verdict"] == "PASS"
    assert reuse.lookup(root, "g3", "b" * 64).reason == "cache miss"


def test_forged_receipt_is_invalid_not_a_miss(world: tuple[Path, Path, str], tmp_path: Path) -> None:   # A22
    root, _, _ = world
    p = reuse.store_dir(root) / f"g3-{K}.json"
    p.parent.mkdir(parents=True)
    p.write_text(canonical({"schema": reuse.REUSE_SCHEMA, "kind": "g3", "key": K, "verdict": "PASS"}))
    other, _ = _key(tmp_path, "intruder")
    sign.sign(p, other, "receipt")
    lk = reuse.lookup(root, "g3", K)
    assert lk.status == "invalid" and lk.reason.startswith("reuse receipt signature invalid")


def test_revoked_signer(world: tuple[Path, Path, str]) -> None:                                         # A25
    root, _, pub = world
    reuse.record(root, "g3", K, {})
    (root / "keys" / "revoked").write_text(pub + "\n")
    lk = reuse.lookup(root, "g3", K)
    assert lk.status == "invalid" and lk.reason.startswith("receipt revoked")


def test_cold_run_writes_and_does_not_read(world: tuple[Path, Path, str],
                                          monkeypatch: pytest.MonkeyPatch) -> None:                    # A30
    root, _, _ = world
    reuse.record(root, "g3", K, {})
    monkeypatch.setenv("CUSTODES_COLD", "1")
    assert reuse.lookup(root, "g3", K).reason == reuse.COLD_REASON
    c = "c" * 64
    assert reuse.record(root, "g3", c, {}) is not None                     # fresh evidence is kept
    lk = reuse.lookup(root, "g3", c)
    assert (lk.status, lk.reason, lk.record) == ("refused", "reuse refused in cold run", None)   # not even its own
    monkeypatch.delenv("CUSTODES_COLD")
    assert reuse.lookup(root, "g3", c).status == "hit"                     # a later warm run may use it


def test_g0_leaves_no_receipt(world: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    root, _, _ = world
    monkeypatch.setenv("CUSTODES_RECEIPT_WRITE", "0")
    assert reuse.record(root, "g3", K, {}) is None and not reuse.store_dir(root).exists()
    src = (REPO / "gates" / "g0_meta.py").read_text(encoding="utf-8")
    assert 'os.environ["CUSTODES_COLD"] = "1"' in src and 'os.environ["CUSTODES_RECEIPT_WRITE"] = "0"' in src


def test_sabotage_one_switch_for_both_policies(world: tuple[Path, Path, str],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    root, _, _ = world
    monkeypatch.setenv("CUSTODES_COLD", "1")
    with monkeypatch.context() as m:
        m.setattr(reuse, "writes", lambda: not reuse.cold())
        assert reuse.record(root, "g3", K, {}) is None                     # the write half of the test above fails
    assert reuse.record(root, "g3", K, {}) is not None
    monkeypatch.setattr(reuse, "cold", lambda: False)
    assert reuse.lookup(root, "g3", K).status == "hit"                     # and here its read half


def test_full_digest_must_match(world: tuple[Path, Path, str], tmp_path: Path) -> None:                 # A29
    root, key, _ = world
    other = K[:24] + "b" + K[25:]
    p = reuse.store_dir(root) / f"g3-{K}.json"
    p.parent.mkdir(parents=True)
    p.write_text(canonical({"schema": reuse.REUSE_SCHEMA, "kind": "g3", "key": other, "verdict": "PASS"}))
    sign.sign(p, key, "receipt")
    assert reuse.lookup(root, "g3", K).reason == "cache miss (full digest differs)"


def test_unsigned_checkout_never_reuses(world: tuple[Path, Path, str]) -> None:
    root, _, _ = world
    reuse.record(root, "g3", K, {})
    (root / "keys" / "allowed_signers").unlink()
    assert reuse.lookup(root, "g3", K).status == "miss"
    assert reuse.record(root, "g3", "d" * 64, {}) is None


def test_stage_key_covers_tests(tmp_path: Path) -> None:                                                # A31
    for rel, text in (("custodes_cert/a.py", "x = 1\n"), ("tests/test_a.py", "def test():\n    assert 1\n    assert 2\n")):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    k1 = reuse.stage_key(tmp_path)
    t = tmp_path / "tests" / "test_a.py"
    t.write_text(t.read_text().replace("    assert 2\n", ""))
    assert reuse.stage_key(tmp_path) != k1
    (tmp_path / "mutants").mkdir()
    (tmp_path / "mutants" / "out.txt").write_text("kill results")     # mutmut output is not an input
    assert reuse.stage_key(tmp_path) == reuse.stage_key(tmp_path)


def test_g3_merge_keeps_reused_units(capsys: pytest.CaptureFixture[str]) -> None:
    """A unit reused in a worker report must reach the gate's REUSED line (found in IC 7: it was dropped)."""
    import importlib
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    g3 = importlib.import_module("gates.g3_replay")
    common = importlib.import_module("gates.common")
    top = common.Report("G3")
    unit = common.Report("G3")
    unit.reused.append("X.lean")
    unit.note("X.lean: REUSED (not run)")
    g3.merge_reports(top, [unit, common.Report("G3")])
    assert top.reused == ["X.lean"]
    assert top.finish() == 0
    out = capsys.readouterr().out
    assert "\nREUSED G3: 1 unit(s)" in "\n" + out


def test_no_test_uses_the_real_receipt_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """tests/conftest.py gives every test its own store, in this process and in the ones it starts."""
    from gates import common
    real = (Path.home() / ".cache" / "custodes" / "receipts").resolve()
    here = Path(os.environ["CUSTODES_RECEIPT_STORE"]).resolve()
    assert here != real and not here.is_relative_to(real)
    code = "import sys; sys.path[:0] = sys.argv[1:]; from gates import common; print(common.AUDIT_STORE)"
    root = Path(common.__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", code, str(root), str(root / "python")], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0 and Path(r.stdout.strip()).resolve() == here, r.stdout + r.stderr
