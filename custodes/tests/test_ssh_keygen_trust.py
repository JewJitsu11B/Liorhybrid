"""Pinning audit item 5: signatures are made and verified by an ssh-keygen at an absolute, root-owned path that is
not group or world writable (python/custodes_cert/sign.py, ssh_keygen_path), never the first one on PATH; the
preflight checks it (preflight.check_ssh_keygen) and the receipt records its path, sha256 and version. That signing,
verifying and the reuse store really use it is tested through those functions, with a shadow that accepts everything.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_ssh_keygen_trust.py -q
"""
from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import reuse, sign  # noqa: E402
from custodes_cert.schema import canonical  # noqa: E402

posix_only = pytest.mark.skipif(os.name == "nt", reason="ownership is checked on POSIX only")


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(sign.SSH_KEYGEN_ENV, raising=False)
    sign.ssh_keygen_path.cache_clear()
    yield
    sign.ssh_keygen_path.cache_clear()


def _fake(d: Path, body: str = "exit 0") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / "ssh-keygen"
    p.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    p.chmod(0o755)
    return p


def test_default_is_absolute_and_not_a_path_lookup() -> None:
    assert sign.default_ssh_keygen().is_absolute()


@posix_only
def test_the_system_binary_is_trusted() -> None:
    if not sign.default_ssh_keygen().is_file():
        pytest.skip("no /usr/bin/ssh-keygen")
    assert sign.ssh_keygen_problem(sign.default_ssh_keygen()) is None
    assert sign.ssh_keygen_path() == str(sign.default_ssh_keygen().resolve())


@posix_only
def test_a_shadow_first_on_path_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not sign.default_ssh_keygen().is_file():
        pytest.skip("no /usr/bin/ssh-keygen")
    _fake(tmp_path / "shadow")
    monkeypatch.setenv("PATH", f"{tmp_path / 'shadow'}:{os.environ.get('PATH', '')}")
    assert sign.ssh_keygen_path() == str(sign.default_ssh_keygen().resolve())


@posix_only
def test_a_shadow_that_accepts_everything_decides_no_signature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The callers, not only the resolver. A program named ssh-keygen that says yes to everything stands first on PATH, and
    sign.sign, sign.verify and reuse.lookup never start it: a file signed meanwhile carries a real signature, a complete
    passing receipt under another file's signature is refused, and the reuse store calls it invalid, not revoked."""
    real = sign.default_ssh_keygen()
    if not real.is_file():
        pytest.skip("no /usr/bin/ssh-keygen")
    pub: dict[str, str] = {}
    for name in ("battery", "old"):
        subprocess.run([str(real), "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(tmp_path / name)], check=True,
                       stdin=subprocess.DEVNULL)
        pub[name] = " ".join((tmp_path / f"{name}.pub").read_text(encoding="utf-8").split()[:2])
    root, started = tmp_path / "checkout", tmp_path / "started"
    (root / "keys").mkdir(parents=True)
    sign.allowed_signers(root).write_text(f'battery@test namespaces="{sign.NAMESPACES["receipt"]}" {pub["battery"]}\n',
                                          encoding="utf-8")
    (root / sign.REVOKED_REL).write_text(pub["old"] + "\n", encoding="utf-8")   # else reuse never asks who was revoked
    monkeypatch.setenv("CUSTODES_RECEIPT_STORE", str(tmp_path / "store"))
    monkeypatch.delenv("CUSTODES_COLD", raising=False)
    _fake(tmp_path / "shadow", f'echo "$*" >> "{started}"\ncase "$*" in *find-principals*) echo battery@test;; esac')
    monkeypatch.setenv("PATH", f"{tmp_path / 'shadow'}:{os.environ.get('PATH', '')}")

    good = tmp_path / "good.json"
    good.write_text("{}", encoding="utf-8")
    sign.sign(good, tmp_path / "battery", "receipt")
    assert sign.verify(good, root, "receipt").ok
    key = "a" * 64
    forged = reuse.store_dir(root) / f"g3-{key}.json"
    forged.parent.mkdir(parents=True)
    forged.write_text(canonical({"schema": reuse.REUSE_SCHEMA, "kind": "g3", "key": key, "verdict": "PASS"}), encoding="utf-8")
    sign.sig_path(forged).write_bytes(sign.sig_path(good).read_bytes())
    assert not sign.verify(forged, root, "receipt").ok
    lk = reuse.lookup(root, "g3", key)
    assert lk.status == "invalid" and lk.reason.startswith("reuse receipt signature invalid"), lk
    assert not started.exists(), started.read_text(encoding="utf-8")


@posix_only
def test_a_user_owned_binary_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.geteuid() == 0:
        pytest.skip("running as root: every file is root-owned")
    fake = _fake(tmp_path / "bin")
    assert "not owned by root" in (sign.ssh_keygen_problem(fake) or "")
    monkeypatch.setenv(sign.SSH_KEYGEN_ENV, str(fake))
    with pytest.raises(sign.SignError, match="ssh-keygen not trusted"):
        sign.ssh_keygen_path()


def test_a_relative_or_missing_path_is_refused(tmp_path: Path) -> None:
    assert "not an absolute path" in (sign.ssh_keygen_problem(Path("ssh-keygen")) or "")
    assert "does not exist" in (sign.ssh_keygen_problem(tmp_path / "none") or "")


@posix_only
def test_preflight_refuses_untrusted_and_shadowed(tmp_path: Path) -> None:
    if os.geteuid() == 0 or not sign.default_ssh_keygen().is_file():
        pytest.skip("needs a non-root user and /usr/bin/ssh-keygen")
    c = pf.Check("ssh-keygen")
    pf.check_ssh_keygen(c, {"PATH": "/usr/bin:/bin", sign.SSH_KEYGEN_ENV: str(_fake(tmp_path / "a"))})
    assert c.findings and c.findings[0].startswith(pf.R_SSH_KEYGEN), c.findings
    c = pf.Check("ssh-keygen")
    pf.check_ssh_keygen(c, {"PATH": f"{tmp_path / 'b'}:/usr/bin:/bin"} if _fake(tmp_path / "b") else {})
    assert c.findings and c.findings[0].startswith(pf.R_SHADOW) and "ssh-keygen" in c.findings[0], c.findings
    c = pf.Check("ssh-keygen")
    pf.check_ssh_keygen(c, {"PATH": "/usr/bin:/bin"})
    assert c.ok, c.findings


@posix_only
def test_identity_names_path_hash_and_version() -> None:
    if not sign.default_ssh_keygen().is_file():
        pytest.skip("no /usr/bin/ssh-keygen")
    ident = sign.ssh_keygen_identity()
    assert ident["path"] == str(sign.default_ssh_keygen().resolve())
    assert len(ident["sha256"]) == 64
    assert ident["version"].startswith("OpenSSH") or ident["version"] == "unknown"
