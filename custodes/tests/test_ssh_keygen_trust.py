"""Pinning audit item 5: signatures are made and verified by an ssh-keygen at an absolute, root-owned path that is
not group or world writable (python/custodes_cert/sign.py, ssh_keygen_path), never the first one on PATH; the
preflight checks it (preflight.check_ssh_keygen) and the receipt records its path, sha256 and version.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_ssh_keygen_trust.py -q
"""
from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import sign  # noqa: E402

posix_only = pytest.mark.skipif(os.name == "nt", reason="ownership is checked on POSIX only")


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(sign.SSH_KEYGEN_ENV, raising=False)
    sign.ssh_keygen_path.cache_clear()
    yield
    sign.ssh_keygen_path.cache_clear()


def _fake(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / "ssh-keygen"
    p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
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
