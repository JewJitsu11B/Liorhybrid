"""keys/allowed_signers must parse line by line (17 Dec 2026).

A line whose options run into the key type (no space after the closing quote of namespaces="...") is
not an error to ssh-keygen: the key is silently unusable, and every signature by it is refused as
"signature invalid". That reached a release battery once. Each line is checked here instead: principal,
a namespaces option, a space, a key ssh-keygen can read, and a principal named once.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ROOT / "keys" / "allowed_signers"
LINE = re.compile(r'^(?P<principal>\S+) namespaces="(?P<ns>[^"]+)" (?P<ktype>ssh-ed25519|ecdsa-sha2-nistp256|ssh-rsa) (?P<key>[A-Za-z0-9+/=]+)(?: .*)?$')


def _entries() -> list[str]:
    if not ALLOWED.is_file():
        return []
    return [ln for ln in ALLOWED.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


@pytest.mark.skipif(not ALLOWED.is_file(), reason="signing not enabled in this checkout")
def test_every_line_parses() -> None:
    bad = [ln[:80] for ln in _entries() if not LINE.match(ln)]
    assert not bad, f"malformed allowed_signers line(s): {bad}"


@pytest.mark.skipif(not ALLOWED.is_file() or shutil.which("ssh-keygen") is None, reason="no allowed_signers or ssh-keygen")
def test_every_key_is_readable(tmp_path: Path) -> None:
    for i, ln in enumerate(_entries()):
        m = LINE.match(ln)
        assert m, ln[:80]
        pub = tmp_path / f"k{i}.pub"
        pub.write_text(f"{m['ktype']} {m['key']} {m['principal']}\n", encoding="utf-8")
        r = subprocess.run(["ssh-keygen", "-l", "-f", str(pub)], capture_output=True, text=True)
        assert r.returncode == 0, f"{m['principal']}: ssh-keygen cannot read the key: {r.stderr.strip()}"


@pytest.mark.skipif(not ALLOWED.is_file(), reason="signing not enabled in this checkout")
def test_principals_unique_and_namespaces_known() -> None:
    names = [ln.split(" ", 1)[0] for ln in _entries()]
    assert len(names) == len(set(names)), f"principal listed twice: {names}"
    for ln in _entries():
        m = LINE.match(ln)
        assert m
        for ns in m["ns"].split(","):
            assert re.fullmatch(r"custodes\.[a-z-]+/1", ns), f"{m['principal']}: unknown namespace {ns!r}"


def test_the_failure_this_guards_is_caught() -> None:
    glued = 'release@author namespaces="custodes.runreport/1"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAII7RYs1z5Jf7YOPbDkiNolDEsgYPckapnrQaALP5atIf'
    assert not LINE.match(glued)


# Every kind a release run signs with its one key (runner: toolcert, runreport; receipt.py and reuse.py: receipt;
# G3 --release: declcert). A missing namespace refuses the run at G8 or G3 after an hour (17 Dec 2026, twice).
RELEASE_SIGNS = ("custodes.toolcert/1", "custodes.runreport/1", "custodes.receipt/1", "custodes.declcert/1")


@pytest.mark.skipif(not ALLOWED.is_file(), reason="signing not enabled in this checkout")
def test_release_key_covers_every_release_namespace() -> None:
    for ln in _entries():
        m = LINE.match(ln)
        if m and m["principal"] == "release@author":
            missing = [ns for ns in RELEASE_SIGNS if ns not in m["ns"].split(",")]
            assert not missing, f"release@author may not sign {missing}"
            return
    pytest.fail("no release@author line")
