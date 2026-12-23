"""Detached signatures with `ssh-keygen -Y` (v0.1.8 step 4, mechanism 3; decisions 1 and 2).

A signed file F has its signature beside it as F.sig: `ssh-keygen -Y sign` over F's exact bytes, under a
namespace that names what F is. A signature made for one namespace never verifies as another, so a tool
certificate's signature cannot be presented as a run receipt's.

    custodes.toolcert/1        tool run certificates (battery key; the release key for a release)
    custodes.runreport/1       report.json of a run (battery key; the release key for a release)
    custodes.receipt/1         run receipts (battery key; the release key for a release)
    custodes.declcert/1        G3 declaration certificates of the imported cone (battery key; the release key
                               for a release)
    custodes.lemmacert/1       lemma certificates of the Cert Library of Alexandria (battery key)
    custodes.challenge-lock/1  challenge statement locks (the statement owner's key)
    custodes.passledger/1      pass ledger entries (battery key; never written in a release run)
    custodes.wrapperresult/1   results of the G3 wrapper regression that a keycompat rule cites (the battery run that
                               ran the test; no key is allowed it until keys/allowed_signers lists it)

Public keys live in the repository at keys/allowed_signers (OpenSSH format; each principal lists the
namespaces it may sign with `namespaces="..."`), revoked keys in keys/revoked. Private keys never enter a
checkout: the signing key is $CUSTODES_SIGNING_KEY or ~/.config/custodes/keys/battery, and a key path inside
the checkout is refused. Signing is enabled for a checkout once keys/allowed_signers exists; from then on an
unsigned or badly signed file is refused for a named reason, never treated as absent.

Standard library only; ssh-keygen (OpenSSH 8.2 or later) does the cryptography. It is called by absolute path
(/usr/bin/ssh-keygen, or $CUSTODES_SSH_KEYGEN), resolved once and refused unless root owns it and its folder and
neither is writable by the group or others; never the first ssh-keygen on PATH (pinning audit item 5)."""
from __future__ import annotations

import functools
import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

NAMESPACES = {
    "toolcert": "custodes.toolcert/1",
    "runreport": "custodes.runreport/1",
    "receipt": "custodes.receipt/1",
    "challenge-lock": "custodes.challenge-lock/1",
    "lemmacert": "custodes.lemmacert/1",   # Cert Library of Alexandria: lemma certificates
    "declcert": "custodes.declcert/1",   # G3: per-declaration certificates of the imported cone
    "passledger": "custodes.passledger/1",   # the pass ledger (passledger.py): step verdicts keyed by their inputs
    "wrapperresult": "custodes.wrapperresult/1",   # keycompat.py: the regression result a wrapper rule cites
}
ALLOWED_REL = Path("keys") / "allowed_signers"
REVOKED_REL = Path("keys") / "revoked"
DEFAULT_KEY = Path.home() / ".config" / "custodes" / "keys" / "battery"
TIMEOUT_S = 60
SSH_KEYGEN_ENV = "CUSTODES_SSH_KEYGEN"   # an absolute path that overrides default_ssh_keygen(); checked the same way


class SignError(RuntimeError):
    """Signing could not be done (no ssh-keygen, no key, a key inside the checkout, ssh-keygen failed)."""


@dataclass(frozen=True)
class Verdict:
    ok: bool
    principal: str | None
    reason: str        # empty when ok; otherwise starts with "signature missing", "signature invalid" or
                       # "signature namespace mismatch"


def sig_path(path: Path) -> Path:
    return path.with_name(path.name + ".sig")


def allowed_signers(root: Path) -> Path:
    return root / ALLOWED_REL


def enabled(root: Path) -> bool:
    """Signing is enabled for the checkout at `root` once it has keys/allowed_signers."""
    return allowed_signers(root).is_file()


def default_ssh_keygen() -> Path:
    """The system ssh-keygen: never a PATH lookup, so a shadowing script cannot decide a signature verdict."""
    if os.name == "nt":
        return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh-keygen.exe"
    return Path("/usr/bin/ssh-keygen")


def ssh_keygen_problem(p: Path) -> str | None:
    """Why `p` is not a trusted ssh-keygen, or None: it must be an absolute path to an existing file, and (POSIX)
    the file and its folder must be owned by root and not writable by the group or others."""
    if not p.is_absolute():
        return f"{p} is not an absolute path"
    try:
        real = p.resolve(strict=True)
    except OSError:
        return f"{p} does not exist"
    if not real.is_file():
        return f"{real} is not a file"
    if os.name != "nt":
        for q in (real, real.parent):
            st = q.stat()
            if st.st_uid != 0:
                return f"{q} is not owned by root (uid {st.st_uid})"
            if st.st_mode & 0o022:
                return f"{q} is writable by its group or others (mode {oct(st.st_mode & 0o777)})"
    return None


@functools.lru_cache(maxsize=1)
def ssh_keygen_path() -> str:
    """The ssh-keygen every signature is made and verified with, resolved once per process and checked:
    $CUSTODES_SSH_KEYGEN (an absolute path) if set, else default_ssh_keygen(). Raises SignError if untrusted."""
    env = os.environ.get(SSH_KEYGEN_ENV)
    p = Path(env) if env else default_ssh_keygen()
    why = ssh_keygen_problem(p)
    if why is not None:
        raise SignError(f"ssh-keygen not trusted: {why} (OpenSSH 8.2 or later, at a root-owned absolute path; "
                        f"set {SSH_KEYGEN_ENV} to override {default_ssh_keygen()})")
    return str(p.resolve())


def ssh_keygen_identity() -> dict[str, str]:
    """What a receipt records of the signing tool: its path, sha256 and OpenSSH version (`ssh -V` of the ssh
    beside it; "unknown" when there is none). Raises SignError if ssh-keygen is not trusted."""
    exe = Path(ssh_keygen_path())
    h = hashlib.sha256()
    with open(exe, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    version = "unknown"
    ssh = exe.with_name("ssh.exe" if os.name == "nt" else "ssh")
    if ssh.is_file():
        try:
            r = subprocess.run([str(ssh), "-V"], capture_output=True, text=True, timeout=TIMEOUT_S,
                               stdin=subprocess.DEVNULL)
            out = (r.stderr or r.stdout).strip()
            if out:
                version = out.splitlines()[0]
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"path": str(exe), "sha256": h.hexdigest(), "version": version}


def _ssh_keygen() -> str:
    return ssh_keygen_path()


def signing_key(root: Path) -> Path:
    """The private key that signs this machine's runs: $CUSTODES_SIGNING_KEY, else the default. Refused
    if missing or if it lies inside the checkout at `root`."""
    env = os.environ.get("CUSTODES_SIGNING_KEY")
    key = Path(env).expanduser() if env else DEFAULT_KEY
    key = key.resolve()
    if not key.is_file():
        raise SignError(f"signing key {key} not found (set CUSTODES_SIGNING_KEY or create {DEFAULT_KEY})")
    if key.is_relative_to(root.resolve()):
        raise SignError(f"signing key {key} lies inside the checkout {root}; private keys never enter a checkout")
    return key


def sign(path: Path, key: Path, kind: str) -> Path:
    """Sign `path` (its exact bytes) under the namespace of `kind`; writes and returns path.sig."""
    ns = NAMESPACES[kind]
    sp = sig_path(path)
    sp.unlink(missing_ok=True)     # ssh-keygen refuses to overwrite
    try:
        r = subprocess.run([_ssh_keygen(), "-q", "-Y", "sign", "-f", str(key), "-n", ns, str(path)],
                           capture_output=True, text=True, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise SignError(f"ssh-keygen -Y sign timed out on {path.name}") from e
    if r.returncode != 0 or not sp.is_file():
        raise SignError(f"ssh-keygen -Y sign failed on {path.name}: {(r.stderr or r.stdout).strip()[-300:]}")
    return sp


def _verify_ns(exe: str, path: Path, sp: Path, allowed: Path, revoked: Path, ns: str) -> str | None:
    """The principal whose key verifies `sp` over `path` in namespace `ns`, else None."""
    fp = subprocess.run([exe, "-Y", "find-principals", "-s", str(sp), "-f", str(allowed)],
                        capture_output=True, text=True, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
    if fp.returncode != 0:
        return None
    for principal in [p.strip() for p in fp.stdout.splitlines() if p.strip()]:
        cmd = [exe, "-Y", "verify", "-f", str(allowed), "-I", principal, "-n", ns, "-s", str(sp)]
        if revoked.is_file():
            cmd[3:3] = ["-r", str(revoked)]
        with open(path, "rb") as fh:
            v = subprocess.run(cmd, stdin=fh, capture_output=True, timeout=TIMEOUT_S)
        if v.returncode == 0:
            return principal
    return None


def verify(path: Path, root: Path, kind: str) -> Verdict:
    """Check path.sig over path's bytes against root's keys/allowed_signers (and keys/revoked), in the
    namespace of `kind`, by a principal allowed that namespace."""
    sp = sig_path(path)
    if not sp.is_file():
        return Verdict(False, None, f"signature missing: {path.name}.sig")
    allowed = allowed_signers(root)
    if not allowed.is_file():
        return Verdict(False, None, f"signature invalid: {kind} (no {ALLOWED_REL.as_posix()} to verify against)")
    exe = _ssh_keygen()
    revoked = root / REVOKED_REL
    try:
        who = _verify_ns(exe, path, sp, allowed, revoked, NAMESPACES[kind])
        if who is not None:
            return Verdict(True, who, "")
        for other, ns in NAMESPACES.items():
            if other != kind and _verify_ns(exe, path, sp, allowed, revoked, ns) is not None:
                return Verdict(False, None, f"signature namespace mismatch: {path.name} is signed as {ns}, "
                                            f"not {NAMESPACES[kind]}")
    except subprocess.TimeoutExpired:
        return Verdict(False, None, f"signature invalid: {kind} (ssh-keygen timed out)")
    return Verdict(False, None, f"signature invalid: {kind} ({path.name}.sig is not a signature over this "
                                f"file by a key in {ALLOWED_REL.as_posix()} allowed {NAMESPACES[kind]})")


def main(argv: list[str] | None = None) -> int:
    """python -m custodes_cert.sign sign --kind KIND --key KEY FILE | verify --kind KIND [--root DIR] FILE"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.sign", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("sign", help="sign FILE (its exact bytes); writes FILE.sig")
    s1.add_argument("--kind", required=True, choices=sorted(NAMESPACES))
    s1.add_argument("--key", required=True, help="private key, outside every checkout")
    s1.add_argument("file")
    s2 = sub.add_parser("verify", help="verify FILE.sig against ROOT/keys/allowed_signers")
    s2.add_argument("--kind", required=True, choices=sorted(NAMESPACES))
    s2.add_argument("--root", default=".", help="the checkout holding keys/allowed_signers")
    s2.add_argument("file")
    a = ap.parse_args(argv)
    f = Path(a.file).resolve()
    if a.cmd == "sign":
        key = Path(a.key).expanduser().resolve()
        checkout = next((d for d in f.parents if (d / ".git").exists()), f.parent)
        if key.is_relative_to(checkout):
            print(f"refused: the key {key} lies inside the checkout {checkout}; keep private keys outside")
            return 2
        try:
            print(f"signed: {sign(f, key, a.kind)}")
        except SignError as e:
            print(f"error: {e}")
            return 2
        return 0
    v = verify(f, Path(a.root).resolve(), a.kind)
    print(f"OK, signed by {v.principal}" if v.ok else v.reason)
    return 0 if v.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
