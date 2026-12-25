"""The release key's fingerprint, pinned outside every checkout (v0.1.8.1 wave 3 "fpr"; decision of 18 December
2026, "Option a").

A4 (step 13) makes the runner require that a release receipt verifies as the principal `release@author` of
keys/allowed_signers. That file lives in the checkout, so whoever can edit the checkout could put an attacker key on
the `release@author` line and sign a receipt with it: the signature would verify and the principal would match.
This module closes that: the runner trusts the release line only if the SHA256 fingerprint of its public key equals
a pin kept outside every checkout, in `~/.config/custodes/release.fpr` (`$CUSTODES_RELEASE_FPR` overrides the path,
for the tests and for the publish workflow, which takes the pin from a setting of the repository).

It also holds the one reader of keys/allowed_signers for the release checks (signer_lines). ssh-keygen takes quoted
principals, lists, patterns, tabs and further options; a check that splits a line at its blanks reads some of these
lines differently, and a second key could then stand for release@author unseen. So exactly one plain form is accepted
and any other line refuses the whole file:

    principal namespaces="ns1,ns2" keytype base64

with single blanks, nothing before or behind, only printable ASCII, and LF line ends. An empty line and a line that
begins with # are skipped. Last, the key inside the signature itself must be the pinned key (signer_key_problem).

The pin file holds one line: the fingerprint as `ssh-keygen -lf <release key>.pub` prints it, either the whole
line (`256 SHA256:... comment (ED25519)`) or its `SHA256:...` field alone. Nothing in Custodiet creates it;
`tools/keys_howto.sh` prints the command the author runs (docs/KEY_CUSTODY.md, "The release fingerprint pin").

Named reasons (each refusal starts with one):
  release key fingerprint pin missing                 no pin file
  release fingerprint pin malformed                   not exactly one line holding exactly one SHA256 fingerprint
  release fingerprint pin writable by others          the file, or its folder, is group- or world-writable
  release fingerprint pin inside the checkout         the pin path lies inside the checkout it guards
  release key differs from the pinned fingerprint     the release line's key is not the pinned key
  allowed_signers is not in the plain form            a line of keys/allowed_signers has another form (signer_lines)
  release receipt not signed by the pinned key        the key inside the signature is not the pinned key

Standard library only. The fingerprint is computed here as OpenSSH computes it (base64 of the SHA-256 of the key
blob, padding removed); tests/test_release_pin.py checks it against `ssh-keygen -lf` itself."""
from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from . import sign

PIN_ENV = "CUSTODES_RELEASE_FPR"
DEFAULT_PIN = Path.home() / ".config" / "custodes" / "release.fpr"
RELEASE_PRINCIPAL = "release@author"

R_MISSING = "release key fingerprint pin missing"
R_MALFORMED = "release fingerprint pin malformed"
R_WRITABLE = "release fingerprint pin writable by others"
R_INSIDE = "release fingerprint pin inside the checkout"
R_DIFFERS = "release key differs from the pinned fingerprint"
R_SIGNERS = "allowed_signers is not in the plain form"
R_OTHER_KEY = "release receipt not signed by the pinned key"
REASONS = (R_MISSING, R_MALFORMED, R_WRITABLE, R_INSIDE, R_DIFFERS, R_SIGNERS, R_OTHER_KEY)

_FPR = re.compile(r"SHA256:[A-Za-z0-9+/]{43}")
PLAIN_FORM = 'principal namespaces="ns1,ns2" keytype base64'
# plain key types only: no certificate, and no pattern letter (* ? !), comma or quote in a principal or a namespace
_KEY_TYPES = (r"ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)|sk-ssh-ed25519@openssh\.com"
              r"|sk-ecdsa-sha2-nistp256@openssh\.com")
_NS = r"custodes\.[a-z-]+/[1-9][0-9]*"
_SIGNER = re.compile(rf'([A-Za-z0-9._@+-]+) namespaces="({_NS}(?:,{_NS})*)" ({_KEY_TYPES}) ([A-Za-z0-9+/]+={{0,2}})')
_SIGNATURE = re.compile(rb"-----BEGIN SSH SIGNATURE-----\r?\n((?:[A-Za-z0-9+/=]+\r?\n)+)"
                        rb"-----END SSH SIGNATURE-----(?:\r?\n)?")


def pin_path(env: Mapping[str, str] | None = None) -> Path:
    """Where the pin is read from: $CUSTODES_RELEASE_FPR (tests and pypi.yml), else ~/.config/custodes/release.fpr."""
    e = os.environ if env is None else env
    v = e.get(PIN_ENV)
    return Path(v).expanduser() if v else DEFAULT_PIN


def fingerprint(key_type: str, key_b64: str) -> str:
    """The SHA256 fingerprint of a public key, exactly as `ssh-keygen -lf` prints it (`SHA256:` + base64 of the
    SHA-256 of the decoded key blob, without padding). Raises ValueError for a blob that is not base64 or whose
    embedded type disagrees with `key_type`."""
    try:
        blob = base64.b64decode(key_b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"public key is not base64: {e}") from e
    n = int.from_bytes(blob[:4], "big") if len(blob) >= 4 else -1
    if n < 0 or blob[4:4 + n].decode("ascii", errors="replace") != key_type:
        raise ValueError(f"public key blob does not start with its type {key_type}")
    return _digest(blob)


def _digest(blob: bytes) -> str:
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")


class SignerLine(NamedTuple):
    """One line of keys/allowed_signers."""
    principal: str
    namespaces: frozenset[str]
    key_type: str
    key: str        # base64


def signer_lines(root: Path) -> list[SignerLine]:
    """Every line of keys/allowed_signers, the only reader of that file for the release checks. ValueError, which names
    the line, for one that is not in the plain form: then nothing in the file is believed. The bytes are split at LF
    alone, as ssh-keygen does; str.splitlines also ends a line at a form feed and at other characters."""
    rel = sign.ALLOWED_REL.as_posix()
    out: list[SignerLine] = []
    try:
        data = sign.allowed_signers(root).read_bytes()
    except OSError as e:
        raise ValueError(f"{rel} cannot be read: {e}") from e
    for n, raw in enumerate(data.split(b"\n"), 1):
        if any(c < 0x20 or c > 0x7e for c in raw):
            raise ValueError(f"{rel} line {n} holds a character that is not printable ASCII (a tab and a carriage "
                             "return count)")
        line = raw.decode("ascii")
        if not line or line.startswith("#"):
            continue
        m = _SIGNER.fullmatch(line)
        if m is None:
            raise ValueError(f"{rel} line {n} is not `{PLAIN_FORM}` with single blanks and nothing else: "
                             f"{line[:80]!r}")
        principal, ns, key_type, key = m.groups()
        try:
            fingerprint(key_type, key)
        except ValueError as e:
            raise ValueError(f"{rel} line {n}: {e}") from e
        out.append(SignerLine(principal, frozenset(ns.split(",")), key_type, key))
    return out


def signature_fingerprint(sig: bytes) -> str:
    """The fingerprint of the public key inside an SSH signature (`ssh-keygen -Y sign`): the key it is verified with.
    The layout is that of OpenSSH's PROTOCOL.sshsig: SSHSIG, version 1, the key, and so on. ValueError otherwise."""
    m = _SIGNATURE.fullmatch(sig)
    if m is None:
        raise ValueError("not one armored SSH signature")
    try:
        blob = base64.b64decode(b"".join(m.group(1).split()), validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"signature is not base64: {e}") from e
    n = int.from_bytes(blob[10:14], "big")
    if blob[:10] != b"SSHSIG\x00\x00\x00\x01" or n == 0 or len(blob) <= 14 + n:
        raise ValueError("not an SSH signature of version 1")
    return _digest(blob[14:14 + n])


def read_pin(path: Path) -> str:
    """The fingerprint the pin file at `path` holds. Raises ValueError (malformed) unless the file has exactly one
    non-blank line and that line exactly one `SHA256:` fingerprint field."""
    lines = [x for x in path.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    if len(lines) != 1:
        raise ValueError(f"{path} has {len(lines)} non-blank lines; exactly one is required")
    fields = [w for w in lines[0].split() if _FPR.fullmatch(w)]
    if len(fields) != 1:
        raise ValueError(f"{path} holds {len(fields)} SHA256 fingerprints; exactly one is required "
                         "(the output of ssh-keygen -lf <release key>.pub)")
    return fields[0]


def _writable_by_others(p: Path) -> bool:
    return bool(p.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH))


def problem(root: Path, env: Mapping[str, str] | None = None) -> tuple[str, str] | None:
    """(named reason, detail) if the checkout at `root` must not be trusted for a release, else None: the pin must
    exist outside the checkout, be writable only by its owner (file and folder), hold one fingerprint, and that
    fingerprint must equal the fingerprint of the one key keys/allowed_signers, plain in every line, names for
    release@author."""
    path = pin_path(env)
    if not path.is_file():
        return R_MISSING, (f"no {path}; the author makes it with `ssh-keygen -lf <release key>.pub > {DEFAULT_PIN}` "
                           "(tools/keys_howto.sh, docs/KEY_CUSTODY.md)")
    real = path.resolve()
    if real.is_relative_to(root.resolve()):
        return R_INSIDE, f"{path} lies inside the checkout {root}; the pin must live outside every checkout"
    for p in (real, real.parent):
        if _writable_by_others(p):
            return R_WRITABLE, f"{p} has mode {p.stat().st_mode & 0o777:o}; only its owner may write it"
    try:
        pinned = read_pin(real)
    except (OSError, ValueError) as e:
        return R_MALFORMED, str(e)
    if not sign.enabled(root):
        return R_DIFFERS, f"no {sign.ALLOWED_REL.as_posix()} in {root}: no release key to compare with the pin"
    try:
        keys = [(x.key_type, x.key) for x in signer_lines(root) if x.principal == RELEASE_PRINCIPAL]
    except ValueError as e:
        return R_SIGNERS, str(e)
    if len(keys) != 1:
        return R_DIFFERS, (f"{sign.ALLOWED_REL.as_posix()} names {RELEASE_PRINCIPAL} on {len(keys)} lines; "
                           "exactly one is required")
    got = fingerprint(*keys[0])
    if got != pinned:
        return R_DIFFERS, (f"{sign.ALLOWED_REL.as_posix()} names {RELEASE_PRINCIPAL} with key {got}; "
                           f"the pin {path} holds {pinned}")
    return None


def signer_key_problem(signed: Path, env: Mapping[str, str] | None = None) -> tuple[str, str] | None:
    """(named reason, detail) unless the key inside the signature of `signed` is the pinned key. For a file whose
    signature sign.verify has accepted, at a checkout for which `problem` is None: verify gives a name, and a name is
    only as good as the file it was read from, so the key is compared too."""
    sig = sign.sig_path(signed)
    try:
        pinned, got = read_pin(pin_path(env).resolve()), signature_fingerprint(sig.read_bytes())
    except (OSError, ValueError) as e:
        return R_OTHER_KEY, f"{sig.name} cannot be compared with the pin: {e}"
    return None if got == pinned else (R_OTHER_KEY, f"{sig.name} is by the key {got}; the pin holds {pinned}")
