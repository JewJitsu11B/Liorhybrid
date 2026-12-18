"""The release key's fingerprint, pinned outside every checkout (v0.1.8.1 wave 3 "fpr"; decision of 18 December
2026, "Option a").

A4 (step 13) makes the runner require that a release receipt verifies as the principal `release@author` of
keys/allowed_signers. That file lives in the checkout, so whoever can edit the checkout could put an attacker key on
the `release@author` line and sign a receipt with it: the signature would verify and the principal would match.
This module closes that: the runner trusts the release line only if the SHA256 fingerprint of its public key equals
a pin kept outside every checkout, in `~/.config/custodes/release.fpr` (`$CUSTODES_RELEASE_FPR` overrides the path,
for tests only).

The pin file holds one line: the fingerprint as `ssh-keygen -lf <release key>.pub` prints it, either the whole
line (`256 SHA256:... comment (ED25519)`) or its `SHA256:...` field alone. Nothing in Custodiet creates it;
`tools/keys_howto.sh` prints the command the author runs (docs/KEY_CUSTODY.md, "The release fingerprint pin").

Named reasons (each refusal starts with one):
  release key fingerprint pin missing                 no pin file
  release fingerprint pin malformed                   not exactly one line holding exactly one SHA256 fingerprint
  release fingerprint pin writable by others          the file, or its folder, is group- or world-writable
  release fingerprint pin inside the checkout         the pin path lies inside the checkout it guards
  release key differs from the pinned fingerprint     the release line's key is not the pinned key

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

from . import sign

PIN_ENV = "CUSTODES_RELEASE_FPR"
DEFAULT_PIN = Path.home() / ".config" / "custodes" / "release.fpr"
RELEASE_PRINCIPAL = "release@author"

R_MISSING = "release key fingerprint pin missing"
R_MALFORMED = "release fingerprint pin malformed"
R_WRITABLE = "release fingerprint pin writable by others"
R_INSIDE = "release fingerprint pin inside the checkout"
R_DIFFERS = "release key differs from the pinned fingerprint"
REASONS = (R_MISSING, R_MALFORMED, R_WRITABLE, R_INSIDE, R_DIFFERS)

_FPR = re.compile(r"SHA256:[A-Za-z0-9+/]{43}")
_KEY_TYPE = re.compile(r"(ssh-|ecdsa-|sk-)[a-z0-9@.-]+")


def pin_path(env: Mapping[str, str] | None = None) -> Path:
    """Where the pin is read from: $CUSTODES_RELEASE_FPR (tests only), else ~/.config/custodes/release.fpr."""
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
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")


def release_keys(root: Path) -> list[tuple[str, str]]:
    """(key type, base64) of every `release@author` line of keys/allowed_signers (comments and blanks skipped)."""
    out: list[tuple[str, str]] = []
    for line in sign.allowed_signers(root).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) < 3 or line.lstrip().startswith("#") or f[0] != RELEASE_PRINCIPAL:
            continue
        i = next((j for j in range(1, len(f) - 1) if _KEY_TYPE.fullmatch(f[j])), None)
        out.append((f[i], f[i + 1]) if i is not None else ("", ""))
    return out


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
    fingerprint must equal the fingerprint of the one key keys/allowed_signers names for release@author."""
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
    keys = release_keys(root)
    if len(keys) != 1:
        return R_DIFFERS, (f"{sign.ALLOWED_REL.as_posix()} names {RELEASE_PRINCIPAL} on {len(keys)} lines; "
                           "exactly one is required")
    try:
        got = fingerprint(*keys[0])
    except ValueError as e:
        return R_DIFFERS, f"the {RELEASE_PRINCIPAL} key of {sign.ALLOWED_REL.as_posix()} is unreadable: {e}"
    if got != pinned:
        return R_DIFFERS, (f"{sign.ALLOWED_REL.as_posix()} names {RELEASE_PRINCIPAL} with key {got}; "
                           f"the pin {path} holds {pinned}")
    return None
