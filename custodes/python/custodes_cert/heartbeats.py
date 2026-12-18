"""Declared heartbeat limits for generated certificates (decision 4, Sam, 17 December 2026).

A certificate is checked under Lean's default limit (`maxHeartbeats` 200000) unless its sidecar
`<stem>.meta.toml`, beside the certificate JSON, declares `max_heartbeats = N`. A declared N must be a positive
integer no larger than the ceiling of gates/heartbeat_policy.toml; 0 (no limit at all) is never allowed. emit.py
writes `set_option maxHeartbeats N` only for a declared N, and run.py names a check that runs out of heartbeats
(`heartbeats-exceeded`).

The limit holds in Lean's default (asynchronous) elaboration mode: measured on this toolchain (v0.1.8.1 step hb),
`set_option maxHeartbeats 100` stops a `decide +kernel` check with "(kernel) deterministic timeout" both with and
without `Elab.async false`, at file level and with `in`. Step 14's observation that a limit of 1000 did not stop a
check counted at 5241 came from the same proposition having been proved earlier in its file under
`#count_heartbeats` (which elaborates synchronously): `decide +kernel` reused that auxiliary lemma, so there was no
second kernel check to stop.

Rule names are shared with G2's heartbeat rule (gates/g2_axioms.py).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, cast

DEFAULT = 200000                       # Lean's own default maxHeartbeats
SIDECAR_SUFFIX = ".meta.toml"
_KEY = re.compile(r"^\s*max_heartbeats\s*=", re.M)
EXCEEDED_MARKERS = ("deterministic timeout", "maximum number of heartbeats")

R_EXCEEDED = "heartbeats-exceeded"
R_ABOVE = "heartbeats-above-ceiling"
R_BAD_SIDECAR = "heartbeats-bad-sidecar"
R_BAD_POLICY = "heartbeats-bad-policy"

if sys.version_info >= (3, 11):
    import tomllib

    def _toml(text: str) -> dict[str, Any]:
        return tomllib.loads(text)
else:  # the package's floor is 3.10; a sidecar that declares a limit is refused there, never ignored
    def _toml(text: str) -> dict[str, Any]:
        raise ValueError("reading a max_heartbeats declaration needs Python 3.11 or newer (tomllib)")


class HeartbeatError(ValueError):
    """A refused declaration. `rule` is the named reason; str(e) starts with it."""

    def __init__(self, rule: str, msg: str) -> None:
        super().__init__(f"{rule}: {msg}")
        self.rule = rule


def policy_path() -> Path:
    from . import run   # late: run imports emit, which imports this module
    return run.CUSTODES / "gates" / "heartbeat_policy.toml"


def ceiling(path: Path | None = None) -> int:
    p = path or policy_path()
    try:
        pol = _toml(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise HeartbeatError(R_BAD_POLICY, f"{p}: {e}") from e
    c = pol.get("ceiling")
    if not isinstance(c, int) or isinstance(c, bool) or c <= 0:
        raise HeartbeatError(R_BAD_POLICY, f"{p}: ceiling must be a positive integer, got {c!r}")
    return c


def check_value(n: object, where: str = "max_heartbeats", policy: Path | None = None) -> int:
    """`n` as a declared limit, or HeartbeatError: not a positive integer, 0, or above the policy ceiling."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise HeartbeatError(R_BAD_SIDECAR, f"{where} must be a positive integer, got {n!r}")
    top = ceiling(policy)
    if n == 0:
        raise HeartbeatError(R_ABOVE, f"{where} = 0 lifts the limit entirely; the policy ceiling is {top}")
    if n > top:
        raise HeartbeatError(R_ABOVE, f"{where} = {n} exceeds the policy ceiling {top}")
    return n


def sidecar_of(cert_path: Path) -> Path:
    name = cert_path.name
    stem = name[: -len(".json")] if name.endswith(".json") else cert_path.stem
    return cert_path.with_name(stem + SIDECAR_SUFFIX)


def declared(cert_path: Path, policy: Path | None = None) -> int | None:
    """The limit the certificate's sidecar declares, None when there is no sidecar or it declares none."""
    side = sidecar_of(cert_path)
    if not side.is_file():
        return None
    try:
        text = side.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise HeartbeatError(R_BAD_SIDECAR, f"{side}: unreadable ({e})") from e
    if not _KEY.search(text):
        return None
    try:
        meta = _toml(text)
    except ValueError as e:
        raise HeartbeatError(R_BAD_SIDECAR, f"{side}: does not parse ({e})") from e
    if "max_heartbeats" not in meta:   # the key is there, but not at top level: refused, never ignored
        raise HeartbeatError(R_BAD_SIDECAR, f"{side}: max_heartbeats must be a top-level key")
    return check_value(meta["max_heartbeats"], f"{side.name}: max_heartbeats", policy)


def exceeded(log: str) -> bool:
    return any(m in log for m in EXCEEDED_MARKERS)


def receipt_record(root: Path) -> dict[str, Any] | None:
    """What the signed run receipt records about heartbeat limits (`max_heartbeats`): Lean's default, the policy
    ceiling, and every limit declared by a sidecar of a certificate in the policy's `[emitted] cert_globs` (the
    files G2 judges), keyed by path relative to `root`. A refused declaration is recorded as its refusal text,
    never as a number. None when the checkout has no heartbeat policy (nothing to record)."""
    pol_path = root / "gates" / "heartbeat_policy.toml"
    if not pol_path.is_file():
        return None
    try:
        pol = _toml(pol_path.read_text(encoding="utf-8"))
        top = ceiling(pol_path)
    except (OSError, ValueError) as e:
        return {"default": DEFAULT, "error": f"{R_BAD_POLICY}: {e}"}
    em: object = pol.get("emitted")
    globs: object = cast("dict[str, object]", em).get("cert_globs") if isinstance(em, dict) else None
    limits: dict[str, Any] = {}
    for g in cast("list[object]", globs) if isinstance(globs, list) else []:
        for p in sorted(root.glob(str(g))):
            if not p.is_file():
                continue
            try:
                n = declared(p, pol_path)
            except HeartbeatError as e:
                limits[p.relative_to(root).as_posix()] = str(e)
                continue
            if n is not None:
                limits[p.relative_to(root).as_posix()] = n
    return {"default": DEFAULT, "ceiling": top, "declared": dict(sorted(limits.items()))}
