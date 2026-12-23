"""Content-addressed reuse key (v0.1.8 speed item 3; step 5.5) and the signed reuse store (step 5.7).

A verdict may only ever be reused for exactly the same check on exactly the same bytes. The key is the full
sha256 (never truncated: attack A29) of the canonical JSON of the sorted list of [name, sha256] of every
verdict-relevant input:

    export            the export bytes as the kernels read them (after any [replay.tamper])
    roots             the roots file, and roots.skipped
    binary:<tool>     every checker binary run (lean, leanchecker, nanoda_bin, leanexport, ...), by content
    code:<path>       the gate code (gates/g3_replay.py, gates/common.py, gates/replay/*)
    config:<what>     the target TOML section, the steps.toml entry, the nanoda JSON (canonical JSON)
    env:<VAR>         relevant environment (LEAN_PATH; `path:<tool>`, the path PATH resolves a tool to)
    cache_format      always added by `reuse_key`: CACHE_FORMAT, so a format change invalidates every key

Changing any single input, adding one, dropping one, or renaming one changes the key (tests/test_reuse.py).
A missing file is an error, never an absent input: a key that silently forgot an input could reuse a verdict
the input would have changed (A23). Never reused, whatever the key: failing verdicts, G0, planted faults, the
attack catalogue, cold release runs (decided by the caller through CUSTODES_COLD, not here).

Store (step 5.7). A verdict is reused only from a reuse receipt: canonical JSON {schema custodes.g3reuse/1,
kind, key, unit, verdict PASS, ...} at <store>/<kind>-<key>.json, signed by the battery key in namespace
custodes.receipt/1. `lookup` answers, in order:

    refused   CUSTODES_COLD=1 (a `--release --cold` run, G0): "reuse refused in cold run" (A30). A warm release
              run (the default since the amendment of 19 December 2026) does not set it and looks up like any run
    miss      no receipt for the full 64-hex key: "cache miss" (A23, A24, A25 by key); a receipt whose own key
              differs from the one looked up: "cache miss (full digest differs)" (A29)
    invalid   the receipt's signature does not verify: "reuse receipt signature invalid" (A22), or it verifies
              only when keys/revoked is ignored: "receipt revoked" (A25). Never a silent miss: the caller fails.
    hit       the recorded verdict, to be shown as REUSED, never PASS (A27)

Reading and writing are two policies. A cold run reads no receipt, and writes one for every verdict it computed
itself: fresh evidence, which a later warm run may use. Only CUSTODES_RECEIPT_WRITE=0 stops the writing; G0 sets it,
so that its planted faults leave nothing in the store.

Nothing is written or read without signing enabled (keys/allowed_signers) and a signing key; only passing
verdicts are recorded. `stage_key` keys the mutation-testing stage on its sources and its tests (A31).

Standard library only (plus custodes_cert.sign, which calls ssh-keygen)."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from . import sign
from .schema import canonical

CACHE_FORMAT = "custodes.reuse/1"
_HEX = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/+\-]*")

Input = tuple[str, str]   # (name, sha256 hex)


class ReuseKeyError(ValueError):
    pass


def _check_name(name: str) -> str:
    if not _NAME.fullmatch(name) or name == "cache_format":
        raise ReuseKeyError(f"invalid input name {name!r}")
    return name


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 of the file's bytes; a missing or unreadable file is an error."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError as e:
        raise ReuseKeyError(f"cannot hash {path}: {e}") from e
    return h.hexdigest()


def file_input(name: str, path: Path) -> Input:
    return _check_name(name), sha256_file(path)


def bytes_input(name: str, data: bytes) -> Input:
    return _check_name(name), sha256_bytes(data)


def config_input(name: str, obj: object) -> Input:
    """A configuration value (TOML table, JSON object), hashed as canonical JSON: key order does not matter,
    every value does."""
    return _check_name(f"config:{name}"), sha256_bytes(canonical(obj).encode())


def env_inputs(env: Mapping[str, str], keys: Iterable[str]) -> list[Input]:
    """One input per variable; an unset variable is hashed as unset, distinct from the empty string."""
    return [(_check_name(f"env:{k}"), sha256_bytes(canonical([k, env.get(k)]).encode())) for k in keys]


def resolved_tool_inputs(resolved: Mapping[str, str]) -> list[Input]:
    """The path PATH resolves each tool to (its content is a separate `binary:` input)."""
    return [(_check_name(f"env:path:{t}"), sha256_bytes(p.encode())) for t, p in resolved.items()]


def binary_inputs(binaries: Mapping[str, Path]) -> list[Input]:
    return [file_input(f"binary:{t}", p) for t, p in binaries.items()]


def code_inputs(root: Path, paths: Iterable[Path]) -> list[Input]:
    """Gate code by path relative to `root` (POSIX) and content."""
    return [file_input(f"code:{p.resolve().relative_to(root.resolve()).as_posix()}", p) for p in paths]


def key_entries(inputs: Sequence[Input]) -> list[list[str]]:
    """The sorted [name, sha256] list the key is taken over, cache_format included."""
    seen: set[str] = set()
    for name, digest in inputs:
        _check_name(name)
        if name in seen:
            raise ReuseKeyError(f"input {name!r} given twice")
        if not _HEX.fullmatch(str(digest)):
            raise ReuseKeyError(f"input {name!r}: not a sha256 hex digest: {digest!r}")
        seen.add(name)
    if not inputs:
        raise ReuseKeyError("no inputs: a key over nothing would match every run")
    entries = [[n, d] for n, d in inputs] + [["cache_format", sha256_bytes(CACHE_FORMAT.encode())]]
    return sorted(entries)


def reuse_key(inputs: Sequence[Input]) -> str:
    """Full sha256 (64 hex digits) over the canonical JSON of `key_entries(inputs)`."""
    return sha256_bytes(canonical(key_entries(inputs)).encode())


def g3_unit_inputs(*, export: Path, roots: Path, binaries: Mapping[str, Path], code_root: Path,
                   code: Iterable[Path], target_section: object, steps_entry: object, nanoda_cfg: object,
                   env: Mapping[str, str], resolved: Mapping[str, str]) -> list[Input]:
    """Every verdict-relevant input of one G3 unit, as listed in the module docstring."""
    skipped = Path(str(roots) + ".skipped")
    return [
        file_input("export", export),
        file_input("roots", roots),
        file_input("roots.skipped", skipped),
        *binary_inputs(binaries),
        *code_inputs(code_root, code),
        config_input("target", target_section),
        config_input("steps", steps_entry),
        config_input("nanoda", nanoda_cfg),
        *env_inputs(env, ("LEAN_PATH",)),
        *resolved_tool_inputs(resolved),
    ]


# ---------------------------------------------------------------- the signed store (step 5.7)

REUSE_SCHEMA = "custodes.g3reuse/1"
COLD_REASON = "reuse refused in cold run"


@dataclass(frozen=True)
class Lookup:
    status: str                       # "hit", "miss", "refused" or "invalid"
    reason: str
    record: dict[str, object] | None = None


def cold() -> bool:
    """G0 and a cold release (`--release --cold`, v0.2) are cold: nothing is reused (CUSTODES_COLD=1). A warm
    release run, the default, does not set it (A30 as amended)."""
    return os.environ.get("CUSTODES_COLD") == "1"


def writes() -> bool:
    """Receipts are written, by warm and cold runs alike, unless CUSTODES_RECEIPT_WRITE=0 (G0). Says nothing about
    reading: that is `cold`."""
    return os.environ.get("CUSTODES_RECEIPT_WRITE") != "0"


def store_dir(root: Path) -> Path:
    """$CUSTODES_RECEIPT_STORE, else ~/.cache/custodes/receipts; never inside the checkout."""
    env = os.environ.get("CUSTODES_RECEIPT_STORE")
    d = (Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "receipts").resolve()
    if d.is_relative_to(root.resolve()):
        raise ReuseKeyError(f"the reuse store {d} lies inside the checkout {root}")
    return d


def _path(root: Path, kind: str, key: str) -> Path:
    if not _HEX.fullmatch(key):
        raise ReuseKeyError(f"not a full sha256 reuse key: {key!r}")
    return store_dir(root) / f"{_check_name(kind)}-{key}.json"


def _revoked_only(path: Path, root: Path) -> bool:
    """True if the receipt verifies against keys/allowed_signers once keys/revoked is ignored."""
    if not (root / sign.REVOKED_REL).is_file():
        return False
    try:
        exe = sign._ssh_keygen()   # pyright: ignore[reportPrivateUsage]
        return sign._verify_ns(exe, path, sign.sig_path(path), sign.allowed_signers(root),  # pyright: ignore[reportPrivateUsage]
                               root / "keys" / ".no-revocations", sign.NAMESPACES["receipt"]) is not None
    except sign.SignError:
        return False


def lookup(root: Path, kind: str, key: str) -> Lookup:
    if cold():
        return Lookup("refused", COLD_REASON)
    if not sign.enabled(root):
        return Lookup("miss", "cache miss (signing not enabled: nothing is reused)")
    p = _path(root, kind, key)
    if not p.is_file():
        return Lookup("miss", "cache miss")
    v = sign.verify(p, root, "receipt")
    if not v.ok:
        if _revoked_only(p, root):
            return Lookup("invalid", f"receipt revoked: {p.name} was signed by a key in keys/revoked")
        return Lookup("invalid", f"reuse receipt signature invalid: {p.name} ({v.reason})")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        return Lookup("invalid", f"reuse receipt signature invalid: {p.name} is not JSON ({e})")
    if not isinstance(doc, dict):
        return Lookup("miss", "cache miss (receipt of another schema or kind)")
    doc = cast(dict[str, object], doc)
    if doc.get("schema") != REUSE_SCHEMA or doc.get("kind") != kind:
        return Lookup("miss", "cache miss (receipt of another schema or kind)")
    if doc.get("key") != key:
        return Lookup("miss", "cache miss (full digest differs)")
    if doc.get("verdict") != "PASS":
        return Lookup("miss", "cache miss (only passing verdicts are reused)")
    return Lookup("hit", f"reuse receipt {p.name} signed by {v.principal}", dict(doc))


def record(root: Path, kind: str, key: str, fields: Mapping[str, object]) -> Path | None:
    """Sign and store a passing verdict for `key`, also in a cold run. Nothing is stored when writing is off (`writes`),
    unsigned or keyless."""
    if not writes() or not sign.enabled(root):
        return None
    try:
        k = sign.signing_key(root)
    except sign.SignError:
        return None
    p = _path(root, kind, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {**fields, "schema": REUSE_SCHEMA, "kind": kind, "key": key, "verdict": "PASS"}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(canonical(doc), encoding="utf-8")
    tmp.replace(p)
    sign.sign(p, k, "receipt")
    return p


def stage_key(stage: Path, parts: Sequence[str] = ("custodes_cert", "gates", "tests")) -> str:
    """Mutation-testing stage key: every file of the staged sources AND the staged tests (A31: a kill result
    must not be reused after a test-only change, e.g. a deleted assertion). Caches and mutmut output excluded."""
    inputs: list[Input] = []
    for part in parts:
        base = stage / part
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc",):
                inputs.append(file_input(f"code:{f.relative_to(stage).as_posix()}", f))
    if not inputs:
        raise ReuseKeyError(f"nothing staged under {stage}")
    return reuse_key(inputs)


def main(argv: list[str] | None = None) -> int:
    """python -m custodes_cert.reuse stage-key STAGE: print the mutation stage key (tools/mutmut_run.sh)."""
    import sys
    a = sys.argv[1:] if argv is None else argv
    if len(a) == 2 and a[0] == "stage-key":
        print(stage_key(Path(a[1])))
        return 0
    print("usage: python -m custodes_cert.reuse stage-key STAGE")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
