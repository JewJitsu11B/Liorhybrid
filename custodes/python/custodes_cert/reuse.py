"""Content-addressed reuse key (v0.1.8 speed item 3; step 5.5). No cache lookup yet.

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
attack catalogue, release runs (decided by the caller, not here).

Standard library only."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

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
