"""The pass ledger (v0.1.8.1 step 18, speed item 1; Sam, 2026-12-18: "keep a ledger of what already passed. So
that way when you go to reuse something, anything not verified successfully doesn't sneak in and gets routed to
verification").

A step that may later have its verdict reused records that verdict as a signed entry, keyed by the full sha256
(never truncated: A29) of every input that can change it:

    tree:<name>       the tree hash of a checkout (custodes_cert.treehash: every file git considers part of it)
    binary:<tool>     every checker binary the step runs, by content (the pinned binaries)
    toolchain:<what>  the Lean toolchain pin (lean-toolchain) of every project the step reads
    code:<path>       the step's own code (gate script, shared gate code, this module)
    config:<what>     the step's configuration and mode, as canonical JSON
    ledger_format     always added by `key_of`: LEDGER_FORMAT, so a format change invalidates every key

Entry: canonical JSON {schema custodes.passledger/1, step, key, inputs [[name, sha256], ...], verdict, record_only,
run, date, ...} at <ledger>/<step>-<key>.json (step with ":" and "/" spelled "_"), signed beside it as .sig under
namespace custodes.passledger/1 (sign.NAMESPACES["passledger"]). The ledger is $CUSTODES_PASS_LEDGER, else
~/.cache/custodes/passledger, never inside the checkout. A later verdict for the same step and key replaces the
earlier one, so a FAIL recorded after a PASS on the same inputs stops the PASS from being reused.

`lookup` gives one of three decisions:

    refused   G0, or any cold run (CUSTODES_COLD=1, which a `--release --cold` run sets): the ledger is not read
              at all (A30). A warm release run (the default, A30 as amended 19 December 2026) may read it like
              any run: an entry is reused only if its signature, key and inputs verify, as below
    verify    anything that is not a PASS this checkout can verify for exactly these inputs; the step is run,
              and the reason says why: no entry, stale key (with the inputs that changed), bad signature,
              malformed entry, key mismatch, inputs that do not hash to the entry's key, a FAIL, ERROR or
              TIMEOUT verdict, a record-only verdict, signing not enabled
    reuse     a PASS entry, not record-only, whose signature verifies against keys/allowed_signers (and not
              keys/revoked), whose recorded inputs hash to its key, and whose key equals the current key

A reused verdict is shown as REUSED, never as PASS (A27). `record` writes nothing in a release run (recording is
not reuse; the release key is not allowed this namespace), in G0 or in a cold run, and nothing without signing
enabled and a signing key.

Standard library only (plus custodes_cert.sign, which calls ssh-keygen, and custodes_cert.treehash, which calls
git)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from . import sign, treehash
from .schema import canonical

SCHEMA = "custodes.passledger/1"
KIND = "passledger"                     # the sign.NAMESPACES entry
LEDGER_FORMAT = "custodes.passledger/1"
VERDICTS = ("PASS", "FAIL", "ERROR", "TIMEOUT")
REUSABLE = "PASS"                       # the only verdict ever reused
_HEX = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/+@\-]*")
_STEP = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/\-]*")

Input = tuple[str, str]   # (name, sha256 hex)

REUSE, VERIFY, REFUSED = "reuse", "verify", "refused"


class LedgerError(ValueError):
    """An input that cannot be hashed, a malformed input list, a ledger folder inside the checkout."""


# ------------------------------------------------------------------------------------------ inputs and key

def _name(name: str) -> str:
    if not _NAME.fullmatch(name) or name == "ledger_format":
        raise LedgerError(f"invalid input name {name!r}")
    return name


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 of a file's bytes; a missing or unreadable file is an error, never an absent input (A23)."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError as e:
        raise LedgerError(f"cannot hash {path}: {e}") from e
    return h.hexdigest()


def file_input(name: str, path: Path) -> Input:
    return _name(name), sha256_file(path)


def bytes_input(name: str, data: bytes) -> Input:
    return _name(name), sha256_bytes(data)


def config_input(name: str, obj: object) -> Input:
    """A configuration value as canonical JSON: key order does not matter, every value does."""
    return _name(f"config:{name}"), sha256_bytes(canonical(obj).encode())


def tree_input(name: str, root: Path, exclude: tuple[str, ...] = ()) -> Input:
    """The tree hash of the checkout (or folder of one) at `root`."""
    try:
        return _name(f"tree:{name}"), treehash.tree_hash(root, exclude)
    except treehash.TreeHashError as e:
        raise LedgerError(f"tree hash of {root} failed: {e}") from e


def code_inputs(root: Path, paths: Iterable[Path]) -> list[Input]:
    """Step code by path relative to `root` (POSIX) and content."""
    return [file_input(f"code:{p.resolve().relative_to(root.resolve()).as_posix()}", p) for p in paths]


def key_entries(inputs: Sequence[Input]) -> list[list[str]]:
    """The sorted [name, sha256] list the key is taken over, ledger_format included."""
    if not inputs:
        raise LedgerError("no inputs: a key over nothing would match every run")
    seen: set[str] = set()
    for name, digest in inputs:
        _name(name)
        if name in seen:
            raise LedgerError(f"input {name!r} given twice")
        if not _HEX.fullmatch(str(digest)):
            raise LedgerError(f"input {name!r}: not a sha256 hex digest: {digest!r}")
        seen.add(name)
    return sorted([[n, d] for n, d in inputs] + [["ledger_format", sha256_bytes(LEDGER_FORMAT.encode())]])


def key_of(inputs: Sequence[Input]) -> str:
    """Full sha256 (64 hex digits) over the canonical JSON of `key_entries(inputs)`."""
    return sha256_bytes(canonical(key_entries(inputs)).encode())


# ------------------------------------------------------------------------------------------ the ledger

@dataclass(frozen=True)
class Answer:
    decision: str                        # "reuse", "verify" or "refused"
    reason: str
    key: str = ""
    entry: dict[str, object] | None = None

    @property
    def reusable(self) -> bool:
        return self.decision == REUSE


def cold() -> bool:
    """G0 and a cold release (`--release --cold`, v0.2) are cold: the ledger is neither read nor written
    (CUSTODES_COLD=1). A warm release run does not set it (A30 as amended)."""
    return os.environ.get("CUSTODES_COLD") == "1"


def ledger_dir(root: Path) -> Path:
    """$CUSTODES_PASS_LEDGER, else ~/.cache/custodes/passledger; never inside the checkout at `root`."""
    env = os.environ.get("CUSTODES_PASS_LEDGER")
    d = (Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "passledger").resolve()
    if d.is_relative_to(root.resolve()):
        raise LedgerError(f"the pass ledger {d} lies inside the checkout {root}")
    return d


def _step(step: str) -> str:
    if not _STEP.fullmatch(step):
        raise LedgerError(f"invalid step name {step!r}")
    return step


def _file_stem(step: str) -> str:
    return _step(step).replace(":", "_").replace("/", "_")


def entry_path(root: Path, step: str, key: str) -> Path:
    if not _HEX.fullmatch(key):
        raise LedgerError(f"not a full sha256 key: {key!r}")
    return ledger_dir(root) / f"{_file_stem(step)}-{key}.json"


def _refusal(release: bool, g0: bool, *, recording: bool = False) -> str | None:
    """Why the ledger is not used at all, or None. A release run never records (recording is not reuse: the release
    key is not allowed custodes.passledger/1, so its entries would never verify); a warm release may read, and a
    cold release (--cold) is refused through CUSTODES_COLD=1 like any cold run (A30 as amended)."""
    if release and recording:
        return "pass ledger refused: release run (a release run records nothing)"
    if g0:
        return "pass ledger refused: G0 (cold: nothing is reused, A30)"
    if cold():
        return "pass ledger refused: cold run (CUSTODES_COLD=1: nothing is reused, A30)"
    return None


def _changed(current: Sequence[Input], recorded: object) -> list[str]:
    """Names of the inputs that differ between the current list and an entry's recorded list (for the reason)."""
    if not isinstance(recorded, list):
        return ["(recorded inputs unreadable)"]
    rec: dict[str, str] = {}
    for item in cast(list[object], recorded):
        if isinstance(item, list) and len(cast(list[object], item)) == 2:
            pair = cast(list[object], item)
            rec[str(pair[0])] = str(pair[1])
    cur = dict(current)
    return sorted(n for n in set(cur) | set(rec) if cur.get(n) != rec.get(n))


def _newest_other(root: Path, step: str, key: str) -> dict[str, object] | None:
    """The most recently written entry of `step` under another key (unverified: used only to name what changed)."""
    d = ledger_dir(root)
    if not d.is_dir():
        return None
    files = [p for p in d.glob(f"{_file_stem(step)}-*.json") if p.name != f"{_file_stem(step)}-{key}.json"]
    for p in sorted(files, key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            return cast(dict[str, object], doc)
    return None


def lookup(root: Path, step: str, inputs: Sequence[Input], *, release: bool = False, g0: bool = False) -> Answer:
    """Whether the verdict of `step` on exactly `inputs` may be reused (see the module docstring). `release` does
    not refuse by itself: a warm release reads like any run, a cold release is refused as a cold run."""
    refused = _refusal(release, g0)
    if refused is not None:
        return Answer(REFUSED, refused)
    try:
        key = key_of(inputs)
        p = entry_path(root, step, key)
    except LedgerError as e:
        return Answer(VERIFY, f"verify: {e}")
    if not sign.enabled(root):
        return Answer(VERIFY, "verify: signing not enabled (no keys/allowed_signers): nothing is reused", key)
    if not p.is_file():
        other = _newest_other(root, step, key)
        if other is None:
            return Answer(VERIFY, f"verify: no entry for {step}", key)
        ch = _changed(inputs, other.get("inputs"))
        return Answer(VERIFY, f"verify: stale key: the newest entry for {step} ({other.get('verdict', '?')}, "
                              f"{other.get('date', '?')}) was recorded for other inputs; changed: "
                              f"{', '.join(ch[:6]) or '(none named)'}{' ...' if len(ch) > 6 else ''}", key)
    v = sign.verify(p, root, KIND)
    if not v.ok:
        return Answer(VERIFY, f"verify: bad signature: {v.reason}", key)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return Answer(VERIFY, f"verify: malformed entry {p.name}: {e}", key)
    if not isinstance(doc, dict):
        return Answer(VERIFY, f"verify: malformed entry {p.name}: not an object", key)
    entry = cast(dict[str, object], doc)
    if entry.get("schema") != SCHEMA or entry.get("step") != step:
        return Answer(VERIFY, f"verify: malformed entry {p.name}: schema {entry.get('schema')!r}, step "
                              f"{entry.get('step')!r}", key)
    if entry.get("key") != key:
        return Answer(VERIFY, f"verify: key mismatch: {p.name} records key {str(entry.get('key'))[:16]}..., "
                              f"not the current key {key[:16]}...", key)
    try:
        rec_inputs = [(str(n), str(d)) for n, d in cast(list[list[object]], entry.get("inputs"))]
        rec_key = key_of(rec_inputs)
    except (LedgerError, TypeError, ValueError) as e:
        return Answer(VERIFY, f"verify: malformed entry {p.name}: inputs unreadable ({e})", key)
    if rec_key != key:
        return Answer(VERIFY, f"verify: key mismatch: the inputs recorded in {p.name} hash to "
                              f"{rec_key[:16]}..., not to its key {key[:16]}...", key)
    verdict = entry.get("verdict")
    if verdict != REUSABLE:
        return Answer(VERIFY, f"verify: {verdict} entry: only a PASS is reused", key, entry)
    if entry.get("record_only") is not False:
        return Answer(VERIFY, "verify: record-only verdict: it never decides, so it is never reused", key, entry)
    return Answer(REUSE, f"reuse: PASS entry {p.name} signed by {v.principal}, recorded {entry.get('date', '?')} "
                         f"by run {entry.get('run', '?')}", key, entry)


def record(root: Path, step: str, inputs: Sequence[Input], verdict: str, *, record_only: bool = False,
           release: bool = False, g0: bool = False, fields: Mapping[str, object] | None = None,
           ) -> tuple[Path | None, str]:
    """Sign and store the verdict of `step` on `inputs`. Returns (path, "") or (None, why nothing was written)."""
    refused = _refusal(release, g0, recording=True)
    if refused is not None:
        return None, refused.replace("pass ledger refused", "not recorded")
    if verdict not in VERDICTS:
        raise LedgerError(f"unknown verdict {verdict!r} (one of {', '.join(VERDICTS)})")
    if not sign.enabled(root):
        return None, "not recorded: signing not enabled (no keys/allowed_signers)"
    try:
        k = sign.signing_key(root)
    except sign.SignError as e:
        return None, f"not recorded: {e}"
    key = key_of(inputs)
    p = entry_path(root, step, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {**(fields or {}), "schema": SCHEMA, "step": _step(step), "key": key,
           "inputs": sorted([n, d] for n, d in inputs),
           "verdict": verdict, "record_only": bool(record_only),
           "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if fields and "date" in fields:
        doc["date"] = fields["date"]
    tmp = p.with_suffix(".tmp")
    tmp.write_text(canonical(doc), encoding="utf-8")
    sign.sig_path(p).unlink(missing_ok=True)    # an entry is never left beside the signature of another
    tmp.replace(p)
    try:
        sign.sign(p, k, KIND)
    except sign.SignError as e:
        return None, f"not recorded: {e}"
    return p, ""


def main(argv: list[str] | None = None) -> int:
    """python -m custodes_cert.passledger list [--root DIR] [--step STEP]: the entries, newest first."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.passledger", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="the entries of the ledger, newest first, with their signature status")
    ls.add_argument("--root", default=".", help="the checkout holding keys/allowed_signers")
    ls.add_argument("--step", default="")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    d = ledger_dir(root)
    files = sorted(d.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True) if d.is_dir() else []
    for p in files:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"unreadable  {p.name}")
            continue
        if not isinstance(doc, dict):
            continue
        e = cast(dict[str, object], doc)
        if a.step and e.get("step") != a.step:
            continue
        v = sign.verify(p, root, KIND)
        print(f"{str(e.get('verdict')):7} {str(e.get('step')):28} {str(e.get('date')):20} key {str(e.get('key'))[:16]} "
              f"{'signed by ' + str(v.principal) if v.ok else v.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
