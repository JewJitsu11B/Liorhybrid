"""The declaration ledger: a hash-locked table of certified keys (custodes.declledger/1; owner, 18 December 2026:
"So compile once. keep a hashlocked ledger of the hashtable of cert keys or whatever, and check those instead of
recompiling.").

A declaration is checked once. G3 keys every node of a unit's closure (declcert.compute_keys with the policy
fingerprint below), and a node whose key is alive in this ledger is not checked again: a certified theorem is turned
into an axiom of the same type before the kernels run (gates/g3_replay.py), so its proof is never re-checked.

Files, in the store `$CUSTODES_ALEXANDRIA/ledger` (default ~/.cache/custodes/alexandria/ledger; refused inside the
checkout), next to the declaration bundles:

    ledger.jsonl     append-only; one canonical JSON object per line, each with `prev`, the sha256 of the line
                     before it (64 zeros for the first). The sha256 of a line is over its exact bytes.
    head.json        the signed head: {schema custodes.declledger-head/1, counter, count, last, prev_head, date}.
                     `count` lines are covered; `last` is the sha256 of line `count`; `counter` grows by one per
                     append batch; `prev_head` is the head id (sha256 of the canonical head) of the head before it.
    head.json.sig    ssh-keygen signature over head.json, namespace custodes.declcert/1 (sign.NAMESPACES).
    units/           per-unit records (the closure's node keys and the cached export's hashes), bound by sha256.
    exports/         cached exports and OleanDigest outputs of passing units, bound by sha256.

Entries (field `op`):

    batch    {file, cert}: a certificate file (a declcert bundle, relative to the Alexandria store) and its sha256
    cert     {key, b}: node key `key` certified by the batch entry on line `b`
    revoke   {key, reason}: `key` is dead from here on (a later cert line for the same key revives it: a re-check)
    unit     {key, file, cert}: a unit whose inputs hash to `key` passed in full; its record file and its sha256
    pathb    {key, module}: path B (leanchecker on the .olean) accepted `module` under inputs hashing to `key`

A run opens the ledger once: the head signature is verified against keys/allowed_signers, every line's `prev` is
checked against the sha256 of the line before it, and the sha256 of line `count` must equal the head's `last`. After
that every lookup is a dictionary membership test: no signature check and no kernel. A certificate file is hashed
the first time a lookup uses one of its entries, once per run.

Freshness. A signed head shows a ledger was valid once, not that it is the latest. Every append writes a checkpoint
(counter, count, last, head id) to a pin file outside the ledger's folder and outside every checkout
($CUSTODES_DECLLEDGER_PIN, else ~/.config/custodes/declledger/<store id>.pin, owner-writable only), and the runner
copies it into every signed run receipt (`declledger_head`). Opening refuses a ledger whose counter is below a
checkpoint ("ledger rolled back"), whose head differs from a checkpoint at the same counter, or whose line at the
checkpoint's count no longer hashes to the checkpoint's `last` ("ledger forked"). A ledger ahead of every
checkpoint whose history contains it is a normal append and is accepted. A non-empty ledger with no checkpoint at
all is refused ("ledger checkpoint missing").

Remaining trust: whoever can replace the ledger, the pin file and the latest receipt together (with a key the
checkout trusts) can roll the ledger back undetected on this machine. Closing that needs an anchor outside the
machine's control, for example the head committed to git and pushed, or a published head; neither is built here.

Named reasons (each refusal starts with one): see the R_* constants.

Which keys, units and path B records count today is decided by `custodes-decide` (lean/CustodesDecide.lean, asked through
custodes_cert/decide.py). This file reads the facts for it, out of the tables of an opened ledger and off the disk, and
turns its answers into reasons to read (`plan`, `node_problems`, `look_at_unit`, `pathb_counts`).

Standard library only (plus custodes_cert.sign, which calls ssh-keygen)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from . import decide, declcert, sign
from .schema import canonical

SCHEMA = "custodes.declledger/1"
HEAD_SCHEMA = "custodes.declledger-head/1"
UNIT_SCHEMA = "custodes.declledger-unit/1"
KIND = "declcert"                     # signing namespace (sign.NAMESPACES): see docs/plans/ONDEMAND_INVENTORY.md
GENESIS = "0" * 64
LEDGER = "ledger.jsonl"
HEAD = "head.json"
OPS = ("batch", "cert", "revoke", "unit", "pathb")
PIN_ENV = "CUSTODES_DECLLEDGER_PIN"
OFF_ENV = "CUSTODES_DECLLEDGER"       # "off": G3 runs without the ledger (every declaration checked in full)

R_SIG = "ledger head signature invalid"
R_HEAD = "ledger head malformed"
R_ALTERED = "ledger entry altered"
R_TRUNCATED = "ledger truncated"
R_CERT = "ledger certificate hash mismatch"
R_ROLLBACK = "ledger rolled back"
R_FORK = "ledger forked"
R_NO_CHECKPOINT = "ledger checkpoint missing"
R_PIN = "ledger checkpoint unusable"
R_ORDER = "dependency certified out of order"
R_INSIDE = "ledger inside the checkout"
REASONS = (R_SIG, R_HEAD, R_ALTERED, R_TRUNCATED, R_CERT, R_ROLLBACK, R_FORK, R_NO_CHECKPOINT, R_PIN, R_ORDER,
           R_INSIDE)

_HEX = re.compile(r"[0-9a-f]{64}")
# a cert line as canonical JSON writes it (keys sorted): the fast path of `open`; anything else is parsed as JSON
_CERT_LINE = re.compile(r'\{"b":(\d+),"key":"([0-9a-f]{64})","op":"cert","prev":"([0-9a-f]{64})"\}')
_PREV = re.compile(r'"prev":"([0-9a-f]{64})"')

Json = dict[str, object]


class LedgerError(RuntimeError):
    """The ledger cannot be used; the message starts with one of REASONS."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def enabled() -> bool:
    return os.environ.get(OFF_ENV, "").strip().lower() != "off"


def alexandria_dir() -> Path:
    return Path(os.environ.get("CUSTODES_ALEXANDRIA") or str(Path.home() / ".cache" / "custodes" / "alexandria")
                ).expanduser().resolve()


def store_dir(checkout: Path, base: Path | None = None) -> Path:
    """The ledger folder: `base`, else $CUSTODES_ALEXANDRIA/ledger. A folder inside the checkout is refused."""
    d = (base if base is not None else alexandria_dir() / "ledger").expanduser().resolve()
    c = checkout.resolve()
    if d == c or c in d.parents:
        raise LedgerError(f"{R_INSIDE}: {d} is inside the checkout {c}; the ledger lives outside it")
    return d


def store_id(store: Path) -> str:
    return sha256_bytes(str(store.resolve()).encode())[:16]


def pin_path(store: Path) -> Path:
    env = os.environ.get(PIN_ENV)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "custodes" / "declledger" / f"{store_id(store)}.pin"


def policy_fingerprint(permitted_axioms: Iterable[str], nanoda: Mapping[str, object], toolchain: str,
                       pins: Mapping[str, str]) -> str:
    """sha256 of the checking policy: the permitted-axiom set, nanoda's settings (literal extensions,
    unpermitted_axiom_hard_error), the toolchain, the checker binary hashes and the scheme of the declaration hashes
    (declcert.FACTS). Part of every ledger key, so a change to any of them invalidates every certificate."""
    pol: Json = {"permitted_axioms": sorted(set(permitted_axioms)),
                 "nanoda": {k: nanoda[k] for k in sorted(nanoda)}, "toolchain": toolchain,
                 "pins": {k: pins[k] for k in sorted(pins)}, "facts": declcert.FACTS}
    return sha256_bytes(("custodes.declledger-policy/1" + canonical(pol)).encode())


# ------------------------------------------------------------------------------------------------- head

@dataclass(frozen=True)
class Head:
    counter: int
    count: int
    last: str
    prev_head: str
    date: str

    def doc(self) -> Json:
        return {"schema": HEAD_SCHEMA, "counter": self.counter, "count": self.count, "last": self.last,
                "prev_head": self.prev_head, "date": self.date}

    def head_id(self) -> str:
        return sha256_bytes(canonical(self.doc()).encode())


EMPTY = Head(0, 0, GENESIS, GENESIS, "")


def parse_head(raw: bytes) -> Head:
    try:
        obj: object = json.loads(raw)
    except ValueError as e:
        raise LedgerError(f"{R_HEAD}: not JSON ({e})") from e
    if not isinstance(obj, dict) or cast(Json, obj).get("schema") != HEAD_SCHEMA:
        raise LedgerError(f"{R_HEAD}: schema is not {HEAD_SCHEMA}")
    d = cast(Json, obj)
    c, n, last, prev, date = d.get("counter"), d.get("count"), d.get("last"), d.get("prev_head"), d.get("date")
    if not (isinstance(c, int) and isinstance(n, int) and c >= 1 and n >= 0 and isinstance(last, str)
            and _HEX.fullmatch(last) and isinstance(prev, str) and _HEX.fullmatch(prev) and isinstance(date, str)):
        raise LedgerError(f"{R_HEAD}: counter, count, last, prev_head or date missing or malformed")
    h = Head(c, n, last, prev, date)
    if canonical(h.doc()).encode() != raw:
        raise LedgerError(f"{R_HEAD}: not in canonical form")
    return h


# ------------------------------------------------------------------------------------------- checkpoints

@dataclass(frozen=True)
class Checkpoint:
    counter: int
    count: int
    last: str
    head_id: str
    source: str

    def doc(self, store: Path) -> Json:
        return {"store": store_id(store), "counter": self.counter, "count": self.count, "last": self.last,
                "head_id": self.head_id}


def _checkpoint(d: object, store: Path, source: str) -> Checkpoint:
    if not isinstance(d, dict):
        raise LedgerError(f"{R_PIN}: {source} is not a JSON object")
    o = cast(Json, d)
    c, n, last, hid = o.get("counter"), o.get("count"), o.get("last"), o.get("head_id")
    if o.get("store") != store_id(store):
        raise LedgerError(f"{R_PIN}: {source} is a checkpoint of another ledger store")
    if not (isinstance(c, int) and isinstance(n, int) and isinstance(last, str) and _HEX.fullmatch(last)
            and isinstance(hid, str) and _HEX.fullmatch(hid)):
        raise LedgerError(f"{R_PIN}: {source} is malformed")
    return Checkpoint(c, n, last, hid, source)


def read_pin(store: Path, checkout: Path) -> Checkpoint | None:
    """The pin file's checkpoint (None if there is no pin file). Refused if it lies inside the checkout or the
    ledger folder, or if it or its folder is writable by others (release_pin.py's rules)."""
    p = pin_path(store)
    if not p.is_file():
        return None
    real = p.resolve()
    if real.is_relative_to(checkout.resolve()) or real.is_relative_to(store.resolve()):
        raise LedgerError(f"{R_PIN}: {p} lies inside the checkout or the ledger folder; it must be independent")
    for q in (real, real.parent):
        if q.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise LedgerError(f"{R_PIN}: {q} is writable by others; only its owner may write it")
    try:
        d: object = json.loads(real.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LedgerError(f"{R_PIN}: {p}: {e}") from e
    return _checkpoint(d, store, f"pin {p}")


def write_pin(store: Path, cp: Checkpoint) -> Path:
    p = pin_path(store)
    p.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(p.parent, 0o700)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(canonical(cp.doc(store)) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(p)
    return p


def receipt_checkpoint(store: Path, checkout: Path) -> Checkpoint | None:
    """The checkpoint in the checkout's latest signed run receipt (.custodiet/receipt.json), if it has one for this
    store and its signature verifies; a receipt that does not verify is not a checkpoint."""
    rp = checkout / ".custodiet" / "receipt.json"
    if not rp.is_file() or not sign.verify(rp, checkout, "receipt").ok:
        return None
    try:
        rec: object = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    d: object = cast(Json, rec).get("declledger_head") if isinstance(rec, dict) else None
    if not isinstance(d, dict) or cast(Json, d).get("store") != store_id(store):
        return None
    return _checkpoint(cast(object, d), store, "the latest signed run receipt")


def receipt_field(store: Path) -> Json | None:
    """What a run receipt records (`declledger_head`): the pin file's checkpoint, as written by the last append."""
    p = pin_path(store)
    try:
        d: object = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(Json, d) if isinstance(d, dict) else None


# ---------------------------------------------------------------------------------------------- ledger

@dataclass
class Ledger:
    """An opened, verified ledger: its head and the tables built from its lines (seq = line number, from 1)."""
    store: Path
    head: Head = EMPTY
    certs: dict[str, tuple[int, int]] = field(default_factory=dict[str, tuple[int, int]])   # key -> (seq, batch seq)
    revoked: dict[str, tuple[int, str]] = field(default_factory=dict[str, tuple[int, str]])  # key -> (seq, reason)
    batches: dict[int, tuple[str, str]] = field(default_factory=dict[int, tuple[str, str]])  # seq -> (file, sha)
    units: dict[str, tuple[int, str, str]] = field(default_factory=dict[str, tuple[int, str, str]])
    pathb: dict[str, tuple[int, str]] = field(default_factory=dict[str, tuple[int, str]])
    notes: list[str] = field(default_factory=list[str])
    seconds: float = 0.0
    _file_now: dict[int, str] = field(default_factory=dict[int, str])     # batch seq -> hash of its file today

    # -------------------------------------------------------------- lookups (plain table membership)

    # Precedence (STRUCTURES_PLAN S1, owner, 18 December 2026): a revocation of a key dominates every certification
    # of the same key, in whatever order the two lines arrive. A revoked key is dead for good; only a NEW key (changed
    # content, policy or binaries) can be certified again. So the live set depends only on the SETS of cert and
    # revoke lines, not on their order.

    def alive(self, key: str) -> bool:
        return key in self.certs and key not in self.revoked

    def cert_seq(self, key: str) -> int:
        c = self.certs.get(key)
        return c[0] if c is not None else 0

    def revoked_reason(self, key: str) -> str | None:
        r = self.revoked.get(key)
        return r[1] if r is not None else None

    def file_now(self, seq: int) -> str:
        """The sha256 of the certificate file of batch `seq` as it is on disk (hashed once per run), or why there is
        none."""
        if seq not in self._file_now:
            try:
                self._file_now[seq] = sha256_file(self.store.parent / self.batches[seq][0])
            except OSError as e:
                self._file_now[seq] = f"unreadable ({e})"
        return self._file_now[seq]


def _lines(p: Path) -> list[bytes]:
    if not p.is_file():
        return []
    raw = p.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]     # a torn last line (crash mid-write) is beyond any signed head
    return raw.split(b"\n")[:-1] if raw else []


def open_ledger(store: Path, keys_root: Path, checkpoints: Sequence[Checkpoint]) -> Ledger:
    """Verify and load the ledger at `store`. Raises LedgerError with a named reason. One signature check (the
    head), one pass over the lines (chain), then the checkpoints."""
    t0 = time.monotonic()
    lp, hp = store / LEDGER, store / HEAD
    lg = Ledger(store)
    lines = _lines(lp)
    if not hp.is_file():
        if lines:
            raise LedgerError(f"{R_SIG}: {LEDGER} has {len(lines)} lines and no signed head")
        for cp in checkpoints:
            if cp.counter > 0:
                raise LedgerError(f"{R_ROLLBACK}: no ledger at {store}, but {cp.source} records counter {cp.counter}")
        lg.seconds = time.monotonic() - t0
        return lg
    v = sign.verify(hp, keys_root, KIND)
    if not v.ok:
        raise LedgerError(f"{R_SIG}: {v.reason}")
    head = parse_head(hp.read_bytes())
    if len(lines) < head.count:
        raise LedgerError(f"{R_TRUNCATED}: the signed head covers {head.count} lines, {LEDGER} has {len(lines)}")
    if len(lines) > head.count:
        lg.notes.append(f"{len(lines) - head.count} line(s) past the signed head ignored (an append that was not "
                        "signed); the next append replaces them")
    prev = GENESIS
    shas: list[str] = []
    for i in range(head.count):
        ln = lines[i]
        m = _CERT_LINE.fullmatch(ln.decode("utf-8", errors="replace"))
        if m is not None:
            if m.group(3) != prev:
                raise LedgerError(f"{R_ALTERED}: line {i + 1}: prev does not match the line before it")
            prev = sha256_bytes(ln)
            shas.append(prev)
            lg.certs[m.group(2)] = (i + 1, int(m.group(1)))
            continue
        try:
            parsed: object = json.loads(ln)
        except ValueError as e:
            raise LedgerError(f"{R_ALTERED}: line {i + 1} is not JSON ({e})") from e
        o = cast(Json, parsed) if isinstance(parsed, dict) else {}
        if not o or o.get("prev") != prev or canonical(o).encode() != ln:
            raise LedgerError(f"{R_ALTERED}: line {i + 1}: prev does not match the line before it, or the line is "
                              "not canonical")
        prev = sha256_bytes(ln)
        shas.append(prev)
        _load_entry(lg, i + 1, o)
    if prev != head.last:
        raise LedgerError(f"{R_ALTERED}: line {head.count} does not hash to the signed head's last "
                          f"({prev[:12]} versus {head.last[:12]})")
    hid = head.head_id()
    for cp in checkpoints:
        if head.counter < cp.counter:
            raise LedgerError(f"{R_ROLLBACK}: the ledger's counter is {head.counter}, {cp.source} records "
                              f"{cp.counter} (head {cp.head_id[:12]})")
        if head.counter == cp.counter and hid != cp.head_id:
            raise LedgerError(f"{R_FORK}: counter {cp.counter} has head {hid[:12]} here, {cp.head_id[:12]} in "
                              f"{cp.source}")
        if head.counter > cp.counter and (cp.count > head.count
                                          or (cp.count > 0 and shas[cp.count - 1] != cp.last)):
            raise LedgerError(f"{R_FORK}: line {cp.count} no longer hashes to {cp.last[:12]} recorded by "
                              f"{cp.source}: this ledger does not extend the checkpointed one")
    if head.counter > 0 and not checkpoints:
        raise LedgerError(f"{R_NO_CHECKPOINT}: the ledger has {head.counter} signed append(s) and no pin file or "
                          f"signed receipt records any of them ({pin_path(store)})")
    lg.head = head
    lg.seconds = time.monotonic() - t0
    return lg


def _load_entry(lg: Ledger, seq: int, o: Json) -> None:
    op = o.get("op")
    key = o.get("key")
    if op not in OPS:
        raise LedgerError(f"{R_ALTERED}: line {seq}: unknown op {op!r}")
    if op == "batch":
        f, c = o.get("file"), o.get("cert")
        if not isinstance(f, str) or not isinstance(c, str) or not _HEX.fullmatch(c):
            raise LedgerError(f"{R_ALTERED}: line {seq}: batch without file or cert sha256")
        lg.batches[seq] = (f, c)
        return
    if not isinstance(key, str) or not _HEX.fullmatch(key):
        raise LedgerError(f"{R_ALTERED}: line {seq}: {op} without a 64-hex key")
    if op == "cert":
        b = o.get("b")
        if not isinstance(b, int):
            raise LedgerError(f"{R_ALTERED}: line {seq}: cert without a batch line")
        lg.certs[key] = (seq, b)
    elif op == "revoke":
        lg.revoked[key] = (seq, str(o.get("reason", "")))
    elif op == "unit":
        f, c = o.get("file"), o.get("cert")
        if not isinstance(f, str) or not isinstance(c, str):
            raise LedgerError(f"{R_ALTERED}: line {seq}: unit without file or cert")
        lg.units[key] = (seq, f, c)
    else:
        lg.pathb[key] = (seq, str(o.get("module", "")))


def checkpoints(store: Path, checkout: Path) -> list[Checkpoint]:
    out: list[Checkpoint] = []
    p = read_pin(store, checkout)
    if p is not None:
        out.append(p)
    r = receipt_checkpoint(store, checkout)
    if r is not None:
        out.append(r)
    return out


def open_for(checkout: Path, keys_root: Path | None = None, store: Path | None = None) -> Ledger:
    """Open the ledger of `checkout` with its checkpoints (pin file and latest signed receipt)."""
    st = store_dir(checkout, store)
    return open_ledger(st, keys_root or checkout, checkpoints(st, checkout))


# ---------------------------------------------------------------------------------------------- append

@contextmanager
def _locked(store: Path) -> Generator[None]:
    store.mkdir(parents=True, exist_ok=True)
    with open(store / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def append(store: Path, checkout: Path, keys_root: Path, entries: Sequence[Json], key: Path) -> Head | None:
    """Append `entries` (op and fields; `prev` is added here) as one batch, then sign one new head and write the
    checkpoint. A cert entry with "b": "last" names the most recent batch entry of this append. Cert entries
    whose key is already alive are dropped. Returns the new head, or None if nothing was left to append. The
    ledger is re-opened and verified under the lock first, so concurrent writers serialize."""
    with _locked(store):
        lg = open_ledger(store, keys_root, checkpoints(store, checkout))
        lp = store / LEDGER
        keep = _lines(lp)[:lg.head.count]
        prev = lg.head.last
        new: list[bytes] = []
        last_batch = 0
        seq = lg.head.count
        pending_batch: list[Json] = []
        for e in entries:
            e = dict(e)
            if e.get("op") == "batch":
                pending_batch = [e]            # written only if a cert entry of it survives
                continue
            if e.get("op") == "cert":
                if lg.alive(str(e.get("key"))):
                    continue
                if pending_batch:
                    b = pending_batch.pop()
                    b["prev"] = prev
                    ln = canonical(b).encode()
                    new.append(ln)
                    seq += 1
                    last_batch = seq
                    prev = sha256_bytes(ln)
                if e.get("b") == "last":
                    e["b"] = last_batch
                lg.certs[str(e["key"])] = (seq + 1, int(cast(int, e["b"])))
            e["prev"] = prev
            ln = canonical(e).encode()
            new.append(ln)
            seq += 1
            prev = sha256_bytes(ln)
        if not new:
            return None
        lines = keep + new
        head = Head(lg.head.counter + 1, len(lines), prev, lg.head.head_id() if lg.head.counter else GENESIS,
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        tmp = store / f".{LEDGER}.tmp{os.getpid()}"
        tmp.write_bytes(b"".join(x + b"\n" for x in lines))
        hp = store / HEAD
        htmp = store / f".{HEAD}.tmp{os.getpid()}"
        htmp.write_bytes(canonical(head.doc()).encode())
        sign.sign(htmp, key, KIND)          # raises SignError: nothing replaced, nothing appended
        tmp.replace(lp)
        sign.sig_path(htmp).replace(sign.sig_path(hp))
        htmp.replace(hp)
        write_pin(store, Checkpoint(head.counter, head.count, head.last, head.head_id(), "append"))
        return head


# ------------------------------------------------------------------- what counts today, asked of custodes-decide

def key_lines(lg: Ledger, node_deps: Mapping[str, Iterable[str]]) -> list[str]:
    """The facts about node keys: an F line for each certificate file behind one of them, then an N line for each key, in
    the order given (dependencies first; declcert.compute_keys's order)."""
    batches = sorted({lg.certs[k][1] for k in node_deps if k in lg.certs} & lg.batches.keys())
    file_at = {b: i for i, b in enumerate(batches)}
    at = {k: i for i, k in enumerate(node_deps)}
    out = [f"F {decide.sha(lg.batches[b][1])} {decide.sha(lg.file_now(b))}" for b in batches]
    for k, deps in node_deps.items():
        seq, batch = lg.certs.get(k, (None, None))
        file = file_at.get(batch) if batch is not None else None
        places = [at.get(d, len(at)) for d in _others(k, deps)]     # past the end: a key that is not in the list
        out.append(f"N {decide.opt(seq)} {decide.flag(k in lg.revoked)} {decide.opt(file)} {decide.counted(places)}")
    return out


def _others(key: str, deps: Iterable[str]) -> list[str]:
    return sorted(d for d in deps if d != key)


def module_line(lg: Ledger, key: str, module: str) -> str:
    """The facts about the path B record of `module` under `key`."""
    p = lg.pathb.get(key)
    return f"M {decide.opt(p and p[0])} {decide.flag(key in lg.revoked)} {module}"


@dataclass
class Plan:
    """Which node keys of one closure are used again, and which must be checked in full, with the reason per miss."""
    hits: set[str] = field(default_factory=set[str])
    misses: dict[str, str] = field(default_factory=dict[str, str])
    findings: list[str] = field(default_factory=list[str])
    withheld: int = 0                                   # keys a cold release does not use, for no other reason
    facts: list[str] = field(default_factory=list[str])     # the lines the answer is about (key_lines)


def plan(lg: Ledger, node_deps: Mapping[str, Iterable[str]], release: bool = False, cold: bool = False) -> Plan:
    """Asks which keys of a closure are used again. `node_deps`: every node key and the keys of its direct dependencies,
    in dependency order. The rules are `Reuse.plan` and `ReleaseReuse.withholdCold` in lean/Custodes/Policy."""
    facts = key_lines(lg, node_deps)
    return _told(lg, node_deps, decide.ask("plan", facts, release, cold).words["N"], facts)


def node_problems(lg: Ledger, keys: Iterable[str]) -> tuple[dict[str, str], bool]:
    """Asks whether the checks behind node keys count today by what the ledger holds of each key itself (certified, not
    revoked, certificate file intact), for those who use keys without a plan: the reason for each that does not, and
    whether all of them stand (never so for no key at all)."""
    alone = {k: list[str]() for k in keys}
    facts = key_lines(lg, alone)
    a = decide.ask("keys", facts)
    return _told(lg, alone, a.words["N"], facts).misses, a.yes("keys")


def _told(lg: Ledger, node_deps: Mapping[str, Iterable[str]], words: list[str], facts: list[str]) -> Plan:
    """The answers for the keys, with reasons to read."""
    p = Plan(facts=facts)
    keys = list(node_deps)
    if len(words) != len(keys):
        raise decide.DecideError(f"did not give as many answers as there are keys ({len(words)} for {len(keys)})")
    for k, w in zip(keys, words, strict=True):
        word, _, at = w.partition(" ")
        if word == "hit":
            if at != str(lg.cert_seq(k)):
                raise decide.DecideError(f"answers for other keys: line {at} does not certify {k[:12]}")
            p.hits.add(k)
        elif word == "withheld":
            p.withheld += 1
        else:
            p.misses[k] = _reason(lg, p, keys, k, _others(k, node_deps[k]), word, at)
            if word == "file" and p.misses[k] not in p.findings:
                p.findings.append(p.misses[k])
    return p


def _reason(lg: Ledger, p: Plan, keys: list[str], k: str, deps: list[str], word: str, at: str) -> str:
    """One answer other than "used again", in words. `at`: the place of the dependency it names."""
    if word == "not-certified":
        return "not certified"
    if word == "revoked":
        return f"revoked ({lg.revoked_reason(k)})"
    if word == "file":
        b = lg.certs[k][1]
        if b not in lg.batches:
            return f"{R_ALTERED}: cert line for {k[:12]} names line {b}, which is not a batch"
        rel, want = lg.batches[b]
        return f"{R_CERT}: {rel} hashes to {lg.file_now(b)[:12]}, the ledger recorded {want[:12]}"
    i = int(at)
    listed = set(keys) if i >= len(keys) else set[str]()
    d = keys[i] if i < len(keys) else next((x for x in deps if x not in listed), "?")
    if word == "not-listed":
        return f"{R_ORDER}: dependency {d[:12]} is not listed before it"
    if word == "late":
        return f"{R_ORDER}: dependency {d[:12]} is certified on line {lg.cert_seq(d)}, after line {lg.cert_seq(k)}"
    m = p.misses[d]
    return f"{R_ORDER}: dependency {d[:12]} was never certified" if m == "not certified" else \
        f"dependency {d[:12]} is not reusable ({m})"


@dataclass
class UnitLook:
    """What the ledger holds of one unit: its record if that counts, whether the unit is used again as a whole, whether its
    cached export may be used, the word for each module, and what stands against it."""
    record: Json | None
    whole: bool
    cached: bool
    modules: list[str]
    why: str = ""                       # why there is no record that counts
    broken: bool = False                # `why` is a finding
    dead: dict[str, str] = field(default_factory=dict[str, str])      # node keys of the record that do not count

    @property
    def nodes(self) -> list[str]:
        return [str(k) for k in cast(list[object], (self.record or {}).get("node_keys", []))]


CACHED = ("x.ndjson", "x.roots", "x.roots.skipped", "x.digest")      # the files of a cached export


def look_at_unit(lg: Ledger, store: Path, key: str, modules: Sequence[str] = (), release: bool = False,
                 cold: bool = False) -> UnitLook | None:
    """Reads the unit record under `key` and asks what it is good for. None if the ledger has no such record. `modules`:
    their facts (`module_line`)."""
    u = lg.units.get(key)
    if u is None:
        return None
    seq, rel, want = u
    rec: Json = {}
    now, why = "", ""
    try:
        raw = (store / rel).read_bytes()
        now = sha256_bytes(raw)
        parsed: object = json.loads(raw)
        rec = cast(Json, parsed) if isinstance(parsed, dict) else {}
    except OSError as e:
        why = f"unit record {rel} unreadable ({e})"
    except ValueError:
        pass                                            # malformed, below
    files, nodes = rec.get("files"), rec.get("node_keys")
    good = rec.get("key") == key and isinstance(nodes, list) and isinstance(rec.get("decls"), int) and isinstance(files, dict)
    keys = {str(k): list[str]() for k in cast(list[object], nodes)} if good else {}
    held = cast(Json, files) if good else {}
    facts = key_lines(lg, keys)
    cdir = store / "exports" / key
    cached = [f"X {decide.sha(held.get(nm))} {decide.sha(sha256_file(cdir / nm)) if (cdir / nm).is_file() else '-'}"
              for nm in CACHED]
    a = decide.ask("unit", [*facts, f"U {seq} {decide.flag(key in lg.revoked)} {decide.sha(want)} {decide.sha(now)}",
                            *cached, *modules], release, cold)
    mods = a.words["M"]
    if a.yes("record") and good:
        return UnitLook(rec, a.yes("unit"), a.yes("cached"), mods,
                        dead=_told(lg, keys, a.words["N"], facts).misses)
    reason = lg.revoked_reason(key)
    if a.yes("record"):
        return UnitLook(None, False, False, mods, f"unit record {rel} is malformed", True)
    if a.said["record"] == "altered" or (reason is None and not why):        # an empty reason revokes too
        return UnitLook(None, False, False, mods, f"{R_CERT}: unit record {rel} hashes to {now[:12]}, the ledger recorded "
                                                  f"{want[:12]}", True)
    return UnitLook(None, False, False, mods, f"revoked ({reason})" if reason is not None else why)


def pathb_counts(lg: Ledger, key: str, module: str) -> bool:
    """Asks whether the path B record under `key` counts."""
    return decide.ask("pathb", [module_line(lg, key, module)]).words["M"] == ["reused"]


# ------------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    """python -m custodes_cert.declledger [--root DIR] status | verify | revoke --key K --reason TEXT"""
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.declledger", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help="the custodes checkout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("verify")
    rv = sub.add_parser("revoke")
    rv.add_argument("--key", required=True)
    rv.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    try:
        if a.cmd == "revoke":
            if not _HEX.fullmatch(a.key):
                print("revoke: --key must be a 64-hex key")
                return 2
            st = store_dir(root)
            h = append(st, root, root, [{"op": "revoke", "key": a.key, "reason": a.reason}], sign.signing_key(root))
            print(f"revoked {a.key[:16]}; head counter {h.counter if h else '?'}")
            return 0
        lg = open_for(root)
    except (LedgerError, sign.SignError) as e:
        print(str(e))
        return 1
    n_rev = sum(1 for k in lg.revoked if lg.revoked_reason(k) is not None)
    print(json.dumps({"store": str(lg.store), "counter": lg.head.counter, "lines": lg.head.count,
                      "certified_keys": len(lg.certs), "revoked": n_rev, "units": len(lg.units),
                      "pathb": len(lg.pathb), "verify_seconds": round(lg.seconds, 3), "notes": lg.notes}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
