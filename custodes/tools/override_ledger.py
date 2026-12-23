#!/usr/bin/env python3
"""The owner's override ledger (ruling R035): what was overridden, when, why, by whom, and how it is put right.

    override_ledger.py init --old-log FILE --by NAME
    override_ledger.py run --what TEXT --why TEXT --by NAME (--remedy TEXT --due DATE | --no-remedy REASON) -- COMMAND...
    override_ledger.py amend --target HASH --by NAME (--done TEXT | --correction TEXT | --due DATE --why TEXT)
    override_ledger.py amend --cut-line SHA256 --by NAME --why TEXT
    override_ledger.py verify [--checkpoint FILE | --head HASH --seq N]
    override_ledger.py open [--checkpoint FILE]
    override_ledger.py head
    (every command takes --ledger FILE; run and amend take --clock-back REASON)

The ledger is /var/lib/custodes-overrides/ledger.jsonl, owned by root and readable by all. Only root writes it, and
root writes no other: --ledger, for tests, is refused to root. This program never calls sudo and asks for no password.

One canonical JSON object per line (custodes_cert.schema.canonical), only ever appended. Every entry: schema, seq
(from 1), kind, time (UTC, from the clock), host, user, sudo_user (SUDO_USER, the one variable that enters an entry),
by, prev (the sha256 of the entry before it, 64 zeros for the first) and sha256 (of the entry without that key:
custodes_cert.overrides.line_digest, the helper of the G8 override log, which is another log). By kind:

    init     old_log (path, sha256, lines, bytes) of the log kept before this one, and note
    intent   what, why, remedy ({"plan", "due"} or {"none": reason}), command (a list of words), cwd, verdict
    outcome  intent (its sha256), exit_code or signal or error, started, ended, duration_ms (monotonic clock), verdict
    amend    target (an entry's sha256), change (remedy done, correction, new due date), text, due, verdict
    cut      cut (bytes, sha256: of the line before it, which a crash or a full disk cut short), and why

`run` writes the intent and flushes it to the disk, starts the command, and writes the outcome. If the intent cannot
be written, the command does not start. An intent without an outcome is reported as open. The verdict is WAIVED for
every use, whatever the exit code: an override is never a pass, and no gate, release step or receipt reads this
ledger as evidence. `run` ends with the command's exit code (128 + n after signal n, 126 or 127 if it could not be
started), and with 125 if this program refused or could not record. The other commands: 0, 1 when something is wrong
with the ledger, 125 refused. A clock that shows an earlier time than the last entry is refused unless --clock-back
says why; an outcome is written all the same and says so.

A chain that was rewritten from the start is consistent in itself, and so is one whose newest entries are gone. Only
an earlier head that lies elsewhere shows it: `head` prints one line (seq, head, time; no text, no command) for
docs/override_checkpoints.jsonl and the release assets, and `verify` compares. This program commits nothing.

Standard library only, Python 3.10 syntax. The page is docs/OVERRIDE_LEDGER.md."""
from __future__ import annotations

import argparse
import datetime as _dt
import errno
import fcntl
import hashlib
import json
import os
import pwd
import re
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType

if __name__ == "__main__":
    sys.dont_write_bytecode = True      # root runs this: it leaves no files of root's in the checkout
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from custodes_cert.overrides import GENESIS, JsonObj, line_digest  # noqa: E402
from custodes_cert.schema import canonical, is_list, is_obj  # noqa: E402

SCHEMA = "custodes.override-ledger/1"
DEFAULT = Path("/var/lib/custodes-overrides/ledger.jsonl")
CHECKPOINTS = ROOT / "docs" / "override_checkpoints.jsonl"
ROOT_UID = 0
WAIVED = "WAIVED"
LOCK_WAIT_S = 30.0
REFUSED, CANNOT_RUN, NOT_FOUND = 125, 126, 127      # exit codes, as env and timeout use them
DONE, CORRECTION, NEW_DUE = "remedy done", "correction", "new due date"
OLD_LOG_NOTE = "This entry names the old log as it was found. It does not show that the old log was intact before."
OUTCOME_CLOCK = "the clock went back while the command ran"
LIMITS = """What it cannot do. It does not prevent, it shows:
  - root can bypass this program, and can change or delete the ledger
  - an action that never went through it leaves no entry
  - what was written after the last checkpoint can be rewritten together with the whole chain
  - the same person holds the machine and the repository with the checkpoints
An override is never a pass: no gate, release step or receipt reads this ledger as evidence."""

COMMON = frozenset({"schema", "seq", "kind", "time", "host", "user", "sudo_user", "by", "prev", "sha256"})
KINDS: dict[str, frozenset[str]] = {
    "init": frozenset({"old_log", "note"}),
    "intent": frozenset({"what", "why", "remedy", "command", "cwd", "verdict"}),
    "outcome": frozenset({"intent", "exit_code", "signal", "error", "started", "ended", "duration_ms", "verdict"}),
    "amend": frozenset({"target", "change", "text", "due", "verdict"}),
    "cut": frozenset({"cut", "why"}),
}

_HEX64 = re.compile(r"[0-9a-f]{64}")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z")

# The common forms of a password or key. A value that starts like a path, a variable or a placeholder is none of them.
_NAME = r"(?:passw(?:or)?d|passphrase|secret|token|(?:api|access|private|secret)[_-]?key|credentials?)"
_VALUE = r"(?![\"']?(?:[$/<*\"']|~/|\.\.?/))\S"
_SECRET_OPTION = re.compile(rf"--?(?:[A-Za-z0-9]+[_-])*{_NAME}", re.IGNORECASE)
SECRETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY")),
    ("an access token", re.compile(r"(?<![A-Za-z0-9])(?:(?:gh[pousr]_|npm_|hf_)[A-Za-z0-9]{16}|(?:AKIA|ASIA)[A-Z0-9]{12}"
                                   r"|(?:github_pat_|glpat-|xox[a-z]-|sk-|pypi-Ag|AIza)[A-Za-z0-9_-]{16})")),
    ("a signed token", re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("a password in an address", re.compile(r"://[^/\s:@]*:" + _VALUE + r"[^/\s@]*@")),
    ("an authorization header", re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{16}|authorization[\"']?\s*:\s*"
                                           r"(?:basic|bearer|digest|token)\s+\S", re.IGNORECASE)),
    ("a password or key", re.compile(_NAME + r"[\"']?\s*[=:]\s*[\"']?" + _VALUE, re.IGNORECASE)),
)


class Refused(Exception):
    """Nothing was written and, for `run`, nothing was started; the message says why and how to go on."""


# --------------------------------------------------------------------------------------------- small helpers

def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _stamp(t: _dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def _time(v: object) -> _dt.datetime | None:
    if not isinstance(v, str) or not _TIME.fullmatch(v):
        return None
    try:
        return _dt.datetime.strptime(v, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=_dt.timezone.utc)
    except ValueError:
        return None


def _shown(v: object) -> str:
    """A stored UTC time in the zone of this system, named."""
    t = _time(v)
    return "?" if t is None else t.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _day(v: object) -> _dt.date | None:
    if not isinstance(v, str) or not _DAY.fullmatch(v):
        return None
    try:
        return _dt.date.fromisoformat(v)
    except ValueError:
        return None


def _is_text(v: object) -> bool:
    return isinstance(v, str) and any(c.isalnum() for c in v)


def _is_hash(v: object) -> bool:
    return isinstance(v, str) and _HEX64.fullmatch(v) is not None


def _is_count(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _printable(v: object) -> str:
    """A stored text for the terminal: control characters are shown, not sent."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(v))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _say(text: str) -> None:
    """To standard error. A terminal that is gone must not keep an outcome out of the ledger."""
    if sys.stderr is not None:      # None when the caller closed it; print would then write to standard output
        try:
            print(text, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            sys.stderr = None           # its buffer would fail again at the end and change the exit code


def secret_in(words: Sequence[str]) -> str | None:
    """What looks like a password or key in these texts (one text, or the words of a command), or None."""
    for i, w in enumerate(words):
        for name, form in SECRETS:
            if form.search(w):
                return name
        if i + 1 < len(words) and _SECRET_OPTION.fullmatch(w) and re.match(r"(?!-)" + _VALUE, words[i + 1]):
            return "a password or key"
    return None


def _checked(name: str, *words: str) -> None:
    for w in words:
        try:
            w.encode("utf-8")
        except UnicodeEncodeError:
            raise Refused(f"{name} is not valid UTF-8 text") from None
    found = secret_in(words)
    if found is not None:
        raise Refused(f"{name} holds what looks like {found}. Everyone on this machine can read the ledger: leave the "
                      "value out, and give the command a file or a variable that holds it")


def _text(name: str, v: str) -> str:
    """A text as it was given, or a refusal."""
    if not _is_text(v):
        raise Refused(f"{name} is empty")
    _checked(name, v)
    return v


def _due(v: str) -> str:
    if _day(v) is None:
        raise Refused(f"--due {_printable(v)} is not a date (YYYY-MM-DD)")
    return v


# ------------------------------------------------------------------------------------- the chain and its rules

@dataclass
class Use:
    """One override: its intent and what later entries say about it."""
    intent: JsonObj
    outcome: JsonObj | None = None
    due: str | None = None              # the date that holds now; None: no remedy is relevant
    done: JsonObj | None = None
    corrections: list[JsonObj] = field(default_factory=list[JsonObj])


@dataclass
class Chain:
    """The entries read so far. `problems` tests an entry against them; reading and writing use the same rules."""
    entries: list[JsonObj] = field(default_factory=list[JsonObj])
    hashes: dict[str, JsonObj] = field(default_factory=dict[str, JsonObj])
    uses: dict[str, Use] = field(default_factory=dict[str, Use])

    def head(self) -> str:
        return str(self.entries[-1].get("sha256")) if self.entries else GENESIS

    def problems(self, e: JsonObj) -> list[str]:
        out: list[str] = []
        if e.get("sha256") != line_digest(e):
            out.append("does not match its own sha256: it was edited")
        if e.get("prev") != self.head():
            out.append("does not name the entry before it: an entry was removed, inserted or moved")
        if e.get("seq") != len(self.entries) + 1 or not _is_count(e.get("seq")):
            out.append(f"has number {_printable(e.get('seq'))} in place {len(self.entries) + 1}: an entry is missing or was "
                       "inserted")
        if (e.get("kind") == "init") != (not self.entries):
            out.append("is out of place: the first entry, and no other, is of kind init")
        t, last = _time(e.get("time")), _time(self.entries[-1].get("time")) if self.entries else None
        if t is not None and last is not None and (t < last) != ("clock_back" in e):
            out.append(f"has the time {e.get('time')}, earlier than the entry before it ({_stamp(last)}), and does not say why"
                       if t < last else "says that the clock went back, and it did not")
        out += _shape(e)
        return out + (self._links(e) if not out else [])

    def _links(self, e: JsonObj) -> list[str]:
        """What an entry says about earlier ones."""
        if e["kind"] == "outcome":
            use = self.uses.get(e["intent"])
            if use is None:
                return ["is the outcome of an intent that is not in the ledger"]
            return ["is a second outcome of one intent"] if use.outcome is not None else []
        if e["kind"] != "amend":
            return []
        if e["target"] not in self.hashes:
            return ["points at an entry that is not in the ledger (unknown target)"]
        if e["change"] == CORRECTION:
            return []
        use = self.uses.get(e["target"])
        if use is None:
            return [f"is a {e['change']} for an entry that is not an intent"]
        if e["change"] == DONE and use.due is None:
            return ["closes a remedy, and the override has none"]
        return ["closes a remedy that is already done"] if e["change"] == DONE and use.done is not None else []

    def add(self, e: JsonObj) -> None:
        self.entries.append(e)
        digest = str(e.get("sha256"))
        self.hashes[digest] = e
        kind = e.get("kind")
        if kind == "intent":
            remedy: object = e.get("remedy")
            self.uses[digest] = Use(e, due=remedy.get("due") if is_obj(remedy) else None)
        elif kind == "outcome" and str(e.get("intent")) in self.uses:
            self.uses[str(e.get("intent"))].outcome = e
        elif kind == "amend" and str(e.get("target")) in self.uses:
            use = self.uses[str(e.get("target"))]
            if e.get("change") == DONE:
                use.done = e
            elif e.get("change") == NEW_DUE:
                use.due, use.done = e.get("due"), None      # a new date opens a remedy again
            else:
                use.corrections.append(e)


def _shape(e: JsonObj) -> list[str]:
    """Fields and values of one entry. Exact: a field that is missing, or that nobody knows, is a problem."""
    kind = e.get("kind")
    if not isinstance(kind, str) or kind not in KINDS:
        return [f"has the unknown kind {_printable(kind)}"]
    want, have = COMMON | KINDS[kind], frozenset(e) - {"clock_back"}
    if have != want:
        return [f"lacks or adds fields: {', '.join(sorted(want ^ have))}"]
    out: list[str] = []
    if "verdict" in want and e["verdict"] != WAIVED:
        out.append(f"has the verdict {_printable(e['verdict'])}: an override is {WAIVED}, never a pass")
    if _time(e["time"]) is None:
        out.append("has no valid UTC time")
    texts = ["host", "user", "by", *(k for k in ("what", "why", "note", "text", "clock_back") if k in e)]
    out += [f"has no text in {k}" for k in texts if not _is_text(e[k])]
    if e["sudo_user"] is not None and not isinstance(e["sudo_user"], str):
        out.append("has no text in sudo_user")
    if kind == "intent":
        out += _remedy_shape(e["remedy"])
        words: object = e["command"]
        if not is_list(words) or not words or not all(isinstance(w, str) for w in words):
            out.append("names no command")
        if not isinstance(e["cwd"], str) or not e["cwd"].startswith("/"):
            out.append("names no working folder")
    elif kind == "outcome":
        if sum(e[k] is not None for k in ("exit_code", "signal", "error")) != 1 or not (
                _is_count(e["exit_code"]) or _is_count(e["signal"]) or _is_text(e["error"])):
            out.append("does not say how the command ended")
        if _time(e["started"]) is None or _time(e["ended"]) is None or not _is_count(e["duration_ms"]):
            out.append("does not say when the command ran")
        if not _is_hash(e["intent"]):
            out.append("does not name its intent")
    elif kind == "amend":
        if not _is_hash(e["target"]):
            out.append("does not name its target")
        if e["change"] not in (DONE, CORRECTION, NEW_DUE):
            out.append("does not say what it changes")
        if (e["change"] == NEW_DUE) != (_day(e["due"]) is not None) or (e["change"] != NEW_DUE and e["due"] is not None):
            out.append("needs a due date for a new due date, and none otherwise")
    named: object = e.get("old_log") if kind == "init" else e.get("cut")
    if kind in ("init", "cut"):
        keys = {"path", "sha256", "lines", "bytes"} if kind == "init" else {"bytes", "sha256"}
        if not is_obj(named) or set(named) != keys or not _is_hash(named["sha256"]) or not _is_count(named["bytes"]) or (
                kind == "init" and not (_is_count(named["lines"]) and _is_text(named["path"]))):
            out.append("does not name the old log" if kind == "init" else "does not name the cut line")
    return out


def _remedy_shape(r: object) -> list[str]:
    if is_obj(r) and set(r) == {"none"} and _is_text(r["none"]):
        return []
    if is_obj(r) and set(r) == {"plan", "due"} and _is_text(r["plan"]) and _day(r["due"]) is not None:
        return []
    return ["has neither a remedy with a due date nor a reason why none is relevant"]


@dataclass
class Reading:
    chain: Chain
    problems: list[str]
    cut: bytes | None = None            # the last line is cut: its bytes and its end, which are no entry (b"": only the end of
                                        # line is missing after an entry)
    aside: int = 0                      # cut lines that a later entry names

    def trouble(self) -> list[str]:
        if self.cut is None:
            return self.problems
        return [*self.problems, f"the last line is cut: {len(self.cut)} bytes after entry {len(self.chain.entries)} are no entry"
                if self.cut else "the last line is cut: its end of line is missing"]


def _entry(raw: bytes) -> JsonObj | None:
    try:
        obj: object = json.loads(raw.decode("utf-8"))
        if not is_obj(obj) or obj.get("schema") != SCHEMA:
            return None
        canonical(obj).encode("utf-8")
    except (ValueError, RecursionError):
        return None
    return obj


def _named(data: bytes) -> JsonObj:
    return {"bytes": len(data), "sha256": _sha(data)}


def parse(data: bytes) -> Reading:
    """Every byte of the ledger is an entry, its end of line, or a cut line that the entry after it names."""
    r = Reading(Chain(), [])
    lines: list[tuple[int, int]] = []       # (first byte, end) of each line
    pos = 0
    while pos < len(data):
        end = data.find(b"\n", pos)
        lines.append((pos, len(data) if end < 0 else end))
        pos = lines[-1][1] + 1
    junk: int | None = None                 # the first byte that is no entry, since the last one that is
    for a, b in lines:
        e = _entry(data[a:b])
        if e is None:
            junk = a if junk is None else junk
            continue
        found = data[junk:a] if junk is not None else b""
        place = f"entry {len(r.chain.entries) + 1}"
        if e.get("kind") == "cut" and e.get("cut") == _named(found):
            r.aside += 1
        elif junk is not None or e.get("kind") == "cut":
            r.problems.append(f"before {place}: {len(found)} bytes are no entry, and no entry names them")
        junk = None
        if canonical(e).encode("utf-8") != data[a:b]:
            r.problems.append(f"{place} is not in the canonical form: it was edited")
        r.problems += [f"{place} {p}" for p in r.chain.problems(e)]
        r.chain.add(e)
    if junk is not None:
        r.cut = data[junk:] if data.endswith(b"\n") else data[junk:] + b"\n"
    elif data and not data.endswith(b"\n"):
        r.cut = b""
    return r


# ------------------------------------------------------------------------------------------ the file

def _is_default(p: Path) -> bool:
    return os.path.realpath(p) == os.path.realpath(DEFAULT)


def _may_write(p: Path) -> None:
    root = os.geteuid() == ROOT_UID
    if _is_default(p) and not root:
        raise Refused(f"only root writes {p}: the owner types sudo in a terminal; this program never calls it")
    if root and not _is_default(p):
        raise Refused(f"root writes {DEFAULT} and no other ledger: --ledger is for tests, which do not run as root")


def _ownership(p: Path) -> list[str]:
    """The default ledger and its folder belong to root and nobody else may write them."""
    out: list[str] = []
    for q in (p.parent, p) if _is_default(p) else ():
        try:
            s = os.stat(q, follow_symlinks=False)
        except OSError as e:
            out.append(f"{q}: {e.strerror}")
            continue
        if s.st_uid != ROOT_UID or stat.S_IMODE(s.st_mode) & 0o022:
            out.append(f"{q} can be changed by someone other than root")
    return out


@contextmanager
def _opened(p: Path, flags: int) -> Generator[int, None, None]:
    """The ledger, open and locked: one writer at a time, and no reader while it writes."""
    try:
        fd = os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    except FileNotFoundError:
        raise Refused(f"there is no folder {p.parent}" if flags & os.O_CREAT else
                      f"there is no ledger at {p}: the owner makes it once, with init") from None
    except OSError as e:
        raise Refused(f"cannot open {p}: "
                      f"{'it is a symbolic link' if e.errno == errno.ELOOP else e.strerror}") from e
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refused(f"{p} is not a regular file: a record written there is not kept")
        until = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fd, (fcntl.LOCK_SH if flags == os.O_RDONLY else fcntl.LOCK_EX) | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise Refused(f"another process holds {p} locked") from None
                time.sleep(0.02)
        yield fd
    finally:
        os.close(fd)


def _all(fd: int) -> bytes:
    parts: list[bytes] = []
    os.lseek(fd, 0, os.SEEK_SET)
    while part := os.read(fd, 1 << 20):
        parts.append(part)
    return b"".join(parts)


def _go_on(p: Path, r: Reading) -> str:
    """How the owner goes on when the ledger is not whole. Nothing is ever deleted."""
    if r.cut and not r.chain.entries:
        return "It holds no entry, so no use is lost. Nothing is deleted: move it to another name, then start with init"
    if r.cut is not None and not r.problems:
        return ("Nothing is deleted: record the cut line, which stays in the file, then repeat the command: "
                f"amend --cut-line {_sha(r.cut)} --by NAME --why TEXT")
    return (f"The ledger was changed. Nothing is deleted: move {p} to another name, keep it, and start a new ledger and a "
            "new checkpoint file with: init --old-log THAT_FILE --by NAME")


def _append(p: Path, kind: str, by: str, fields: Mapping[str, object], *, clock_back: str | None = None,
            cut_line: str | None = None) -> JsonObj:
    """The only function that writes. It appends one entry, flushes it to the disk and returns it, or raises."""
    _may_write(p)
    sudo_user = os.environ.get("SUDO_USER")
    _checked("SUDO_USER", sudo_user or "")
    try:
        user = pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        user = f"uid {os.geteuid()}"
    if kind == "init" and _is_default(p):
        if not p.parent.exists():
            p.parent.mkdir()
            p.parent.chmod(0o755)
            _sync_folder(p.parent.parent)
    with _opened(p, os.O_RDWR | os.O_APPEND | (os.O_CREAT if kind == "init" else 0)) as fd:
        data = _all(fd)
        if kind == "init":
            if data:
                raise Refused(f"{p} exists already: a ledger is started once"
                              + ("" if (old := parse(data)).chain.entries else f". {_go_on(p, old)}"))
            os.fchmod(fd, 0o644)
        elif not data:
            raise Refused(f"{p} is empty: the owner starts it once, with init")
        if bad := _ownership(p):
            raise Refused("; ".join(bad))
        r = parse(data)
        if cut_line is None and r.trouble():
            raise Refused(f"{p} is not whole: {'; '.join(r.trouble()[:5])}. {_go_on(p, r)}")
        lead = b""
        if cut_line is not None:
            if r.problems or r.cut is None:
                raise Refused(f"{p} is not whole: {'; '.join(r.problems[:5])}. {_go_on(p, r)}" if r.problems
                              else f"the last line of {p} is not cut")
            if not r.chain.entries:
                raise Refused(f"{p} is not whole. {_go_on(p, r)}")
            if cut_line != _sha(r.cut):
                raise Refused(f"the cut line has another sha256: {_sha(r.cut)}")
            fields = {**fields, "cut": _named(r.cut)}
            lead = b"" if data.endswith(b"\n") else b"\n"
        now, last = _now(), _time(r.chain.entries[-1]["time"]) if r.chain.entries else None
        back = last is not None and _stamp(now) < _stamp(last)
        if back and clock_back is None:
            raise Refused(f"the clock went back: it shows {_stamp(now)}, and the last entry was written at "
                          f"{_stamp(last) if last else ''}. Set the clock, or say why with --clock-back REASON")
        if clock_back is not None and not back and kind != "outcome":
            raise Refused("--clock-back: the clock did not go back")
        entry: JsonObj = {"schema": SCHEMA, "seq": len(r.chain.entries) + 1, "kind": kind, "time": _stamp(now),
                          "host": os.uname().nodename, "user": user, "sudo_user": sudo_user, "by": by, **fields,
                          "prev": r.chain.head()}
        if back:
            entry["clock_back"] = clock_back
        entry["sha256"] = line_digest(entry)
        if wrong := r.chain.problems(entry):
            raise Refused("; ".join(f"the entry {w}" for w in wrong))
        line = lead + canonical(entry).encode("utf-8") + b"\n"
        try:
            left = memoryview(line)
            while left:
                left = left[os.write(fd, left):]
            os.fsync(fd)
            if kind == "init":
                _sync_folder(p.parent)
            here, there = os.fstat(fd), os.stat(p, follow_symlinks=False)
        except OSError as e:
            raise Refused(f"cannot write {p}: {e.strerror}") from e
        if (here.st_dev, here.st_ino) != (there.st_dev, there.st_ino) or here.st_size != len(data) + len(line):
            raise Refused(f"{p} was replaced or changed while this program wrote it")
    return entry


def _sync_folder(p: Path) -> None:
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(p: Path) -> Reading:
    with _opened(p, os.O_RDONLY) as fd:
        r = parse(_all(fd))
    if not r.chain.entries and r.cut is None:
        r.problems.append("the ledger is empty")
    return r


# ----------------------------------------------------------------------------------------- earlier heads

def read_heads(p: Path) -> tuple[list[tuple[int, str]], list[str]]:
    """((seq, head) of every line of a checkpoint file, problems). A line is what `head` printed, nothing else."""
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, ValueError) as e:
        return [], [f"cannot read the checkpoint file {p}: {e}"]
    heads: list[tuple[int, str]] = []
    bad: list[str] = []
    for n, raw in enumerate(text.split("\n"), 1):
        if not raw.strip():
            continue
        try:
            d: object = json.loads(raw)
        except (ValueError, RecursionError):
            d = None
        if (is_obj(d) and set(d) == {"seq", "head", "time"} and _is_count(d["seq"]) and _is_hash(d["head"])
                and _time(d["time"]) is not None and canonical(d) == raw.strip()):
            heads.append((d["seq"], d["head"]))
        else:
            bad.append(f"line {n} of {p} is not a line of `head`")
    if not heads and not bad:
        bad.append(f"{p} holds no checkpoint")
    return heads, bad


def compare(chain: Chain, heads: Sequence[tuple[int, str]]) -> list[str]:
    """Problems of the chain against earlier heads: each must still stand in its place."""
    out: list[str] = []
    for seq, head in heads:
        if seq > len(chain.entries):
            out.append(f"the checkpoint at entry {seq} is missing: the ledger ends at entry {len(chain.entries)}, so its newest "
                       "entries were removed or the ledger was replaced")
        elif seq < 1 or chain.entries[seq - 1].get("sha256") != head:
            out.append(f"entry {seq} is not the one of the checkpoint: the ledger was rewritten")
    return out


def _heads(p: Path, given: str | None) -> tuple[list[tuple[int, str]], list[str], str]:
    """The checkpoints to compare with: the file given, else for the default ledger the repository's own, if there."""
    f = Path(given) if given is not None else CHECKPOINTS if _is_default(p) and CHECKPOINTS.exists() else None
    if f is None:
        return [], [], ""
    heads, bad = read_heads(f)
    return heads, bad, f"{f} (a file of this machine: whether its lines were pushed is not checked)"


# ------------------------------------------------------------------------------------------- commands

def cmd_init(p: Path, a: argparse.Namespace) -> int:
    old = Path(a.old_log).resolve()
    _checked("--old-log", str(old))
    by = _text("--by", a.by)
    try:
        data = old.read_bytes()
    except OSError as err:
        raise Refused(f"cannot read the old log {old}: {err.strerror}") from err
    lines = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    e = _append(p, "init", by, {"old_log": {"path": str(old), "lines": lines, **_named(data)}, "note": OLD_LOG_NOTE})
    _say(f"{p} started. Entry 1 {e['sha256']} names {old}: {lines} lines, sha256 {e['old_log']['sha256']}. {OLD_LOG_NOTE}")
    return 0


@contextmanager
def _signals(child: list[subprocess.Popen[bytes]]) -> Generator[None, None, None]:
    """While the command runs and until its outcome is written, the four signals that a terminal or a shutdown sends do
    not end this program. Another one can (SIGKILL, SIGUSR1, SIGALRM): then the intent stays open and is listed. The
    terminal sends an interrupt to the command as well; a request to end that came to this program alone is passed on. A
    signal that is ignored already (nohup) stays ignored, here and in the command."""
    def on(num: int, frame: FrameType | None) -> None:
        if child and num in (signal.SIGTERM, signal.SIGHUP):
            child[0].send_signal(num)
    nums = [n for n in (signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGHUP)
            if signal.getsignal(n) != signal.SIG_IGN]
    old = [(n, signal.signal(n, on)) for n in nums]     # a handler, not SIG_IGN, which the command would inherit
    try:
        yield
    finally:
        for n, h in old:
            signal.signal(n, h if h is not None else signal.SIG_DFL)


def cmd_run(p: Path, a: argparse.Namespace, command: list[str]) -> int:
    if not command or not command[0]:
        raise Refused("no command: it stands after --")
    if a.no_remedy is not None and (a.remedy is not None or a.due is not None):
        raise Refused("--no-remedy excludes --remedy and --due")
    if a.no_remedy is not None:
        remedy = {"none": _text("--no-remedy", a.no_remedy)}
    elif a.remedy is None:
        raise Refused("an override needs a remedy with a due date (--remedy TEXT --due DATE) or --no-remedy REASON")
    elif a.due is None:
        raise Refused("a remedy needs a due date: --due YYYY-MM-DD")
    else:
        remedy = {"plan": _text("--remedy", a.remedy), "due": _due(a.due)}
    what, why, by = _text("--what", a.what), _text("--why", a.why), _text("--by", a.by)
    _checked("the command", *command)
    try:
        cwd = os.getcwd()
    except OSError as e:
        raise Refused(f"the working folder is gone: {e.strerror}") from e
    _checked("the working folder", cwd)
    child: list[subprocess.Popen[bytes]] = []
    intent = _append(p, "intent", by, {"what": what, "why": why, "remedy": remedy, "command": command, "cwd": cwd,
                                       "verdict": WAIVED}, clock_back=_reason(a))
    with _signals(child):
        _say(f"override ledger: entry {intent['seq']} {intent['sha256']} is on the disk; the command starts. {WAIVED}, "
             "never a pass")
        if not _is_default(p):
            _say(f"override ledger: {p} is not the owner's ledger; a use recorded here is a test")
        ends: JsonObj = {"exit_code": None, "signal": None, "error": None}
        started, clock = _stamp(_now()), time.monotonic_ns()
        try:
            child.append(subprocess.Popen(command))
        except (OSError, ValueError) as e:
            code = NOT_FOUND if isinstance(e, FileNotFoundError) else CANNOT_RUN
            ends["error"] = str(e)
        else:
            rc = child[0].wait()
            code = rc if rc >= 0 else 128 - rc
            ends["exit_code" if rc >= 0 else "signal"] = abs(rc)
        took = (time.monotonic_ns() - clock) // 1_000_000
        how = (f"was not started ({ends['error']})" if ends["error"] is not None else f"was ended by signal {ends['signal']}"
               if ends["signal"] is not None else f"ended with exit code {ends['exit_code']}")
        try:
            out = _append(p, "outcome", by, {"intent": intent["sha256"], **ends, "started": started, "ended": _stamp(_now()),
                                             "duration_ms": took, "verdict": WAIVED}, clock_back=OUTCOME_CLOCK)
        except (Refused, OSError) as e:
            _say(f"override ledger: THE OUTCOME IS NOT RECORDED: {e}\nThe command {how}. Entry {intent['seq']} stays open. Say how "
                 f"the command ended with: amend --target {intent['sha256']} --by NAME --correction TEXT")
            return REFUSED
        _say(f"override ledger: entry {out['seq']} {out['sha256']}: the command {how}. {WAIVED}, never a pass. "
             "NOT CHECKPOINTED: `head` prints the line to commit")
        return code


def _reason(a: argparse.Namespace) -> str | None:
    return None if a.clock_back is None else _text("--clock-back", a.clock_back)


def cmd_amend(p: Path, a: argparse.Namespace) -> int:
    by = _text("--by", a.by)
    given = [k for k in ("done", "correction", "due", "cut_line") if getattr(a, k) is not None]
    if len(given) != 1:
        raise Refused("amend takes one of --done, --correction, --due and --cut-line")
    if (a.why is not None) != (given[0] in ("due", "cut_line")):
        raise Refused("--why goes with --due and with --cut-line, which need it")
    if (a.target is not None) != (given[0] != "cut_line"):
        raise Refused("--target names the entry that is amended; --cut-line needs none")
    if given[0] == "cut_line":
        e = _append(p, "cut", by, {"why": _text("--why", a.why)}, clock_back=_reason(a), cut_line=str(a.cut_line))
    else:
        if not _is_hash(a.target):
            raise Refused("--target is not the sha256 of an entry (64 digits, as `open` and `run` print it)")
        change = {"done": DONE, "correction": CORRECTION, "due": NEW_DUE}[given[0]]
        text = _text("--why", a.why) if change == NEW_DUE else _text(f"--{given[0]}", getattr(a, given[0]))
        e = _append(p, "amend", by, {"target": a.target, "change": change, "text": text,
                                     "due": _due(a.due) if change == NEW_DUE else None, "verdict": WAIVED},
                    clock_back=_reason(a))
    _say(f"override ledger: entry {e['seq']} {e['sha256']} added; the entry it is about stays as it is. NOT CHECKPOINTED: "
         "`head` prints the line to commit")
    return 0


def cmd_verify(p: Path, a: argparse.Namespace) -> int:
    if (a.head is None) != (a.seq is None):
        raise Refused("--head and --seq go together")
    if a.head is not None and a.checkpoint is not None:
        raise Refused("give a checkpoint file or a head, not both")
    if a.head is not None and not _is_hash(a.head):
        raise Refused("--head is not a sha256 (64 digits)")
    r = read(p)
    heads, bad, source = _heads(p, a.checkpoint) if a.head is None else ([(int(a.seq), str(a.head))], [], "the head given")
    problems = [*_ownership(p), *r.trouble(), *bad, *compare(r.chain, heads)]
    for x in problems:
        print(f"PROBLEM: {x}")
    n = len(r.chain.entries)
    if problems:
        print(f"{p}: {n} entries, {len(problems)} problems. "
              + (_go_on(p, r) if r.trouble() else "The chain is consistent in itself"))
        return 1
    print(f"{p}: {n} entries, the chain is consistent"
          + (f"; {r.aside} cut lines are named by the entry after them" if r.aside else ""))
    if not heads:
        print("NOT COMPARED with an earlier head: this does not show whether the whole chain was rewritten or its newest "
              "entries were removed")
        return 0
    top = max(seq for seq, _ in heads)
    print(f"compared with {source}: {len(heads)} earlier heads, all in place, the newest at entry {top}; "
          + (f"entries {top + 1} to {n} are NOT CHECKPOINTED" if top < n else "every entry is covered"))
    return 0


def cmd_open(p: Path, a: argparse.Namespace) -> int:
    r = read(p)
    heads, bad, source = _heads(p, a.checkpoint)
    problems = [*_ownership(p), *r.trouble(), *bad, *compare(r.chain, heads)]
    if problems:
        for x in problems:
            print(f"PROBLEM: {x}")
        print(f"{p}: {len(problems)} problems; run verify")
        return 1
    now, uses, n = _now(), list(r.chain.uses.values()), len(r.chain.entries)
    recent = sum(1 for u in uses if (t := _time(u.intent["time"])) is not None and now - t < _dt.timedelta(days=30))
    print(f"{p}: {n} entries, {len(uses)} overrides, {recent} of them in the last 30 days")
    left = [u for u in uses if u.outcome is None]
    print(f"intents without an outcome: {len(left)}")
    for u in left:
        note = f"; see the correction in entry {u.corrections[-1]['seq']}" if u.corrections else ""
        print(f"  {_line(u)}, written {_shown(u.intent['time'])}: running, or it ended without a record{note}")
    owed = sorted((u for u in uses if u.due is not None and u.done is None), key=lambda u: str(u.due))
    late = [u for u in owed if overdue(str(u.due), now)]
    print(f"remedies not done: {len(owed)}, overdue: {len(late)}")
    for u in owed:
        plan = u.intent["remedy"].get("plan", "none at first; see the new due date")
        print(f"  {'OVERDUE' if u in late else 'due'} {u.due}: {_line(u)}; remedy: {_printable(plan)}")
    top = max((seq for seq, _ in heads), default=0)
    print(f"entries NOT CHECKPOINTED: {n - top}" + (f" ({top + 1} to {n})" if top < n else "")
          + (f"; compared with {source}" if source else "; no checkpoint file was given or found"))
    return 0


def overdue(due: str, now: _dt.datetime) -> bool:
    """A day is over when it has ended everywhere on earth, 12:00 UTC on the next day: no variable moves it."""
    d = _day(due)
    return d is not None and (now - _dt.timedelta(hours=12)).date() > d     # no sum with d: 9999-12-31 has no next day


def _line(u: Use) -> str:
    return f"entry {u.intent['seq']} {u.intent['sha256']} by {_printable(u.intent['by'])}: {_printable(u.intent['what'])}"


def cmd_head(p: Path) -> int:
    r = read(p)
    if bad := [*_ownership(p), *r.trouble()]:
        raise Refused(f"no checkpoint of a ledger that is not whole: {'; '.join(bad[:5])}")
    print(canonical({"seq": len(r.chain.entries), "head": r.chain.head(), "time": _stamp(_now())}))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="override_ledger.py", description="The owner's override ledger: record an override, run its "
                                 "command, record the outcome.\nThe page is docs/OVERRIDE_LEDGER.md.", epilog=LIMITS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=text, description=text, epilog=LIMITS, allow_abbrev=False,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        c.add_argument("--ledger", default=str(DEFAULT), help="another ledger, for tests (default: %(default)s)")
        return c
    init = command("init", "start the ledger, once; the first entry names the old log")
    init.add_argument("--old-log", required=True, help="the log kept before this ledger; it is read, not changed")
    init.add_argument("--by", required=True)
    run = command("run", "record an override, run its command, record the outcome")
    run.usage = ("override_ledger.py run --what TEXT --why TEXT --by NAME (--remedy TEXT --due DATE | --no-remedy REASON) "
                 "[--clock-back REASON] [--ledger FILE] -- COMMAND...")
    run.add_argument("--what", required=True, help="what is overridden")
    run.add_argument("--why", required=True)
    run.add_argument("--by", required=True, help="who decided it")
    run.add_argument("--remedy", help="how it is put right; needs --due")
    run.add_argument("--due", help="by when, YYYY-MM-DD")
    run.add_argument("--no-remedy", metavar="REASON", help="why no remedy is relevant")
    amend = command("amend", "add an entry about an earlier one, which stays as it is")
    amend.add_argument("--target", metavar="HASH", help="the sha256 of the entry")
    amend.add_argument("--by", required=True)
    amend.add_argument("--done", metavar="TEXT", help="the remedy is done; what shows it")
    amend.add_argument("--correction", metavar="TEXT", help="a correction or an addition")
    amend.add_argument("--due", metavar="DATE", help="a new due date, YYYY-MM-DD; needs --why")
    amend.add_argument("--cut-line", metavar="SHA256", help="record a last line that a crash cut short; needs --why")
    amend.add_argument("--why", metavar="TEXT")
    for c in (run, amend):
        c.add_argument("--clock-back", metavar="REASON", help="why the clock shows an earlier time than the last entry")
    verify = command("verify", "check the chain, and against earlier heads if there are any")
    verify.add_argument("--checkpoint", metavar="FILE", help="lines of `head` (default for the owner's ledger: docs/"
                        "override_checkpoints.jsonl, if it is there)")
    verify.add_argument("--head", metavar="HASH")
    verify.add_argument("--seq", type=int, metavar="N")
    opened = command("open", "list what is not finished: intents without an outcome, remedies, entries without a checkpoint")
    opened.add_argument("--checkpoint", metavar="FILE", help="as for verify")
    command("head", "print the line for the checkpoint file")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    command: list[str] | None = None
    if args[:1] == ["run"] and "--" in args:
        command, args = args[args.index("--") + 1:], args[:args.index("--")]
    a = parser().parse_args(args)
    try:
        p = Path(os.path.abspath(a.ledger))
        if a.cmd == "init":
            return cmd_init(p, a)
        if a.cmd == "run":
            return cmd_run(p, a, command or [])
        if a.cmd == "amend":
            return cmd_amend(p, a)
        return cmd_head(p) if a.cmd == "head" else cmd_verify(p, a) if a.cmd == "verify" else cmd_open(p, a)
    except (Refused, OSError) as e:
        _say(f"REFUSED: {e}" + (". Nothing was started" if a.cmd == "run" else ""))
        return REFUSED


if __name__ == "__main__":
    set_errors = getattr(sys.stdout, "reconfigure", None)
    if set_errors is not None:          # a letter that this terminal cannot show does not end a list
        set_errors(errors="backslashreplace")
    raise SystemExit(main())
