"""The incident log (A5, v0.1.8.1 step 16; docs/plans/INCIDENT_LOG_PLAN.md): process errors, never verdicts.

One JSON line per incident, schema custodes.incident/1, in ~/.cache/custodes/incidents/incidents.jsonl
($CUSTODES_INCIDENTS overrides; `off` records nothing), outside every checkout, like the timing ledger. It records errors of the process
that runs the checks (a job that did not run, a step killed or timed out, a budget refused), so that they can be
counted by class and the process redesigned where a cause recurs. A FAIL, an abstention or a planted fault caught
is a result, not an incident, and is never written here.

    {"schema": "custodes.incident/1", "id": "INC-YYYYMMDD-NN", "phase", "category", "what",
     optional: "time", "detected", "reporter", "impact", "cause", "fix", "prevention", "recurs", "refs",
               "time_lost_s", "draft", "source", "step", "run_id", "exit_code"}

Times: a stored clock time is UTC with its offset (2026-12-22T13:40:00+00:00), and the day in a new id is the UTC
day; a shown time is in the system's own zone, named. A `time` or `detected` given without a zone is read in the
system's zone and stored in UTC; a day without a clock time stays a day, and `detected` may be free text. Lines
written before v0.1.9 carry -07:00 (Arizona time); they are read as they are and never rewritten.

Automatic records (the runner: a step ERROR, killed or TIMEOUT; tools/timed.sh: its own failures, a budget
refused, a command killed or not runnable) are drafts: `cause` and `prevention` stay empty until the integrating
session fills them. Writing an incident never raises into its caller and never changes an exit code
(`safe_add`). Every tenth incident writes a report to reports/ beside the log.

Resolution (INCIDENT_LOG_PLAN.md, "Resolution lifecycle"): incident lines are never edited. A second line kind,
schema custodes.incident-resolution/1, appended to the same log, records one event about one incident:

    {"schema": "custodes.incident-resolution/1", "id": "INC-...", "event": "fixed" | "verified" | "reopened",
     "time", fixed: "fix", "refs" (at least one: a commit sha, "PR <n>" or a file path), optional "cause",
     "prevention"; verified: "evidence" (a later run with the same step PASS, or a test name); reopened: "reason";
     optional on any event: "source", "reporter", "run_id", "step"}

The status of an incident is derived from its lines, never stored: open (no fix), fixed (a fix, no
verification), verified (verified, cause or prevention still missing), closed (verified, with cause and
prevention), reopened (a reopened line after the last fix or verification). `sync` writes a fixed line per
(incident, commit) from the `Fixes-Incident:` trailers of a branch; `settle` (the runner at the end of a run,
tools/timed.sh after its command) verifies the open or fixed incidents of a step that passed and reopens the
verified ones of a step that ended ERROR again.

Three separate properties of the lifecycle (STRUCTURES_PLAN.md S2, "Stateful components"):
  1. Order: the transitions are path-dependent; the status is a function of the order of the lines, not of their
     set, as the commutation table below states.
  2. Sufficiency: the derived status (with cause and prevention) is sufficient for routing, that is, for what to
     fix and what to verify next. It is lossy with respect to history: two different paths can give one status.
  3. Auditability: the append-only lines are the history, kept for accountability. No line is ever edited,
     compacted or dropped, to save space or for any other reason.

The commutation table, for two events applied to the same incident in either order from any status
(tests/test_incident_resolution.py checks every row):

    pair                      commute   first order                       reverse order
    fixed, verified           yes       verified (closed with cause and prevention), both orders
                                        (e.g. a fixed line from sync and a verified line from a run)
    fixed, fixed              yes       fixed (or the status already reached)
    verified, verified        yes       verified or closed
    reopened, reopened        yes       reopened
    verified, reopened        no        verified then reopened: reopened  reopened then verified: verified
    fixed, reopened           no        fixed then reopened: reopened     reopened then fixed: fixed

A verified line followed by a new ERROR of the same step (settle writes reopened) leaves the incident reopened; the
reverse order (an ERROR settled, then a PASS) leaves it verified.

CLI (also tools/incidents.py):
    python -m custodes_cert.incidents add --phase P --category C --what TEXT [--cause ...] [...]
    python -m custodes_cert.incidents capture --source S --phase P (--category C | --classify TEXT) --what TEXT
                                              [--step ID] [--exit-code N]   (never fails: exit 0)
    python -m custodes_cert.incidents report [--out FILE] [--no-save]
    python -m custodes_cert.incidents seed       (the plan's seed incidents and the owed entry; idempotent)
    python -m custodes_cert.incidents check      (every line, of both kinds, against its schema)
    python -m custodes_cert.incidents resolve ID --fix TEXT --ref R [--ref R ...] [--cause ...] [--prevention ...]
    python -m custodes_cert.incidents verify ID --evidence TEXT
    python -m custodes_cert.incidents reopen ID --reason TEXT
    python -m custodes_cert.incidents open [--all]       (unresolved incidents, oldest first, with age)
    python -m custodes_cert.incidents status [--brief]
    python -m custodes_cert.incidents sync --repo DIR [--branch origin/main]   (Fixes-Incident trailers; idempotent)
    python -m custodes_cert.incidents settle --source S --run R [--pass STEP ...] [--error STEP ...]  (exit 0)
    python -m custodes_cert.incidents check-msg FILE     (the commit-msg hook: refuses an unknown id)

Standard library only, Python 3.10 syntax."""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import json
import os
import re
import statistics
import subprocess
import sys
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

SCHEMA = "custodes.incident/1"
CATEGORIES: dict[str, str] = {
    "E-ENV": "environment: PATH, PYTHONPATH, interpreter, venv, worktree",
    "E-LAUNCH": "job launch and detach: did not start, died on launch, ran twice",
    "E-INTERF": "interference between jobs or tracks: kills, shared files, lock misuse",
    "E-RES": "resources: memory caps, disk, timeouts",
    "E-SEM": "tool semantics misread: a check that does not check what it is believed to",
    "E-ISO": "isolation: tests or tools writing to real shared state",
    "E-STALE": "stale artefacts: old scripts, caches, builds, documents",
    "E-DIAG": "wrong diagnosis acted upon",
    "E-DOC": "documents out of step with what was run",
    "E-RULE": "breach of a standing rule",
    "E-TOOL": "a helper written for the work (merge resolver, script) did the wrong thing",   # wave 3
    "E-TEST": "a test that is wrong or unsafe: asserts the wrong thing, or acts on real keys or files",   # wave 3
}
PHASES = ("launch", "build", "gate", "test", "integration", "documents", "release")
REQUIRED = ("schema", "id", "phase", "category", "what")
OPTIONAL = ("time", "detected", "reporter", "impact", "cause", "fix", "prevention", "recurs", "refs", "time_lost_s",
            "draft", "source", "step", "run_id", "exit_code")
REPORT_EVERY = 10
ID_RE = re.compile(r"^INC-(\d{8})-(\d{2,})$")
UTC = _dt.timezone.utc
MST = _dt.timezone(_dt.timedelta(hours=-7), "MST")   # Arizona time: only to read a time of the log that names no zone
JsonObj = dict[str, object]

RESOLUTION_SCHEMA = "custodes.incident-resolution/1"
EVENTS = ("fixed", "verified", "reopened")
RES_REQUIRED = ("schema", "id", "event", "time")
RES_COMMON = ("source", "reporter", "run_id", "step")
RES_FIELDS: dict[str, tuple[str, ...]] = {   # the event's own fields; the first is required
    "fixed": ("fix", "refs", "cause", "prevention"),
    "verified": ("evidence",),
    "reopened": ("reason", "incident"),
}
STATUSES = ("open", "fixed", "verified", "closed", "reopened")
TRAILER = "Fixes-Incident"
SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
PR_RE = re.compile(r"^PR \d+$")
TRAILER_RE = re.compile(r"^[\s*>-]*" + TRAILER + r":[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)
INC_TOKEN_RE = re.compile(r"[^\s,;]+")


class IncidentError(ValueError):
    """An incident that does not meet the schema, or a log that cannot be read or written."""


OFF = "off"   # CUSTODES_INCIDENTS=off: nothing is recorded (runs of planted faults, whose errors are results)


def log_path() -> Path:
    env = os.environ.get("CUSTODES_INCIDENTS")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "incidents" / "incidents.jsonl"


def disabled() -> bool:
    return os.environ.get("CUSTODES_INCIDENTS", "").strip().lower() == OFF


def reports_dir(log: Path) -> Path:
    return log.parent / "reports"


def now_utc() -> _dt.datetime:
    return _dt.datetime.now(UTC).replace(microsecond=0)


def stored_time(s: str) -> str | None:
    """An ISO clock time as the log stores it: in UTC, with its offset (one without a zone is in the system's zone).
    A day alone stays a day. None: neither."""
    t = s.strip()
    try:
        if "T" not in t and ":" not in t:
            return _dt.date.fromisoformat(t).isoformat()
        d = _dt.datetime.fromisoformat(t[:-1] + "+00:00" if t.endswith(("Z", "z")) else t)   # Python 3.10 reads no Z
        return d.astimezone(UTC).isoformat()
    except (ValueError, OverflowError):
        return None


def shown_time(t: _dt.datetime) -> str:
    """A time for a reader: in the system's own zone, named."""
    return t.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


# --------------------------------------------------------------------------------------------- schema

def problems(d: object) -> list[str]:
    """Why `d` is not an incident of schema custodes.incident/1 (empty: it is)."""
    if not isinstance(d, dict):
        return ["not a JSON object"]
    e = cast("dict[object, object]", d)
    out = [f"lacks {k!r}" for k in REQUIRED if k not in e]
    out += [f"unknown key {k!r}" for k in sorted(map(str, e)) if k not in REQUIRED and k not in OPTIONAL]
    if "schema" in e and e["schema"] != SCHEMA:
        out.append(f"schema is {e['schema']!r}, expected {SCHEMA!r}")
    if "id" in e and not (isinstance(e["id"], str) and ID_RE.match(e["id"])):
        out.append(f"id {e['id']!r} is not INC-YYYYMMDD-NN")
    if "category" in e and e["category"] not in CATEGORIES:
        out.append(f"category {e['category']!r} is not one of {', '.join(CATEGORIES)}")
    if "phase" in e and e["phase"] not in PHASES:
        out.append(f"phase {e['phase']!r} is not one of {', '.join(PHASES)}")
    if "what" in e and not (isinstance(e["what"], str) and e["what"].strip()):
        out.append("what is empty")
    if "recurs" in e and not (isinstance(e["recurs"], list) and all(isinstance(x, str) for x in cast("list[object]", e["recurs"]))):
        out.append("recurs must be a list of incident ids")
    t = e.get("time_lost_s")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0):
        out.append("time_lost_s must be a non-negative number or null")
    return out


def ref_ok(r: object) -> bool:
    """A resolution ref: a commit sha (7 to 40 hex digits), `PR <n>`, or a file path (has a / or a .)."""
    if not isinstance(r, str) or not r.strip() or r != r.strip():
        return False
    return bool(SHA_RE.match(r) or PR_RE.match(r)) or (not r.upper().startswith("PR") and ("/" in r or "." in r))


def _nonempty_str(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def resolution_problems(d: object) -> list[str]:
    """Why `d` is not a resolution line of schema custodes.incident-resolution/1 (empty: it is). Whether its id
    names an incident of the log is checked by `read_lines`."""
    if not isinstance(d, dict):
        return ["not a JSON object"]
    e = cast("dict[object, object]", d)
    out = [f"lacks {k!r}" for k in RES_REQUIRED if k not in e]
    if "schema" in e and e["schema"] != RESOLUTION_SCHEMA:
        out.append(f"schema is {e['schema']!r}, expected {RESOLUTION_SCHEMA!r}")
    if "id" in e and not (isinstance(e["id"], str) and ID_RE.match(e["id"])):
        out.append(f"id {e['id']!r} is not INC-YYYYMMDD-NN")
    if "time" in e and not _nonempty_str(e["time"]):
        out.append("time is empty")
    ev = e.get("event")
    if "event" in e and ev not in EVENTS:
        out.append(f"event {ev!r} is not one of {', '.join(EVENTS)}")
        return out
    if ev is None:
        return out
    own = RES_FIELDS[str(ev)]
    allowed = set(RES_REQUIRED) | set(RES_COMMON) | set(own)
    out += [f"unknown key {k!r} for event {ev}" for k in sorted(map(str, e)) if k not in allowed]
    for k in RES_COMMON + own[1:]:
        if k in e and k != "refs" and not isinstance(e[k], str):
            out.append(f"{k} must be a string")
    first = own[0]
    if not _nonempty_str(e.get(first)):
        out.append(f"a {ev} line needs a non-empty {first!r}")
    if ev == "fixed":
        refs = e.get("refs")
        if not (isinstance(refs, list) and refs):
            out.append("a fixed line needs at least one ref (a commit sha, `PR <n>` or a file path)")
        else:
            out += [f"ref {r!r} is not a commit sha, `PR <n>` or a file path"
                    for r in cast("list[object]", refs) if not ref_ok(r)]
    return out


def _schema_of(d: object) -> object:
    return cast("dict[object, object]", d).get("schema") if isinstance(d, dict) else None


def read_lines(path: Path | None = None) -> tuple[list[JsonObj], list[str]]:
    """Every valid line of the log in order, incidents and resolution lines alike, and one problem line per line
    that is neither (line number first). A resolution line whose id names no incident of the log is a problem."""
    p = path or log_path()
    if not p.is_file():
        return [], []
    good: list[JsonObj] = []
    bad: list[str] = []
    pending: list[tuple[int, JsonObj]] = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d: object = json.loads(line)
        except ValueError as e:
            bad.append(f"line {n}: not JSON: {e}")
            continue
        is_res = _schema_of(d) == RESOLUTION_SCHEMA
        probs = resolution_problems(d) if is_res else problems(d)
        if probs:
            bad.append(f"line {n}: " + "; ".join(probs))
            continue
        obj: JsonObj = {str(k): v for k, v in cast("dict[object, object]", d).items()}
        good.append(obj)
        if is_res:
            pending.append((n, obj))
    known = {str(o["id"]) for o in good if o.get("schema") == SCHEMA}
    orphans = {id(o) for _n, o in pending if str(o["id"]) not in known}
    bad += [f"line {n}: resolution line for {o['id']}, which is not an incident of the log"
            for n, o in pending if id(o) in orphans]
    return [o for o in good if id(o) not in orphans], bad


def read(path: Path | None = None) -> tuple[list[JsonObj], list[str]]:
    """Every incident of the log (resolution lines left out), and one problem line per line that is not a valid
    line of either kind (line number first)."""
    lines, bad = read_lines(path)
    return [o for o in lines if o.get("schema") == SCHEMA], bad


@contextlib.contextmanager
def _locked(log: Path) -> Generator[None, None, None]:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log.with_name(log.name + ".lock"), "a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def next_id(entries: Sequence[Mapping[str, object]], day: str) -> str:
    """INC-<day>-NN: one more than the largest NN of that day in the log."""
    nn = [int(m.group(2)) for e in entries if (m := ID_RE.match(str(e.get("id", "")))) and m.group(1) == day]
    return f"INC-{day}-{max(nn, default=0) + 1:02d}"


def add(fields: Mapping[str, object], path: Path | None = None) -> JsonObj:
    """Append one incident (id and time assigned when absent; a given `time` or `detected` stored as `stored_time`
    has it); returns it. Raises IncidentError if it does not meet the schema or the log cannot be written.
    Every REPORT_EVERY-th incident writes a report."""
    log = path or log_path()
    with _locked(log):
        entries, _ = read(log)
        now = now_utc()
        d: JsonObj = {"schema": SCHEMA, "id": "", **{k: v for k, v in fields.items() if v is not None}}
        if not d.get("id"):
            d["id"] = next_id(entries, now.strftime("%Y%m%d"))
        elif any(e["id"] == d["id"] for e in entries):
            raise IncidentError(f"{d['id']} is already in the log")
        d.setdefault("time", now.isoformat())
        for k in ("time", "detected"):
            t = stored_time(str(d[k])) if k in d else None
            if t is not None:
                d[k] = t
            elif k == "time":
                raise IncidentError(f"time {d[k]!r} is not an ISO day or time")
        probs = problems(d)
        if probs:
            raise IncidentError("; ".join(probs))
        try:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        except OSError as e:
            raise IncidentError(f"cannot write {log}: {e}") from e
        total = len(entries) + 1
    if total % REPORT_EVERY == 0:
        save_report(log, total)
    return d


def safe_add(fields: Mapping[str, object], path: Path | None = None) -> str | None:
    """`add` for automatic capture: never raises; a failure is one line on stderr. Returns the id or None."""
    try:
        return str(add(fields, path)["id"])
    except Exception as e:   # noqa: BLE001  (the incident log must never change what its caller does)
        print(f"incident log: not recorded ({type(e).__name__}: {e})", file=sys.stderr)
        return None


def classify(text: str) -> str:
    """A first category for an automatic record from its reason text; the integrating session may revise it."""
    t = text.lower()
    if any(w in t for w in ("timeout", "timed out", "killed", "signal", "memory", "budget", "disk", "cap ")):
        return "E-RES"
    if any(w in t for w in ("cannot start", "not found", "not executable", "did not start", "usage")):
        return "E-LAUNCH"
    if "stale" in t:
        return "E-STALE"
    if "lock" in t:
        return "E-INTERF"
    return "E-ENV"


def capture(*, source: str, phase: str, what: str, category: str | None = None, step: str | None = None,
            run_id: str | None = None, exit_code: int | None = None, refs: Sequence[str] = (),
            path: Path | None = None) -> str | None:
    """An automatic, draft record (cause and prevention empty). Never raises. Nothing with CUSTODES_INCIDENTS=off."""
    if path is None and disabled():
        return None
    return safe_add({"phase": phase, "category": category or classify(what), "what": what,
                     "reporter": f"automatic capture ({source})", "source": source, "draft": True,
                     "cause": "", "prevention": "", "step": step, "run_id": run_id, "exit_code": exit_code,
                     "refs": list(refs) or None}, path)


# ------------------------------------------------------------------------------------ resolution lifecycle

@dataclass
class Lifecycle:
    """One incident and its resolution lines, with the status derived from them."""
    incident: JsonObj
    status: str = "open"
    fixes: list[JsonObj] = field(default_factory=lambda: list[JsonObj]())
    verifications: list[JsonObj] = field(default_factory=lambda: list[JsonObj]())
    reopenings: list[JsonObj] = field(default_factory=lambda: list[JsonObj]())

    @property
    def id(self) -> str:
        return str(self.incident["id"])

    def _latest(self, key: str) -> str:
        """The last non-empty value of `key` among the incident and its fixed lines (log order)."""
        val = str(self.incident.get(key) or "").strip()
        for f in self.fixes:
            v = str(f.get(key) or "").strip()
            if v:
                val = v
        return val

    @property
    def cause(self) -> str:
        return self._latest("cause")

    @property
    def prevention(self) -> str:
        return self._latest("prevention")


def lifecycles(lines: Sequence[Mapping[str, object]]) -> dict[str, Lifecycle]:
    """The derived status of every incident, from the log's lines in order (read_lines): open until a fixed line,
    fixed until a verified line, verified until cause and prevention are both known (then closed); a reopened
    line makes it reopened until the next fixed (fixed) or verified (verified) line."""
    out: dict[str, Lifecycle] = {}
    for line in lines:
        iid = str(line.get("id", ""))
        if line.get("schema") == SCHEMA:
            out.setdefault(iid, Lifecycle(dict(line)))
            continue
        lc = out.get(iid)
        if lc is None or line.get("schema") != RESOLUTION_SCHEMA:
            continue
        ev = line.get("event")
        if ev == "fixed":
            lc.fixes.append(dict(line))
            if lc.status in ("open", "reopened"):
                lc.status = "fixed"
        elif ev == "verified":
            lc.verifications.append(dict(line))
            lc.status = "verified"
        elif ev == "reopened":
            lc.reopenings.append(dict(line))
            lc.status = "reopened"
    for lc in out.values():
        if lc.status == "verified" and lc.cause and lc.prevention:
            lc.status = "closed"
    return out


def status_counts(lcs: Mapping[str, Lifecycle]) -> dict[str, int]:
    c = Counter(lc.status for lc in lcs.values())
    return {s: c.get(s, 0) for s in STATUSES}


def status_brief(lcs: Mapping[str, Lifecycle]) -> str:
    """One line, e.g. "incidents: 52 total, 18 open, 4 fixed, 2 verified, 28 closed" (", N reopened" when any)."""
    c = status_counts(lcs)
    line = (f"incidents: {len(lcs)} total, {c['open']} open, {c['fixed']} fixed, {c['verified']} verified, "
            f"{c['closed']} closed")
    return line + (f", {c['reopened']} reopened" if c["reopened"] else "")


def _append_lines(log: Path, objs: Sequence[Mapping[str, object]]) -> None:
    """Append lines to the log; the caller holds the lock."""
    if not objs:
        return
    try:
        with open(log, "a", encoding="utf-8") as fh:
            for o in objs:
                fh.write(json.dumps(dict(o), ensure_ascii=False) + "\n")
    except OSError as e:
        raise IncidentError(f"cannot write {log}: {e}") from e


def _resolution(id_: str, event: str, fields: Mapping[str, object]) -> JsonObj:
    d: JsonObj = {"schema": RESOLUTION_SCHEMA, "id": id_, "event": event, "time": now_utc().isoformat()}
    d.update({k: v for k, v in fields.items() if v is not None and v != ""})
    return d


def add_resolution(id_: str, event: str, fields: Mapping[str, object], path: Path | None = None) -> JsonObj:
    """Append one resolution line for an incident of the log; returns it. Raises IncidentError if the line does
    not meet its schema, the id is not in the log, or the log cannot be written."""
    log = path or log_path()
    d = _resolution(id_, event, fields)
    probs = resolution_problems(d)
    if probs:
        raise IncidentError("; ".join(probs))
    with _locked(log):
        entries, _ = read(log)
        if not any(str(e["id"]) == id_ for e in entries):
            raise IncidentError(f"{id_} is not an incident of the log")
        _append_lines(log, [d])
    return d


def resolve(id_: str, *, fix: str, refs: Sequence[str], cause: str | None = None, prevention: str | None = None,
            source: str = "manual", path: Path | None = None) -> JsonObj:
    """A fixed line: what was done, and at least one ref (commit sha, `PR <n>` or a file path)."""
    return add_resolution(id_, "fixed", {"fix": fix, "refs": list(refs), "cause": cause, "prevention": prevention,
                                         "source": source}, path)


def verify(id_: str, *, evidence: str, source: str = "manual", path: Path | None = None) -> JsonObj:
    """A verified line: a later run id with the same step PASS, or a test name."""
    return add_resolution(id_, "verified", {"evidence": evidence, "source": source}, path)


def reopen(id_: str, *, reason: str, source: str = "manual", path: Path | None = None) -> JsonObj:
    return add_resolution(id_, "reopened", {"reason": reason, "source": source}, path)


def settle(*, source: str, run_id: str, passed: Sequence[str] = (), errored: Mapping[str, str | None] | None = None,
           path: Path | None = None) -> tuple[list[str], list[str]]:
    """Hook B, at the end of a run (the runner) or of a command (tools/timed.sh, its series id as the step):
    every open, fixed or reopened incident of `source` whose step PASSED in this run gets a verified line with
    evidence "run <run_id> step <step> PASS"; every verified or closed incident of `source` whose step ended
    ERROR again in this run gets a reopened line. Only incidents recorded by the same source are touched (a
    runner step never settles a timed.sh series of the same name). Nothing with CUSTODES_INCIDENTS=off; planted
    fault runs never call it. Never raises. Returns (ids verified, ids reopened)."""
    if path is None and disabled():
        return [], []
    err: Mapping[str, str | None] = errored or {}
    try:
        log = path or log_path()
        with _locked(log):
            lines, _ = read_lines(log)
            new: list[JsonObj] = []
            verified: list[str] = []
            reopened: list[str] = []
            for lc in lifecycles(lines).values():
                inc = lc.incident
                step = str(inc.get("step") or "")
                if inc.get("source") != source or not step:
                    continue
                if step in err and lc.status in ("verified", "closed"):
                    if err[step] == lc.id:
                        continue
                    new.append(_resolution(lc.id, "reopened", {
                        "reason": f"run {run_id} step {step} ERROR again after verification",
                        "incident": err[step], "run_id": run_id, "step": step, "source": source}))
                    reopened.append(lc.id)
                elif step in passed and step not in err and lc.status in ("open", "fixed", "reopened"):
                    new.append(_resolution(lc.id, "verified", {
                        "evidence": f"run {run_id} step {step} PASS", "run_id": run_id, "step": step,
                        "source": source}))
                    verified.append(lc.id)
            _append_lines(log, new)
        return verified, reopened
    except Exception as e:   # noqa: BLE001  (settling never changes what its caller does)
        print(f"incident log: not settled ({type(e).__name__}: {e})", file=sys.stderr)
        return [], []


# ------------------------------------------------------------------------------- Fixes-Incident trailers

def trailer_ids(message: str) -> list[str]:
    """The tokens of every `Fixes-Incident:` trailer line of a commit message, in order, duplicates dropped. A
    token that is not INC-YYYYMMDD-NN is kept, so that the caller can refuse it."""
    out: list[str] = []
    for m in TRAILER_RE.finditer(message):
        for tok in INC_TOKEN_RE.findall(m.group(1)):
            if tok not in out:
                out.append(tok)
    return out


def check_message(message: str, path: Path | None = None) -> list[str]:
    """The commit-msg hook's check: one problem per Fixes-Incident token that is not an incident of the log."""
    toks = trailer_ids(message)
    if not toks:
        return []
    entries, _ = read(path)
    known = {str(e["id"]) for e in entries}
    return [f"{TRAILER}: {t} is not an incident of the log ({path or log_path()})" for t in toks if t not in known]


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False, timeout=120)
    if r.returncode != 0:
        raise IncidentError(f"git {' '.join(args[:2])} failed in {repo}: {r.stderr.strip()[:300]}")
    return r.stdout


PR_SUBJECT_RE = re.compile(r"\(#(\d+)\)\s*$")
PR_MERGE_RE = re.compile(r"^Merge pull request #(\d+)\b")


def _pr_of(repo: Path, sha: str, subject: str, branch: str) -> str | None:
    """The PR number of a commit: its own subject's `(#N)` (a squash merge), else the first merge commit that
    brought it into `branch` when that merge names a pull request."""
    m = PR_SUBJECT_RE.search(subject)
    if m:
        return m.group(1)
    try:
        merges = _git(repo, "log", "--ancestry-path", "--merges", "--reverse", "--format=%s",
                      f"{sha}..{branch}").splitlines()
    except IncidentError:
        return None
    for s in merges[:1]:
        mm = PR_MERGE_RE.match(s) or PR_SUBJECT_RE.search(s)
        if mm:
            return mm.group(1)
    return None


def sync(repo: Path, branch: str = "origin/main", path: Path | None = None) -> tuple[list[str], list[str]]:
    """Hook A: scan `branch` of `repo` for commits carrying `Fixes-Incident: INC-...` trailers and write one
    fixed line per (incident, commit), refs = the commit sha and, where known, `PR <n>`. Idempotent: a pair
    already recorded is skipped. A trailer naming an id that is not in the log is warned about and skipped.
    Returns (one "INC-... <sha12>" per line written, warnings). Raises IncidentError only when git or the log
    fails."""
    log = path or log_path()
    sep_f, sep_r = "\x1f", "\x1e"
    raw = _git(repo, "log", "--reverse", "-i", f"--grep={TRAILER}:", f"--format=%H{sep_f}%s{sep_f}%B{sep_r}",
               branch)
    commits: list[tuple[str, str, list[str]]] = []
    for rec in raw.split(sep_r):
        parts = rec.strip("\n").split(sep_f)
        if len(parts) < 3 or not parts[0].strip():
            continue
        sha, subject, body = parts[0].strip(), parts[1], parts[2]
        ids = trailer_ids(body)
        if ids:
            commits.append((sha, subject, ids))
    written: list[str] = []
    warnings: list[str] = []
    if not commits:
        return written, warnings
    prs = {sha: _pr_of(repo, sha, subject, branch) for sha, subject, _ in commits}
    with _locked(log):
        lines, _ = read_lines(log)
        known = {str(o["id"]) for o in lines if o.get("schema") == SCHEMA}
        have = {(str(o["id"]), str(r)) for o in lines if o.get("schema") == RESOLUTION_SCHEMA
                and o.get("event") == "fixed" for r in cast("list[object]", o.get("refs") or [])}
        new: list[JsonObj] = []
        for sha, subject, ids in commits:
            for iid in ids:
                if iid not in known:
                    warnings.append(f"sync: commit {sha[:12]} names {iid}, which is not an incident of the log; "
                                    "skipped")
                    continue
                if (iid, sha) in have:
                    continue
                pr = prs.get(sha)
                new.append(_resolution(iid, "fixed", {
                    "fix": f"commit {sha[:12]}: {subject}"[:600], "refs": [sha] + ([f"PR {pr}"] if pr else []),
                    "source": f"sync {branch}"}))
                have.add((iid, sha))
                written.append(f"{iid} {sha[:12]}")
        _append_lines(log, new)
    return written, warnings


# ------------------------------------------------------------------------------------- seed incidents

def _seed(id_: str, phase: str, category: str, what: str, cause: str, prevention: str) -> JsonObj:
    day = ID_RE.match(id_)
    assert day is not None
    time = f"{day.group(1)[:4]}-{day.group(1)[4:6]}-{day.group(1)[6:]}"
    return {"schema": SCHEMA, "id": id_, "time": time, "phase": phase, "category": category, "what": what,
            "cause": cause, "prevention": prevention, "reporter": "seed (INCIDENT_LOG_PLAN.md)"}


SEED: tuple[JsonObj, ...] = (
    _seed("INC-20261216-01", "gate", "E-INTERF",
          "The step 1 to 3 G3 job ran outside the heavy-job lock and was killed under contention.",
          "Launched without `flock`.", "Lock rule in every brief; heavy jobs only under the lock."),
    _seed("INC-20261217-01", "gate", "E-SEM",
          "G3 path B called leanchecker once per module; on aggregate modules this replayed every module under the "
          "prefix in parallel (over 40 GB), and every module more than once. Diagnosed first as a cap too small.",
          "leanchecker's default mode expands a name by prefix (`LeanChecker.lean`, `checkOlean`); not read before "
          "use.", "One prefix call with LEAN_NUM_THREADS and a `--verbose` coverage check; tests."),
    _seed("INC-20261217-02", "gate", "E-DIAG",
          "The rc -9 kill was treated as a memory-cap size problem and a measurement was queued to choose a larger "
          "cap (about 1 h of lock time).", "Symptom fixed before the tool's semantics were checked.",
          "Read a tool's source or documentation before tuning a limit around it."),
    _seed("INC-20261217-03", "launch", "E-LAUNCH",
          "Two detached jobs (integration check, Library requeue) died on launch; time waiting for them was waiting "
          "for nothing.", "`setsid nohup` from `wsl.exe` no longer survives the call returning; no start-line check.",
          "systemd-run units; launch wrapper with a start line (build step 2)."),
    _seed("INC-20261217-04", "integration", "E-ENV",
          "The Library's certification and indexing steps imported the installed package, failed with \"No module "
          "named\", and the job reported done.", "PYTHONPATH not set to the branch's `python/`.",
          "Import check at the top of every job script; requeued with PYTHONPATH."),
    _seed("INC-20261217-05", "test", "E-ISO",
          "The runner's tests wrote toy rows (`step:a`, `step:b`, ...) into the real timing ledger.",
          "The runner hook writes to the default ledger; tests had no isolation.",
          "Autouse test fixture giving each test its own ledger; checked that none reach the real one."),
    _seed("INC-20261217-06", "launch", "E-STALE",
          "A refused script write left an older script of the same name, which was then run: it killed s5's G3 "
          "library replay by name pattern and started a stray battery and pytest. s5's release result invalidated.",
          "Write and run in one batch; reused generic script name; pattern kill in the old script.",
          "Never run a script whose write failed; unique names; no pattern kills."),
)
# The owed entry (V0.1.8.1_PLAN.md, A5): its id is assigned when seeded (the next free number of 17 December).
# The facts beyond these are not in the sources this module was built from: a draft for the integrating session.
OWED: JsonObj = {
    "schema": SCHEMA, "time": "2026-12-17", "phase": "gate", "category": "E-LAUNCH",
    "what": "The papers' advanced self-test run of 17 December 2026 was orphaned: it was left running with no "
            "session collecting its result, so its result was not recorded and the run had to be repeated "
            "(step 7 of v0.1.8.1).",
    "cause": "", "prevention": "", "draft": True, "reporter": "owed entry (V0.1.8.1_PLAN.md, A5)",
    "refs": ["V0.1.8.1_PLAN.md step 7"],
}
OWED_KEY = "papers' advanced self-test run of 17 December 2026 was orphaned"


def seed(path: Path | None = None) -> list[str]:
    """Import SEED and the owed entry, skipping any already in the log (by id; the owed entry by its text).
    Returns the ids added."""
    log = path or log_path()
    entries, _ = read(log)
    have = {str(e["id"]) for e in entries}
    added = [str(add(e, log)["id"]) for e in SEED if e["id"] not in have]
    entries, _ = read(log)
    if not any(OWED_KEY in str(e.get("what", "")) for e in entries):
        owed = dict(OWED, id=next_id(entries, "20261217"))
        added.append(str(add(owed, log)["id"]))
    return added


# --------------------------------------------------------------------------------------------- report

def _lag_s(e: Mapping[str, object]) -> float | None:
    try:
        t = _dt.datetime.fromisoformat(str(e["time"]))
        d = _dt.datetime.fromisoformat(str(e["detected"]))
    except (KeyError, ValueError):
        return None
    if (t.tzinfo is None) != (d.tzinfo is None):
        return None
    return (d - t).total_seconds()


def counts(entries: Sequence[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """Incidents by category (every category of the taxonomy, zero included) and by phase."""
    cat = Counter(str(e["category"]) for e in entries)
    ph = Counter(str(e["phase"]) for e in entries)
    return {"category": {c: cat.get(c, 0) for c in CATEGORIES}, "phase": {p: ph.get(p, 0) for p in PHASES}}


def _when(s: object) -> _dt.datetime | None:
    """An ISO time or date of the log as an aware datetime (one without a zone is Arizona time); None if unparsable."""
    try:
        t = _dt.datetime.fromisoformat(str(s))
    except ValueError:
        return None
    return t if t.tzinfo is not None else t.replace(tzinfo=MST)


def _span(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


def age_s(lc: Lifecycle, now: _dt.datetime | None = None) -> float | None:
    t = _when(lc.incident.get("time"))
    return None if t is None else ((now or now_utc()) - t).total_seconds()


def fix_lag_s(lc: Lifecycle) -> float | None:
    """Detection to first fix: from `detected` (or `time` when absent) to the first fixed line."""
    if not lc.fixes:
        return None
    d = _when(lc.incident.get("detected") or lc.incident.get("time"))
    f = _when(lc.fixes[0].get("time"))
    return None if d is None or f is None else (f - d).total_seconds()


def lifecycle_section(lines: Sequence[Mapping[str, object]], now: _dt.datetime | None = None) -> list[str]:
    """The report's resolution section: the status line, then every incident not closed with its status, age and
    detection-to-fix lag, oldest first."""
    lcs = lifecycles(lines)
    out = ["## 8. Resolution lifecycle", "", status_brief(lcs) + ".", "",
           "Open, fixed, verified and reopened incidents, oldest first (closed ones are counted above only).", ""]
    rows = [lc for lc in lcs.values() if lc.status != "closed"]
    if not rows:
        return out + ["- none: every incident is closed", ""]
    rows.sort(key=lambda lc: -(age_s(lc, now) or 0.0))
    out += ["| id | category | status | age | detection to fix | missing |", "| --- | --- | --- | --- | --- | --- |"]
    for lc in rows:
        a, lag = age_s(lc, now), fix_lag_s(lc)
        missing = ", ".join(k for k in ("cause", "prevention") if not getattr(lc, k)) or "none"
        out.append(f"| {lc.id} | {lc.incident.get('category')} | {lc.status} | {_span(a) if a is not None else '?'} "
                   f"| {_span(lag) if lag is not None else 'not fixed'} | {missing} |")
    lags = [x for x in (fix_lag_s(lc) for lc in lcs.values()) if x is not None]
    out += ["", f"Detection-to-fix lag over {len(lags)} fixed incident(s): median {_span(statistics.median(lags))}, "
                f"worst {_span(max(lags))}." if lags else "No incident has a fix recorded yet.", ""]
    return out


def report(entries: Sequence[Mapping[str, object]], last: Mapping[str, Mapping[str, int]] | None = None,
           log_lines: Sequence[Mapping[str, object]] | None = None) -> str:
    """The periodic report, grouped by class (INCIDENT_LOG_PLAN.md, "Periodic analysis"), as Markdown. `log_lines`
    (read_lines: incidents and resolution lines in log order) adds the resolution lifecycle; without it the
    incidents alone are taken, every one open."""
    c = counts(entries)
    n = len(entries)
    lines = ["# Incident report (custodes.incident/1)", "",
             f"DRAFT. {n} incident(s) in the log; generated {shown_time(now_utc())}.", "",
             "## 1. Counts by category", "", "| category | meaning | count | change |", "| --- | --- | --- | --- |"]

    def change(kind: str, k: str) -> str:
        if last is None:
            return "first report"
        d = c[kind][k] - int(last.get(kind, {}).get(k, 0))
        return f"{d:+d}"

    for k, meaning in CATEGORIES.items():
        lines.append(f"| {k} | {meaning} | {c['category'][k]} | {change('category', k)} |")
    lines += ["", f"Total: {sum(c['category'].values())}.", "", "## 2. Counts by phase", "",
              "| phase | count | change |", "| --- | --- | --- |"]
    lines += [f"| {k} | {c['phase'][k]} | {change('phase', k)} |" for k in PHASES]
    lines += ["", "## 3. Recurrence", ""]
    rec = [e for e in entries if e.get("recurs")]
    lines += [f"- {e['id']} ({e['category']}) recurs {', '.join(map(str, cast('list[object]', e['recurs'])))}"
              for e in rec] or ["- none recorded"]
    lines += ["", "## 4. Detection lag", ""]
    lags: dict[str, list[float]] = {}
    for e in entries:
        lag = _lag_s(e)
        if lag is not None:
            lags.setdefault(str(e["category"]), []).append(lag)
    lines += [f"- {k}: median {statistics.median(v):.0f} s, worst {max(v):.0f} s ({len(v)} with both times)"
              for k, v in sorted(lags.items())] or ["- no incident records both `time` and `detected`"]
    lines += ["", "## 5. Cost (time lost, seconds)", ""]
    cost: Counter[str] = Counter()
    for e in entries:
        t = e.get("time_lost_s")
        if isinstance(t, (int, float)) and not isinstance(t, bool):
            cost[str(e["category"])] += int(t)
    lines += [f"- {k}: {v} s" for k, v in sorted(cost.items())] or ["- no time lost recorded"]
    lines += ["", "## 6. Prevention effectiveness", ""]
    seen_prevention: dict[str, str] = {}
    recurred: list[str] = []
    for e in entries:   # log order is the order of record
        k = str(e["category"])
        if k in seen_prevention:
            recurred.append(f"- {k}: {e['id']} after the prevention recorded with {seen_prevention[k]}")
        prev = str(e.get("prevention", "")).strip()
        if prev and not prev.lower().startswith("none") and k not in seen_prevention:
            seen_prevention[k] = str(e["id"])
    lines += recurred or ["- no category recurred after a prevention was recorded"]
    drafts = [str(e["id"]) for e in entries if e.get("draft") or not str(e.get("cause", "")).strip()]
    lines += ["", "## 7. Drafts awaiting cause and prevention", "",
              (", ".join(drafts) if drafts else "none") + ".", ""]
    lines += lifecycle_section(log_lines if log_lines is not None else entries)
    lines += ["Redesign proposals, each with pros, cons and alternatives, are added by the integrating session "
              "before approval.", ""]
    return "\n".join(lines)


def save_report(log: Path, total: int | None = None) -> Path | None:
    """Write the report for the log's current state to reports/report-NNNN.md and remember its counts for the
    next report's changes. Never raises (a report is a convenience, not a record)."""
    try:
        all_lines, _ = read_lines(log)
        entries = [o for o in all_lines if o.get("schema") == SCHEMA]
        d = reports_dir(log)
        d.mkdir(parents=True, exist_ok=True)
        state = d / "last.json"
        last: object = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else None
        text = report(entries, cast("Mapping[str, Mapping[str, int]] | None", last), all_lines)
        out = d / f"report-{total if total is not None else len(entries):04d}.md"
        out.write_text(text, encoding="utf-8")
        state.write_text(json.dumps(counts(entries)), encoding="utf-8")
        return out
    except Exception as e:   # noqa: BLE001
        print(f"incident log: report not written ({type(e).__name__}: {e})", file=sys.stderr)
        return None


# ------------------------------------------------------------------------------------------------ CLI

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.incidents", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--log", help="the log (default: $CUSTODES_INCIDENTS or ~/.cache/custodes/incidents/...)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("add", help="record one incident")
    a1.add_argument("--phase", required=True, choices=PHASES)
    a1.add_argument("--category", required=True, choices=list(CATEGORIES))
    a1.add_argument("--what", required=True)
    for k in ("time", "detected", "reporter", "impact", "cause", "fix", "prevention"):
        a1.add_argument(f"--{k}")
    a1.add_argument("--recurs", nargs="*")
    a1.add_argument("--refs", nargs="*")
    a1.add_argument("--time-lost-s", type=float)
    c = sub.add_parser("capture", help="an automatic draft record; never fails")
    c.add_argument("--source", required=True)
    c.add_argument("--phase", default="gate")
    c.add_argument("--category")
    c.add_argument("--classify", default="")
    c.add_argument("--what", required=True)
    c.add_argument("--step")
    c.add_argument("--exit-code", type=int)
    r = sub.add_parser("report", help="the periodic report, grouped by class")
    r.add_argument("--out", help="also write it here")
    r.add_argument("--no-save", action="store_true", help="print only; do not update reports/")
    sub.add_parser("seed", help="import the plan's seed incidents and the owed entry (idempotent)")
    sub.add_parser("check", help="check every line, incidents and resolution lines, against its schema")
    rs = sub.add_parser("resolve", help="a fixed line: --fix and at least one --ref")
    rs.add_argument("id")
    rs.add_argument("--fix", required=True)
    rs.add_argument("--ref", action="append", default=[], help="a commit sha, `PR <n>` or a file path (repeatable)")
    rs.add_argument("--cause")
    rs.add_argument("--prevention")
    vf = sub.add_parser("verify", help="a verified line: a later run with the same step PASS, or a test name")
    vf.add_argument("id")
    vf.add_argument("--evidence", required=True)
    ro = sub.add_parser("reopen", help="a reopened line")
    ro.add_argument("id")
    ro.add_argument("--reason", required=True)
    op = sub.add_parser("open", help="unresolved incidents (open, reopened), oldest first, with age and category")
    op.add_argument("--all", action="store_true", help="also fixed and verified ones (everything not closed)")
    st = sub.add_parser("status", help="counts by derived status")
    st.add_argument("--brief", action="store_true", help="one line")
    sy = sub.add_parser("sync", help="fixed lines from the Fixes-Incident trailers of a branch (idempotent)")
    sy.add_argument("--repo", required=True)
    sy.add_argument("--branch", default="origin/main")
    se = sub.add_parser("settle", help="verify on PASS, reopen on ERROR again (Hook B); never fails")
    se.add_argument("--source", required=True)
    se.add_argument("--run", required=True)
    se.add_argument("--pass", dest="passed", action="append", default=[])
    se.add_argument("--error", dest="errored", action="append", default=[])
    cm = sub.add_parser("check-msg", help="the commit-msg hook: refuse a Fixes-Incident id not in the log")
    cm.add_argument("file")
    a = ap.parse_args(argv)
    log = Path(a.log).expanduser() if a.log else log_path()
    if a.cmd in ("resolve", "verify", "reopen"):
        try:
            if a.cmd == "resolve":
                d = resolve(a.id, fix=a.fix, refs=a.ref, cause=a.cause, prevention=a.prevention, path=log)
            elif a.cmd == "verify":
                d = verify(a.id, evidence=a.evidence, path=log)
            else:
                d = reopen(a.id, reason=a.reason, path=log)
        except IncidentError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        lcs = lifecycles(read_lines(log)[0])
        print(f"{d['id']} {d['event']}: now {lcs[str(d['id'])].status}")
        return 0
    if a.cmd == "settle":
        if not a.log and disabled():
            return 0
        v, r2 = settle(source=a.source, run_id=a.run, passed=a.passed, errored={s: None for s in a.errored},
                       path=log)
        for iid in v:
            print(f"incident {iid} verified", file=sys.stderr)
        for iid in r2:
            print(f"incident {iid} reopened", file=sys.stderr)
        return 0
    if a.cmd == "sync":
        try:
            written, warnings = sync(Path(a.repo), a.branch, log)
        except IncidentError as e:
            print(f"sync: not done: {e}", file=sys.stderr)
            return 2
        for w in warnings:
            print(w, file=sys.stderr)
        print(f"sync: {len(written)} fixed line(s) written" + (f": {', '.join(written)}" if written else ""))
        return 0
    if a.cmd == "check-msg":
        msg = Path(a.file).read_text(encoding="utf-8", errors="replace")
        msg = "\n".join(x for x in msg.splitlines() if not x.startswith("#"))
        probs = check_message(msg, log)
        for p in probs:
            print(f"commit-msg: refused: {p}", file=sys.stderr)
        return 1 if probs else 0
    if a.cmd in ("open", "status"):
        lines, bad = read_lines(log)
        for b in bad:
            print(f"warning: {b}", file=sys.stderr)
        lcs = lifecycles(lines)
        if a.cmd == "status":
            print(status_brief(lcs))
            if not a.brief:
                for s, n in status_counts(lcs).items():
                    print(f"  {s}: {n}")
            return 0
        want = ("open", "reopened") + (("fixed", "verified") if a.all else ())
        rows = sorted((lc for lc in lcs.values() if lc.status in want), key=lambda lc: -(age_s(lc) or 0.0))
        for lc in rows:
            ag = age_s(lc)
            print(f"{lc.id}  {lc.status:<9} {str(lc.incident.get('category')):<9} "
                  f"{_span(ag) if ag is not None else '?':>8}  {str(lc.incident.get('what'))[:100]}")
        print(f"{len(rows)} incident(s) {'not closed' if a.all else 'unresolved'}; {status_brief(lcs)}")
        return 0
    if a.cmd == "capture":
        if not a.log and disabled():
            return 0
        cat = a.category if a.category in CATEGORIES else classify(a.classify or a.what)
        phase = a.phase if a.phase in PHASES else "gate"
        got = capture(source=a.source, phase=phase, what=a.what, category=cat, step=a.step, exit_code=a.exit_code,
                      path=log)
        if got:
            print(f"incident {got} recorded ({cat})", file=sys.stderr)
        return 0
    if a.cmd == "add":
        fields: JsonObj = {k: getattr(a, k) for k in ("phase", "category", "what", "time", "detected", "reporter",
                                                       "impact", "cause", "fix", "prevention", "recurs", "refs")}
        fields["time_lost_s"] = a.time_lost_s
        try:
            print(add(fields, log)["id"])
        except IncidentError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "seed":
        try:
            added = seed(log)
        except IncidentError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        print(f"seeded {len(added)}: {', '.join(added)}" if added else "nothing to seed: all present")
        return 0
    all_lines, bad = read_lines(log)
    entries = [o for o in all_lines if o.get("schema") == SCHEMA]
    if a.cmd == "check":
        print("\n".join(bad) if bad else f"OK: {len(entries)} incident(s) and {len(all_lines) - len(entries)} "
                                         f"resolution line(s) in {log}")
        return 1 if bad else 0
    text = report(entries, None, all_lines) if a.no_save else ""
    if not a.no_save:
        out = save_report(log)
        text = out.read_text(encoding="utf-8") if out is not None else report(entries, None, all_lines)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
