"""The incident log (A5, v0.1.8.1 step 16; docs/plans/INCIDENT_LOG_PLAN.md): process errors, never verdicts.

One JSON line per incident, schema custodes.incident/1, in ~/.cache/custodes/incidents/incidents.jsonl
($CUSTODES_INCIDENTS overrides; `off` records nothing), outside every checkout, like the timing ledger. It records errors of the process
that runs the checks (a job that did not run, a step killed or timed out, a budget refused), so that they can be
counted by class and the process redesigned where a cause recurs. A FAIL, an abstention or a planted fault caught
is a result, not an incident, and is never written here.

    {"schema": "custodes.incident/1", "id": "INC-YYYYMMDD-NN", "phase", "category", "what",
     optional: "time", "detected", "reporter", "impact", "cause", "fix", "prevention", "recurs", "refs",
               "time_lost_s", "draft", "source", "step", "run_id", "exit_code"}

Automatic records (the runner: a step ERROR, killed or TIMEOUT; tools/timed.sh: its own failures, a budget
refused, a command killed or not runnable) are drafts: `cause` and `prevention` stay empty until the integrating
session fills them. Writing an incident never raises into its caller and never changes an exit code
(`safe_add`). Every tenth incident writes a report to reports/ beside the log.

CLI (also tools/incidents.py):
    python -m custodes_cert.incidents add --phase P --category C --what TEXT [--cause ...] [...]
    python -m custodes_cert.incidents capture --source S --phase P (--category C | --classify TEXT) --what TEXT
                                              [--step ID] [--exit-code N]   (never fails: exit 0)
    python -m custodes_cert.incidents report [--out FILE] [--no-save]
    python -m custodes_cert.incidents seed       (the plan's seed incidents and the owed entry; idempotent)
    python -m custodes_cert.incidents check      (every line against the schema)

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
import sys
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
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
MST = _dt.timezone(_dt.timedelta(hours=-7), "MST")   # Arizona local time, no daylight saving
JsonObj = dict[str, object]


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


def now_mst() -> _dt.datetime:
    return _dt.datetime.now(MST).replace(microsecond=0)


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


def read(path: Path | None = None) -> tuple[list[JsonObj], list[str]]:
    """Every incident of the log, and one problem line per line that is not one (line number first)."""
    p = path or log_path()
    if not p.is_file():
        return [], []
    good: list[JsonObj] = []
    bad: list[str] = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d: object = json.loads(line)
        except ValueError as e:
            bad.append(f"line {n}: not JSON: {e}")
            continue
        probs = problems(d)
        if probs:
            bad.append(f"line {n}: " + "; ".join(probs))
        else:
            good.append({str(k): v for k, v in cast("dict[object, object]", d).items()})
    return good, bad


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
    """Append one incident (id and time assigned when absent); returns it. Raises IncidentError if it does not
    meet the schema or the log cannot be written. Every REPORT_EVERY-th incident writes a report."""
    log = path or log_path()
    with _locked(log):
        entries, _ = read(log)
        now = now_mst()
        d: JsonObj = {"schema": SCHEMA, "id": "", **{k: v for k, v in fields.items() if v is not None}}
        if not d.get("id"):
            d["id"] = next_id(entries, now.strftime("%Y%m%d"))
        elif any(e["id"] == d["id"] for e in entries):
            raise IncidentError(f"{d['id']} is already in the log")
        d.setdefault("time", now.isoformat())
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


def report(entries: Sequence[Mapping[str, object]], last: Mapping[str, Mapping[str, int]] | None = None) -> str:
    """The periodic report, grouped by class (INCIDENT_LOG_PLAN.md, "Periodic analysis"), as Markdown."""
    c = counts(entries)
    n = len(entries)
    lines = ["# Incident report (custodes.incident/1)", "",
             f"DRAFT. {n} incident(s) in the log; generated {now_mst().isoformat()} (Arizona time).", "",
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
              (", ".join(drafts) if drafts else "none") + ".", "",
              "Redesign proposals, each with pros, cons and alternatives, are added by the integrating session "
              "before approval.", ""]
    return "\n".join(lines)


def save_report(log: Path, total: int | None = None) -> Path | None:
    """Write the report for the log's current state to reports/report-NNNN.md and remember its counts for the
    next report's changes. Never raises (a report is a convenience, not a record)."""
    try:
        entries, _ = read(log)
        d = reports_dir(log)
        d.mkdir(parents=True, exist_ok=True)
        state = d / "last.json"
        last: object = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else None
        text = report(entries, cast("Mapping[str, Mapping[str, int]] | None", last))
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
    sub.add_parser("check", help="check every line against the schema")
    a = ap.parse_args(argv)
    log = Path(a.log).expanduser() if a.log else log_path()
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
    entries, bad = read(log)
    if a.cmd == "check":
        print("\n".join(bad) if bad else f"OK: {len(entries)} incident(s) in {log}")
        return 1 if bad else 0
    text = report(entries, None) if a.no_save else ""
    if not a.no_save:
        out = save_report(log)
        text = out.read_text(encoding="utf-8") if out is not None else report(entries, None)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
