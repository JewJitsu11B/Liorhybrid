"""Timing ledger: how long each test, gate and build takes, for estimates and for trend analysis.

Every timed run appends one row to a JSON Lines ledger outside the checkout (`$CUSTODES_TIMINGS`, default
`~/.cache/custodes/timings/ledger.jsonl`), shared by every worktree on the machine. A series is one test id plus a
variant (for example `g3` with variant `release`, or `g0` with `jobs=4`), so averages compare like with like.

- Run time and lock wait are separate fields. The estimate uses run time only; a queue is not a test's cost.
- The estimate is the mean run time of the last 5 completed runs of the series (rc 0 or 1: a gate that rejects
  still ran in full). Killed, timed-out and errored runs are kept in the ledger but never enter the average.
- Every 10th completed run of a series appends a checkpoint row: the 5-run average at that point, the median, min
  and max of the last 10, and the change from the previous checkpoint. Checkpoints are the trend line.
- Recording never changes a verdict: a ledger that cannot be written is reported on stderr and skipped.

CLI: python -m custodes_cert.timings {record|estimate|report|trend} ...  (see --help)."""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import json
import os
import statistics
import sys
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO, cast

SCHEMA = "custodes.timing/1"
WINDOW = 5            # runs in the estimate
CHECKPOINT_EVERY = 10  # completed runs between checkpoint rows
COMPLETED = (0, 1)     # exit codes of a run that ran in full (pass or reject)


def ledger_path() -> Path:
    env = os.environ.get("CUSTODES_TIMINGS")
    return Path(env) if env else Path.home() / ".cache" / "custodes" / "timings" / "ledger.jsonl"


@dataclass(frozen=True)
class Run:
    id: str
    variant: str
    seconds: float
    rc: int
    wait_s: float = 0.0
    peak_kb: int | None = None
    commit: str = ""
    branch: str = ""
    host: str = ""
    note: str = ""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@contextlib.contextmanager
def _locked(path: Path) -> Generator[TextIO, None, None]:
    """Open the ledger for read and append under an exclusive lock, so concurrent writers cannot interleave."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _rows(text: str) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj: object = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn or foreign line is skipped, never fatal
        if isinstance(obj, dict):
            d = cast("dict[str, object]", obj)
            if d.get("schema") == SCHEMA:
                out.append(d)
    return out


def load(path: Path | None = None) -> list[dict[str, object]]:
    p = path or ledger_path()
    return _rows(p.read_text(encoding="utf-8")) if p.is_file() else []


def _completed(rows: list[dict[str, object]], id_: str, variant: str) -> list[float]:
    return [float(cast(float, r["seconds"])) for r in rows
            if r.get("kind") == "run" and r.get("id") == id_ and r.get("variant") == variant
            and r.get("rc") in COMPLETED]


def _checkpoints(rows: list[dict[str, object]], id_: str, variant: str) -> list[dict[str, object]]:
    return [r for r in rows if r.get("kind") == "checkpoint" and r.get("id") == id_ and r.get("variant") == variant]


def average(times: list[float]) -> float | None:
    last = times[-WINDOW:]
    return round(statistics.fmean(last), 3) if last else None


def record(run: Run, path: Path | None = None) -> list[dict[str, object]]:
    """Append the run (and a checkpoint row when this is the series' 10th, 20th, ... completed run).
    Returns the rows written."""
    p = path or ledger_path()
    row: dict[str, object] = {"schema": SCHEMA, "kind": "run", "time": _now(), "id": run.id, "variant": run.variant,
                              "seconds": round(run.seconds, 3), "rc": run.rc, "wait_s": round(run.wait_s, 3),
                              "peak_kb": run.peak_kb, "commit": run.commit, "branch": run.branch,
                              "host": run.host or os.uname().nodename, "note": run.note}
    written = [row]
    with _locked(p) as f:
        rows = _rows(f.read()) + [row]
        done = _completed(rows, run.id, run.variant)
        if run.rc in COMPLETED and len(done) % CHECKPOINT_EVERY == 0:
            last10 = done[-CHECKPOINT_EVERY:]
            prev = _checkpoints(rows, run.id, run.variant)
            avg = average(done)
            prev_avg = cast("float | None", prev[-1]["avg5"]) if prev else None
            change = round(100.0 * (avg - prev_avg) / prev_avg, 1) if avg is not None and prev_avg else None
            written.append({"schema": SCHEMA, "kind": "checkpoint", "time": row["time"], "id": run.id,
                            "variant": run.variant, "n": len(done), "avg5": avg,
                            "median10": round(statistics.median(last10), 3), "min10": round(min(last10), 3),
                            "max10": round(max(last10), 3), "change_pct": change, "commit": run.commit})
        f.seek(0, os.SEEK_END)
        f.write("".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in written))
        f.flush()
    return written


def safe_record(run: Run, path: Path | None = None) -> None:
    """record(), but a failure is reported and swallowed: timing never changes a verdict."""
    try:
        record(run, path)
    except Exception as e:  # noqa: BLE001  (the ledger is advisory; any failure must not reach the caller)
        print(f"timings: not recorded ({type(e).__name__}: {e})", file=sys.stderr)


def estimate(id_: str, variant: str = "", path: Path | None = None) -> tuple[float | None, int]:
    """(5-run average of run time, number of runs it rests on), or (None, 0) for an unseen series."""
    done = _completed(load(path), id_, variant)
    return average(done), min(len(done), WINDOW)


def series(rows: list[dict[str, object]]) -> list[tuple[str, str]]:
    return sorted({(str(r["id"]), str(r["variant"])) for r in rows if r.get("kind") == "run"})


def report(path: Path | None = None) -> str:
    rows = load(path)
    lines = [f"{'test':28} {'variant':12} {'runs':>5} {'avg5 s':>9} {'last s':>9} {'wait avg5 s':>12} "
             f"{'ckpts':>5} {'trend':>8}"]
    for id_, var in series(rows):
        runs = [r for r in rows if r.get("kind") == "run" and r.get("id") == id_ and r.get("variant") == var]
        done = _completed(rows, id_, var)
        waits = [float(cast(float, r["wait_s"])) for r in runs if r.get("rc") in COMPLETED][-WINDOW:]
        cps = _checkpoints(rows, id_, var)
        trend = ""
        if len(cps) >= 2:
            a, b = cast(float, cps[0]["avg5"]), cast(float, cps[-1]["avg5"])
            trend = f"{100.0 * (b - a) / a:+.1f}%" if a else ""
        avg = average(done)
        lines.append(f"{id_:28} {var or '-':12} {len(runs):>5} {avg if avg is not None else '-':>9} "
                     f"{float(cast(float, runs[-1]['seconds'])):>9.1f} "
                     f"{round(statistics.fmean(waits), 1) if waits else '-':>12} {len(cps):>5} {trend:>8}")
    return "\n".join(lines)


def trend_csv(id_: str, variant: str = "", path: Path | None = None) -> str:
    cps = _checkpoints(load(path), id_, variant)
    out = ["n,time,avg5,median10,min10,max10,change_pct,commit"]
    out += [",".join(str(c.get(k, "")) for k in ("n", "time", "avg5", "median10", "min10", "max10", "change_pct",
                                                    "commit")) for c in cps]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.timings", description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="append one run")
    r.add_argument("id")
    r.add_argument("--variant", default="")
    r.add_argument("--seconds", type=float, required=True)
    r.add_argument("--rc", type=int, required=True)
    r.add_argument("--wait", type=float, default=0.0)
    r.add_argument("--peak-kb", type=int)
    r.add_argument("--commit", default="")
    r.add_argument("--branch", default="")
    r.add_argument("--note", default="")
    e = sub.add_parser("estimate", help="5-run average run time of a series")
    e.add_argument("id")
    e.add_argument("--variant", default="")
    sub.add_parser("report", help="one line per series: runs, average, last, lock wait, checkpoints, trend")
    t = sub.add_parser("trend", help="checkpoint rows of one series as CSV")
    t.add_argument("id")
    t.add_argument("--variant", default="")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        safe_record(Run(a.id, a.variant, a.seconds, a.rc, a.wait, a.peak_kb, a.commit, a.branch, note=a.note))
    elif a.cmd == "estimate":
        avg, n = estimate(a.id, a.variant)
        print(f"{a.id} [{a.variant or '-'}]: " + (f"{avg} s (average of {n} run(s))" if avg is not None
                                                  else "no completed runs yet"))
    elif a.cmd == "report":
        print(report())
    else:
        print(trend_csv(a.id, a.variant))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
