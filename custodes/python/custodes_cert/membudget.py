"""Memory-budget scheduler for heavy jobs: several jobs at once, never more memory reserved than the pool holds.

Replaces the all-or-nothing heavy-job lock (`~/.custodes-heavy.lock`) without breaking it:

- A budget job holds that lock SHARED for its whole run. A legacy job holding it EXCLUSIVE (`flock` with no
  flags) still has the machine to itself: budget jobs wait for it, and it waits for them.
- Each job reserves `gb` gigabytes from a pool (`CUSTODES_POOL_GB`, default: the WSL allotment, the memory Linux sees rounded up to 4 GB) and
  runs under a cgroup cap of exactly that much (`systemd-run --user --scope -p MemoryMax`), so a wrong estimate
  kills the job (reported as killed, never as a verdict) and can never overcommit the machine.
- A reservation is taken from the timing ledger when not given: the largest peak of the series' last 5 completed
  runs plus 25 percent; a series with no recorded peak reserves the whole pool.
- Order: priority (critical, normal, low), then arrival. A waiter may overtake one ahead of it that does not fit
  yet, but only while that one has waited less than `BYPASS_S`, so a large job cannot be starved.
- State is one JSON file under `CUSTODES_BUDGET_DIR` (default `~/.cache/custodes/budget`), changed only under its
  own short file lock. Entries of dead processes (pid and start time checked) are dropped, so a crashed job frees
  its reservation.

CLI:
  python -m custodes_cert.membudget run [--gb N | --id ID [--variant V]] [--priority P] [--label L]
                                        [--wait-file F] -- COMMAND...
  python -m custodes_cert.membudget status
  python -m custodes_cert.membudget estimate ID [--variant V]

`run` exports CUSTODES_BUDGET_GB (the reservation in GB) to the command, and exits 2 with the named reason
"reservation refused" when the reservation is outside the pool; otherwise it returns the command's exit code.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO, cast

from . import timings

SCHEMA = "custodes.budget/1"
PRIORITIES = {"critical": 0, "normal": 1, "low": 2}
HEADROOM_GB = 0          # none (Sam, 17 Dec 2026: "I said 64"): the pool is the whole WSL allotment; each job's
                         # own MemoryMax cap still binds, and swap covers the memory the kernel keeps
ALLOT_STEP_GB = 4        # WSL allotments are set in whole GB; Linux sees about 1.2 GB less (kernel reserve)
MARGIN = 1.25            # reservation = measured peak x MARGIN
MIN_GB = 2
BYPASS_S = 900           # a waiter that does not fit may be overtaken for at most this long
BUDGET_ENV = "CUSTODES_BUDGET_GB"   # exported to the job: the gigabytes reserved for it
R_REFUSED = "reservation refused"    # `run` exits 2 with this reason; the command did not run


def budget_dir() -> Path:
    env = os.environ.get("CUSTODES_BUDGET_DIR")
    return Path(env) if env else Path.home() / ".cache" / "custodes" / "budget"


def heavy_lock_path() -> Path:
    env = os.environ.get("CUSTODES_HEAVY_LOCK")
    return Path(env) if env else Path.home() / ".custodes-heavy.lock"


def poll_s() -> float:
    return float(os.environ.get("CUSTODES_BUDGET_POLL", "2"))


def pool_gb() -> int:
    env = os.environ.get("CUSTODES_POOL_GB")
    if env:
        return int(env)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            seen = int(line.split()[1]) / (1024 * 1024)            # GB Linux sees (64 GB allotted -> 62.8)
            allot = -(-int(seen) // ALLOT_STEP_GB) * ALLOT_STEP_GB  # back to the allotment (64)
            return max(MIN_GB, allot - HEADROOM_GB)
    raise RuntimeError("cannot read MemTotal from /proc/meminfo")


def _start_time(pid: int) -> str | None:
    """The process start time from /proc (field 22), so a reused pid is not mistaken for the original."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


@dataclass
class Entry:
    id: str
    pid: int
    start: str
    gb: int
    prio: int
    since: int
    label: str

    def alive(self) -> bool:
        return _start_time(self.pid) == self.start


def _entry(obj: object) -> Entry | None:
    """One stored reservation, or None for a malformed one (dropped: the state file is advisory bookkeeping
    under its own lock, and a dropped entry can only free memory that the cgroup caps still bound)."""
    if not isinstance(obj, dict):
        return None
    d = cast("dict[str, object]", obj)
    i, pid, start, gb, prio, since, label = (d.get(k) for k in ("id", "pid", "start", "gb", "prio", "since", "label"))
    if not (isinstance(i, str) and isinstance(pid, int) and isinstance(start, str) and isinstance(gb, int)
            and isinstance(prio, int) and isinstance(since, int) and isinstance(label, str)):
        return None
    return Entry(i, pid, start, gb, prio, since, label)


@contextlib.contextmanager
def _state() -> Generator[dict[str, list[Entry]], None, None]:
    """Read, yield for change, and write back the state, under the state file's own exclusive lock."""
    d = budget_dir()
    d.mkdir(parents=True, exist_ok=True)
    with (d / "state.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            p = d / "state.json"
            raw: dict[str, object] = {}
            if p.is_file():
                try:
                    loaded: object = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        raw = cast("dict[str, object]", loaded)
                except json.JSONDecodeError:
                    raw = {}
            st: dict[str, list[Entry]] = {}
            for key in ("granted", "waiting"):
                items = raw.get(key, [])
                parsed = [_entry(e) for e in cast("list[object]", items)] if isinstance(items, list) else []
                st[key] = [e for e in parsed if e is not None and e.alive()]
            yield st
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"schema": SCHEMA, **{k: [vars(e) for e in v] for k, v in st.items()}},
                                      indent=1), encoding="utf-8")
            tmp.replace(p)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _ahead(w: Entry, me: Entry) -> bool:
    """`w` is ahead of `me` in line: higher priority (lower number), or the same priority and earlier."""
    return w.prio < me.prio or (w.prio == me.prio and w.since < me.since)


def _may_go(me: Entry, waiting: list[Entry], free: int, now: int) -> bool:
    """Whether `me` may be granted now: it fits, and no other waiter ahead of it either fits too (it goes first)
    or has waited at least BYPASS_S (it is no longer overtaken). The same decision as `mayGo` in
    lean/Custodes/Policy/Budget.lean, checked against the compiled Lean function in tests/test_membudget.py."""
    if me.gb > free:
        return False
    return not any(w.id != me.id and _ahead(w, me) and (w.gb <= free or max(0, now - w.since) >= BYPASS_S)
                   for w in waiting)


@contextlib.contextmanager
def reserve(gb: int, priority: str = "normal", label: str = "") -> Generator[float, None, None]:
    """Hold `gb` of the pool (and the legacy lock, shared) for the duration; yields the seconds waited."""
    pool = pool_gb()
    if gb < 1 or gb > pool:
        raise ValueError(f"reservation of {gb} GB is outside the pool (1 to {pool} GB)")
    if priority not in PRIORITIES:
        raise ValueError(f"unknown priority {priority!r} (one of {', '.join(PRIORITIES)})")
    t0 = time.monotonic()
    me = Entry(uuid.uuid4().hex, os.getpid(), _start_time(os.getpid()) or "", gb, PRIORITIES[priority],
               int(time.time()), label)
    lp = heavy_lock_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a") as legacy:
        fcntl.flock(legacy, fcntl.LOCK_SH)   # waits while a legacy job holds it exclusive
        try:
            with _state() as st:
                st["waiting"].append(me)
            granted = False
            try:
                while not granted:
                    with _state() as st:
                        used = sum(e.gb for e in st["granted"])
                        if _may_go(me, st["waiting"], max(0, pool - used), int(time.time())):
                            st["waiting"] = [e for e in st["waiting"] if e.id != me.id]
                            st["granted"].append(me)
                            granted = True
                    if not granted:
                        time.sleep(poll_s())
                yield time.monotonic() - t0
            finally:
                with _state() as st:
                    st["waiting"] = [e for e in st["waiting"] if e.id != me.id]
                    st["granted"] = [e for e in st["granted"] if e.id != me.id]
        finally:
            fcntl.flock(legacy, fcntl.LOCK_UN)


def estimate_gb(id_: str, variant: str = "", path: Path | None = None) -> tuple[int, str]:
    """(reservation, how it was chosen): the largest peak of the last 5 completed runs x MARGIN, else the pool."""
    rows = [r for r in timings.load(path) if r.get("kind") == "run" and r.get("id") == id_
            and r.get("variant") == variant and r.get("rc") in timings.COMPLETED and r.get("peak_kb")]
    peaks = [int(cast(int, r["peak_kb"])) for r in rows][-timings.WINDOW:]
    pool = pool_gb()
    if not peaks:
        return pool, "no recorded peak: whole pool"
    gb = max(MIN_GB, math.ceil(max(peaks) * MARGIN / (1024 * 1024)))
    return min(gb, pool), f"largest of {len(peaks)} recorded peak(s) {max(peaks) / 1048576:.1f} GB x {MARGIN}"


def capped(argv: list[str], gb: int) -> list[str]:
    """The command under a cgroup memory cap equal to its reservation (when systemd-run is available)."""
    if os.environ.get("CUSTODES_BUDGET_NOCAP") != "1" and shutil.which("systemd-run"):
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={gb}G", *argv]
    return argv


def status() -> str:
    with _state() as st:
        used = sum(e.gb for e in st["granted"])
        lines = [f"pool {pool_gb()} GB, reserved {used} GB, {len(st['granted'])} running, "
                 f"{len(st['waiting'])} waiting"]
        now = int(time.time())
        for k in ("granted", "waiting"):
            for e in sorted(st[k], key=lambda e: (e.prio, e.since)):
                prio = next(n for n, v in PRIORITIES.items() if v == e.prio)
                lines.append(f"  {k:8} {e.gb:>3} GB  {prio:8} {now - e.since:>7.0f} s  pid {e.pid}  {e.label}")
    return "\n".join(lines)


def _out(msg: str, stream: TextIO = sys.stderr) -> None:
    print(f"membudget: {msg}", file=stream, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m custodes_cert.membudget",
                                 description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="reserve memory, run COMMAND under that cap, release")
    r.add_argument("--gb", type=int)
    r.add_argument("--id", help="timing-ledger series to estimate the reservation from")
    r.add_argument("--variant", default="")
    r.add_argument("--priority", default="normal", choices=list(PRIORITIES))
    r.add_argument("--label", default="")
    r.add_argument("--wait-file", help="write the seconds waited here")
    r.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("status", help="pool, reservations and waiters")
    e = sub.add_parser("estimate", help="the reservation a series would get")
    e.add_argument("id")
    e.add_argument("--variant", default="")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(status())
        return 0
    if a.cmd == "estimate":
        gb, why = estimate_gb(a.id, a.variant)
        print(f"{a.id} [{a.variant or '-'}]: {gb} GB ({why})")
        return 0
    cmd = a.command[1:] if a.command[:1] == ["--"] else list(a.command)
    if not cmd:
        ap.error("run needs a command after --")
    if a.gb is not None:
        gb, why = a.gb, "given"
    elif a.id:
        gb, why = estimate_gb(a.id, a.variant)
    else:
        gb, why = pool_gb(), "no size and no series: whole pool"
    label = a.label or (a.id or cmd[0])
    _out(f"requesting {gb} GB ({why}), priority {a.priority}: {label}")
    try:
        with reserve(gb, a.priority, label) as waited:
            _out(f"granted {gb} GB after {waited:.1f} s")
            if a.wait_file:
                Path(a.wait_file).write_text(f"{waited:.3f}\n", encoding="utf-8")
            # the job learns its own reservation (G3 reads it before the cgroup memory.max to size nanoda's threads)
            env = {**os.environ, BUDGET_ENV: str(gb)}
            rc = subprocess.run(capped(cmd, gb), check=False, env=env).returncode
    except ValueError as e:   # a reservation outside the pool, or an unknown priority: refused, nothing ran
        _out(f"{R_REFUSED}: {e}")
        return 2
    if rc < 0 or rc == 137:
        _out(f"command killed (rc {rc}): the {gb} GB cap or a signal, not a verdict")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
