"""The memory-budget scheduler (python/custodes_cert/membudget.py): its grant decision against the compiled Lean
`mayGo` (lean/Custodes/Policy/Budget.lean), and its behaviour with real processes on a small pool."""
from __future__ import annotations

import fcntl
import itertools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import membudget, runner, timings  # noqa: E402
from custodes_cert.membudget import Entry  # noqa: E402

EXE_CANDIDATES = [os.environ.get("CUSTODES_BUDGET_EXE", ""),
                  str(REPO / "lean" / ".lake" / "build" / "bin" / "custodes-budget")]


def lean_exe() -> str:
    for c in EXE_CANDIDATES:
        if c and Path(c).is_file():
            return c
    # Until v0.1.9.1 no step built this program, so the comparison was skipped in every release and the suite passed.
    # The runner builds it with custodes-policy now: where that one exists, this one is missing by mistake.
    if (REPO / runner.POLICY_EXE).is_file():
        pytest.fail("custodes-policy is built and custodes-budget is not: the comparison with Lean cannot run "
                    "(lake build custodes-budget in lean/)")
    pytest.skip("custodes-budget is not built (lake build custodes-budget)")


@pytest.fixture
def pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CUSTODES_BUDGET_DIR", str(tmp_path / "budget"))
    monkeypatch.setenv("CUSTODES_HEAVY_LOCK", str(tmp_path / "heavy.lock"))
    monkeypatch.setenv("CUSTODES_POOL_GB", "4")
    monkeypatch.setenv("CUSTODES_BUDGET_POLL", "0.05")
    monkeypatch.setenv("CUSTODES_BUDGET_NOCAP", "1")
    return tmp_path


def job(i: int, gb: int, prio: int, since: int) -> Entry:
    return Entry(f"j{i}", 0, "", gb, prio, since, "")


# --- the decision against the compiled Lean function -------------------------------------------------------

def lean_line(free: int, now: int, bypass: int, me: tuple[int, int, int, int],
              ws: list[tuple[int, int, int, int]]) -> str:
    return " ".join(map(str, (free, now, bypass, *me))) + "".join(" ; " + " ".join(map(str, w)) for w in ws)


def py_decision(free: int, now: int, bypass: int, me: tuple[int, int, int, int],
                ws: list[tuple[int, int, int, int]], monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(membudget, "BYPASS_S", bypass)
    return "1" if membudget._may_go(job(*me), [job(*w) for w in ws], free, now) else "0"  # pyright: ignore[reportPrivateUsage]


def test_python_decision_equals_lean(monkeypatch: pytest.MonkeyPatch) -> None:
    exe = lean_exe()
    cases: list[tuple[int, int, int, tuple[int, int, int, int], list[tuple[int, int, int, int]]]] = []
    # exhaustive: one other waiter, plus `me` itself in the list (the Python list always holds the asker)
    for free, now, bypass, mg, mp, ms, wg, wp, ws_ in itertools.product(
            range(4), range(5), range(1, 4), range(4), range(3), range(3), range(4), range(3), range(5)):
        me = (0, mg, mp, ms)
        cases.append((free, now, bypass, me, [me, (1, wg, wp, ws_)]))
    rng = random.Random(20261217)
    for _ in range(20000):   # several waiters, shared ids allowed
        me = (rng.randrange(3), rng.randrange(5), rng.randrange(3), rng.randrange(6))
        ws = [me] + [(rng.randrange(4), rng.randrange(5), rng.randrange(3), rng.randrange(8))
                     for _ in range(rng.randrange(4))]
        cases.append((rng.randrange(6), rng.randrange(10), rng.randrange(1, 6), me, ws))
    text = "\n".join(lean_line(*c) for c in cases) + "\n"
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.split()
    assert len(out) == len(cases) and "E" not in out
    bad = [(c, o) for c, o in zip(cases, out) if py_decision(*c, monkeypatch=monkeypatch) != o]
    assert not bad, f"{len(bad)} of {len(cases)} disagree, first {bad[0]}"


def test_decision_properties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(membudget, "BYPASS_S", 10)
    me = job(0, 2, 1, 5)
    assert not membudget._may_go(me, [me], 1, 5)                                # does not fit  # pyright: ignore[reportPrivateUsage]
    assert membudget._may_go(me, [me, job(1, 3, 1, 1)], 2, 5)                  # bigger, earlier, young: overtaken  # pyright: ignore[reportPrivateUsage]
    assert not membudget._may_go(me, [me, job(1, 3, 1, 1)], 2, 11)             # aged past bypass: not overtaken  # pyright: ignore[reportPrivateUsage]
    assert not membudget._may_go(me, [me, job(1, 1, 1, 1)], 2, 5)             # earlier and fits: goes first  # pyright: ignore[reportPrivateUsage]
    assert not membudget._may_go(me, [me, job(1, 1, 0, 9)], 2, 9)             # higher priority and fits  # pyright: ignore[reportPrivateUsage]
    assert membudget._may_go(me, [me, job(1, 1, 2, 0)], 2, 5)                 # lower priority never blocks  # pyright: ignore[reportPrivateUsage]


# --- behaviour with real processes ------------------------------------------------------------------------

def start_job(tmp: Path, name: str, gb: int, secs: float, priority: str = "normal") -> subprocess.Popen[str]:
    mark = tmp / f"{name}.times"
    script = f"import time,pathlib;p=pathlib.Path({str(mark)!r});p.write_text(str(time.time()));" \
             f"time.sleep({secs});p.write_text(p.read_text()+' '+str(time.time()))"
    return subprocess.Popen([sys.executable, "-m", "custodes_cert.membudget", "run", "--gb", str(gb),
                             "--priority", priority, "--label", name, "--", sys.executable, "-c", script],
                            env={**os.environ, "PYTHONPATH": str(REPO / "python")}, text=True,
                            stderr=subprocess.PIPE)


def span(tmp: Path, name: str) -> tuple[float, float]:
    a, b = (tmp / f"{name}.times").read_text().split()
    return float(a), float(b)


def test_fitting_jobs_overlap_and_a_third_waits(pool: Path) -> None:
    ps = [start_job(pool, "a", 2, 1.0), start_job(pool, "b", 2, 1.0)]
    time.sleep(0.3)
    ps.append(start_job(pool, "c", 2, 0.2))
    for p in ps:
        assert p.wait(timeout=30) == 0
    (a0, a1), (b0, b1), (c0, _) = span(pool, "a"), span(pool, "b"), span(pool, "c")
    assert a0 < b1 and b0 < a1                  # a and b ran together (2 + 2 = pool of 4)
    assert c0 >= min(a1, b1) - 0.05             # c started only once one of them released


def test_legacy_exclusive_lock_and_budget_exclude_each_other(pool: Path) -> None:
    lockp = pool / "heavy.lock"
    with lockp.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)           # a legacy job holds the machine
        p = start_job(pool, "d", 1, 0.1)
        time.sleep(0.6)
        assert not (pool / "d.times").exists()  # the budget job waits
        fcntl.flock(f, fcntl.LOCK_UN)
    assert p.wait(timeout=30) == 0
    q = start_job(pool, "e", 1, 1.0)
    deadline = time.time() + 10
    while not (pool / "e.times").exists() and time.time() < deadline:
        time.sleep(0.05)
    with lockp.open("a") as f:                  # while a budget job runs, a legacy job cannot take the lock
        with pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert q.wait(timeout=30) == 0


def test_dead_reservation_is_reclaimed(pool: Path) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    d = pool / "budget"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"schema": membudget.SCHEMA, "waiting": [], "granted": [
        {"id": "x", "pid": dead.pid, "start": "1", "gb": 4, "prio": 1, "since": 0, "label": "crashed"}]}))
    p = start_job(pool, "f", 4, 0.1)
    assert p.wait(timeout=30) == 0              # the whole pool was free again


def test_reservation_outside_pool_refused(pool: Path) -> None:
    with pytest.raises(ValueError):
        with membudget.reserve(5):
            pass
    with pytest.raises(ValueError):
        with membudget.reserve(0):
            pass


def test_run_refusal_exits_2_with_its_reason_and_runs_nothing(pool: Path) -> None:
    mark = pool / "ran"
    r = subprocess.run([sys.executable, "-m", "custodes_cert.membudget", "run", "--gb", "9", "--",
                        "touch", str(mark)], env={**os.environ, "PYTHONPATH": str(REPO / "python")},
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2, r.stderr
    assert membudget.R_REFUSED in r.stderr and "Traceback" not in r.stderr
    assert not mark.exists()


def test_run_exports_the_reservation_to_the_job(pool: Path) -> None:
    out = pool / "gb"
    script = f"import os,pathlib;pathlib.Path({str(out)!r}).write_text(os.environ.get('CUSTODES_BUDGET_GB','unset'))"
    env = {k: v for k, v in os.environ.items() if k != membudget.BUDGET_ENV}
    r = subprocess.run([sys.executable, "-m", "custodes_cert.membudget", "run", "--gb", "3", "--",
                        sys.executable, "-c", script], env={**env, "PYTHONPATH": str(REPO / "python")},
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert out.read_text() == "3"


def test_estimate_from_the_timing_ledger(pool: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    led = pool / "ledger.jsonl"
    monkeypatch.setenv("CUSTODES_POOL_GB", "54")
    assert membudget.estimate_gb("g3", "", led)[0] == 54                     # no peak: whole pool
    for kb in (8 * 1048576, 12 * 1048576):
        timings.record(timings.Run("g3", "", 10, 0, peak_kb=kb), led)
    timings.record(timings.Run("g3", "", 10, -9, peak_kb=40 * 1048576), led)  # killed: not a measurement
    gb, why = membudget.estimate_gb("g3", "", led)
    assert gb == 15 and "12.0 GB" in why                                      # ceil(12 x 1.25)


def test_status_lists_reservations(pool: Path) -> None:
    with membudget.reserve(3, "critical", "ic4"):
        s = membudget.status()
    assert "reserved 3 GB" in s and "critical" in s and "ic4" in s
    assert "reserved 0 GB" in membudget.status()
