"""The timing ledger (python/custodes_cert/timings.py), its runner hook and tools/timed.sh."""
from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import runner, timings  # noqa: E402
from custodes_cert.timings import Run  # noqa: E402


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = tmp_path / "t" / "ledger.jsonl"
    monkeypatch.setenv("CUSTODES_TIMINGS", str(p))
    return p


def runs(path: Path, kind: str = "run") -> list[dict[str, object]]:
    return [r for r in timings.load(path) if r["kind"] == kind]


def test_average_is_last_five_completed_runs(ledger: Path) -> None:
    for s in (100, 1, 2, 3, 4, 5):
        timings.record(Run("g0", "", s, 0))
    assert timings.estimate("g0") == (3.0, 5)          # 100 has left the window
    timings.record(Run("g0", "", 999, -9))              # killed: kept, never averaged
    timings.record(Run("g0", "", 999, 2))               # errored: kept, never averaged
    timings.record(Run("g0", "", 6, 1))                 # a reject ran in full: averaged
    assert timings.estimate("g0") == (4.0, 5)
    assert len(runs(ledger)) == 9


def test_unseen_series_has_no_estimate(ledger: Path) -> None:
    assert timings.estimate("nothing") == (None, 0)


def test_lock_wait_is_not_run_time(ledger: Path) -> None:
    timings.record(Run("g3", "", 10, 0, wait_s=3000))
    assert timings.estimate("g3") == (10.0, 1)
    assert runs(ledger)[0]["wait_s"] == 3000


def test_checkpoint_every_tenth_completed_run(ledger: Path) -> None:
    for _ in range(9):
        timings.record(Run("g2", "", 10, 0))
    timings.record(Run("g2", "", 50, -9))               # not completed: does not count toward 10
    assert runs(ledger, "checkpoint") == []
    w = timings.record(Run("g2", "", 10, 0))            # 10th completed
    assert [r["kind"] for r in w] == ["run", "checkpoint"]
    for _ in range(10):
        timings.record(Run("g2", "", 5, 0))
    cps = runs(ledger, "checkpoint")
    assert [c["n"] for c in cps] == [10, 20]
    assert (cps[0]["avg5"], cps[0]["change_pct"]) == (10.0, None)
    assert (cps[1]["avg5"], cps[1]["median10"], cps[1]["min10"], cps[1]["max10"]) == (5.0, 5.0, 5.0, 5.0)
    assert cps[1]["change_pct"] == -50.0


def test_variants_are_separate_series(ledger: Path) -> None:
    timings.record(Run("g3", "", 100, 0))
    timings.record(Run("g3", "release", 2000, 0))
    assert timings.estimate("g3") == (100.0, 1)
    assert timings.estimate("g3", "release") == (2000.0, 1)
    assert timings.series(timings.load()) == [("g3", ""), ("g3", "release")]


def _writer(path: str, k: int) -> None:
    os.environ["CUSTODES_TIMINGS"] = path
    for _ in range(25):
        timings.record(Run("par", "", float(k), 0))


def test_concurrent_writers_do_not_interleave(ledger: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    ps = [ctx.Process(target=_writer, args=(str(ledger), k)) for k in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert all(json.loads(x)["schema"] == timings.SCHEMA for x in lines)      # no torn line
    assert len(runs(ledger)) == 100
    assert [c["n"] for c in runs(ledger, "checkpoint")] == list(range(10, 101, 10))


def test_failure_to_record_never_raises(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "dir").mkdir()
    timings.safe_record(Run("x", "", 1, 0), tmp_path / "dir")                  # a directory is not a ledger
    assert "timings: not recorded" in capsys.readouterr().err


def test_torn_and_foreign_lines_are_skipped(ledger: Path) -> None:
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"schema":"other"}\n{"broken\n', encoding="utf-8")
    timings.record(Run("g1", "", 2, 0))
    assert timings.estimate("g1") == (2.0, 1)


def test_report_and_trend(ledger: Path) -> None:
    for s in [20.0] * 10 + [10.0] * 10:
        timings.record(Run("g4", "", s, 0))
    rep = timings.report()
    assert "g4" in rep and "-50.0%" in rep
    csv = timings.trend_csv("g4").splitlines()
    assert csv[0].startswith("n,time,avg5") and len(csv) == 3


def test_runner_hook_records_each_step_but_skip(ledger: Path) -> None:
    outs = [runner.StepOutcome("g0", "PASS", 1.5, 0, "", None, []),
            runner.StepOutcome("g3", "FAIL", 2.5, 1, "", None, []),
            runner.StepOutcome("g8", "ERROR", 0.5, 2, "", None, []),
            runner.StepOutcome("g9", "SKIP", 0.0, None, "", None, [])]
    runner._record_timings(outs, True, 4, "r1")  # pyright: ignore[reportPrivateUsage]
    got = [(r["id"], r["variant"], r["rc"]) for r in runs(ledger)]
    assert got == [("step:g0", "release,jobs=4", 0), ("step:g3", "release,jobs=4", 1),
                   ("step:g8", "release,jobs=4", 2)]


@pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="needs /usr/bin/time")
def test_timed_wrapper_keeps_exit_code_and_records(ledger: Path) -> None:
    env = {**os.environ, "CUSTODES_PYTHON": sys.executable}
    r = subprocess.run(["bash", str(REPO / "tools" / "timed.sh"), "wrap", "--variant", "v", "--",
                        "sh", "-c", "exit 3"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 3, r.stdout + r.stderr
    [row] = runs(ledger)
    assert (row["id"], row["variant"], row["rc"]) == ("wrap", "v", 3)
    assert "timed: wrap [v]" in r.stdout


@pytest.mark.skipif(not Path("/usr/bin/time").exists(), reason="needs /usr/bin/time")
def test_timed_wrapper_budget_records_wait_apart(ledger: Path, tmp_path: Path) -> None:
    env = {**os.environ, "CUSTODES_PYTHON": sys.executable, "CUSTODES_BUDGET_DIR": str(tmp_path / "b"),
           "CUSTODES_HEAVY_LOCK": str(tmp_path / "h.lock"), "CUSTODES_POOL_GB": "4", "CUSTODES_BUDGET_NOCAP": "1",
           "CUSTODES_BUDGET_POLL": "0.05"}
    r = subprocess.run(["bash", str(REPO / "tools" / "timed.sh"), "bud", "--budget", "2", "--priority", "critical",
                        "--", "sh", "-c", "exit 1"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 1, r.stdout + r.stderr
    [row] = runs(ledger)
    assert (row["id"], row["rc"]) == ("bud", 1)
    assert "granted 2 GB" in r.stderr
    bad = subprocess.run(["bash", str(REPO / "tools" / "timed.sh"), "x", "--budget", "2", "--lock", "--", "true"],
                         capture_output=True, text=True, env=env, check=False)
    assert bad.returncode == 2 and "replaces --lock" in bad.stderr
