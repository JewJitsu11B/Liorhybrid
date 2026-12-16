"""The advanced self-test runs the gates on the real targets in lanes side by side.

A fake gate run stands in for run_gates.py, so no Lean is needed: it records when each target starts and
ends. The lanes must overlap (liorhybrid starts before custodes ends), keep their own order (physcheck after
custodes), and every target must be reported exactly once.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # tools.* as a namespace package, as tests/test_beartype_claw.py does

from tools import selftest_advanced as sa  # noqa: E402


def test_every_target_is_in_exactly_one_lane() -> None:
    in_lanes = [t for lane in sa.GATE_LANES for t in lane]
    assert sorted(in_lanes) == sorted(t for t, _ in sa.GATE_TARGETS)
    assert len(in_lanes) == len(set(in_lanes))


def test_lanes_run_side_by_side_and_keep_their_order() -> None:
    """Overlap is shown by a handshake, not by timing: custodes waits until liorhybrid has started. If the
    lanes ran one after the other, liorhybrid could not start until custodes had finished and the wait
    would time out, so a busy machine cannot fake or break the result."""
    log: list[tuple[str, str]] = []
    lock = threading.Lock()
    lior_started = threading.Event()
    overlapped: list[bool] = []

    def fake(tgt: str) -> sa.GateRun:
        with lock:
            log.append(("start", tgt))
        if tgt == "liorhybrid":
            lior_started.set()
        if tgt == "custodes":
            overlapped.append(lior_started.wait(timeout=30))
        with lock:
            log.append(("end", tgt))
        return (0 if tgt != "liorhybrid" else 1, f"out {tgt}", 0.3)

    res = sa.gates_on_targets(fake)
    assert res == {"custodes": (0, "out custodes", 0.3), "physcheck": (0, "out physcheck", 0.3),
                   "liorhybrid": (1, "out liorhybrid", 0.3)}
    assert overlapped == [True], "the lanes did not overlap"
    assert log.index(("start", "physcheck")) > log.index(("end", "custodes")), "physcheck must follow custodes"
