"""The advanced self-test runs the gates on the real targets in lanes side by side.

A fake gate run stands in for run_gates.py, so no Lean is needed: it records when each target starts and
ends. The lanes must overlap (liorhybrid starts before custodes ends), keep their own order (physcheck after
custodes), and every target must be reported exactly once.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # tools.* as a namespace package, as tests/test_beartype_claw.py does

from tools import selftest_advanced as sa  # noqa: E402


@pytest.mark.parametrize("fault", ["a G2 fixture", "a paper", "a gate"])
def test_a_gate_on_a_planted_fault_signs_nothing(fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Until v0.1.9.1 the G2 run on tools/fixtures/g2_fail_partial left its audit in the receipt store, signed with the key of
    the machine: an overlay and the checkout both have the signer list, and the gates sign what they compute."""
    o = tmp_path / "overlay" / "c"
    (o / "gates").mkdir(parents=True)
    (o / "p.tex").write_text("text", encoding="utf-8")
    (o / "gates" / "gates.toml").write_text('[[gate]]\nid = "G1"\n', encoding="utf-8")
    seen: list[dict[str, str]] = []

    def overlay(root: Path, full: bool) -> Path:
        return o

    def sh(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: float = 3600) -> tuple[int, str, float]:
        seen.append(env or {})
        return 1, "", 0.0
    monkeypatch.setattr(sa, "overlay", overlay)
    monkeypatch.setattr(sa, "sh", sh)
    if fault == "a G2 fixture":
        sa.b_case_partial(REPO)
    elif fault == "a paper":
        sa.b_paper_g4(REPO, {"id": "x", "file": "p.tex", "find": "text", "replace": "", "expect": "x"})
    else:
        sa.b_gate(REPO, {"id": "x", "gate": "G1", "file": "gates/g1_tokens.py", "whole": "", "expect": "x"})
    assert [(e.get("CUSTODES_COLD"), e.get("CUSTODES_RECEIPT_WRITE")) for e in seen] == [("1", "0")]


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
