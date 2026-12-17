"""G3 path B: prefix selection and the coverage check on leanchecker --verbose output (no Lean needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from gates import g3_replay  # noqa: E402
from gates.common import GateError, Report  # noqa: E402


def test_top_prefixes_cover_each_module_once() -> None:
    mods = ["Custodes", "Custodes.Topology.HP2", "Custodes.Topology.HP2.Chunk1", "Custodes.LinAlg",
            "Other.A", "Other.AB"]
    # Other.A does not prefix Other.AB (name components, not characters)
    assert g3_replay.top_prefixes(mods) == ["Custodes", "Other.A", "Other.AB"]
    assert g3_replay.top_prefixes(["X.Y", "X.Y"]) == ["X.Y"]


def test_replayed_reads_verbose_lines() -> None:
    out = "replaying A\nreplaying A.B\nsomething else\nreplaying G3OleanRoot with --fresh\n"
    assert g3_replay.replayed(out) == {"A", "A.B", "G3OleanRoot"}


def run_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rc: int, out: str,
              modules: list[str]) -> tuple[Report, list[list[str]]]:
    calls: list[list[str]] = []

    def fake(host: Path, targets: list[str], lp: str, fresh: bool, cwd: Path) -> tuple[int, str, float]:
        calls.append(targets)
        return rc, out, 1.0

    def fake_lp(host: Path, extra: Path | None) -> str:
        return "LP"

    monkeypatch.setattr(g3_replay, "lean_path", fake_lp)
    monkeypatch.setattr(g3_replay, "leanchecker_olean", fake)
    rep = Report("G3")
    g3_replay.check_olean("u", tmp_path, modules, None, False, rep, tmp_path)
    return rep, calls


def test_one_call_on_prefixes_and_full_coverage_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rep, calls = run_check(monkeypatch, tmp_path, 0, "replaying A\nreplaying A.B\nreplaying A.C\n", ["A", "A.B"])
    assert calls == [["A"]]
    assert not rep.findings
    assert any("1 module(s) beyond the unit" in n for n in rep.notes)


def test_module_not_replayed_is_a_finding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rep, _ = run_check(monkeypatch, tmp_path, 0, "replaying A\n", ["A", "B"])
    assert any("did not replay 1 module(s) of the unit: B" in f for f in rep.findings)


def test_killed_run_is_not_called_a_kernel_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rep, _ = run_check(monkeypatch, tmp_path, -9, "", ["A"])
    assert any("killed by signal 9" in f and "not a kernel verdict" in f for f in rep.findings)


def test_rejection_is_a_finding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rep, _ = run_check(monkeypatch, tmp_path, 1, "leanchecker found a problem in A", ["A"])
    assert any("rc 1" in f and "found a problem in A" in f for f in rep.findings)


def test_refuses_empty_or_invalid_targets(tmp_path: Path) -> None:
    with pytest.raises(GateError):
        g3_replay.leanchecker_olean(tmp_path, [], "LP", False, tmp_path)
    with pytest.raises(GateError):
        g3_replay.leanchecker_olean(tmp_path, ["A", "B"], "LP", True, tmp_path)
    with pytest.raises(GateError):
        g3_replay.leanchecker_olean(tmp_path, ["A; rm -rf /"], "LP", False, tmp_path)
