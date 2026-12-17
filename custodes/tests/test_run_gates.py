"""run_gates.py refuses what the release policy refuses: a target with no gates or an unknown gate id, a
run in which nothing but G0 ran, and it keeps a waived G8 as WAIVED, never PASS."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_gates  # noqa: E402

Row = tuple[str, int, float, str]


def fake_pass(label: str, cmd: list[str]) -> Row:
    return label, 0, 0.0, "PASS"


def target(tmp: Path, gates: str) -> str:
    p = tmp / "t.toml"
    p.write_text(f"gates = {gates}\n", encoding="utf-8")
    return str(p)


def go(tmp: Path, monkeypatch: pytest.MonkeyPatch, gates: str, *extra: str) -> int:
    monkeypatch.setattr(run_gates, "run", fake_pass)
    monkeypatch.setattr(sys, "argv", ["run_gates.py", "--report-dir", str(tmp / "rep"), *extra, target(tmp, gates)])
    return run_gates.main()


def test_declared_gates_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert go(tmp_path, monkeypatch, '["G1", "G2"]') == 0
    assert "ALL DECLARED GATES PASS" in capsys.readouterr().out


def test_no_gates_declared_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    assert go(tmp_path, monkeypatch, "[]") == 1
    assert "declares no gates" in capsys.readouterr().out


def test_unknown_gate_id_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    assert go(tmp_path, monkeypatch, '["G1", "G9"]') == 1    # G9 was renumbered to G8 and is not a target gate
    assert "unknown gate id(s) ['G9']" in capsys.readouterr().out


def test_nothing_checked_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    def only_g0_passes(label: str, cmd: list[str]) -> Row:      # every gate after G0 comes back SKIP, code 0
        return (label, 0, 0.0, "PASS") if label.startswith("G0") else (label, 0, 0.0, "SKIP")
    monkeypatch.setattr(sys, "argv", ["run_gates.py", "--report-dir", str(tmp_path / "rep"),
                                      target(tmp_path, '["G1"]')])
    monkeypatch.setattr(run_gates, "run", only_g0_passes)
    assert run_gates.main() == 1
    assert "nothing was checked" in capsys.readouterr().out


def test_waived_g8_is_kept_as_waived() -> None:
    code = "print('WAIVED G8: x'); print('WAIVERS G8: 1 violation(s) waived, not passed')"
    assert run_gates.run("G8", [sys.executable, "-c", code])[3] == "WAIVED"
    assert run_gates.run("G8", [sys.executable, "-c", "print('GATE G8 PASS')"])[3] == "PASS"
    assert run_gates.run("G8", [sys.executable, "-c", "import sys; sys.exit(1)"])[3] == "REJECT"


def test_no_waivers_reaches_g8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def spy(label: str, cmd: list[str]) -> Row:
        seen.append(cmd)
        return label, 0, 0.0, "PASS"
    (tmp_path / "toolcerts").mkdir()
    (tmp_path / "toolcerts" / "a.toolcert.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_gates, "run", spy)
    run_gates.g8_rows(tmp_path, no_waivers=True)
    run_gates.g8_rows(tmp_path)
    assert "--no-waivers" in seen[0] and "--no-waivers" not in seen[1]
