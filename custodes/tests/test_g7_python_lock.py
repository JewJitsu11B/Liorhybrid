"""Pinning audit item 4: G7 compares the whole installed distribution set with tools/requirements-lock.txt by name
and version, not only the direct pins (gates/g7_pins.py, python_lock_checks).

The unit tests feed a synthetic installed set, so they do not depend on the venv; the fixture tests run the gate
on the G0 cases gates/fixtures/g7/*python_lock* in the venv that runs them.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_g7_python_lock.py -q
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from gates import g7_pins  # noqa: E402
from gates.common import GateError, Report, load_target  # noqa: E402

LOCK = "# comment\n\nalpha==1.0 --hash=sha256:00\nTyping_Extensions==4.16.0 --hash=sha256:11\n"


def _check(tmp_path: Path, have: dict[str, str], extra: list[str] | None = None) -> list[str]:
    lock = tmp_path / "lock.txt"
    lock.write_text(LOCK, encoding="utf-8")
    rep = Report("G7")
    g7_pins.python_lock_checks(rep, lock, have, extra or [])
    return rep.findings


def test_equal_sets_pass_and_names_are_normalized(tmp_path: Path) -> None:
    assert _check(tmp_path, {"alpha": "1.0", "typing-extensions": "4.16.0"}) == []


def test_drifted_version_fails(tmp_path: Path) -> None:
    f = _check(tmp_path, {"alpha": "1.1", "typing-extensions": "4.16.0"})
    assert f == ["python lock: alpha 1.1 installed, lock 1.0"]


def test_extra_package_fails_unless_allowed(tmp_path: Path) -> None:
    have = {"alpha": "1.0", "typing-extensions": "4.16.0", "evil": "6.6.6"}
    assert _check(tmp_path, have) == ["python lock: evil 6.6.6 installed, not in the lock"]
    assert _check(tmp_path, have, ["Evil"]) == []


def test_missing_package_fails(tmp_path: Path) -> None:
    f = _check(tmp_path, {"alpha": "1.0"})
    assert f == ["python lock: typing-extensions 4.16.0 is in the lock but not installed"]


def test_missing_lock_file_fails(tmp_path: Path) -> None:
    rep = Report("G7")
    g7_pins.python_lock_checks(rep, tmp_path / "nope.txt", {}, [])
    assert rep.findings and "does not exist" in rep.findings[0]


def test_malformed_lock_line_is_an_error(tmp_path: Path) -> None:
    p = tmp_path / "lock.txt"
    p.write_text("alpha>=1.0\n", encoding="utf-8")
    with pytest.raises(GateError):
        g7_pins.read_lock(p)


def test_real_lock_parses() -> None:
    lock = g7_pins.read_lock(REPO / "tools" / "requirements-lock.txt")
    assert len(lock) >= 54 and lock["sympy"] == "1.14.0"


@pytest.mark.parametrize("case,code", [("pass_python_lock", 0), ("fail_python_lock_drift", 1),
                                       ("fail_python_lock_extra", 1)])
def test_g0_fixtures(case: str, code: int) -> None:
    d = REPO / "gates" / "fixtures" / "g7" / case
    r = subprocess.run([sys.executable, str(REPO / "gates" / "g7_pins.py"), "--target", str(d / "target.toml")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == code, r.stdout + r.stderr
    for line in (d / "expect").read_text(encoding="utf-8").splitlines()[1:]:
        assert line in r.stdout, (line, r.stdout[-2000:])


def test_targets_name_the_lock() -> None:
    for t in ("custodes", "liorhybrid"):
        cfg = load_target(REPO / "targets" / f"{t}.toml")
        assert cfg.rel_to_cfg(cfg.cfg["python"]["lock"]) == (REPO / "tools" / "requirements-lock.txt").resolve()
