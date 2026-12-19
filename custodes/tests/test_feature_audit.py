"""tools/audit/feature_audit.py: FEATURES_AND_FIXTURES.md is generated from the repository and must not drift."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "audit" / "feature_audit.py"
COMMITTED = ROOT / "FEATURES_AND_FIXTURES.md"


def _check(out: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(ROOT), "--out", str(out), "--check"],
                          capture_output=True, text=True, env=env, timeout=900)


def test_committed_audit_is_current() -> None:
    r = _check(COMMITTED)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "is current" in r.stdout


def test_check_refuses_a_hand_edited_count(tmp_path: Path) -> None:
    text = COMMITTED.read_text(encoding="utf-8")
    m = re.search(r"\*\*Total:\*\* (\d+)", text)
    assert m is not None
    edited = text[: m.start(1)] + str(int(m.group(1)) + 1) + text[m.end(1):]
    copy = tmp_path / "FEATURES_AND_FIXTURES.md"
    copy.write_text(edited, encoding="utf-8")
    r = _check(copy)
    assert r.returncode == 1, r.stdout
    assert "is stale" in r.stderr


def test_check_refuses_a_missing_file(tmp_path: Path) -> None:
    r = _check(tmp_path / "absent.md")
    assert r.returncode == 1
