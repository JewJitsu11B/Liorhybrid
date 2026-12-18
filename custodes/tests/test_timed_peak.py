"""tools/timed.sh records the peak of every process the command started, orphans included, and stops them."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TIMED = ROOT / "tools" / "timed.sh"


def _scope_ok() -> bool:
    if not shutil.which("systemd-run"):
        return False
    r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _scope_ok(), reason="needs a systemd user session for cgroup scopes")


def test_orphan_peak_counted_and_orphan_stopped(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    marker = tmp_path / "orphan_alive"
    child = (
        "import pathlib, time; a = bytearray(200 << 20); "
        f"[(pathlib.Path({str(marker)!r}).write_text(str(i)), time.sleep(0.2)) for i in range(100)]"
    )
    # The parent exits at once and leaves a 200 MB child behind, as `timeout` leaves `lean` behind `lake`.
    cmd = f"{sys.executable} -c {child!r} & sleep 1; exit 0"
    env = dict(os.environ, CUSTODES_TIMINGS=str(ledger), CUSTODES_PYTHON=sys.executable)
    r = subprocess.run([str(TIMED), "test-timed-peak", "--", "bash", "-c", cmd],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    rec = json.loads(ledger.read_text().splitlines()[-1])
    peak_kb = rec.get("peak_kb")
    assert isinstance(peak_kb, int) and peak_kb >= 190_000, (peak_kb, r.stdout)
    # the orphan was stopped: its marker stops advancing
    before = marker.read_text() if marker.exists() else ""
    time.sleep(1.0)
    after = marker.read_text() if marker.exists() else ""
    assert before == after
