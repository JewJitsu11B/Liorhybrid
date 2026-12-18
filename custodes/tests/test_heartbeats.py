"""Heartbeat limits of emitted certificates (decision 4; v0.1.8.1 step hb): emit.py writes a maxHeartbeats option
only for a limit the certificate's sidecar declares, run.py names a check that runs out (`heartbeats-exceeded`),
and G2 applies its heartbeat rule to the emitted source of every shipped certificate. The planted cases and the
sabotages live in tools/hb_faults.py; its Lean layer (`--lean`) needs the built library and is run apart.

Run: ~/.venvs/custodes/bin/python -m pytest tests/test_heartbeats.py -q
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_hb_faults_and_sabotage() -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "tools/hb_faults.py", "--sabotage"], capture_output=True, text=True, env=env,
                       cwd=REPO, timeout=600)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "FAIL" not in out.replace("FAIL=0", ""), out[-3000:]
    assert "PASS=61 FAIL=0" in out, out[-500:]
    for d in ("gates", "python", "tools"):
        assert not list((REPO / d).rglob("*_sabotage_tmp*"))
