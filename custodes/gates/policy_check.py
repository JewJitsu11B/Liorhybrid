"""The release policy, as a gate G0 can test: runs the compiled Lean program `custodes-policy`
(lean/Custodes/Policy/Main.lean) on one run report and passes its answer through.

Exit 0 RELEASE, 1 REFUSE (the planted reports of gates/fixtures/policy must all be refused for the stated
step and verdict), 2 no decision (the program is not built, crashed, or could not read the report). G0 runs
it on every fixture, so a policy program that releases a waived, absent, skipped or failed gate is caught.

Usage: python3 gates/policy_check.py --report REPORT.json
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, Report, main_wrapper  # noqa: E402

EXE = CUSTODES / "lean" / ".lake" / "build" / "bin" / "custodes-policy"


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    if not EXE.is_file():
        raise RuntimeError(f"{EXE} is not built (lake build custodes-policy in lean/)")
    r = subprocess.run([str(EXE), a.report], capture_output=True, text=True, timeout=120, check=False)
    print(r.stdout, end="")
    if r.returncode not in (0, 1):
        raise RuntimeError(f"custodes-policy exited {r.returncode}: {r.stderr.strip()[-300:]}")
    rep = Report("POLICY")
    lines = r.stdout.strip().splitlines()
    if r.returncode == 1:
        rep.fail(lines[-1] if lines else "refused without saying why")
    else:
        rep.note(" ".join(lines))
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("POLICY", gate)
