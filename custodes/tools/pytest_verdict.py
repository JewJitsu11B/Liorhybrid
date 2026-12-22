"""The pytest_scripts verdict, read from the one run of the suite (steps.toml id `pytest_scripts`).

Usage: python tools/pytest_verdict.py --from RESULTS_DIR/beartype.result.json

Since v0.1.8.2 the suite (`pytest tests/ -m "not lean_kernel"`) runs once per battery, inside the beartype step,
with beartype.claw on. That run yields both verdicts: the beartype step judges the runtime types and the planted
fault, and this step reports the tests themselves, from the counts and exit code the beartype step recorded in
its result JSON (pass, fail, skipped, exit). Running the suite a second time measured nothing new and cost the
whole suite again, serialized behind it because the two runs wrote the same sabotage copies.

The suite always ran with the claw on (tests/conftest.py turns it on for every pytest run), so the verdict is the
same run the step made before, with the same claw. When the result JSON is absent (the beartype step was not
selected, was skipped for want of the beartype tool, or wrote nothing), this step runs the suite itself, as it
did before v0.1.8.2, so pytest_scripts is never reported from nothing. A result JSON that is not the beartype
step's run of this suite is refused.

Exit: 0 the suite passed, 1 a test failed or the result was refused, 2 the suite could not be run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
SUITE_ARGS = ["tests/", "-m", "not lean_kernel"]   # tools/beartype_step.py SUITE_ARGS: the same suite
R_NOT_SUITE = "refused: the result JSON is not the beartype step's run of the pytest_scripts suite"


def verdict_from_result(res: dict[str, object]) -> tuple[bool, str]:
    """(passed, summary line) from the beartype step's result JSON, or a refusal."""
    cmd = res.get("command")
    if res.get("tool") != "beartype" or not isinstance(cmd, list):
        return False, f"{R_NOT_SUITE} (tool {res.get('tool')!r})"
    args = [str(x) for x in cast("list[object]", cmd)]
    i = next((k for k, a in enumerate(args) if a == "pytest"), -1)
    if i < 0 or [a for a in args[i + 1:] if a != "-q"] != SUITE_ARGS:
        return False, f"{R_NOT_SUITE} (command {' '.join(args[i + 1:]) if i >= 0 else ' '.join(args)!r})"
    raw = res.get("result")
    if not isinstance(raw, dict):
        return False, f"{R_NOT_SUITE} (no result counts)"
    r = cast("dict[str, object]", raw)
    try:
        passed, fail, skipped, code = (int(str(r["pass"])), int(str(r["fail"])), int(str(r["skipped"])),
                                       int(str(r["exit"])))
    except (KeyError, TypeError, ValueError):
        return False, f"{R_NOT_SUITE} (result counts unreadable)"
    ok = code == 0 and fail == 0 and passed > 0
    line = (f"{passed} passed, {fail} failed, {skipped} skipped (exit {code}); from the beartype step's run of the "
            f"suite under beartype.claw, not run again")
    return ok, line


def run_suite() -> tuple[bool, str]:
    """The suite run here, as the step ran it before v0.1.8.2: the fallback when no beartype result exists."""
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-m", "pytest", *SUITE_ARGS, "-q"], cwd=ROOT, capture_output=True,
                       text=True, errors="replace", env=env, check=False)
    out = r.stdout + r.stderr
    last = next((ln for ln in reversed(out.splitlines()) if re.search(r"\d+ (passed|failed|error)", ln)), "")
    if r.returncode not in (0, 1) or not last:
        raise RuntimeError(f"pytest exited {r.returncode}: {out.strip()[-600:]}")
    for ln in out.splitlines():
        if ln.startswith(("FAILED ", "ERROR ")):
            print(f"  {ln}")
    return r.returncode == 0, f"{last.strip()}; run here (no beartype result in this run)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--from", dest="src", required=True, help="the beartype step's result JSON")
    a = ap.parse_args(argv)
    src = Path(a.src)
    try:
        if src.is_file():
            ok, line = verdict_from_result(json.loads(src.read_text(encoding="utf-8")))
        else:
            ok, line = run_suite()
    except (OSError, ValueError, RuntimeError) as e:
        print(f"pytest_scripts: could not read or run the suite: {e}", file=sys.stderr)
        return 2
    print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
