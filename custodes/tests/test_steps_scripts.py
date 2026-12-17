"""Every script that steps.toml names exists in the checkout.

Kept apart from test_runner.py on purpose: tools/mutmut_run.sh stages test_runner.py into a partial copy with
no tools/ or rust/, where this check cannot hold, and a failing unmutated run stops mutmut before it tests any
mutant. It needs the full checkout, like the other suites mutmut does not stage.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from custodes_cert import runner  # noqa: E402


def test_every_step_command_names_an_existing_script() -> None:
    # a renamed gate or tool must not leave steps.toml pointing at a file that is gone
    root = Path(__file__).resolve().parents[1]
    missing = [(s.id, a) for s in runner.load_registry(root).steps for a in s.command
               if a.endswith((".py", ".sh")) and "{" not in a and not (root / a).is_file()]
    assert missing == [], missing
