"""Fast test of tools/crosshair_step.py (unit U12).

CrossHair's tracer turns the GIL back on, so it is never imported here: the step runs as a subprocess and
starts `crosshair check` as its own subprocess. The test checks that the GIL is still off in this process
afterwards and that no crosshair module was loaded into it.

Fast mode: only check_kan_bounds.sub (4 postconditions) at FAST_TIMEOUT s each, plus its planted off-by-one
fault. The full run (27 postconditions, 8 planted faults) is the `crosshair` step itself.

FAST_TIMEOUT is measured, not guessed: `crosshair check` straight on the faulted sub (5 runs each, 2026-12-15)
found the counterexample 0/5 times at 2 s, 5/5 at 5 s and 5/5 at 10 s. An earlier version of this test used
2 s and failed (the step correctly refused a run whose planted fault was not caught); 10 s is twice the
smallest budget that caught it every time.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parent.parent
FAST_TIMEOUT = "10"   # seconds per postcondition; see the module docstring for the measurement


def gil_off() -> bool:
    probe = getattr(sys, "_is_gil_enabled", None)
    return callable(probe) and not bool(probe())


def no_crosshair_loaded() -> bool:
    return not any(m == "crosshair" or m.startswith(("crosshair.", "_crosshair")) for m in sys.modules)


def test_gil_off_and_crosshair_not_imported() -> None:
    assert gil_off(), "this test process must run on 3.14t with the GIL off"
    assert no_crosshair_loaded()


def test_step_fast_sub_and_planted_fault(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    r = subprocess.run([sys.executable, str(REPO / "tools" / "crosshair_step.py"), "--result", str(out),
                        "--only", "check_kan_bounds.sub", "--timeout", FAST_TIMEOUT],
                       cwd=REPO, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    res: dict[str, Any] = json.loads(out.read_text())   # json gives Any
    assert res["tool"] == "crosshair"
    rel = "python/check_kan_bounds.py"
    assert res["scope_actual"] == {
        "files": {rel: hashlib.sha256((REPO / rel).read_bytes()).hexdigest()},
        "families": ["contracts"], "items": ["check_kan_bounds.sub"]}
    # narrowed run: 4 of the 27 declared postconditions, reported honestly (G8 would refuse it)
    assert res["coverage"] == {"checked": 4, "in_scope": 27}
    assert res["result"]["fail"] == 0
    assert res["result"]["per_condition_timeout_s"] == float(FAST_TIMEOUT)
    assert {c["status"] for c in res["conditions"]} <= {"confirmed", "not_refuted"}
    faults: list[dict[str, Any]] = res["faults"]
    assert [f["id"] for f in faults] == ["crosshair_sub_off_by_one"]
    assert faults[0]["caught"] is True
    assert "sub(" in str(faults[0]["counterexample"])
    assert res["gil_off"] is True                      # the step process itself kept the GIL off
    assert gil_off() and no_crosshair_loaded()         # and so did this one


def step_module() -> ModuleType:
    """tools/crosshair_step.py by file path, under a name the claw does not cover (it never imports CrossHair)."""
    spec = importlib.util.spec_from_file_location("crosshair_step_for_tests", REPO / "tools" / "crosshair_step.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # its dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


def test_planted_fault_caught_under_load_and_missed_without_its_postconditions(tmp_path: Path) -> None:
    """A planted fault missed at the real budget is retried at its own (fault_per_condition_timeout), so a catch
    does not depend on machine load: the fault is caught with four CPU burners beside it. Sabotage: the catcher's
    postconditions removed from a copy of the script; the same fault is then not caught, retry included."""
    cs = step_module()
    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(4)]
    try:
        fr: dict[str, Any] = cs.check_one_fault("crosshair_sub_off_by_one")
    finally:
        for b in burners:
            b.kill()
            b.wait()
    assert fr["caught"] is True and fr["counterexample"], fr
    assert gil_off() and no_crosshair_loaded()
    root = tmp_path / "co"
    (root / "python").mkdir(parents=True)
    for s in cs.SCRIPTS:
        shutil.copyfile(REPO / s, root / s)
    script = root / "python" / "check_kan_bounds.py"
    head, rest = script.read_text(encoding="utf-8").split("\ndef sub(", 1)
    body, sep, tail = rest.partition("\ndef ")
    assert "post:" in body
    body = "\n".join(ln for ln in body.split("\n") if "post:" not in ln)
    script.write_text(head + "\ndef sub(" + body + sep + tail, encoding="utf-8")
    # a short retry: with its postconditions gone CrossHair still searches the function (for exceptions) to the
    # end of each budget, and the full retry budget would cost 300 s to show nothing more
    fr = cs.check_one_fault("crosshair_sub_off_by_one", timeout=10, src_root=root, retry_timeout=20)
    assert fr["caught"] is False and len(fr["passes_s"]) == 2, fr   # missed, and retried before saying so
