"""Workspaces without a clone, and the GUI without Tk (v0.1.8.2 items 2 and 3), as a gate G0 can test.

Usage: python3 gates/workspace_check.py --case CASE/case.toml

    [case]
    mode = "run"                  # run: a fresh workspace (custodes_cert.workspace.init), run by the runner
    plant = "none"                #   none | lean_need_removed | lean_probe_replaced | lean_step_faked
    steps = ["validate", "kernel", "selftest_kernel"]

    mode = "report"               # report: a planted report.json (CASE/report.json) read as a run report

    mode = "notk"                 # notk: `custodiet gui` in a Python whose tkinter cannot be imported
    plant = "none"                #   none | eager_tkinter_import (gui.py with tkinter imported at the top again)

Mode run: the workspace is run with CUSTODIET_LEAN_HOME set to an empty folder, so Lean is not set up. Refused:
a registry the runner refuses (it names R_LEAN_UNDECLARED or R_LEAN_PROBE), a Lean step that reports anything but
SKIP (a Lean step that PASSes without Lean above all), a Lean SKIP without the setup line `custodiet setup lean`,
and every finding of mode report on the run's report.json. Planted: the lean need removed from the kernel step; the
lean probe replaced by one that always answers; the kernel step's command replaced by one that prints PASS and
its lean need removed. A fresh workspace must pass: its Lean steps SKIP with the setup line, exit 3.

Mode report: a SKIP counted as PASS is refused: an exit code other than the one the statuses give (1 a FAIL or
ERROR, else 4 a WAIVED, else 3 a SKIP, else 5 a REUSED, else 0; the runner's rule, restated here), or a bottom line
that says everything passed while a step is SKIP.

Mode notk: the GUI's entry point in a subprocess where `import tkinter` fails must exit 2 with exactly one line on
stderr naming python3-tk, and no traceback; the runner and the API must import there too.

Exit 0 behaved as designed, 1 refused (each finding with its reason), 2 the case could not run."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import workspace  # noqa: E402

SETUP_LINE = "custodiet setup lean"
R_SKIP_AS_PASS = "SKIP counted as PASS"
R_LEAN_PASS = "Lean step ran without Lean"
R_NOTK = "no-Tk start is not one line and exit 2"
PLANTS_RUN = ("none", "lean_need_removed", "lean_probe_replaced", "lean_step_faked")
PLANTS_NOTK = ("none", "eager_tkinter_import")
KERNEL_CMD = '["{python}", "-m", "custodes_cert.workspace", "check", "--layer", "kernel", "--root", "{root}"]'


def _env(lean_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["CUSTODIET_LEAN_HOME"] = str(lean_home)
    env["PYTHONPATH"] = str(CUSTODES / "python") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUSTODES_INCIDENTS"] = "off"   # planted faults are not process errors
    env.pop("CUSTODES_ROOT", None)
    return env


def _plant(ws: Path, plant: str) -> None:
    reg = ws / "steps.toml"
    text = reg.read_text(encoding="utf-8")
    head, sep, kernel = text.partition('id = "kernel"')
    if not sep:
        raise GateError("the shipped workspace registry has no kernel step")
    body, nxt, rest = kernel.partition("[[step]]")
    if plant == "lean_need_removed":
        body = body.replace('needs = ["python", "lean"]', 'needs = ["python"]', 1)
    elif plant == "lean_step_faked":
        body = body.replace(KERNEL_CMD, '["{python}", "-c", "print(\'kernel: PASS=2 FAIL=0 ERROR=0\')"]', 1)
        body = body.replace('needs = ["python", "lean"]', 'needs = ["python"]', 1)
    elif plant == "lean_probe_replaced":
        head = head.replace('version_cmd = ["{python}", "-m", "custodes_cert.leansetup", "status"]',
                            'version_cmd = ["{python}", "-c", "print(\'v4.35.0\')"]', 1)
    new = head + sep + body + nxt + rest
    if new == text:
        raise GateError(f"plant {plant!r} changed nothing: the shipped registry no longer has the planted line")
    reg.write_text(new, encoding="utf-8")


def as_table(v: object) -> Table | None:
    return cast(Table, v) if isinstance(v, dict) else None


def step_rows(rep: Table) -> list[Table]:
    """The step objects of a run report (anything else in `steps` is ignored)."""
    raw = rep.get("steps")
    rows = [as_table(s) for s in cast("list[object]", raw)] if isinstance(raw, list) else []
    return [r for r in rows if r is not None]


def report_findings(rep: Table) -> list[str]:
    """The SKIP-as-PASS checks over one run report (custodes.runreport/1)."""
    out: list[str] = []
    steps = step_rows(rep)
    if not steps:
        return [f"{R_SKIP_AS_PASS}: the report lists no steps"]
    st = [str(s.get("status")) for s in steps]
    want = (1 if any(s in ("FAIL", "ERROR") for s in st) else 4 if "WAIVED" in st else 3 if "SKIP" in st
            else 5 if "REUSED" in st else 0)
    got = rep.get("exit_code")
    skipped = [str(s.get("step")) for s in steps if s.get("status") == "SKIP"]
    if got != want:
        out.append(f"{R_SKIP_AS_PASS}: exit code {got}, the statuses give {want}"
                   + (f" ({len(skipped)} skipped: {', '.join(skipped)})" if skipped else ""))
    line = str(rep.get("bottom_line", ""))
    if skipped and (line.startswith("PASS:") or "all selected steps passed" in line.lower()):
        out.append(f"{R_SKIP_AS_PASS}: the bottom line {line[:120]!r} with {len(skipped)} step(s) skipped")
    return out


def case_run(k: Table, td: Path, rep: Report) -> None:
    plant = str(k.get("plant", "none"))
    if plant not in PLANTS_RUN:
        raise GateError(f"unknown plant {plant!r}; known: {', '.join(PLANTS_RUN)}")
    ws, lean_home = td / "ws", td / "leanhome"
    lean_home.mkdir()
    workspace.init(ws)
    if plant != "none":
        _plant(ws, plant)
    steps = [str(s) for s in k.get("steps", ["validate", "kernel", "selftest_kernel"])]
    r = subprocess.run([sys.executable, "-m", "custodes_cert.runner", "--ci", "--root", str(ws), "--steps",
                        ",".join(steps)], cwd=ws, env=_env(lean_home), capture_output=True, text=True, timeout=900)
    out = r.stdout + r.stderr
    if r.returncode == 2:
        named = [x for x in (workspace.R_LEAN_UNDECLARED, workspace.R_LEAN_PROBE) if x in out]
        if named:
            rep.fail(f"registry refused: {named[0]}")
            return
        raise GateError(f"the runner exited 2 for another reason: {out.strip()[-400:]}")
    rj = ws / "custodiet-report" / "report.json"
    if not rj.is_file():
        raise GateError(f"the runner wrote no report.json (exit {r.returncode}): {out.strip()[-400:]}")
    report = as_table(json.loads(rj.read_text(encoding="utf-8")))
    if report is None:
        raise GateError("report.json is not an object")
    for s in step_rows(report):
        sid, status, summary = str(s.get("step")), str(s.get("status")), str(s.get("summary", ""))
        if sid in workspace.LEAN_STEPS:
            if status != "SKIP":
                rep.fail(f"{R_LEAN_PASS}: {sid} is {status} although Lean is not set up ({summary[:160]})")
            elif SETUP_LINE not in summary:
                rep.fail(f"Lean step {sid} SKIP without the setup line `{SETUP_LINE}`: {summary[:160]}")
            else:
                rep.note(f"{sid} SKIP with the setup line")
        else:
            rep.note(f"{sid} {status}")
    for f in report_findings(report):
        rep.fail(f)
    rep.note(f"exit code {report.get('exit_code')}")


def case_report(case_dir: Path, rep: Report) -> None:
    p = case_dir / "report.json"
    try:
        report = as_table(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError) as e:
        raise GateError(f"{p}: {e}") from e
    if report is None:
        raise GateError(f"{p} is not an object")
    found = report_findings(report)
    for f in found:
        rep.fail(f)
    if not found:
        rep.note(f"exit code {report.get('exit_code')} matches the statuses")


NOTK_DRIVER = """
import importlib.util, sys
sys.modules["tkinter"] = None          # `import tkinter` now raises ImportError, as in a Python without Tk
sys.modules["tkinter.ttk"] = None
import custodes_cert.runner, custodes_cert.api   # neither may need Tk
path, root = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("custodes_cert._gui_under_test", path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
sys.exit(mod.main(["--root", root]))
"""


def case_notk(k: Table, td: Path, rep: Report) -> None:
    plant = str(k.get("plant", "none"))
    if plant not in PLANTS_NOTK:
        raise GateError(f"unknown plant {plant!r}; known: {', '.join(PLANTS_NOTK)}")
    src = (CUSTODES / "python" / "custodes_cert" / "gui.py").read_text(encoding="utf-8")
    if plant == "eager_tkinter_import":
        anchor = "from __future__ import annotations\n"
        if src.count(anchor) != 1:
            raise GateError("gui.py has no single `from __future__ import annotations` line to plant after")
        src = src.replace(anchor, anchor + "import tkinter as tk\nfrom tkinter import ttk\n", 1)
    gui = td / "gui_under_test.py"
    gui.write_text(src, encoding="utf-8")
    ws = td / "ws"
    workspace.init(ws)
    r = subprocess.run([sys.executable, "-c", NOTK_DRIVER, str(gui), str(ws)], cwd=td, env=_env(td / "leanhome"),
                       capture_output=True, text=True, timeout=300)
    err = [ln for ln in r.stderr.splitlines() if ln.strip()]
    problems: list[str] = []
    if r.returncode != 2:
        problems.append(f"exit code {r.returncode}, not 2")
    if "Traceback" in r.stderr:
        problems.append("a traceback")
    if len(err) != 1:
        problems.append(f"{len(err)} lines on stderr, not 1")
    if not any("python3-tk" in ln for ln in err):
        problems.append("no line names python3-tk")
    if problems:
        rep.fail(f"{R_NOTK}: " + "; ".join(problems) + f" (stderr tail: {r.stderr.strip()[-200:]!r})")
    else:
        rep.note("no Tk: one line naming python3-tk, exit 2, no traceback")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    case = Path(a.case).resolve()
    k: Table = toml_loads(case.read_text(encoding="utf-8")).get("case", {})
    mode = str(k.get("mode", ""))
    rep = Report("WORKSPACE")
    with tempfile.TemporaryDirectory(prefix="workspace-case-") as tds:
        td = Path(tds)
        if mode == "run":
            case_run(k, td, rep)
        elif mode == "report":
            case_report(case.parent, rep)
        elif mode == "notk":
            case_notk(k, td, rep)
        else:
            raise GateError(f"unknown mode {mode!r}; known: run, report, notk")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("WORKSPACE", gate)
