"""Declared timeouts (v0.1.8.1 step 8, item A3) as a gate G0 can test: one planted step in a throwaway checkout.

Usage: python3 gates/timeout_check.py --case CASE/case.toml

    [case]
    mode = "run"          # run: the runner runs the planted step; preflight: check 6 reads its steps.toml
    limit_s = 1           # the planted step's timeout_s
    declare = true        # false: the step declares no timeout_s
    sleep_s = 120         # how long the planted step sleeps (past limit_s: it hangs)
    children = true       # it starts a child in its process group and one in a new session
    orphan = true         # and a grandchild in a new session whose parent exits (only the step token finds it)
    bound_s = 20          # the runner must return within this many seconds (else: the run hung)

Mode run: the runner (custodes_cert.runner, light run, no preflight step) runs the planted step and a quick step
after it. The gate refuses a step that ended ERROR and prints its summary (the named reason `timeout after N s`);
then it checks every process the step started is gone ("no process left behind") and that the step after it
still ran. A leftover process, a hung run or a run that stopped early is a finding of its own, and the notes
that a clean stop prints are absent, so a case expecting them fails under G0. Leftovers are killed at the end.

Mode preflight: the planted steps.toml is read with runner.load_registry and checked by preflight's
check_timeouts with its default (every step needs its own timeout_s, the run's limit is no substitute).

Exit 0 the step passed in time, 1 refused (each finding with its reason), 2 the case could not run."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import CUSTODES, GateError, Report, Table, main_wrapper, toml_loads  # noqa: E402

sys.path.insert(0, str(CUSTODES / "python"))
from custodes_cert import preflight as pf  # noqa: E402
from custodes_cert import runner  # noqa: E402

HEAD = ('schema = "custodes.steps/1"\n\n[tool.python]\npin = "3"\nversion_cmd = ["{python}", "-c", "print(3)"]\n'
        'setup = "bash tools/setup_env.sh"\n\n')
ORPHAN = ("import subprocess, sys; p = subprocess.Popen(['sleep', '%d'], start_new_session=True, "
          "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print(p.pid)")


def step_code(k: Table) -> str:
    sleep_s = int(k.get("sleep_s", 120))
    lines = ["import os, subprocess, sys, time", "pids = [os.getpid()]"]
    if k.get("children"):
        lines += [f"pids.append(subprocess.Popen(['sleep', '{sleep_s}']).pid)",
                  f"pids.append(subprocess.Popen(['sleep', '{sleep_s}'], start_new_session=True).pid)"]
    if k.get("orphan"):
        lines += [f"o = subprocess.run([sys.executable, '-c', {json.dumps(ORPHAN % sleep_s)}], "
                  "capture_output=True, text=True, check=True)",
                  "pids.append(int(o.stdout.split()[0]))"]
    lines += ["open(sys.argv[1], 'w').write(' '.join(map(str, pids)))", "print('started', pids, flush=True)",
              f"time.sleep({sleep_s})"]
    return "\n".join(lines)


def step_toml(sid: str, argv: list[str], timeout_s: int | None) -> str:
    extra = f"timeout_s = {timeout_s}\n" if timeout_s is not None else ""
    return (f'[[step]]\nid = "{sid}"\ngroup = "Re-checks"\ntitle = "{sid}"\ndescription = "planted step {sid}"\n'
            f'command = {json.dumps(argv)}\nneeds = ["python"]\nest_s = 1\ninterpreter = "venv"\n{extra}\n')


def checkout(td: Path, k: Table) -> Path:
    root = td / "co"
    root.mkdir()
    (root / "step.py").write_text(step_code(k) + "\n", encoding="utf-8")
    limit = int(k.get("limit_s", 1)) if k.get("declare", True) else None
    body = (step_toml("hang", ["{python}", "{root}/step.py", "{root}/pids.txt"], limit)
            + step_toml("after", ["{python}", "-c", "print('after ran')"], 60))
    (root / "steps.toml").write_text(HEAD + body, encoding="utf-8")
    return root


def alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def run_mode(rep: Report, k: Table, root: Path) -> None:
    reg = runner.load_registry(root)
    bound = float(k.get("bound_s", 20))
    out: dict[str, runner.RunReport] = {}
    cancel = threading.Event()

    def go() -> None:
        # planted TIMEOUT cases are not process errors: nothing of them goes into the incident log (A5)
        out["r"] = runner.run(reg, runner.RunConfig(jobs=1, timeout_s=3600, report_dir=root / "rep",
                                                    incidents=False), root, cancel=cancel)

    t0 = time.monotonic()
    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(bound)
    took = time.monotonic() - t0
    pids_file = root / "pids.txt"
    pids = [int(x) for x in pids_file.read_text().split()] if pids_file.is_file() else []
    try:
        if th.is_alive():
            cancel.set()
            rep.fail(f"timeout: run hung past {bound:.0f} s (the step was not stopped)")
            return
        rep.note(f"run ended within {bound:.0f} s ({took:.1f} s)")
        st = {o.step: o for o in out["r"].outcomes}
        hang, after = st["hang"], st["after"]
        if hang.status == "ERROR":
            rep.fail(f"step hang: {hang.summary}")
        elif hang.status != "PASS":
            rep.fail(f"step hang ended {hang.status}: {hang.summary}")
        if after.status == "PASS":
            rep.note("step after ran: PASS")
        else:
            rep.fail(f"timeout: the run did not continue: step after is {after.status}: {after.summary}")
        deadline = time.monotonic() + 3
        left = [p for p in pids if alive(p)]
        while left and time.monotonic() < deadline:
            time.sleep(0.1)
            left = [p for p in pids if alive(p)]
        if left:
            rep.fail(f"timeout: process left behind: {', '.join(map(str, left))} of {len(pids)} started")
        else:
            rep.note(f"no process left behind ({len(pids)} checked)")
    finally:
        for p in pids:   # never leave a planted sleeper running, whatever the verdict
            if alive(p):
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass


def preflight_mode(rep: Report, k: Table, root: Path) -> None:
    reg = runner.load_registry(root)
    c = pf.Check("timeouts")
    pf.check_timeouts(c, [pf.StepPlan(s.id, tuple(s.command), s.timeout_s) for s in reg.steps], 3600)
    for n in c.notes:
        rep.note(n)
    for f in c.findings:
        rep.fail(f)


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    k: Table = toml_loads(Path(a.case).read_text(encoding="utf-8")).get("case", {})
    mode = str(k.get("mode"))
    if mode not in ("run", "preflight"):
        raise GateError(f"unknown mode {mode!r}; known: run, preflight")
    rep = Report("TIMEOUT")
    with tempfile.TemporaryDirectory(prefix="timeout-case-") as tds:
        root = checkout(Path(tds), k)
        (run_mode if mode == "run" else preflight_mode)(rep, k, root)
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("TIMEOUT", gate)
