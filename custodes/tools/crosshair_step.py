"""CrossHair tool step (steps.toml id `crosshair`): symbolic search for counterexamples to the contracts on
the pure helpers of python/check_kan_bounds.py and python/check_verdicts.py.

Usage: python tools/crosshair_step.py --result FILE [--only NAME ...] [--timeout S] [--fault-timeout S] [--budget S]

Unfinished is not passed (owner review, 19 Dec 2026). A `crosshair check` process stopped by its wall budget
(budget_s; fault_budget_s for a retried fault) leaves its unreported conditions INCONCLUSIVE, counted and named,
never PASS; a planted fault whose search was stopped that way before a counterexample is "not reached", neither
caught nor missed. Exit 0 (PASS) only when every condition finished (confirmed, or not refuted within its CPU
budget) and every planted fault was caught; 1 (FAIL) for a counterexample to a real condition or a fault the
finished search missed; 3 (INCONCLUSIVE, an ERROR to the runner, never PASS) when nothing failed but something did
not finish; 2 when CrossHair could not run. Isolation (threads declared to the runner, CPU budgets per condition,
measured idle: tools/crosshair.toml [measured]) makes INCONCLUSIVE rare; it cannot make it impossible.

CrossHair always runs in its own process (`crosshair check`): its C tracer turns the GIL back on, so it is
never imported here, in the runner or in the tests. Configuration: tools/crosshair.toml (functions, the
number of postconditions each declares, per-condition timeout, wall budget, planted faults).

Two kinds of contract are searched:
  * PEP316 docstring contracts on the scalar helpers in the scripts themselves (add, sub, consistent);
  * the space-level contracts (the band L <= U, L = U = data at observed points, the enclosure
    L(x) <= g(x) <= U(x) of every admissible g, the verdicts of diagnose), written as PEP316 contracts on the
    harness functions h_* at the end of this file. The harness takes integers plus INF masks and calls the
    real, unmodified functions of the scripts. Measured reason: with the scripts' own value type
    (Fraction | float | int) CrossHair did not find a known counterexample in 60 s per condition, while the
    same search over integer inputs finds it in seconds. Integers lose nothing: every one of these
    statements is invariant under multiplying all finite values by a common positive denominator.
    The harness is imported only inside the crosshair process (env CUSTODES_CROSSHAIR_SCRIPTS names the
    directory holding the scripts it calls); this process never imports the scripts or CrossHair.

What is recorded, all taken from CrossHair's own output, never from the declaration:
  scope_actual.items   the functions CrossHair's `--list_targets --json` reports as checked AND for which the
                       check run reported a result for every postcondition;
  scope_actual.files   the files their contracts live in or exercise, with sha256;
  coverage             postconditions searched without a counterexample (checked) of postconditions declared
                       in tools/crosshair.toml (in_scope);
  result.confirmed     postconditions CrossHair reports "Confirmed over all paths" (exhaustive);
  result.not_refuted   postconditions it reports "Not confirmed": no counterexample within the budget. This
                       is search, not proof;
  faults               each planted fault of tools/crosshair.toml, applied to a temporary copy of its script,
                       with the concrete counterexample CrossHair found (caught) or none (not caught), and the
                       seconds its search took.
A planted fault missed at the real conditions' budget is searched once more with its own, larger budget
(fault_per_condition_timeout, CPU seconds), and that retry stops at the first counterexample from a catcher. With
30 CPU s, crosshair_ver_L_wrong_direction was missed once under machine load (19 Dec 2026 release run, 7 of 8
caught; 8 of 8 in the battery before), and again with eight CPU burners beside it (measured: missed at 30 s,
caught at 300 s in 103 s wall). A catch that fits the budget only on an idle machine was a flaky gate. The first
pass costs what it always did; only a miss pays for the retry, and a fault missed by both still fails the step.
The real conditions' search is unchanged. A single larger budget for every fault run was measured and rejected:
CrossHair searches every postcondition of a catcher, and the ones a fault does not break each ran to the full
budget (the fast test's sub fault went past 300 s wall).
--only restricts the run to the named functions (and the faults whose catchers are all among them); coverage
then shows the narrowed scope honestly (checked < in_scope) and G8 refuses it. Exit: 0 every condition
searched without a counterexample and every planted fault caught; 1 otherwise; 2 CrossHair could not run."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "tools" / "crosshair.toml"
SELF = "tools/crosshair_step.py"
SCRIPTS = ("python/check_kan_bounds.py", "python/check_verdicts.py")
ENV_SCRIPTS = "CUSTODES_CROSSHAIR_SCRIPTS"
LINE_RE = re.compile(r"^(?P<file>.+?\.py):(?P<line>\d+): (?P<kind>info|error|warning): (?P<msg>.*)$")
INF = float("inf")

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, object]:
        return tomllib.loads(path.read_text(encoding="utf-8"))
else:
    def load_toml(path: Path) -> dict[str, object]:
        raise SystemExit(f"crosshair_step.py needs Python 3.11+ to read {path.name}")


class StepError(Exception):
    """CrossHair could not be run or its output could not be read (exit 2)."""


def table(v: object) -> dict[str, object]:
    if not isinstance(v, dict):
        return {}
    return {str(k): x for k, x in cast("dict[object, object]", v).items()}


def tables(v: object) -> list[dict[str, object]]:
    return [table(x) for x in cast("list[object]", v)] if isinstance(v, list) else []


def str_list(v: object) -> list[str]:
    return [str(x) for x in cast("list[object]", v)] if isinstance(v, list) else []


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@dataclass
class Func:
    """One contracted function, located by parsing its file (never importing it)."""
    name: str            # module.function, as CrossHair names it
    line: int            # the `def` line
    end: int             # last line of the function
    posts: list[int]     # line numbers of its `post:` docstring lines


@dataclass
class Target:
    """One function to search: where its contract lives, and which script it exercises."""
    name: str
    file: str            # relative path of the file holding the contract
    script: str          # relative path of the script it exercises


@dataclass
class CheckRun:
    command: list[str]
    exit: int
    status: dict[tuple[str, int], str] = field(default_factory=lambda: dict[tuple[str, int], str]())
    errors: list[tuple[str, int, str]] = field(default_factory=lambda: list[tuple[str, int, str]]())
    timed_out: bool = False   # stopped by its wall budget: what it did not report is unfinished, not passed


def locate(path: Path, module: str) -> dict[str, Func]:
    """Every top-level function of the file with its docstring `post:` lines (absolute line numbers)."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    out: dict[str, Func] = {}
    for node in ast.parse(src).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        posts: list[int] = []
        doc = node.body[0] if node.body else None
        if (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)
                and isinstance(doc.value.value, str)):
            for i, text in enumerate(lines[doc.lineno - 1:(doc.end_lineno or doc.lineno)]):
                if text.strip().startswith("post:"):
                    posts.append(doc.lineno + i)
        out[f"{module}.{node.name}"] = Func(f"{module}.{node.name}", node.lineno, node.end_lineno or node.lineno,
                                            posts)
    return out


def tool_env(scripts_dir: Path) -> dict[str, str]:
    """The environment of every crosshair process: this one's, plus the scripts directory for the harness,
    with the test suite's beartype claw off (tests/conftest.py): CrossHair must search the plain functions,
    not beartype wrappers around them."""
    return {**os.environ, "CUSTODES_BEARTYPE_CLAW": "0", ENV_SCRIPTS: str(scripts_dir)}


def crosshair_exe() -> Path:
    exe = Path(sys.executable).parent / "crosshair"
    if not exe.exists():
        raise StepError(f"{exe} not found: crosshair-tool is not installed in this venv")
    return exe


def list_targets(exe: Path, kind: str, files: list[Path]) -> list[dict[str, object]]:
    cmd = [str(exe), "check", "--list_targets", "--json", "--analysis_kind", kind, *map(str, files)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False, timeout=300,
                       env=tool_env(ROOT / "python"))
    if r.returncode != 0:
        raise StepError(f"crosshair --list_targets exited {r.returncode}: {r.stderr.strip()[-400:]}")
    try:
        return tables(table(json.loads(r.stdout)).get("targets"))
    except json.JSONDecodeError as e:
        raise StepError(f"crosshair --list_targets printed no JSON: {e}") from e


def _check_stream(cmd: list[str], scripts_dir: Path, budget: float, stop_at_error: bool) -> tuple[int, str, bool]:
    """`crosshair check` with a wall budget: (exit, output, timed_out). Stopped by the budget, it reports what it
    printed so far and timed_out; with stop_at_error, stopped at its first counterexample (exit then 1)."""
    import threading
    proc = subprocess.Popen(cmd, cwd=scripts_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace", env=tool_env(scripts_dir))
    expired = threading.Event()

    def expire() -> None:
        expired.set()
        proc.kill()
    timer = threading.Timer(budget, expire)
    timer.start()
    out: list[str] = []
    stopped = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            out.append(line)
            m = LINE_RE.match(line.rstrip("\n"))
            if stop_at_error and m is not None and m.group("kind") == "error":
                stopped = True
                proc.kill()
                break
        rc = proc.wait()
    finally:
        timer.cancel()
    if stopped:
        return 1, "".join(out), False
    if expired.is_set():
        return (1 if any(LINE_RE.match(ln.rstrip("\n")) and ": error:" in ln for ln in out) else 0), "".join(out), True
    return rc, "".join(out), False


def run_check(exe: Path, kind: str, timeout: float, budget: float, targets: list[tuple[Path, Func]],
              scripts_dir: Path, stop_at_error: bool = False) -> CheckRun:
    """One `crosshair check` process over the given functions (targets file:line); with stop_at_error, ended at
    its first counterexample."""
    cmd = [str(exe), "check", "--report_all", "--analysis_kind", kind, "--per_condition_timeout", str(timeout),
           *[f"{p}:{f.line}" for p, f in targets]]
    code, stdout, timed_out = _check_stream(cmd, scripts_dir, budget, stop_at_error)
    if code not in (0, 1) and not timed_out:
        raise StepError(f"crosshair check exited {code}: {stdout.strip()[-600:]}")
    run = CheckRun(cmd, code, timed_out=timed_out)
    for line in stdout.splitlines():
        m = LINE_RE.match(line)
        if m is None:
            continue
        key = (str(Path(m.group("file")).resolve()), int(m.group("line")))
        kind_, msg = m.group("kind"), m.group("msg").strip()
        if kind_ == "error":
            run.errors.append((key[0], key[1], msg))
            run.status[key] = "counterexample"
        elif msg.startswith("Confirmed over all paths"):
            run.status.setdefault(key, "confirmed")
        elif msg.startswith("Not confirmed"):
            run.status.setdefault(key, "not_refuted")
        elif msg.startswith("Unable to meet precondition"):
            run.status.setdefault(key, "precondition_unmet")
        else:
            run.status.setdefault(key, f"other: {msg}")
    return run


def first_error_in(run: CheckRun, path: Path, f: Func) -> str | None:
    for file, n, msg in run.errors:
        if file == str(path.resolve()) and f.line <= n <= f.end:
            return f"{f.name} line {n}: {msg}"
    return None


def run_fault(exe: Path, kind: str, timeout: float, budget: float, fault: dict[str, object],
              targets: dict[str, Target], harness: Path | None = None, src_root: Path = ROOT,
              retry_timeout: float | None = None, retry_budget: float | None = None) -> dict[str, object]:
    """One planted fault: its script copied with the fault applied, then CrossHair on its catchers at `timeout`;
    if missed and a retry_timeout is given, once more at retry_timeout, stopped at the first counterexample.
    `harness` replaces tools/crosshair_step.py as the file of the h_* catchers, and `src_root` the checkout the
    scripts are copied from (tests: sabotaged copies)."""
    import time
    t0 = time.monotonic()
    fid, rel = str(fault.get("id")), str(fault.get("file"))
    catchers = str_list(fault.get("functions"))
    old, new = str(fault.get("old")), str(fault.get("new"))
    base: dict[str, object] = {"id": fid, "file": rel, "functions": catchers, "why": str(fault.get("why", ""))}
    src = (src_root / rel).read_text(encoding="utf-8")
    if src.count(old) != 1:
        return {**base, "caught": False, "error": f"fault text occurs {src.count(old)} times in {rel}, not once"}
    with tempfile.TemporaryDirectory(prefix="custodes-crosshair-fault-") as td:
        tmp = Path(td)
        for s in SCRIPTS:                       # copies of both scripts, the faulted one changed
            shutil.copyfile(src_root / s, tmp / Path(s).name)
        (tmp / Path(rel).name).write_text(src.replace(old, new), encoding="utf-8")
        tlist: list[tuple[Path, Func]] = []
        for c in catchers:
            t = targets.get(c)
            if t is None:
                return {**base, "caught": False, "error": f"{c} is not a declared function"}
            path = (harness or ROOT / SELF) if t.file == SELF else tmp / Path(t.file).name
            f = locate(path, path.stem).get(c)
            if f is None:
                return {**base, "caught": False, "error": f"{c} not found in {path.name}"}
            tlist.append((path, f))
        run = run_check(exe, kind, timeout, budget, tlist, tmp)
        cx = next((e for e in (first_error_in(run, p, f) for p, f in tlist) if e is not None), None)
        passes = [timeout]
        if (cx is None or run.exit != 1) and retry_timeout is not None and retry_timeout > timeout:
            run = run_check(exe, kind, retry_timeout, retry_budget or budget, tlist, tmp, stop_at_error=True)
            cx = next((e for e in (first_error_in(run, p, f) for p, f in tlist) if e is not None), None)
            passes.append(retry_timeout)
    caught = cx is not None and run.exit == 1
    outcome = "caught" if caught else ("not_reached" if run.timed_out else "missed")
    return {**base, "caught": caught, "outcome": outcome, "counterexample": cx, "exit": run.exit,
            "passes_s": passes, "seconds": round(time.monotonic() - t0, 1),
            "budget_s": retry_budget if len(passes) > 1 and retry_budget else budget}


def check_one_fault(fid: str, timeout: float | None = None, src_root: Path = ROOT,
                    harness: Path | None = None, retry_timeout: float | None = None) -> dict[str, object]:
    """One planted fault of tools/crosshair.toml, by id, as the step runs it: the configured budgets, or `timeout`
    and `retry_timeout`."""
    cfg = load_toml(CONFIG)
    an = table(cfg.get("analysis"))
    kind = str(an.get("kind", "PEP316"))
    t = float(timeout) if timeout is not None else float(cast("float", an.get("per_condition_timeout", 10)))
    budget = float(cast("float", an.get("budget_s", 900)))
    rt = (float(retry_timeout) if retry_timeout is not None
          else float(cast("float", an.get("fault_per_condition_timeout", t))))
    rb = float(cast("float", an.get("fault_budget_s", budget)))
    targets = {str(f.get("name")): Target(str(f.get("name")), str(f.get("file")), str(f.get("script", f.get("file"))))
               for f in tables(cfg.get("function"))}
    fault = next((f for f in tables(cfg.get("fault")) if f.get("id") == fid), None)
    if fault is None:
        raise StepError(f"no planted fault {fid} in tools/crosshair.toml")
    return run_fault(crosshair_exe(), kind, t, budget, fault, targets, harness, src_root, rt, rb)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--result", required=True, help="write the tool step result JSON here")
    ap.add_argument("--only", action="append", default=[], help="check only this function (repeatable)")
    ap.add_argument("--timeout", type=float, help="override per_condition_timeout (seconds)")
    ap.add_argument("--budget", type=float, help="override budget_s and fault_budget_s (wall seconds per process)")
    ap.add_argument("--fault-timeout", type=float,
                    help="override fault_per_condition_timeout (seconds): the retry of a missed planted fault")
    a = ap.parse_args(argv)
    gil = getattr(sys, "_is_gil_enabled", None)
    gil_off = not bool(gil()) if callable(gil) else False
    cfg = load_toml(CONFIG)
    an = table(cfg.get("analysis"))
    kind = str(an.get("kind", "PEP316"))
    timeout = float(a.timeout) if a.timeout is not None else float(cast("float", an.get("per_condition_timeout", 10)))
    budget = float(cast("float", an.get("budget_s", 900)))
    f_timeout = (float(a.fault_timeout) if a.fault_timeout is not None
                 else float(cast("float", an.get("fault_per_condition_timeout", timeout))))   # the retry's
    f_budget = float(cast("float", an.get("fault_budget_s", budget)))
    if a.budget is not None:
        budget = f_budget = float(a.budget)
    jobs = int(cast("int", an.get("jobs", 2)))
    fcfg = tables(cfg.get("function"))
    declared = {str(f.get("name")): int(cast("int", f.get("conditions", 0))) for f in fcfg}
    targets = {str(f.get("name")): Target(str(f.get("name")), str(f.get("file")), str(f.get("script", f.get("file"))))
               for f in fcfg}
    only: list[str] = [str(x) for x in cast("list[object]", a.only)]
    unknown = sorted(set(only) - set(declared))
    if unknown:
        print(f"crosshair step: --only names not in tools/crosshair.toml: {unknown}", file=sys.stderr)
        return 2
    wanted = [n for n in declared if not only or n in only]
    problems: list[str] = []
    try:
        version = metadata.version("crosshair-tool")   # package metadata only; the tracer is not imported
        exe = crosshair_exe()
        funcs: dict[str, Func] = {}
        for rel in sorted({t.file for t in targets.values()}):
            funcs.update(locate(ROOT / rel, Path(rel).stem))
        listed = list_targets(exe, kind, [ROOT / r for r in sorted({t.file for t in targets.values()})])
        listed_checked = {str(t.get("name")) for t in listed if t.get("checked") is True}
        if listed_checked != set(declared):
            problems.append(f"CrossHair would check {sorted(listed_checked)}, tools/crosshair.toml declares "
                            f"{sorted(declared)}")
        for n in declared:
            got = len(funcs[n].posts) if n in funcs else -1
            if got != declared[n]:
                problems.append(f"{n}: {got} postconditions in the docstring, {declared[n]} declared")
        groups: dict[str, list[tuple[Path, Func]]] = {}
        for n in wanted:
            if n in funcs:
                groups.setdefault(targets[n].script, []).append((ROOT / targets[n].file, funcs[n]))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {s: pool.submit(run_check, exe, kind, timeout, budget, tl, ROOT / "python")
                    for s, tl in groups.items()}
            runs = {s: fut.result() for s, fut in futs.items()}
            fault_cfg = [f for f in tables(cfg.get("fault"))
                         if not only or set(str_list(f.get("functions"))) <= set(only)]

            def one_fault(fc: dict[str, object]) -> dict[str, object]:
                return run_fault(exe, kind, timeout, budget, fc, targets, retry_timeout=f_timeout,
                                 retry_budget=f_budget)
            faults = list(pool.map(one_fault, fault_cfg))
    except (StepError, OSError, subprocess.SubprocessError, metadata.PackageNotFoundError) as e:
        print(f"crosshair step: could not run: {e}", file=sys.stderr)
        return 2
    conditions: list[dict[str, object]] = []
    items: list[str] = []
    for n in wanted:
        fn = funcs.get(n)
        if fn is None:
            continue
        path, run = str((ROOT / targets[n].file).resolve()), runs[targets[n].script]
        st = [run.status.get((path, p), "inconclusive" if run.timed_out else "not_reported") for p in fn.posts]
        for p, s in zip(fn.posts, st):
            conditions.append({"function": n, "line": p, "status": s})
        if fn.posts and all(s != "not_reported" for s in st) and n in listed_checked:
            items.append(n)
        for file, line, msg in run.errors:
            if file == path and fn.line <= line <= fn.end and line not in fn.posts:
                problems.append(f"{n}: error at line {line}: {msg}")
    n_conf = sum(1 for c in conditions if c["status"] == "confirmed")
    n_nr = sum(1 for c in conditions if c["status"] == "not_refuted")
    inconclusive = [f"{c['function']} line {c['line']}" for c in conditions if c["status"] == "inconclusive"]
    not_reached = [str(fr["id"]) for fr in faults if fr.get("outcome") == "not_reached"]
    n_bad = len(conditions) - n_conf - n_nr - len(inconclusive)
    for c in conditions:
        if c["status"] not in ("confirmed", "not_refuted", "inconclusive"):
            problems.append(f"{c['function']} line {c['line']}: {c['status']}")
    for fr in faults:
        if not fr["caught"] and fr.get("outcome") != "not_reached":
            problems.append(f"planted fault {fr['id']} NOT caught" + (f" ({fr['error']})" if "error" in fr else ""))
    files = sorted({targets[n].file for n in items} | {targets[n].script for n in items})
    rc_tool = max((r.exit for r in runs.values()), default=0)
    res: dict[str, object] = {
        "tool": "crosshair", "version": version,
        "command": [sys.executable, SELF, "--result", str(a.result),
                    *[x for n in only for x in ("--only", n)],
                    *(["--timeout", str(a.timeout)] if a.timeout is not None else []),
                    *(["--fault-timeout", str(a.fault_timeout)] if a.fault_timeout is not None else [])],
        "tool_commands": [[c.replace(str(ROOT) + "/", "") for c in r.command] for r in runs.values()],
        "scope_actual": {"files": {rel: sha256(ROOT / rel) for rel in files},
                         "families": ["contracts"], "items": sorted(items)},
        "coverage": {"checked": n_conf + n_nr, "in_scope": sum(declared.values())},
        "result": {"pass": n_conf + n_nr, "fail": n_bad, "exit": rc_tool, "confirmed": n_conf,
                   "not_refuted": n_nr, "per_condition_timeout_s": timeout,
                   "fault_per_condition_timeout_s": f_timeout,
                   "inconclusive": len(inconclusive), "inconclusive_conditions": inconclusive,
                   "faults_not_reached": not_reached,
                   "verdict": "FAIL" if problems else ("INCONCLUSIVE" if inconclusive or not_reached else "PASS"),
                   "note": "CrossHair is search, not proof: not_refuted = no counterexample within the budget"},
        "conditions": conditions,
        "faults": faults,
        "headroom": headroom(cfg, faults, runs, budget),
        "problems": problems,
        "config": {"tools/crosshair.toml": sha256(CONFIG)},
        "gil_off": gil_off,
        "crosshair_process": "separate subprocess (its tracer enables the GIL there, never in this process)",
    }
    Path(a.result).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    caught = sum(1 for fr in faults if fr["caught"])
    print(f"crosshair {version}: {len(items)} functions, {len(conditions)} postconditions searched at "
          f"{timeout:g} s each: {n_conf} confirmed over all paths, {n_nr} not refuted within budget, "
          f"{n_bad} failed; planted faults caught {caught}/{len(faults)}")
    for fr in faults:
        print(f"  fault {fr['id']}: {str(fr.get('outcome', 'caught' if fr['caught'] else 'missed')).upper()}: "
              f"{fr.get('counterexample')}")
    for prob in problems:
        print(f"  PROBLEM: {prob}")
    if inconclusive or not_reached:
        print(f"  INCONCLUSIVE: {len(inconclusive)} condition(s) not finished within the wall budget"
              + (f" ({', '.join(inconclusive[:8])})" if inconclusive else "")
              + (f"; planted fault(s) not reached: {', '.join(not_reached)}" if not_reached else ""))
    print(f"crosshair: PASS={n_conf + n_nr} FAIL={n_bad + len([f for f in faults if not f['caught']]) - len(not_reached)} "
          f"INCONCLUSIVE={len(inconclusive) + len(not_reached)}")
    if problems:
        return 1
    return 3 if inconclusive or not_reached else 0


def headroom(cfg: dict[str, object], faults: list[dict[str, object]], runs: dict[str, CheckRun],
             budget: float) -> dict[str, object]:
    """The measured idle times of tools/crosshair.toml [measured] beside this run's: how far each is from its
    budget (a fault's search time against its wall budget), so shrinking headroom shows before it fails."""
    measured = table(cfg.get("measured"))
    return {"idle": measured,
            "faults": {str(f["id"]): {"seconds": f.get("seconds"), "budget_s": f.get("budget_s"),
                                      "headroom_s": round(float(cast("float", f.get("budget_s") or 0))
                                                          - float(cast("float", f.get("seconds") or 0)), 1)}
                       for f in faults},
            "check_budget_s": budget, "checks_timed_out": sorted(s for s, r in runs.items() if r.timed_out)}


# ---- CrossHair harness ----------------------------------------------------------------------------------
# Analysed by CrossHair in its own process only; never called by the step. Inputs are integers >= 0 plus a
# boolean INF mask per value, turned into the scripts' values [0, inf]. The scripts are imported only when
# CUSTODES_CROSSHAIR_SCRIPTS is set (the step sets it for the crosshair process, never for itself).
# The reference helpers below (_plus, ref_lawvere_ok, ref_consistent_ok) state the preconditions independently of
# the code under test.

_MODS: dict[str, ModuleType] = {}
if os.environ.get(ENV_SCRIPTS):
    sys.path.insert(0, os.environ[ENV_SCRIPTS])
    for _name in ("check_kan_bounds", "check_verdicts"):
        _MODS[_name] = importlib.import_module(_name)

Num = int | float   # an integer value, or INF


def _kb() -> ModuleType:
    return _MODS["check_kan_bounds"]


def _cv() -> ModuleType:
    return _MODS["check_verdicts"]


def _plus(a: Num, b: Num) -> Num:
    return INF if a == INF or b == INF else a + b


def _sp(d: list[list[int]], dinf: list[list[bool]]) -> list[list[Num]]:
    return [[INF if dinf[i][j] else d[i][j] for j in range(len(d))] for i in range(len(d))]


def _vals(v: list[int], vinf: list[bool]) -> list[Num]:
    return [INF if vinf[i] else v[i] for i in range(len(v))]


def ref_shape_ok(d: list[list[int]], dinf: list[list[bool]]) -> bool:
    n = len(d)
    return (1 <= n <= 3 and len(dinf) == n and all(len(r) == n for r in d) and all(len(r) == n for r in dinf)
            and all(e >= 0 for r in d for e in r))


def ref_lawvere_ok(sp: list[list[Num]]) -> bool:
    """Zero diagonal and the triangle inequality: a finite Lawvere space."""
    n = len(sp)
    return (all(sp[i][i] == 0 for i in range(n))
            and all(sp[i][k] <= _plus(sp[i][j], sp[j][k]) for i in range(n) for j in range(n) for k in range(n)))


def ref_data_ok(n: int, ps: list[int], vs: list[int], vinf: list[bool]) -> bool:
    return 1 <= len(ps) <= 3 and len(vs) == len(vinf) == len(ps) and all(0 <= p < n for p in ps) and \
        all(v >= 0 for v in vs)


def ref_consistent_ok(sp: list[list[Num]], ps: list[int], f: list[Num]) -> bool:
    """Some nonexpansive g extends the data: f_a <= f_b + d(p_b, p_a) for every two observations."""
    return all(f[a] <= _plus(f[b], sp[ps[b]][ps[a]]) for a in range(len(ps)) for b in range(len(ps)))


def h_kan_band(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
               x: int) -> bool:
    """check_kan_bounds: on a Lawvere space with consistent data the band is never empty, L(x) <= U(x).

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf)) and 0 <= x < len(d)
    pre: ref_data_ok(len(d), ps, vs, vinf) and ref_consistent_ok(_sp(d, dinf), ps, _vals(vs, vinf))
    post: __return__
    """
    sp, f = _sp(d, dinf), _vals(vs, vinf)
    return bool(_kb().L(sp, ps, f, x) <= _kb().U(sp, ps, f, x))


def h_kan_observed(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
                   x: int) -> bool:
    """check_kan_bounds: at an observed point x, L(x) and U(x) both equal the observed value.

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf)) and x in ps
    pre: ref_data_ok(len(d), ps, vs, vinf) and ref_consistent_ok(_sp(d, dinf), ps, _vals(vs, vinf))
    post: __return__
    """
    sp, f = _sp(d, dinf), _vals(vs, vinf)
    v = f[ps.index(x)]
    return bool(_kb().L(sp, ps, f, x) == v and _kb().U(sp, ps, f, x) == v)


def h_kan_enclosure(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
                    g: list[int], ginf: list[bool]) -> bool:
    """check_kan_bounds: every admissible g (nonexpansive, agreeing with the data) lies in the band:
    L(x) <= g(x) <= U(x) at every x.

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf))
    pre: ref_data_ok(len(d), ps, vs, vinf)
    pre: len(g) == len(ginf) == len(d) and all(v >= 0 for v in g)
    post: __return__
    """
    sp, f, gv, n = _sp(d, dinf), _vals(vs, vinf), _vals(g, ginf), len(d)
    if not _kb().admissible(sp, ps, f, gv, n):
        return True
    return all(_kb().L(sp, ps, f, x) <= gv[x] <= _kb().U(sp, ps, f, x) for x in range(n))


def h_ver_band(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
               x: int) -> bool:
    """check_verdicts: on a Lawvere space with consistent data the band is never empty, L(x) <= U(x).

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf)) and 0 <= x < len(d)
    pre: ref_data_ok(len(d), ps, vs, vinf) and ref_consistent_ok(_sp(d, dinf), ps, _vals(vs, vinf))
    post: __return__
    """
    sp, obs = _sp(d, dinf), list(zip(ps, _vals(vs, vinf)))
    return bool(_cv().L(sp, obs, x) <= _cv().U(sp, obs, x))


def h_ver_observed(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
                   x: int) -> bool:
    """check_verdicts: at an observed point x, L(x) and U(x) both equal every observation at x.

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf)) and x in ps
    pre: ref_data_ok(len(d), ps, vs, vinf) and ref_consistent_ok(_sp(d, dinf), ps, _vals(vs, vinf))
    post: __return__
    """
    sp, obs = _sp(d, dinf), list(zip(ps, _vals(vs, vinf)))
    lo, hi = _cv().L(sp, obs, x), _cv().U(sp, obs, x)
    return all(lo == v and hi == v for p, v in obs if p == x)


def h_ver_enclosure(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
                    g: list[int], ginf: list[bool]) -> bool:
    """check_verdicts: every admissible g lies in the band: L(x) <= g(x) <= U(x) at every x.

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf))
    pre: ref_data_ok(len(d), ps, vs, vinf)
    pre: len(g) == len(ginf) == len(d) and all(v >= 0 for v in g)
    post: __return__
    """
    sp, obs, gv = _sp(d, dinf), list(zip(ps, _vals(vs, vinf))), _vals(g, ginf)
    if not _cv().admissible(sp, obs, gv):
        return True
    return all(_cv().L(sp, obs, x) <= gv[x] <= _cv().U(sp, obs, x) for x in range(len(gv)))


def h_ver_diagnose(d: list[list[int]], dinf: list[list[bool]], ps: list[int], vs: list[int], vinf: list[bool],
                   x: int, tau: int) -> str:
    """check_verdicts.diagnose on the claim g(x) > tau.

    pre: ref_shape_ok(d, dinf) and ref_lawvere_ok(_sp(d, dinf)) and 0 <= x < len(d) and tau >= 0
    pre: ref_data_ok(len(d), ps, vs, vinf)
    post: (__return__ == 'inconsistent') == (not ref_consistent_ok(_sp(d, dinf), ps, _vals(vs, vinf)))
    post: __return__ != 'accept' or tau < _cv().L(_sp(d, dinf), list(zip(ps, _vals(vs, vinf))), x)
    post: __return__ != 'reject' or _cv().U(_sp(d, dinf), list(zip(ps, _vals(vs, vinf))), x) < tau
    post: __return__ != 'ambiguous' or _cv().L(_sp(d, dinf), list(zip(ps, _vals(vs, vinf))), x) <= tau <= _cv().U(_sp(d, dinf), list(zip(ps, _vals(vs, vinf))), x)
    """
    return str(_cv().diagnose(_sp(d, dinf), list(zip(ps, _vals(vs, vinf))), x, tau))


if __name__ == "__main__":
    sys.exit(main())
