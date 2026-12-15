"""Run CrossHair (PEP 316 contracts) on every contract of fts_contracts.py and every negative control of fts_controls.py
(the check-script helpers of "Field Theoretic Self-Attention", Matrix edition 5 and Category edition 3).

Usage: python3 docs/paper/fts/falsify/crosshair/run_crosshair.py
   or: python3 docs/paper/fts/tools/bt_run.py docs/paper/fts/falsify/crosshair/run_crosshair.py
Each `c_*` / `n_*` function is analysed in its own `crosshair check --analysis_kind=PEP316 --report_all` process
(at most WORKERS at a time) with a per-condition CPU timeout.
  contract `c_*`: PASS iff CrossHair exits 0 with no error line (no counterexample within the bound; numerical-level
                  support only), reports a result for every postcondition, and never reports that it could not
                  meet the preconditions (a vacuous run is a FAIL);
  control  `n_*`: PASS iff CrossHair exits 1 and reports a counterexample ("false when calling ...") to it.
Also checked: loading the helpers (helpers.py) in a plain interpreter prints nothing and leaves the global random
state unchanged, and both modules' concrete smoke runs (main()) exit 0 and print exactly their pinned
`PASS n / FAIL 0` line.
Prints PASS/FAIL per item and `PASS n / FAIL m`; exit status 0 iff FAIL is 0.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
WORKERS = 2
PER_CONDITION_TIMEOUT = 20.0  # CPU seconds per postcondition
PER_PATH_TIMEOUT = 4.0        # CPU seconds per execution path
WALL_TIMEOUT = 600.0          # seconds per crosshair process (a timeout is a FAIL)
LINE = re.compile(r"^(?P<file>.*?):(?P<line>\d+): (?P<level>info|error|warning): (?P<msg>.*)$")


@dataclass(frozen=True)
class Target:
    module: str
    func: str
    control: bool
    n_post: int


@dataclass(frozen=True)
class Outcome:
    target: Target
    ok: bool
    summary: str
    detail: str
    seconds: float


def targets(module: str, prefix: str, control: bool) -> list[Target]:
    """The `prefix*` functions of `module` and their numbers of `post:` lines (read from the source, not imported)."""
    with open(os.path.join(HERE, module + ".py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    out: list[Target] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(prefix):
            doc = ast.get_docstring(node) or ""
            n_post = sum(1 for ln in doc.splitlines() if ln.strip().startswith("post:"))
            out.append(Target(module, node.name, control, n_post))
    return out


def analyse(t: Target) -> Outcome:
    cmd = ["crosshair", "check", "--analysis_kind=PEP316", "--report_all",
           f"--per_condition_timeout={PER_CONDITION_TIMEOUT}", f"--per_path_timeout={PER_PATH_TIMEOUT}",
           f"{t.module}.{t.func}"]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=WALL_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        return Outcome(t, False, f"wall-clock timeout after {WALL_TIMEOUT:.0f}s", "", time.perf_counter() - t0)
    dt = time.perf_counter() - t0
    msgs = [m for m in (LINE.match(ln) for ln in r.stdout.splitlines()) if m is not None]
    errors = [m.group("msg") for m in msgs if m.group("level") == "error"]
    infos = [m.group("msg") for m in msgs if m.group("level") == "info"]
    detail = (r.stdout + r.stderr).strip()
    if t.control:
        cex = [e for e in errors if e.startswith("false when calling")]
        ok = r.returncode == 1 and len(cex) > 0
        summary = f"counterexample found: {cex[0]}" if cex else f"NO counterexample (exit {r.returncode})"
    else:
        confirmed = sum(1 for i in infos if i.startswith("Confirmed over all paths"))
        vacuous = [i for i in infos if "precondition" in i.lower()]
        ok = r.returncode == 0 and not errors and not vacuous and len(infos) >= t.n_post
        summary = (f"no counterexample; {len(infos)} postcondition results for {t.n_post} post lines, "
                   f"{confirmed} confirmed over all paths" if ok else f"exit {r.returncode}: " + "; ".join(errors or infos))
    return Outcome(t, ok, summary, detail, dt)


def side_effect_check() -> tuple[bool, str]:
    """Load helpers.py in a plain interpreter: nothing printed, global random state unchanged."""
    code = ("import random; s = random.getstate(); import helpers as h; "
            "print(repr(h.IMPORT_STDOUT), h.IMPORT_RANDOM_OK, random.getstate() == s)")
    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, check=False)
    return r.returncode == 0 and r.stdout.strip() == "'' True True", (r.stdout + r.stderr).strip()


SMOKE_OUTPUT = {"fts_contracts": "PASS 162 / FAIL 0\n", "fts_controls": "PASS 37 / FAIL 0\n"}  # pinned fact counts


def smoke(module: str) -> tuple[bool, str]:
    """Run module.main() as a script: exit 0 and stdout exactly the pinned `PASS n / FAIL 0` line, nothing else."""
    r = subprocess.run([sys.executable, module + ".py"], cwd=HERE, capture_output=True, text=True, check=False)
    lines = (r.stdout + r.stderr).strip().splitlines()
    return (r.returncode == 0 and r.stdout == SMOKE_OUTPUT[module] and r.stderr == "",
            lines[-1] if lines else f"no output, exit {r.returncode}")


def main() -> None:
    print(f"crosshair-tool {version('crosshair-tool')}, Python {sys.version.split()[0]}; "
          f"per_condition_timeout={PER_CONDITION_TIMEOUT}s, per_path_timeout={PER_PATH_TIMEOUT}s, workers={WORKERS}")
    passed = failed = 0

    def record(ok: bool, line: str) -> None:
        nonlocal passed, failed
        passed += ok
        failed += not ok
        print(("PASS  " if ok else "FAIL  ") + line)

    ok, out = side_effect_check()
    record(ok, f"loading helpers prints nothing and keeps the global random state  [{out}]")
    for mod in ("fts_contracts", "fts_controls"):
        ok, out = smoke(mod)
        record(ok, f"concrete smoke run of {mod}.main()  [{out}]")
    ts = targets("fts_contracts", "c_", False) + targets("fts_controls", "n_", True)
    ts.sort(key=lambda t: -t.n_post)  # longest analyses first, for better packing on the workers
    n_ctl = sum(t.control for t in ts)
    record(n_ctl >= 4 and len(ts) - n_ctl >= 15, f"{len(ts)} targets found: {len(ts) - n_ctl} contracts (>= 15), "
           f"{n_ctl} negative controls (>= 4)")
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(analyse, ts))
    for o in results:
        kind = "control " if o.target.control else "contract"
        record(o.ok, f"{kind} {o.target.module}.{o.target.func:24s} {o.seconds:6.1f}s  {o.summary}")
        if not o.ok:
            print("      " + o.detail.replace("\n", "\n      "))
    print(f"\nCrossHair wall time {time.perf_counter() - t_all:.1f}s")
    print(f"PASS {passed} / FAIL {failed}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
