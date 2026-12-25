"""The release smoke lane (R024, 19 Dec 2026: "smoke/unit test the runs so we stop doing this").

A release battery must pass when it is launched. The cold battery of 19 Dec 2026 ran 98 minutes and failed, and every
failure could have been found in minutes: it kept running for 94 minutes after G0 failed at 227 s. This module is the
lane that prevents that. It has three parts, all standard library only (the runner imports it; it imports the runner
only inside `run_lane`, so there is no cycle).

1. Fail fast. `fail_fast_on(cfg)` is true for a release run unless `--no-fail-fast`, and for any run with
   `--fail-fast`. `on_outcome` is called by the runner's pool after each step ends: the first deciding step (not a
   record-only one) to end FAIL or ERROR cancels the run, so running steps are stopped, pending steps never start,
   and the run says which step stopped it.
2. Cheap first. `schedule_key` orders ready steps run_first, then every step estimated at or under CHEAP_LIMIT_S
   (10 minutes) before any longer one, then longest first within each class. Under fail-fast this puts a cheap
   failure in front of the first long step. `ordering_problems` checks steps.toml against the same rule.
3. The smoke command, `python -m custodes_cert.smoke`: the static checks (every step classified, order,
   generated files current, the claw's scope against the beartype step's declared scope, the mutation step's stage
   and its list of equivalent mutants against the current code, the paper's counts), then
   every step's cheap form (the
   runner over the cheap steps, plus a reduced mutation run), in under 15 minutes on 5 slots, ending in a smoke
   receipt. Exit 0 only when every check passed.

Smoke receipt (schema custodes.smoke/1, unsigned JSON, `smoke.receipt.json` in the report folder). The release launch
checklist reads it:
    schema          "custodes.smoke/1"
    commit          git HEAD of the checkout
    tree_hash       tree hash (custodes_cert.treehash) when the lane ended; equals tree_hash_start or the lane failed
    tree_hash_start tree hash when the lane began
    tree_exclude    the paths left out of both hashes (the report folder and .custodiet)
    steps_toml      sha256 of steps.toml
    started, finished  UTC ISO-8601; wall_s  seconds; jobs  CPU slots; fail_fast  true
    verdict         "PASS" or "FAIL"; first_failure  null or {"check", "why"}
    checks          [{"id", "kind": "static"|"step"|"extra", "verdict": "PASS"|"FAIL"|"ERROR"|"SKIP", "elapsed_s", "detail"}]
    step_list       [{"id", "form": "step"|"extra"|"auto"|"skipped", "why"}] for every step of steps.toml
    digest          sha256 of the canonical JSON of every other key
A launch accepts a receipt when verdict is PASS, schema matches, tree_hash equals the tree it is about to run on,
and step_list names every step of that tree's steps.toml (the classification is checked again at launch).

The lane never signs, never writes into the checkout, and never reuses: it runs real checks, each in its cheap form."""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from . import receipt as _receipt
from . import treehash
from .schema import canonical, loads

# The runner's Step, StepOutcome and context are passed as Any: this module is imported by the runner, so it cannot
# import them, and beartype.claw (the test suite) cannot resolve a name that exists only under TYPE_CHECKING.

SCHEMA = "custodes.smoke/1"
RECEIPT_NAME = "smoke.receipt.json"
RECEIPT_ENV = "CUSTODES_SMOKE_RECEIPT"       # names the receipt a release launch reads, as --smoke-receipt does
R_SMOKE = "preflight: smoke receipt refused"
CHEAP_LIMIT_S = 600          # a step estimated at or under this is cheap: it runs before any longer one
MUTATION_GLOB = "gates.g8_scope.x_match__mutmut_*"   # equals tools/mutmut_step.py PLANT_GLOB (tests check)
BUDGET_S = 15 * 60           # the lane's wall-time promise
DEFAULT_JOBS = 7             # 7 slots, one more than the suite has parts; at most 12 threads together (THREADS)
THREADS = 12                 # what the slots and the reduced mutation run beside them may use at the same moment
DECIDING = "decide"
# cheap forms that change what a step runs, through its environment: tests/test_g3_wrapper_regression.py replays the
# 18 Dec exports of the machine-local Alexandria store (about 12 minutes of one process, and a result that depends on the
# machine's store); with no store it runs its committed-fixture cases only. A release battery runs it in full.
REGRESS_STORE_ENV = "CUSTODES_REGRESS_STORE"
FAIL_FAST = "FAIL-FAST: "     # the run line that names the step that stopped it

# ---------------------------------------------------------------------------------------- classification
# Every step of steps.toml is exactly one of these. A step added to steps.toml and named in none of them makes the
# lane refuse (classification_problems), so a new step cannot silently miss the smoke lane.

# run through the runner, as they are: each is under 5 minutes alone (the three beartype parts are the whole
# suite but the lean_kernel tests, in three, and the merge reads their results)
RUNNER_STEPS: tuple[str, ...] = (
    "g0", "g1", "g2", "g4", "g5", "g6", "g7", "mypy", "pyright", "z3", "arb_enclosures", "arb_mediation_exact",
    "cadabra_tensors", "sage_homology", "imaging", "clippy", "decidematch", "beartype_part1", "beartype_part2",
    "beartype_part3", "beartype_part4", "beartype_part5", "beartype_part6", "beartype", "pytest_scripts", "g8")
# the preflight runs by itself, in process, first, whenever a heavy step is selected
AUTO_STEPS: tuple[str, ...] = ("preflight",)
# reduced forms, run by the lane beside the runner: id -> what runs
EXTRA_STEPS: dict[str, str] = {
    "mutmut": "the mutation run on gates.g8_scope only, with the planted fault (tools/mutmut_step.py --only)",
    "selftest_advanced": "the A side only: every count and total of the paper recomputed (the B side plants faults "
                         "in a copy of the repository and takes the better part of an hour)",
}
# not run by the lane, each with the reason; a step needing this list to grow needs a cheap form first
SKIPPED_BY_DESIGN: dict[str, str] = {
    "g3": "the independent kernel replay: hours, and certified work the lane must not repeat",
    "selftest": "needs the Rust CLI built (a release cargo build) and runs about 4 minutes on top",
    "docstats": "rewrites README.md and docs/SELFTEST.md from the self-test's results, so it needs the self-test",
    "pytest_lean": "the lean_kernel tests: Lean and kernel runs, about 40 minutes on top; G3's cold and incremental "
                   "runs are certified work",
    "crosshair": "symbolic search with a fixed 690 s budget, no reduced form",
    "sandboxbuild": "builds the Lean library in the bubblewrap sandbox; the cold build is the runner's own build",
    "attacks": "waits for G3 and G4 and replays their fixtures",
}


def fail_fast_on(cfg: object) -> bool:
    """True when the run stops at the first failed deciding step: --fail-fast, or a release run without
    --no-fail-fast (RunConfig.fail_fast None means that default)."""
    ff = getattr(cfg, "fail_fast", None)
    return bool(getattr(cfg, "release", False)) if ff is None else bool(ff)


def schedule_key(step: Any, pos: int) -> tuple[bool, bool, int, int]:
    """Sort key of ready steps under fail-fast: run_first steps (G0), then every cheap step before any step
    estimated over CHEAP_LIMIT_S, then longest estimate first inside each class (the long steps of a class take
    the first slots), then file order."""
    return (not step.run_first, step.est_s > CHEAP_LIMIT_S, -step.est_s, pos)


def on_outcome(ctx: Any, step: Any, outcome: Any) -> None:
    """Called by the runner's pool after each step ends. Under fail-fast the first deciding step to end FAIL or
    ERROR cancels the run: running steps are stopped, pending steps are SKIP, and one line names the step. This choice is
    not in the decision table (stepdecide.py): it says when to stop, and changes no verdict."""
    if not fail_fast_on(ctx.cfg) or step.kind != DECIDING or outcome.status not in ("FAIL", "ERROR"):
        return
    if ctx.cancel.is_set():
        return
    ctx.cancel.set()
    ctx.emit({"kind": "done", "text": f"{FAIL_FAST}{step.id}: {outcome.status}: {outcome.summary[:240]}; the other "
                                      "steps are stopped and none starts"})


# --------------------------------------------------------------------------------------------- static checks

def classification_problems(step_ids: Sequence[str]) -> list[str]:
    """Every step of steps.toml is run by the runner, is a reduced form, is automatic, or is skipped with a reason;
    none is in two places; none of the lists names a step that is not in steps.toml."""
    where: dict[str, list[str]] = {}
    for label, ids in (("runner", RUNNER_STEPS), ("auto", AUTO_STEPS), ("extra", tuple(EXTRA_STEPS)),
                       ("skipped", tuple(SKIPPED_BY_DESIGN))):
        for i in ids:
            where.setdefault(i, []).append(label)
    out: list[str] = []
    for i in step_ids:
        if i not in where:
            out.append(f"step {i!r} is not classified in custodes_cert/smoke.py (RUNNER_STEPS, AUTO_STEPS, "
                       "EXTRA_STEPS or SKIPPED_BY_DESIGN): the smoke lane would not run it")
    for i, w in sorted(where.items()):
        if len(w) > 1:
            out.append(f"step {i!r} is classified twice: {', '.join(w)}")
        if i not in step_ids:
            out.append(f"smoke.py classifies {i!r}, which is not a step of steps.toml")
    return out


def ordering_problems(steps: Sequence[Any]) -> list[str]:
    """steps.toml lists every cheap step (estimate at or under CHEAP_LIMIT_S) before any longer one, except the
    gates, which keep their number order for the GUI (G3 is long and sits between G2 and G4); and the start order the
    scheduler gives the whole registry under fail-fast has no long step before a cheap one."""
    out: list[str] = []
    long_seen: str | None = None
    for s in steps:
        if s.est_s > CHEAP_LIMIT_S:
            if long_seen is None and not re.fullmatch(r"g\d", s.id):
                long_seen = s.id
        elif long_seen is not None and not re.fullmatch(r"g\d", s.id):
            out.append(f"steps.toml: {s.id} (~{s.est_s} s) is listed after {long_seen}, which is estimated over "
                       f"{CHEAP_LIMIT_S} s: every cheap step is listed first")
    ordered = sorted(steps, key=lambda s: schedule_key(s, steps.index(s)))
    first_long = next((i for i, s in enumerate(ordered) if s.est_s > CHEAP_LIMIT_S and not s.run_first), None)
    if first_long is not None:
        late = [s.id for s in ordered[first_long:] if s.est_s <= CHEAP_LIMIT_S and not s.run_first]
        if late:
            out.append(f"schedule: {late[0]} would start after {ordered[first_long].id}, which is over "
                       f"{CHEAP_LIMIT_S} s")
    return out


def _load_by_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def scope_problems(root: Path, step_id: str = "beartype", timeout_s: int = 300,
                   registry: Path | None = None) -> tuple[list[str], str]:
    """The files the claw decorates while pytest only collects the suite (every test module's top-level imports),
    against the files steps.toml declares for the step. A decorated file that is not declared is scope creep, the
    G8 refusal that failed the 19 Dec 2026 battery after 94 minutes. Returns (problems, detail). The real run can
    decorate more (a module a test imports inside a function): the beartype parts and G8 settle that."""
    bs = _load_by_path("custodes_smoke_beartype_step", root / "tools" / "beartype_step.py")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="custodes-smoke-claw-") as td:
        rec_dir = Path(td) / "records"
        env = bs.claw_env(rec_dir)
        cmd = [sys.executable, "-m", "pytest", *bs.SUITE_ARGS, "--collect-only", "-q", "-p", "no:cacheprovider"]
        r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, errors="replace", timeout=timeout_s,
                           check=False)
        if r.returncode not in (0, 5):
            return ([f"pytest could not collect the suite under the claw (exit {r.returncode}): "
                     f"{(r.stdout + r.stderr).strip()[-300:]}"], "")
        decorated: set[str] = set()
        for rec in bs.read_records(rec_dir):
            for m in cast("list[dict[str, str]]", rec.get("modules", [])):
                decorated.add(bs.checkout_path(root, m["name"], m["file"]))
    declared = set(cast("list[str]", bs.declared_files(root, registry or root / "steps.toml", step_id)))
    extra = sorted(decorated - declared)
    out = [f"scope_extra {f}: the claw decorates it while the suite is collected but steps.toml [{step_id}] scope "
           "does not declare it (G8 refuses: scope creep)" for f in extra]
    return out, f"{len(decorated)} files decorated at collection, {len(declared)} declared"


def scope_registry_problems(root: Path, step_id: str = "beartype",
                            registry: Path | None = None) -> tuple[list[str], str]:
    """G8's registry-side scope checks, in seconds and without running any test. Every declared path pattern of
    every step must match a file (gates.g8_scope.unmatched_patterns: a family name written into `paths` matches
    none and G8 refuses with scope_missing), and the step's declared families must equal the families the tool
    reports (beartype_step.FAMILIES). Smoke run-9b26c801df (19 Dec 2026): `runtime_types` sat in the paths of the
    beartype scope and no family was declared; the lane found it only after 15 minutes of beartype tests."""
    bs = _load_by_path("custodes_smoke_beartype_step", root / "tools" / "beartype_step.py")
    reg = bs.load_toml(registry or root / "steps.toml")
    steps = cast("list[dict[str, Any]]", reg.get("step", []))
    out: list[str] = []
    checked = 0
    for s in steps:
        scope = cast("dict[str, Any]", s.get("scope") or {})
        for pat in cast("list[str]", scope.get("paths", [])):
            checked += 1
            if not any(p.is_file() for p in root.glob(pat)):
                out.append(f"scope_missing {pat}: declared in steps.toml [{s.get('id')}] paths but matches no file "
                           "in the tree (a family or item name written into paths?)")
        if s.get("id") == step_id:
            declared = sorted(cast("list[str]", scope.get("families", [])))
            if declared != sorted(bs.FAMILIES):
                out.append(f"scope_family steps.toml [{step_id}] declares families {declared} but the tool "
                           f"reports {sorted(bs.FAMILIES)} (G8: scope_missing and scope_extra)")
    return out, f"{checked} declared path patterns in {len(steps)} steps, each matched; families of {step_id} compared"


def _imported_files(root: Path, rel: str) -> set[str]:
    """The checkout files of the claw packages (tools, gates, custodes_cert, python/ scripts) that the module `rel`
    imports anywhere in its source, inside functions included. Static: nothing is imported or run."""
    path = root / rel
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            names.add(n.module)
            names.update(f"{n.module}.{a.name}" for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level > 0:
            base = path.parent
            for _ in range(n.level - 1):
                base = base.parent
            pkg = base.relative_to(root).as_posix().split("/")
            mod = pkg + (n.module.split(".") if n.module else [])
            if pkg[:2] == ["python", "custodes_cert"]:
                names.add(".".join(["custodes_cert", *mod[2:]]))
                names.update(".".join(["custodes_cert", *mod[2:], a.name]) for a in n.names)
    found: set[str] = set()
    for name in names:
        parts = name.split(".")
        if parts[0] in ("tools", "gates"):
            cand = root.joinpath(*parts).with_suffix(".py")
        elif parts[0] == "custodes_cert":
            cand = (root / "python").joinpath(*parts).with_suffix(".py")
        elif len(parts) == 1:
            cand = root / "python" / f"{parts[0]}.py"
        else:
            continue
        if cand.is_file() and cand.name in {p.name for p in cand.parent.iterdir()}:   # exact case, as on ext4
            found.add(cand.relative_to(root).as_posix())
    return found


def import_closure_problems(root: Path, step_id: str = "beartype",
                            registry: Path | None = None) -> tuple[list[str], str]:
    """Every claw-package module the test suite reaches by imports, followed through the modules it reaches, must
    be declared in the step's scope; one that is not is scope creep (G8 scope_extra) when the real run decorates it.
    This sees the imports made inside functions, which the collection-time check (scope_problems) cannot. It does
    not see a script a test copies and runs as a subprocess: smoke run-9b26c801df found tools/git_maint.py that way
    (tests/test_git_maint.py copies it into a throwaway repository; 87 files decorated against 86 declared), and
    only the real run and G8 settle that class."""
    bs = _load_by_path("custodes_smoke_beartype_step", root / "tools" / "beartype_step.py")
    declared = set(cast("list[str]", bs.declared_files(root, registry or root / "steps.toml", step_id)))
    seen: set[str] = set()
    todo = sorted(p.relative_to(root).as_posix() for p in (root / "tests").glob("*.py"))
    while todo:
        cur = todo.pop()
        for f in sorted(_imported_files(root, cur) - seen):
            seen.add(f)
            todo.append(f)
    extra = sorted(seen - declared)
    out = [f"scope_extra {f}: the test suite reaches it by imports but steps.toml [{step_id}] scope does not "
           "declare it (G8 refuses: scope creep)" for f in extra]
    return out, f"{len(seen)} claw modules reached from tests/, {len(declared)} declared"


def claims_problems(root: Path, jobs: int = DEFAULT_JOBS, tex: str | None = None) -> tuple[list[str], str]:
    """The advanced self-test's A side, without its planted faults: every re-check script run, every count and total
    of the paper (docs/explainer/gluing_obstructions.tex) compared with it, and the partition of the scripts. A
    claim that needs Cadabra is recomputed only when Cadabra's environment answers; otherwise it is listed as not
    checkable and the claims that need it are not decided here."""
    sa = _load_by_path("custodes_smoke_selftest_advanced", root / "tools" / "selftest_advanced.py")
    man = sa.toml_loads((root / "docs/explainer/claims.toml").read_text(encoding="utf-8"))
    if tex is None:
        tex = (root / "docs/explainer/gluing_obstructions.tex").read_text(encoding="utf-8")
    names = sorted({s for c in man["count"] for s in c["scripts"] if s != "cadabra"})
    def one(name: str) -> Any:
        return sa.run_script(root, name)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        results = dict(zip(names, ex.map(one, names)))
    cad = sa.run_script(root, "cadabra", timeout=300)
    results["cadabra"] = cad
    out: list[str] = list(sa.partition_check(root, man))
    undecided = 0
    for c in sa.compare_claims(tex, man, results):
        if c["ok"]:
            continue
        if "cadabra" in c.get("scripts", []) + c.get("parts", []) or (
                c["kind"] == "total" and c["got"] is None and cad["pass"] is None):
            undecided += 1
            continue
        out.append(f"{c['kind']} {c['id']}: {c['why']}")
    return out, f"{len(names)} scripts run; {undecided} claim(s) need Cadabra and were not decided here"


def _stage_only(root: Path, stage: Path, timeout_s: float) -> tuple[dict[str, str], str]:
    """Stage the tree of the mutation step into `stage` and run nothing: (environment for the staged tree, why it
    failed or ""). In a process group of its own, stopped as a whole at the time limit: a copy still running would
    write the folder again after its removal."""
    env = {**os.environ, "CUSTODES_PY": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.Popen(["bash", str(root / "tools" / "mutmut_run.sh"), "--stage", str(stage), "--stage-only"],
                         cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                         errors="replace", env=env, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        p.communicate()
        return env, f"staging failed: it did not end within {timeout_s:g} s"
    if p.returncode != 0:
        return env, f"staging failed (exit {p.returncode}): {(out.strip().splitlines() or ['no output'])[-1][:200]}"
    return env, ""


def mutation_stage_problems(root: Path, timeout_s: float = 300) -> tuple[list[str], str]:
    """The tests tools/mutmut_run.sh stages can be collected, in the tree mutmut copies them into. When one file the
    suite reads is not staged (tests/ci_needs.toml, read by conftest at collection, was not) every pytest run of the
    stage ends in an INTERNALERROR, mutmut's stats and clean runs fail, all mutants stay "not checked" and the step
    exits 2 after minutes: the 0.1.8.3 smoke lane lost its mutation verdict that way, twice. Staging and a
    collect-only run take seconds."""
    work = Path(tempfile.mkdtemp(prefix="smoke-mutstage-"))
    try:
        stage = work / "stage"
        env, failed = _stage_only(root, stage, timeout_s)
        if failed:
            return [failed], ""
        cenv = {**env, "CUSTODES_MUTMUT_STAGE": "1", "CUSTODES_BEARTYPE_CLAW": "0"}
        c = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m",
                            "not slow", "tests"], cwd=stage / "mutants", capture_output=True, text=True,
                           errors="replace", check=False, timeout=timeout_s, env=cenv)
        text = c.stdout + c.stderr
        m = re.search(r"(\d+) tests? collected", text)
        if c.returncode != 0 or m is None or int(m.group(1)) == 0:
            lines = text.strip().splitlines()
            why = [ln.strip() for ln in lines if ln.startswith(("E ", "ERROR "))]
            why += [ln.strip() for ln in lines if ln.startswith("INTERNALERROR>")][-1:]
            err = " | ".join(why[:2]) or (lines[-1] if lines else "no output")
            return [f"the staged tests cannot be collected (exit {c.returncode}): {err[:240]}"], ""
        return [], f"{m.group(1)} staged tests collect"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def equivalence_problems(root: Path, jobs: int = DEFAULT_JOBS, timeout_s: float = 300) -> tuple[list[str], str]:
    """Every entry of tools/mutmut_equivalent.toml still names a mutant of the current code, with the listed diff.
    A change of a mutated module shifts the mutant ids, and only the full mutation run (20 minutes) noticed: on 22 Dec
    2026 it found 5 stale entries of custodes_cert.specs (record run-be69ffa0fc). Here the mutants of every module
    of the step's scope are generated in a private stage and no test runs; the comparison is the step's own
    (tools/mutmut_step.py equivalents). A generator that fails is a problem, never a pass."""
    ms = _load_by_path("custodes_smoke_mutmut_step", root / "tools" / "mutmut_step.py")
    steps = cast("list[dict[str, object]]", _toml(root / "steps.toml").get("step", []))
    command = [str(x) for s in steps if s.get("id") == "mutmut" for x in cast("list[object]", s.get("command", []))]
    globs = command[command.index("--only") + 1:] if "--only" in command else []
    work = Path(tempfile.mkdtemp(prefix="smoke-equiv-"))
    try:
        stage = work / "stage"
        _, failed = _stage_only(root, stage, timeout_s)
        if failed:
            return [failed], ""
        return cast("tuple[list[str], str]", ms.stale_equivalents(stage, sys.executable, globs, jobs))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _toml(path: Path) -> dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib.loads(path.read_text(encoding="utf-8"))
    raise RuntimeError("the smoke lane reads TOML and needs Python 3.11 or newer")


def generated_problems(root: Path, timeout_s: int = 300) -> tuple[list[str], str]:
    """Every generated set is sound: for an entry of tools/generated.toml (the feature audit and the two repository maps),
    run from the repository top. A tracked entry: its `check` command, the committed copy is current. An entry with
    `tracked = false` (R039, the three sets today): its generator runs, exits 0 and is deterministic, the generator's own
    check passing right after a generation, since there is no committed copy to compare with. The suite finds a stale
    committed copy only after ten minutes; this answers in seconds."""
    top_r = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                           check=False, timeout=30)
    top = Path(top_r.stdout.strip()) if top_r.returncode == 0 else root
    out: list[str] = []
    n = 0
    for e in _toml(root / "tools" / "generated.toml").get("generated", []):
        if not (top / str(e.get("requires", ""))).is_file():
            continue
        n += 1
        env = {**os.environ, "PYTHONPATH": str(root / "python")}
        untracked = e.get("tracked", True) is False
        reg_paths: list[str] = [str(x) for x in e["paths"]] if untracked else []
        for p in reg_paths:
            ls = subprocess.run(["git", "-C", str(top), "ls-files", "--", str(p)], capture_output=True, text=True,
                                check=False, timeout=30)
            if ls.stdout.strip():
                out.append(f"{e['name']}: {p} is tracked by git but registered tracked = false (git rm --cached {p})")
        steps: list[tuple[str, list[str]]] = []
        if untracked:
            steps.append(("generator", [str(x) for x in e["generate"]] + ([str(e["pdf_flag"])] if e.get("pdf_flag") else [])))
        steps.append(("not deterministic: second generation differs" if untracked else "stale or failing",
                      [str(x) for x in e["check"]]))
        for what, argv in steps:
            cmd = [sys.executable if a == "{python}" else str(a) for a in argv]
            r = subprocess.run(cmd, cwd=top, capture_output=True, text=True, errors="replace", check=False,
                               timeout=timeout_s, env=env)
            if r.returncode != 0:
                last = (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no output"]
                out.append(f"{e['name']}: {what} (exit {r.returncode}): {last[0][:200]}")
                break
    return out, f"{n} generated sets sound"


# ------------------------------------------------------------------------------------------------ the lane

def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _git_head(root: Path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30,
                           check=False)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _extra_mutation(root: Path, report_dir: Path, jobs: int, cancel: threading.Event) -> tuple[str, str]:
    """The reduced mutation run: only the mutants of the one function the planted fault is judged on (MUTATION_GLOB,
    the step's PLANT_GLOB), through the step's own script, its result file written beside the report. mutmut stages
    and runs the whole test suite once per stage whatever the glob, so a wider glob costs minutes: gates.g8_scope.*
    (996 mutants) took 847 s in the first full run of this lane, these 12 about 270 s. The same check as the step's
    own, arranged for time: the two stages lie in a temporary folder on the Linux disk (--work), not beside the report,
    which the lane is given on a Windows drive, and the planted run goes beside the main run (--side-by-side) and
    makes mutants of the file it judges only (--plant-one-file). The main run rewrites every file, as the full step
    does: its test run on the rewritten files notices a module that breaks once rewritten. The folder is made and
    removed here, so it is gone also when fail-fast stops the step."""
    result = report_dir / "results" / "mutmut_smoke.result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="smoke-mutation-"))
    try:
        return _mutation_process([sys.executable, "tools/mutmut_step.py", "--result", str(result), "--jobs", str(jobs),
                                  "--work", str(work), "--side-by-side", "--plant-one-file", "--only",
                                  MUTATION_GLOB],
                                 root, report_dir, cancel)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _mutation_process(cmd: list[str], root: Path, report_dir: Path, cancel: threading.Event) -> tuple[str, str]:
    log = report_dir / "results" / "mutmut_smoke.log"   # not under logs/: the runner clears that folder at its start
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as lg:
        lg.write("$ " + " ".join(cmd) + "\n")
        lg.flush()
        p = subprocess.Popen(cmd, cwd=root, stdout=lg, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        while True:
            try:
                rc = p.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    _kill_group(p)
                    return "SKIP", "stopped by fail-fast"
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
    last = " | ".join(x.strip() for x in tail)[:300]
    return ("PASS" if rc == 0 else ("FAIL" if rc == 1 else "ERROR")), f"exit {rc}: {last}"


def _kill_group(p: Any) -> None:
    import signal
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass


Check = dict[str, Any]


DETAIL_CHARS = 600           # of a check's detail in the receipt
PROBLEM_CHARS = 4000         # of a failed static check's problems there: about 30 stale equivalence entries


def problem_text(problems: Sequence[str], limit: int = PROBLEM_CHARS) -> str:
    """The problems in one line, as many as fit in `limit` characters, whole; what does not fit is counted. The first
    is always there, cut if it alone is too long."""
    more = "; and {} more, {} in all (not shown here)"
    room = limit - len(more.format(len(problems), len(problems)))
    text, n = problems[0], 1
    while n < len(problems) and len(text) + 2 + len(problems[n]) <= room:
        text, n = f"{text}; {problems[n]}", n + 1
    return text[:room] + (more.format(len(problems) - n, len(problems)) if n < len(problems) else "")


def _check(cid: str, kind: str, verdict: str, elapsed: float, detail: str, limit: int = DETAIL_CHARS) -> Check:
    return {"id": cid, "kind": kind, "verdict": verdict, "elapsed_s": round(elapsed, 1), "detail": detail[:limit]}


def default_report_dir(root: Path) -> Path:
    """Below .custodiet, which every tree hash leaves out: a receipt kept here does not change the tree it speaks for."""
    return root / ".custodiet" / "smoke-report"


def run_lane(root: Path, report_dir: Path, *, jobs: int = DEFAULT_JOBS,
             log: Callable[[str], None] = print) -> tuple[dict[str, Any], int]:
    """Run the lane and return (receipt document, exit code). The static checks run first and stop the lane at the
    first failure; then the runner runs the cheap steps while the reduced forms run beside it; the first deciding
    failure of either stops both."""
    from . import runner
    t0 = time.monotonic()
    started = _utc()
    report_dir = report_dir.resolve()
    reg = runner.load_registry(root)
    exclude = _receipt.exclusions(root, report_dir)
    left = _receipt.left_reports(root, exclude)
    if left:   # the runner's preflight says the same, but only after the static checks
        raise runner.PreflightRefused(f"report folder of an earlier run in the checkout: {', '.join(d + '/' for d in left)}; "
                                      f"the tree hash would count it: move it out of {root} or delete it")
    tree_start = treehash.tree_hash(root, exclude)
    checks: list[Check] = []
    first: dict[str, str] | None = None
    cancel = threading.Event()

    def record(c: Check) -> None:
        nonlocal first
        checks.append(c)
        log(f"{c['verdict']:5} {c['id']} ({c['elapsed_s']} s): {c['detail']}")
        if c["verdict"] in ("FAIL", "ERROR") and first is None:
            first = {"check": str(c["id"]), "why": str(c["detail"])}
            cancel.set()

    # 1. static checks, seconds each, cheapest first
    ids = [s.id for s in reg.steps]
    statics: list[tuple[str, Callable[[], tuple[list[str], str]]]] = [
        ("classification", lambda: (classification_problems(ids), f"{len(ids)} steps classified")),
        ("order", lambda: (ordering_problems(reg.steps), f"{len(ids)} steps in cheap-first order")),
        ("generated", lambda: generated_problems(root)),
        ("scope_registry", lambda: scope_registry_problems(root)),
        ("scope_imports", lambda: import_closure_problems(root)),
        ("scope", lambda: scope_problems(root)),
        ("mutation_stage", lambda: mutation_stage_problems(root)),
        ("equivalence_list", lambda: equivalence_problems(root, jobs)),
        ("claims", lambda: claims_problems(root, jobs)),
    ]
    for cid, fn in statics:
        if cancel.is_set():
            record(_check(cid, "static", "SKIP", 0.0, "stopped by fail-fast"))
            continue
        t = time.monotonic()
        try:
            problems, detail = fn()
        except Exception as e:   # a check that cannot run is an ERROR, never a pass
            record(_check(cid, "static", "ERROR", time.monotonic() - t, f"{type(e).__name__}: {e}"))
            continue
        record(_check(cid, "static", "FAIL" if problems else "PASS", time.monotonic() - t,
                      problem_text(problems) if problems else detail, PROBLEM_CHARS if problems else DETAIL_CHARS))

    # 2. the runner over the cheap steps, and the reduced mutation run beside it
    saved_env = os.environ.get(REGRESS_STORE_ENV)
    os.environ[REGRESS_STORE_ENV] = str(report_dir / "no-regress-store")   # absent: the stored-export cases skip
    if not cancel.is_set():
        cfg = runner.RunConfig(steps=list(RUNNER_STEPS), jobs=jobs, report_dir=report_dir, fail_fast=True)
        mut: dict[str, tuple[str, str, float]] = {}

        def mutate() -> None:
            t = time.monotonic()
            try:
                v, d = _extra_mutation(root, report_dir, max(1, jobs // 2), cancel)
            except Exception as e:  # a crash is a verdict of the lane, never a silent "did not run"
                v, d = "ERROR", f"{type(e).__name__}: {e}"[:300]
            mut["mutmut"] = (v, d, time.monotonic() - t)
            if v in ("FAIL", "ERROR"):
                cancel.set()
        th = threading.Thread(target=mutate, name="smoke-mutation", daemon=True)
        th.start()
        def on_event(ev: Any) -> None:
            nonlocal first
            runner._print_event(ev)  # pyright: ignore[reportPrivateUsage]
            text = ev.get("text", "")
            if ev.get("kind") == "done" and text.startswith(FAIL_FAST) and first is None:
                first = {"check": text[len(FAIL_FAST):].split(":", 1)[0], "why": text}

        rep = runner.run(reg, cfg, root, on_event=on_event, cancel=cancel)
        th.join()
        for o in rep.outcomes:
            record(_check(o.step, "step", o.status if o.status in ("PASS", "FAIL", "ERROR", "SKIP") else "FAIL",
                          o.elapsed_s, o.summary))
        v, d, el = mut.get("mutmut", ("SKIP", "did not run", 0.0))
        record(_check("mutmut", "extra", v, el, d))
    if saved_env is None:
        os.environ.pop(REGRESS_STORE_ENV, None)
    else:
        os.environ[REGRESS_STORE_ENV] = saved_env

    wall = time.monotonic() - t0
    tree_end = treehash.tree_hash(root, exclude)
    if tree_end != tree_start and first is None:
        first = {"check": "tree", "why": "the lane changed the checkout's tree"}
    verdict = "PASS" if first is None and all(c["verdict"] == "PASS" for c in checks) else "FAIL"
    if verdict == "FAIL" and first is None:
        bad = next(c for c in checks if c["verdict"] != "PASS")
        first = {"check": str(bad["id"]), "why": str(bad["detail"])}
    step_list = forms_of(ids)
    doc: dict[str, Any] = {
        "schema": SCHEMA, "commit": _git_head(root), "tree_hash": tree_end, "tree_hash_start": tree_start,
        "tree_exclude": list(exclude),
        "steps_toml": hashlib.sha256((root / "steps.toml").read_bytes()).hexdigest(),
        "started": started, "finished": _utc(), "wall_s": round(wall, 1), "jobs": jobs, "fail_fast": True,
        "cheap_form_env": {REGRESS_STORE_ENV: "an absent folder (the stored-export cases of tests/test_g3_wrapper_regression.py skip)"},
        "verdict": verdict, "first_failure": first, "checks": checks, "step_list": step_list}
    if wall > BUDGET_S and verdict == "PASS":
        doc["verdict"] = verdict = "FAIL"
        doc["first_failure"] = {"check": "wall_time", "why": f"{wall:.0f} s is over the {BUDGET_S} s budget"}
    doc["digest"] = hashlib.sha256(canonical({k: v for k, v in doc.items() if k != "digest"}).encode()).hexdigest()
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / RECEIPT_NAME).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc, 0 if verdict == "PASS" else 1


def forms_of(ids: Sequence[str]) -> list[dict[str, str]]:
    """The step list of a receipt: how the lane covers each step of steps.toml, and why."""
    out: list[dict[str, str]] = []
    for sid in ids:
        if sid in RUNNER_STEPS:
            out.append({"id": sid, "form": "step", "why": "run by the runner"})
        elif sid in AUTO_STEPS:
            out.append({"id": sid, "form": "auto", "why": "the runner's own preflight"})
        elif sid in EXTRA_STEPS:
            out.append({"id": sid, "form": "extra", "why": EXTRA_STEPS[sid]})
        else:
            out.append({"id": sid, "form": "skipped", "why": SKIPPED_BY_DESIGN.get(sid, "unclassified")})
    return out


def _coverage_problem(doc: Mapping[str, Any], root: Path) -> str | None:
    """Why a receipt with the verdict PASS does not cover the steps of the checkout (None when it does)."""
    from . import runner
    ids = [s.id for s in runner.load_registry(root).steps]
    unclear = classification_problems(ids)
    if unclear:
        return f"the steps of this checkout are not classified: {unclear[0]}"
    if doc.get("steps_toml") != hashlib.sha256((root / "steps.toml").read_bytes()).hexdigest():
        return "the receipt is for another steps.toml"
    forms = forms_of(ids)
    if doc.get("step_list") != forms:
        return "the receipt's step list is not that of this checkout's steps.toml"
    checks = [cast("dict[str, Any]", c) if isinstance(c, dict) else {} for c in cast("list[object]", doc.get("checks") or [])]
    bad = [str(c.get("id")) for c in checks if c.get("verdict") != "PASS"]
    if bad:
        return f"the receipt says PASS over checks that did not pass: {', '.join(bad)}"
    ran = {str(c.get("id")) for c in checks}
    absent = [f["id"] for f in forms if f["form"] in ("step", "extra") and f["id"] not in ran]
    if absent:
        return f"the receipt has no check for {', '.join(absent)}"
    return None


def _tracked_excluded(root: Path, exclude: tuple[str, ...]) -> list[str]:
    """Tracked files the receipt's hash left out: the lane leaves out its report folder and .custodiet, no source."""
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", *(x or "." for x in exclude)],
                       capture_output=True, timeout=120, stdin=subprocess.DEVNULL, check=False)
    if r.returncode != 0:
        raise treehash.TreeHashError(f"git ls-files failed: {r.stderr.decode(errors='replace').strip()[:200]}")
    return [p for p in r.stdout.decode("utf-8", errors="surrogateescape").split("\0") if p]


def release_problems(root: Path, path: Path | None, env: Mapping[str, str] | None = None) -> list[str]:
    """Why a release run at `root` may not start for want of a passed smoke lane (empty: it may). The receipt is
    `path`, else $CUSTODES_SMOKE_RECEIPT, else the lane's own default folder. Fails closed on anything unreadable. The
    receipt is not signed: this catches a lane that was forgotten, failed or ran on another tree, not a forger. The
    commit it names is not compared: the tree hash says what was tested, and a merge that changes no file keeps it."""
    env = os.environ if env is None else env
    p = path if path is not None else (Path(env[RECEIPT_ENV]) if env.get(RECEIPT_ENV)
                                       else default_report_dir(root) / RECEIPT_NAME)
    if not p.is_file():
        return [f"no smoke receipt at {p}: a release run needs the smoke lane passed on this tree "
                f"(python -m custodes_cert.smoke; --smoke-receipt PATH or ${RECEIPT_ENV})"]
    try:
        doc: object = loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return [f"{p} is no smoke receipt (not a JSON object)"]
        why = receipt_problem(cast("dict[str, Any]", doc), root)
    except Exception as e:   # noqa: BLE001  (fail closed: a receipt that cannot be checked refuses)
        return [f"{p} not checkable ({type(e).__name__}: {e})"]
    return [] if why is None else [f"{p}: {why}"]


def receipt_problem(doc: Mapping[str, Any], root: Path) -> str | None:
    """Why a smoke receipt is not acceptable for the tree at `root` (None when it is): the check a release launch
    makes before it starts."""
    if doc.get("schema") != SCHEMA:
        return "not a smoke receipt (schema)"
    body = {k: v for k, v in doc.items() if k != "digest"}
    if doc.get("digest") != hashlib.sha256(canonical(body).encode()).hexdigest():
        return "the receipt's digest does not match its content"
    if doc.get("verdict") != "PASS":
        return f"the smoke lane did not pass: {doc.get('first_failure')}"
    exclude = tuple(str(x) for x in cast("list[object]", doc.get("tree_exclude", [])))
    hidden = _tracked_excluded(root, exclude) if exclude else []
    if hidden:
        return f"the receipt's tree hash leaves out {len(hidden)} tracked file(s), first {hidden[0]}"
    if doc.get("tree_hash") != doc.get("tree_hash_start"):
        return "the lane changed the tree it ran on"
    if doc.get("tree_hash") != treehash.tree_hash(root, exclude):
        return "the receipt is for another tree than this checkout (run the smoke lane again)"
    return _coverage_problem(doc, root)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet smoke", description="The release smoke lane: static checks, then every "
                                 "step's cheap form, fail-fast, in under 15 minutes; writes smoke.receipt.json. "
                                 "Exit 0 all passed, 1 a check failed, 2 setup error.")
    ap.add_argument("--root", help="the checkout (default: found from here)")
    ap.add_argument("--report-dir", help="where the report, logs and the smoke receipt go (default: .custodiet/smoke-report)")
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help=f"CPU slots (default {DEFAULT_JOBS})")
    ap.add_argument("--verify", metavar="RECEIPT", help="check a smoke receipt against the checkout and exit")
    a = ap.parse_args(argv)
    from . import runner
    try:
        root = runner.find_root(Path(a.root) if a.root else None)
    except runner.RunnerError as e:
        print(f"custodiet smoke: {e}", file=sys.stderr)
        return 2
    if a.verify:
        why = "; ".join(release_problems(root, Path(a.verify))) or None   # as a release launch reads it
        print("ACCEPTED" if why is None else f"REFUSED: {why}")
        return 0 if why is None else 1
    rd = Path(a.report_dir).resolve() if a.report_dir else default_report_dir(root)
    try:
        doc, code = run_lane(root, rd, jobs=max(1, min(int(a.jobs), 12)))
    except (runner.RunnerError, treehash.TreeHashError, OSError) as e:
        print(f"custodiet smoke: {e}", file=sys.stderr)
        return 2
    print(f"\nSMOKE {doc['verdict']}: {len(doc['checks'])} checks in {doc['wall_s']} s"
          + (f"; first failure: {doc['first_failure']}" if doc["first_failure"] else "")
          + f"\nreceipt: {rd / RECEIPT_NAME}")
    return code


if __name__ == "__main__":
    sys.exit(main())
