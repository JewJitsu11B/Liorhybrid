"""The custodiet runner: runs the steps of steps.toml and writes one report (docs/plans/RUNNER_API.md).

    python -m custodes_cert.runner --ci [--config custodiet.toml] [--steps a,b] [--jobs N] [--no-strict]
                                   [--no-waivers] [--release [--cold]] [--report-dir DIR] [--list] [--root DIR]

A release run (--release) needs a launch checklist (launchcheck.py) and the receipt of a smoke lane that passed on this
tree (smoke.py), refuses to start unless every gate G0 to G8 is selected, and implies --no-waivers
and strict typing. A release run is warm by default (A30 as amended; owner's ruling of 18 December 2026,
confirmed 19 December 2026: "Reuse signed receipts. I'll do cold on v0.2."): it does not set CUSTODES_COLD, so a
gate may reuse a verdict through the verified paths only (a signed reuse receipt for the full key, a verified
ledger entry, a key-compat acceptance); a REUSED step satisfies its gate for the release decision and is still
reported as REUSED, never PASS (A27). `--release --cold` is the explicit cold release (v0.2): it sets
CUSTODES_COLD=1 and CUSTODES_G3_RELEASE_COLD=1 and the policy refuses any REUSED step. The runner never adds
--cold by itself. A step listed in stepreuse.SPECS (v0.1.9.1: crosshair) may as a whole take the signed PASS of
an earlier ordinary run with the same inputs; G8 then judges its restored certificate afresh, and the inputs are
compared once more at the end of the run. It exits 0 only if all nine gates and every other selected step pass. The release decision
itself is made by the compiled Lean program `custodes-policy` (lean/Custodes/Policy/Gate.lean, its properties
proved there): the runner writes report.json, runs the program on it, and refuses the release unless it prints
RELEASE and its exit code agrees with the runner's. A missing or failing program refuses (fail closed).
A release receipt must be signed by the release key (A4): the runner verifies the receipt's signature and
requires the principal `release@author` of keys/allowed_signers, and neither writes nor accepts
(`--accept-receipt DIR`) a release receipt that fails this, for the named reason R_RELEASE_SIGNER.
The release line itself is trusted only if its key's SHA256 fingerprint equals the pin kept outside every
checkout (~/.config/custodes/release.fpr, module release_pin; decision of 2026-12-18): a release run without a
matching pin is refused before any step, and no release receipt is written or accepted without one.

Steps run as subprocesses in the checkout, at most `jobs` at once (never more than 12), each with
OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to 1. A step whose tools are missing is
SKIP with the reason and the setup command; SKIP is never PASS. A tool step (one whose command has
{result}) writes a result JSON; the runner turns it into a custodes.toolcert/1 certificate, writes it to
the report directory and runs gate G8 on it. A G8 failure fails the step; waived violations are listed
as WAIVED at the top of the report, never as passed.

Exit codes: 0 every step passed, 1 a step failed (or a release was refused), 2 setup or configuration error,
3 every step that ran passed but something was skipped, 4 nothing failed but a step passed only with waivers
(never 0: a waiver is not a pass), 5 nothing failed, was waived or skipped, but a verdict was reused rather than run
(REUSED is not PASS; a warm release may end with it).

A step of kind "record" (A2) runs and its verdict is reported and signed, but never decides: for the exit code
and the release it counts only through whether it ran (absent or SKIP refuse a release; REUSED refuses a cold
one and counts as run in a warm one).

What a step's facts mean (its verdict, the acceptance of a restored certificate, of G8's runs and of a receipt, the exit
code, the reuse of a whole step) is decided by the custodiet program (stepdecide.py), not here: this file establishes
the facts and carries the answers out. The program is that of the checkout this file lies in, brought up to date
with cargo before the first question (0.1 s when it is current, about 10 s with 4 cores when it is not), or the one an
installation came with. Without a usable program no run starts, and no receipt is accepted; one that stops
answering during a run makes the run fail. Decided here, because the decision table does not cover it: that a
preflight without a finding is PASS, errors that end a run without a verdict (RunnerError), when a run stops early
(smoke.on_outcome), and what a failed signature does to a finished run (_sign_run).

This module is part of the shipped package: standard library only, Python 3.10 syntax. It needs a
checkout (a folder holding steps.toml) or a workspace (`custodiet workspace init`, custodes_cert.workspace) to do
anything, and reading TOML needs Python 3.11 or newer. In a workspace a Lean step must need lean and the lean
probe must be the shipped one (workspace.registry_problems), so a Lean step is SKIP without Lean, never PASS.
It never imports tkinter; the window lives in custodes_cert.gui."""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as _dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Literal, TypedDict, cast

from . import (heartbeats, incidents, launchcheck, passledger, preflight, receipt, release_pin, releasegate,
               reuseforecast, sign, smoke, stepdecide, stepreuse, timings, toolcert, treehash, workspace)
from .schema import canonical, loads

REPORT_SCHEMA = "custodes.runreport/1"
REGISTRY_SCHEMA = "custodes.steps/1"
CONFIG_VERSION = 1
MAX_JOBS = 12
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
G0_STEP = "g0"
RELEASE_GATES = tuple(f"g{i}" for i in range(9))   # a release run must select every one of these
G8_STEP = "g8"
RENUMBER_NOTE = "Gates renumbered in rev. 11: G8 is now G0; G9 is now G8."
PROBE_TIMEOUT_S = 120
BUILD_TIMEOUT_S = 3600
POLICY_EXE = Path("lean") / ".lake" / "build" / "bin" / "custodes-policy"   # built with the Lean library
POLICY_TIMEOUT_S = 120
# A3 (v0.1.8.1 step 8): a step past its timeout_s is ERROR with this named reason, stopped with every process it
# started: its process group, its descendants, and any process carrying its token (one that left the group).
TIMEOUT_REASON = "timeout after"
STEP_TOKEN_VAR = "CUSTODIET_STEP_TOKEN"
# A4 (v0.1.8.1 step 13): a release receipt must be signed by the release key. The runner checks this itself, by
# verifying the signature, rather than relying on key custody alone (release_receipt_problem).
RELEASE_PRINCIPAL = "release@author"
R_RELEASE_SIGNER = "release receipt not signed by the release key"

STEP_REQUIRED = ("id", "group", "title", "description", "command", "needs", "est_s", "interpreter")
STEP_OPTIONAL = ("fixtures", "scope", "strict", "run_first", "exclusive", "timeout_s", "builds", "release_arg",
                 "kind", "disk_gb", "after", "mem_gb", "threads")
# A2 (v0.1.8.1 step 15): a step's kind. "decide" (the default) decides release or refuse; "record" runs and its
# verdict is reported and signed, but never decides: only whether it ran at all (Policy/Gate.lean, judgeK).
KINDS = ("decide", "record")
RECORD = "record"
R_RECORD_NOT_RUN = "record-only step did not run"
RECORD_NOT_RUN = ("SKIP", "REUSED")   # verdicts of a record-only step that did not run (Gate.lean, recordProblem)
BUILDS = ("lean", "cli")   # build outputs a step may read; see _builds_needed
CLI_BUILD = ("cargo", "build", "--locked", "--release", "-p", "custodes-cli")   # in rust/
TOOL_KEYS = ("pin", "version_cmd", "setup")
RUN_KEYS = ("version", "steps", "jobs", "timeout_s", "report_dir", "strict_types", "no_waivers", "target")

Status = Literal["PASS", "FAIL", "SKIP", "ERROR", "WAIVED", "REUSED"]
NO_FAILURE = ("PASS", "SKIP", "WAIVED", "REUSED")   # for the bottom line, which names the steps with any other word
_PLACEHOLDER = re.compile(r"\{(python|root|target|result|results|cert)\}")
_WAIVED = re.compile(r"^WAIVED G8: \[(?P<step>[^\]]+)\] (?P<rule>\S+) (?P<item>.+?): .*\| reason: (?P<reason>.*)"
                     r" \| by (?P<by>.*) \| expires (?P<expires>\S+)$")
_LOG_LOCK = threading.Lock()   # the override log is a hash chain: one appender at a time


class RunnerError(Exception):
    """Base of the runner's own errors; the CLI turns every one into exit code 2. Such a run has no verdict, so this
    code is not one of the decision table."""


class ConfigError(RunnerError):
    """steps.toml or custodiet.toml is invalid, or the selection names an unknown step."""


class CheckoutError(RunnerError):
    """No checkout was found."""


class PreflightRefused(RunnerError):
    """A preflight check failed: the run is refused before any step or build starts (exit 2)."""


class NoDecisions(RunnerError):
    """The program that makes the step decisions is missing or not usable: no step starts (exit 2)."""


# ------------------------------------------------------------------------------------------ data types

@dataclass(frozen=True)
class Step:
    """One [[step]] of steps.toml, every key as a typed field."""
    id: str
    group: str
    title: str
    description: str
    command: list[str]
    needs: list[str]
    est_s: int
    interpreter: str
    fixtures: str | None
    scope: dict[str, list[str]] | None
    strict: bool
    run_first: bool = False
    exclusive: bool = False   # runs alone, after every other step, one exclusive step at a time
    timeout_s: int | None = None   # this step's own time limit; None: the run's timeout_s
    builds: tuple[str, ...] = ()   # build outputs it reads ("lean", "cli"): built once, before any step runs
    release_arg: bool = False   # a release run appends --release (G3: imported cone must be certified)
    kind: str = "decide"        # "record": runs, verdict recorded and signed, never decides (A2)
    disk_gb: float | None = None   # GB it may write; None: the preflight's small default (disk hold)
    after: tuple[str, ...] = ()  # steps whose end this step waits for (it reads their output); selected ones only
    mem_gb: int | None = None    # memory it needs at peak, in whole GB: admitted only while the run's budget has room
    threads: int = 1             # cores it keeps busy at once: it takes that many of the run's job slots (at most all)

    @property
    def is_tool_step(self) -> bool:
        return any("{result}" in a for a in self.command)


@dataclass(frozen=True)
class Tool:
    """One [tool.<id>] of steps.toml."""
    id: str
    pin: str
    version_cmd: list[str]
    setup: str


@dataclass(frozen=True)
class Registry:
    steps: list[Step]
    tools: dict[str, Tool]

    def step(self, step_id: str) -> Step | None:
        return next((s for s in self.steps if s.id == step_id), None)


@dataclass(frozen=True)
class ToolStatus:
    available: bool
    version: str | None
    reason: str
    setup: str


@dataclass
class RunConfig:
    """custodiet.toml, table [run], version = 1."""
    steps: list[str] | Literal["all"] = "all"
    jobs: int = 12   # thread slots (MAX_JOBS): each step takes its declared `threads` of them (F6)
    timeout_s: int = 3600
    report_dir: Path = Path("custodiet-report")
    strict_types: bool = True
    no_waivers: bool = False
    target: str = "targets/custodes.toml"
    release: bool = False   # command line only (--release), never read from or saved to custodiet.toml
    cold: bool = False      # command line only (--release --cold): the explicit cold release (v0.2); never set by
    #                         the runner itself, never read from custodiet.toml (A30 as amended)
    incidents: bool = True  # record process errors in the incident log (A5); False for planted-fault runs (G0)
    checklist: Path | None = None   # command line only (--checklist): the METT-TC checklist a release needs
    smoke_receipt: Path | None = None   # command line only (--smoke-receipt): the passed smoke lane a release needs
    dists: Path | None = None       # command line only (--dists): the built wheels and sdist a release receipt binds
    fail_fast: bool | None = None   # stop at the first failed deciding step; None: on for a release run (smoke.py)


class Event(TypedDict, total=False):
    kind: Literal["start", "line", "end", "g8", "build", "done"]
    step: str
    status: Status
    text: str
    elapsed_s: float


@dataclass
class StepOutcome:
    step: str
    status: str
    elapsed_s: float
    exit_code: int | None
    summary: str
    toolcert: Path | None
    waivers: list[dict[str, str]]
    fault: bool = False   # something went wrong although the status may not say so: a record-only step that could not
    #                       start is SKIP and not ERROR, and the incident log and the pass ledger still have to know
    undecided: str = ""   # the end of `summary` if nobody could decide on the step; what stands before it is the
    #                       step's own, and `fault` says whether that went wrong


@dataclass
class RunReport:
    outcomes: list[StepOutcome]
    exit_code: int
    report_md: Path
    report_json: Path
    strict_types: bool
    waivers: list[dict[str, str]]


# ------------------------------------------------------------------------------------- checkout, TOML

def find_root(start: Path | None = None) -> Path:
    """The checkout or workspace: the nearest folder at or above `start` (default $CUSTODES_ROOT, else the current
    directory) that holds steps.toml or is a workspace (custodiet.toml with a [workspace] table, written by
    `custodiet workspace init`; v0.1.8.2 item 3), or such a folder's custodes/ subfolder."""
    if start is None:
        env = os.environ.get("CUSTODES_ROOT")
        start = Path(env) if env else Path.cwd()
    start = start.resolve()
    for d in (start, *start.parents):
        for cand in (d, d / "custodes"):
            if (cand / "steps.toml").is_file() or workspace.is_workspace(cand):
                return cand
    raise CheckoutError(f"no Custodiet Scientiam checkout or workspace at or above {start}. The runner "
                        "needs a checkout or a workspace: run it from inside a clone, set CUSTODES_ROOT, or make a "
                        "workspace with `custodiet workspace init DIR` and run it from there.")


if sys.version_info >= (3, 11):
    import tomllib

    def _toml_parse(text: str, path: Path) -> dict[str, object]:
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path} is not valid TOML: {e}") from e
else:
    def _toml_parse(text: str, path: Path) -> dict[str, object]:
        raise ConfigError(f"reading {path.name} needs Python 3.11 or newer (the tomllib module); this is "
                          f"Python {sys.version.split()[0]}. Run the runner with the checkout's 3.14t venv "
                          "(bash tools/setup_env.sh).")


def _load_toml(path: Path) -> dict[str, object]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    return _toml_parse(text, path)


def _table(v: object, what: str) -> dict[str, object]:
    if not isinstance(v, dict):
        raise ConfigError(f"{what} must be a table")
    out: dict[str, object] = {}
    for k, x in cast(dict[object, object], v).items():
        if not isinstance(k, str):
            raise ConfigError(f"{what} has a non-string key {k!r}")
        out[k] = x
    return out


def _str(v: object, what: str) -> str:
    if not isinstance(v, str):
        raise ConfigError(f"{what} must be a string, not {type(v).__name__}")
    return v


def _str_list(v: object, what: str) -> list[str]:
    if not isinstance(v, list):
        raise ConfigError(f"{what} must be a list of strings")
    return [_str(x, f"{what}[{i}]") for i, x in enumerate(cast(list[object], v))]


def _int(v: object, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{what} must be an integer")
    return v


def _bool(v: object, what: str) -> bool:
    if not isinstance(v, bool):
        raise ConfigError(f"{what} must be true or false")
    return v


def _step_timeout(t: dict[str, object], where: str) -> int | None:
    """A step's optional timeout_s: a positive whole number of seconds."""
    if "timeout_s" not in t:
        return None
    v = _int(t["timeout_s"], f"{where} timeout_s")
    if v <= 0:
        raise ConfigError(f"{where} timeout_s must be positive")
    return v


def _step_disk(t: dict[str, object], where: str) -> float | None:
    """A step's optional disk_gb: the GB it may write, a non-negative number (the preflight's disk hold)."""
    if "disk_gb" not in t:
        return None
    v = t["disk_gb"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < float("inf"):
        raise ConfigError(f"{where} disk_gb must be a non-negative number of GB")
    return float(v)


def _parse_step(raw: object, n: int) -> Step:
    t = _table(raw, f"steps.toml step {n}")
    sid = _str(t.get("id"), f"steps.toml step {n} id") if "id" in t else f"#{n}"
    where = f"steps.toml step {sid!r}"
    missing = [k for k in STEP_REQUIRED if k not in t]
    if missing:
        raise ConfigError(f"{where} lacks {', '.join(missing)}")
    extra = sorted(set(t) - set(STEP_REQUIRED) - set(STEP_OPTIONAL))
    if extra:
        raise ConfigError(f"{where} has unknown keys {extra}")
    scope: dict[str, list[str]] | None = None
    if "scope" in t:
        scope = {k: _str_list(v, f"{where} scope.{k}") for k, v in _table(t["scope"], f"{where} scope").items()}
    command = _str_list(t["command"], f"{where} command")
    if not command:
        raise ConfigError(f"{where} has an empty command")
    est = _int(t["est_s"], f"{where} est_s")
    return Step(id=sid, group=_str(t["group"], f"{where} group"), title=_str(t["title"], f"{where} title"),
                description=_str(t["description"], f"{where} description"), command=command,
                needs=_str_list(t["needs"], f"{where} needs"), est_s=est,
                interpreter=_str(t["interpreter"], f"{where} interpreter"),
                fixtures=_str(t["fixtures"], f"{where} fixtures") if "fixtures" in t else None,
                scope=scope, strict=_bool(t["strict"], f"{where} strict") if "strict" in t else False,
                run_first=_bool(t["run_first"], f"{where} run_first") if "run_first" in t else False,
                exclusive=_bool(t["exclusive"], f"{where} exclusive") if "exclusive" in t else False,
                timeout_s=_step_timeout(t, where), builds=_builds(t, where),
                release_arg=_bool(t["release_arg"], f"{where} release_arg") if "release_arg" in t else False,
                kind=_kind(t, sid, where), disk_gb=_step_disk(t, where),
                after=tuple(dict.fromkeys(_str_list(t["after"], f"{where} after"))) if "after" in t else (),
                mem_gb=_mem_gb(t, where), threads=_threads(t, where))


def _threads(t: Mapping[str, object], where: str) -> int:
    """A step's optional threads: how many cores it keeps busy at once (default 1)."""
    if "threads" not in t:
        return 1
    v = _int(t["threads"], f"{where} threads")
    if v <= 0:
        raise ConfigError(f"{where} threads must be positive")
    return v


def _mem_gb(t: Mapping[str, object], where: str) -> int | None:
    """A step's optional mem_gb: a positive whole number of gigabytes (its measured peak, rounded up)."""
    if "mem_gb" not in t:
        return None
    v = _int(t["mem_gb"], f"{where} mem_gb")
    if v <= 0:
        raise ConfigError(f"{where} mem_gb must be positive")
    return v


def _check_after(steps: Sequence[Step]) -> None:
    """`after` names known steps, never the step itself, the preflight, G8, a run_first or an exclusive step (those
    already run before or after every other step), and the order it sets has no cycle."""
    by_id = {s.id: s for s in steps}
    for s in steps:
        for a in s.after:
            where = f"steps.toml step {s.id!r} after"
            if a not in by_id:
                raise ConfigError(f"{where}: unknown step {a!r}")
            if a == s.id:
                raise ConfigError(f"{where}: a step cannot wait for itself")
            if a in (PREFLIGHT_STEP, G8_STEP) or by_id[a].run_first or by_id[a].exclusive:
                raise ConfigError(f"{where}: {a!r} already runs before or after every other step; drop it")
        if s.after and (s.run_first or s.exclusive or s.id == G8_STEP):
            raise ConfigError(f"steps.toml step {s.id!r}: after applies only to the main steps (not run_first, "
                              "exclusive or g8)")
    state: dict[str, int] = {}   # 1 on the path, 2 done

    def visit(i: str, path: list[str]) -> None:
        if state.get(i) == 2:
            return
        if state.get(i) == 1:
            raise ConfigError("steps.toml `after` has a cycle: " + " -> ".join([*path, i]))
        state[i] = 1
        for a in by_id[i].after:
            visit(a, [*path, i])
        state[i] = 2
    for s in steps:
        visit(s.id, [])


def _kind(t: Mapping[str, object], sid: str, where: str) -> str:
    """A step's kind; a gate, the preflight and G8's own step always decide (a record-only gate could never
    refuse anything)."""
    if "kind" not in t:
        return "decide"
    k = _str(t["kind"], f"{where} kind")
    if k not in KINDS:
        raise ConfigError(f"{where} kind: unknown kind {k!r} (known: {', '.join(KINDS)})")
    if k == RECORD and (sid in RELEASE_GATES or sid == PREFLIGHT_STEP):
        raise ConfigError(f"{where} kind: {sid} decides release; it cannot be record-only")
    return k


def _builds(t: Mapping[str, object], where: str) -> tuple[str, ...]:
    if "builds" not in t:
        return ()
    got = _str_list(t["builds"], f"{where} builds")
    bad = [b for b in got if b not in BUILDS]
    if bad:
        raise ConfigError(f"{where} builds: unknown build {bad[0]!r} (known: {', '.join(BUILDS)})")
    return tuple(dict.fromkeys(got))


def load_registry(root: Path) -> Registry:
    """steps.toml of the checkout, validated: known keys only, unique step ids, every need a [tool.*]."""
    path = root / "steps.toml"
    if not path.is_file():
        if workspace.is_workspace(root):
            raise CheckoutError(f"the workspace {root} has no steps.toml; rerun `custodiet workspace init {root} "
                                "--force` to restore it")
        raise CheckoutError(f"{root} has no steps.toml; the runner needs a checkout or a workspace")
    data = _load_toml(path)
    extra = sorted(set(data) - {"schema", "tool", "step"})
    if extra:
        raise ConfigError(f"steps.toml has unknown top-level keys {extra}")
    if data.get("schema") != REGISTRY_SCHEMA:
        raise ConfigError(f"steps.toml schema is {data.get('schema')!r}, expected {REGISTRY_SCHEMA!r}")
    tools: dict[str, Tool] = {}
    for tid, raw in _table(data.get("tool", {}), "steps.toml [tool]").items():
        t = _table(raw, f"steps.toml [tool.{tid}]")
        bad = sorted(set(t) ^ set(TOOL_KEYS))
        if bad:
            raise ConfigError(f"steps.toml [tool.{tid}] must have exactly {list(TOOL_KEYS)}; differs in {bad}")
        tools[tid] = Tool(id=tid, pin=_str(t["pin"], f"[tool.{tid}] pin"),
                          version_cmd=_str_list(t["version_cmd"], f"[tool.{tid}] version_cmd"),
                          setup=_str(t["setup"], f"[tool.{tid}] setup"))
    raw_steps = data.get("step", [])
    if not isinstance(raw_steps, list):
        raise ConfigError("steps.toml `step` must be an array of tables")
    steps = [_parse_step(r, n) for n, r in enumerate(cast(list[object], raw_steps), 1)]
    seen: set[str] = set()
    for s in steps:
        if s.id in seen:
            raise ConfigError(f"steps.toml has two steps with id {s.id!r}")
        seen.add(s.id)
        unknown = [x for x in s.needs if x not in tools]
        if unknown:
            raise ConfigError(f"steps.toml step {s.id!r} needs {unknown}, which have no [tool.*] entry")
    _check_after(steps)
    if workspace.is_workspace(root):
        # v0.1.8.2 item 3: a workspace's Lean steps must SKIP without Lean, never report PASS
        probe = tools["lean"].version_cmd if "lean" in tools else None
        problems = workspace.registry_problems([(s.id, s.command, s.needs) for s in steps], probe)
        if problems:
            raise ConfigError("; ".join(problems))
    return Registry(steps=steps, tools=tools)


# --------------------------------------------------------------------------------------------- config

def _check_ids(ids: Sequence[str], reg: Registry, where: str) -> None:
    known = {s.id for s in reg.steps}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ConfigError(f"{where}: unknown step id(s) {', '.join(unknown)}; known: {', '.join(sorted(known))}")


def load_config(path: Path, registry: Registry | None = None) -> RunConfig:
    """Table [run] of a custodiet.toml (version = 1). Unknown keys or unknown step ids raise ConfigError.
    Step ids are checked against `registry`, else against the checkout at or above the file."""
    data = _load_toml(path)
    if "run" not in data:
        raise ConfigError(f"{path} has no [run] table")
    t = _table(data["run"], f"{path} [run]")
    extra = sorted(set(t) - set(RUN_KEYS))
    if extra:
        raise ConfigError(f"{path} [run] has unknown keys {extra}; allowed: {', '.join(RUN_KEYS)}")
    if t.get("version") != CONFIG_VERSION:
        raise ConfigError(f"{path} [run] version must be {CONFIG_VERSION}, found {t.get('version')!r}")
    cfg = RunConfig()
    if "steps" in t:
        s = t["steps"]
        cfg.steps = "all" if s == "all" else _str_list(s, f"{path} [run] steps (a list of ids, or \"all\")")
    if "jobs" in t:
        cfg.jobs = _int(t["jobs"], f"{path} [run] jobs")
        if not 1 <= cfg.jobs <= MAX_JOBS:
            raise ConfigError(f"{path} [run] jobs must be between 1 and {MAX_JOBS}, found {cfg.jobs}")
    if "timeout_s" in t:
        cfg.timeout_s = _int(t["timeout_s"], f"{path} [run] timeout_s")
        if cfg.timeout_s <= 0:
            raise ConfigError(f"{path} [run] timeout_s must be positive")
    if "report_dir" in t:
        cfg.report_dir = Path(_str(t["report_dir"], f"{path} [run] report_dir"))
    if "strict_types" in t:
        cfg.strict_types = _bool(t["strict_types"], f"{path} [run] strict_types")
    if "no_waivers" in t:
        cfg.no_waivers = _bool(t["no_waivers"], f"{path} [run] no_waivers")
    if "target" in t:
        cfg.target = _str(t["target"], f"{path} [run] target")
    if cfg.steps != "all":
        reg = registry if registry is not None else load_registry(find_root(path.resolve().parent))
        _check_ids(cfg.steps, reg, f"{path} [run] steps")
    return cfg


def _toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def save_config(path: Path, cfg: RunConfig) -> None:
    """Write `cfg` as the [run] table of `path`, keeping every other table of the file ([hooks], ...)."""
    steps = '"all"' if cfg.steps == "all" else "[" + ", ".join(_toml_str(s) for s in cfg.steps) + "]"
    block = ("[run]\n"
             f"version = {CONFIG_VERSION}\n"
             f"steps = {steps}\n"
             f"jobs = {cfg.jobs}\n"
             f"timeout_s = {cfg.timeout_s}\n"
             f"report_dir = {_toml_str(cfg.report_dir.as_posix())}\n"
             f"strict_types = {'true' if cfg.strict_types else 'false'}\n"
             f"no_waivers = {'true' if cfg.no_waivers else 'false'}\n"
             f"target = {_toml_str(cfg.target)}\n")
    kept: list[str] = []
    if path.exists():
        in_run = False
        for line in path.read_text(encoding="utf-8").splitlines():
            head = line.strip()
            if head.startswith("[") and not head.startswith("[["):
                in_run = head.split("#", 1)[0].strip() == "[run]"
            elif head.startswith("[["):
                in_run = False
            if not in_run:
                kept.append(line)
    rest = "\n".join(kept).strip()
    path.write_text(block + ("\n" + rest + "\n" if rest else ""), encoding="utf-8")


# ------------------------------------------------------------------------------------- subprocesses

def _python() -> str:
    return os.environ.get("CUSTODES_PYTHON") or sys.executable


# Where elan and rustup install their tools. A shell's profile puts them on PATH; a desktop launcher, cron or a
# non-login shell often does not, and then every Lean and Rust step would show as "not installed". They are
# appended, so a PATH that already names a lean or cargo still wins. Nothing is trusted by this: G7 and every
# tool probe still check the pinned version of whatever binary is found.
USER_TOOL_DIRS = (".elan/bin", ".cargo/bin")


def with_user_tool_dirs(path: str, home: Path) -> str:
    parts = [p for p in path.split(os.pathsep) if p]
    for d in USER_TOOL_DIRS:
        full = str(home / d)
        if full not in parts and (home / d).is_dir():
            parts.append(full)
    return os.pathsep.join(parts)


COLD_ENV = "CUSTODES_COLD"                      # "1": no gate reuses a verdict (reuse.py, passledger.py, common.py)
G3_RELEASE_COLD_ENV = "CUSTODES_G3_RELEASE_COLD"   # "1": no ledger entry counts in G3 (g3_replay.RELEASE_COLD_ENV)


def _env(root: Path, cold: bool = False) -> dict[str, str]:
    """The environment of every step and build. `cold` (a release run with --cold, v0.2) sets CUSTODES_COLD=1 and
    CUSTODES_G3_RELEASE_COLD=1: no gate reuses a verdict. Otherwise neither is set here (a value inherited from the
    caller's environment is kept), so a warm release reuses through the verified paths only (A30 as amended)."""
    env = dict(os.environ)
    if cold:
        env[COLD_ENV] = "1"
        env[G3_RELEASE_COLD_ENV] = "1"
    env["PATH"] = with_user_tool_dirs(env.get("PATH", ""), Path.home())
    for v in THREAD_VARS:
        env[v] = "1"
    env["CUSTODES_PYTHON"] = _python()
    env["CUSTODES_ROOT"] = str(root)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_env(root: Path, cfg: RunConfig) -> dict[str, str]:
    """The environment of a run's steps, builds and preflight: cold only for `--release --cold` (cfg.cold). A release
    run is warm by default; the runner never makes it cold by itself (A30 as amended, 19 December 2026)."""
    return _env(root, cfg.cold)


def _subst(argv: Sequence[str], values: Mapping[str, str], where: str) -> list[str]:
    def one(m: re.Match[str]) -> str:
        key = m.group(1)
        if key not in values:
            raise ConfigError(f"{where}: placeholder {{{key}}} has no value here")
        return values[key]
    return [_PLACEHOLDER.sub(one, a) for a in argv]


def _probe_tool(tool: Tool, root: Path) -> ToolStatus:
    try:
        argv = _subst(tool.version_cmd, {"python": _python(), "root": str(root)}, f"[tool.{tool.id}] version_cmd")
    except ConfigError as e:
        return ToolStatus(False, None, str(e), tool.setup)
    shown = " ".join(argv)
    try:
        r = subprocess.run(argv, cwd=root, env=_env(root), capture_output=True, text=True, errors="replace",
                           timeout=PROBE_TIMEOUT_S, check=False)
    except FileNotFoundError:
        return ToolStatus(False, None, f"{tool.id} is not installed: {argv[0]} was not found", tool.setup)
    except subprocess.TimeoutExpired:
        return ToolStatus(False, None, f"`{shown}` did not answer within {PROBE_TIMEOUT_S} s", tool.setup)
    except OSError as e:
        return ToolStatus(False, None, f"`{shown}` could not run: {e}", tool.setup)
    lines = [x.strip() for x in (r.stdout + "\n" + r.stderr).splitlines() if x.strip()]
    if r.returncode != 0:
        last = lines[-1] if lines else "no output"
        return ToolStatus(False, None, f"`{shown}` exited {r.returncode}: {last[:200]}", tool.setup)
    version = lines[0] if lines else ""
    note = "found" if tool.pin in version else f"found {version!r}; the pin is {tool.pin!r} (G8 compares them)"
    return ToolStatus(True, version, note, tool.setup)


def _tool_status(reg: Registry, root: Path, ids: Sequence[str]) -> dict[str, ToolStatus]:
    wanted = [reg.tools[i] for i in dict.fromkeys(ids) if i in reg.tools]
    if not wanted:
        return {}
    def probe(t: Tool) -> ToolStatus:
        return _probe_tool(t, root)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(wanted))) as ex:
        found = list(ex.map(probe, wanted))
    return {t.id: s for t, s in zip(wanted, found)}


def tool_status(reg: Registry, root: Path) -> dict[str, ToolStatus]:
    """Whether each [tool.*] of the registry answers its version command, with the reason and setup."""
    return _tool_status(reg, root, list(reg.tools))


def _step_processes(pid: int, token: str) -> list[int]:
    """The live processes a step started (Linux /proc): the descendants of its leader by parent pid, and every
    process whose environment carries the step's token (one that left the process group or was orphaned)."""
    proc = Path("/proc")
    if not token or not proc.is_dir():
        return []
    parent: dict[int, int] = {}
    found: set[int] = set()
    needle = f"{STEP_TOKEN_VAR}={token}".encode()
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            state, ppid = (d / "stat").read_text().rsplit(")", 1)[1].split()[:2]
            if state == "Z":   # already dead, waiting to be reaped
                continue
            parent[int(d.name)] = int(ppid)
            if needle in (d / "environ").read_bytes().split(b"\0"):
                found.add(int(d.name))
        except (OSError, ValueError, IndexError):
            continue
    tree = {pid}
    while True:
        new = {c for c, pp in parent.items() if pp in tree} - tree
        if not new:
            break
        tree |= new
    return sorted((tree | found) - {pid, os.getpid()})


def _kill(p: subprocess.Popen[str], token: str = "") -> None:
    for _ in range(3):   # a process may fork while the first sweep kills: sweep until none is left
        others = _step_processes(p.pid, token)
        if sys.platform != "win32":
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for pid in others:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            p.kill()
        except OSError:
            pass
        if not others:
            break
        time.sleep(0.1)


# ---------------------------------------------------------------------------------------------- run

@dataclass
class _Exec:
    exit_code: int | None
    lines: list[str]
    problem: str | None   # "cancelled", "timed out ...", "cannot start ..."
    started: bool         # the operating system started the program


@dataclass
class _Ctx:
    reg: Registry
    cfg: RunConfig
    root: Path
    report_dir: Path
    run_id: str
    jobs: int
    on_event: Callable[[Event], None] | None
    cancel: threading.Event
    lock: threading.Lock = field(default_factory=threading.Lock)
    gil_off_cache: dict[str, bool] = field(default_factory=dict[str, bool])
    signing_key: Path | None = None   # set when the checkout has keys/allowed_signers (signing enabled)
    tree_exclude: tuple[str, ...] = ()
    tree_hash_start: str = ""         # the tree when the run began (signed runs; the receipt records it)
    incident_sync: str | None = None  # the preflight's incident sync, for the report's notes (Hook A)
    forecast_note: str | None = None  # the reuse forecast, current or stale, at the start of the run
    copies: dict[str, stepreuse.Prepared] = field(default_factory=dict[str, stepreuse.Prepared])   # by step
    begun: dict[str, stepreuse.StepMark] = field(default_factory=dict[str, stepreuse.StepMark])   # reusable, but it ran
    late: set[str] = field(default_factory=set[str])   # reused, then an input changed (_settle_reuse)
    # one for the whole run: once it failed, it fails for every later question, the exit code included
    decider: stepdecide.Program = field(default_factory=lambda: stepdecide.Program(stepdecide.own_program()))

    def verdict(self, q: stepdecide.Step | stepdecide.G8Step) -> Status:
        return cast("Status", self.decider.ask([q])[0])

    def undecided(self, status: str) -> str:
        """The end of a step's summary if nobody could decide on it, else empty. Only ERROR and SKIP stand for no
        answer: a step decided before the program failed beside it keeps its verdict and its summary."""
        return f"; {NO_DECISION}{self.decider.missing}" if self.decider.problem and status in ("ERROR", "SKIP") else ""

    def emit(self, ev: Event) -> None:
        if self.on_event is not None:
            with self.lock:
                self.on_event(ev)

    def values(self, step: Step) -> dict[str, str]:
        tgt = Path(self.cfg.target)
        v = {"python": _python(), "root": str(self.root),
             "target": str(tgt if tgt.is_absolute() else self.root / tgt)}
        if step.is_tool_step:
            v["result"] = str(self.report_dir / "results" / f"{step.id}.result.json")
        v["results"] = str(self.report_dir / "results")   # every step's result JSON, for a step that reads another's
        return v

    def exec(self, step_id: str, argv: list[str], log: IO[str], kind: Literal["line", "g8"],
             timeout_s: int | None = None, copy: stepreuse.Prepared | None = None) -> _Exec:
        """Run argv in the checkout, or, for a reusable step, in its copy with the environment made for it."""
        log.write("$ " + " ".join(argv) + "\n")
        token = uuid.uuid4().hex
        env = run_env(self.root, self.cfg) if copy is None else dict(copy.env)
        env[STEP_TOKEN_VAR] = token
        try:
            p = subprocess.Popen(argv, cwd=self.root if copy is None else copy.tree, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors="replace",
                                 bufsize=1, start_new_session=sys.platform != "win32")
        except OSError as e:
            return _Exec(None, [], f"cannot start {argv[0]}: {e}", False)
        lines: list[str] = []

        def pump() -> None:
            out = p.stdout
            if out is None:
                return
            for raw in out:
                line = raw.rstrip("\n")
                lines.append(line)
                log.write(line + "\n")
                self.emit({"kind": kind, "step": step_id, "text": line})

        reader = threading.Thread(target=pump, name=f"custodiet-{step_id}-out", daemon=True)
        reader.start()
        limit = timeout_s if timeout_s is not None else self.cfg.timeout_s
        deadline = time.monotonic() + limit
        problem: str | None = None
        rc: int | None = None
        while True:
            try:
                rc = p.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            if self.cancel.is_set():
                problem = "cancelled while running"
            elif time.monotonic() > deadline:
                problem = f"{TIMEOUT_REASON} {limit} s"
            if problem is not None:
                _kill(p, token)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                rc = None
                break
        reader.join(timeout=10)
        return _Exec(rc, lines, problem, True)

    def gil_off(self, interpreter: str, result: Mapping[str, object]) -> bool:
        v = result.get("gil_off")
        if isinstance(v, bool):
            return v
        if interpreter != "venv":
            return False
        with self.lock:
            if "venv" not in self.gil_off_cache:
                try:
                    r = subprocess.run([_python(), "-c", "import sys; print(int(not sys._is_gil_enabled()))"],
                                       capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False)
                    self.gil_off_cache["venv"] = r.returncode == 0 and r.stdout.strip() == "1"
                except (OSError, subprocess.TimeoutExpired):
                    self.gil_off_cache["venv"] = False
            return self.gil_off_cache["venv"]


def _reused_line(ex: _Exec) -> str | None:
    """A gate's reuse line, if there is one: REUSED is not PASS (A27)."""
    return next((x.strip()[:300] for x in ex.lines if x.startswith("REUSED G")), None)


def _says(ex: _Exec) -> str:
    """How the program of a step ended, in words."""
    if ex.problem is not None:
        return ex.problem
    if ex.exit_code not in (0, 1):
        return f"exit code {ex.exit_code}"
    return (_reused_line(ex) if ex.exit_code == 0 else None) or _last_line(ex.lines)


def _not_started(ctx: _Ctx, step: Step, why: str, summary: str, elapsed: float = 0.0) -> StepOutcome:
    """The outcome of a step that is not known to have started; `why` is a word of stepdecide.Step.start. Record-only
    it is SKIP in every case, since ERROR would say that it ran; `fault` keeps what went wrong."""
    status = ctx.verdict(stepdecide.Step(step.kind == RECORD, why))
    undecided = ctx.undecided(status)
    summary += undecided
    if why != "canceled":
        ctx.emit({"kind": "end", "step": step.id, "status": status, "text": summary, "elapsed_s": elapsed})
    return StepOutcome(step.id, status, round(elapsed, 3), None, summary, None, [], why not in ("no-tool", "canceled"),
                       undecided)


def _last_line(lines: Sequence[str]) -> str:
    for x in reversed(lines):
        if x.strip():
            return x.strip()[:300]
    return "no output"


def _g8_argv(ctx: _Ctx, cert: Path) -> list[str]:
    g8 = ctx.reg.step(G8_STEP)
    base = g8.command if g8 is not None else ["{python}", "gates/g8_scope.py", "--cert", "{cert}"]
    argv = _subst(base, {"python": _python(), "root": str(ctx.root), "cert": str(cert)}, "steps.toml g8")
    argv += ["--root", str(ctx.root)]
    if ctx.cfg.no_waivers:
        argv.append("--no-waivers")
    return argv


def _waivers_of(lines: Sequence[str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for line in lines:
        m = _WAIVED.match(line)
        if m:
            out.append({k: m.group(k) for k in ("step", "rule", "item", "reason", "by", "expires")})
    return out


@dataclass(frozen=True)
class _Certified:
    """What became of a result: the facts for the decision, and the words for the reader."""
    facts: stepdecide.Cert
    why: str | None = None               # what speaks against the certificate
    path: Path | None = None
    waivers: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    named: bool = False                  # the result names the run it came from (asked for a reused step only)


def _certify(ctx: _Ctx, step: Step, result_path: Path, log: IO[str], *, reused: bool = False) -> _Certified:
    """Result JSON -> toolcert -> G8. For a `reused` step no certificate is written unless the result names the run it
    came from."""
    if not result_path.is_file():
        return _Certified(stepdecide.Cert("missing"), "the step wrote no result JSON")
    try:
        raw: object = loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return _Certified(stepdecide.Cert("unreadable"), f"result JSON unreadable: {e}")
    if not isinstance(raw, dict):
        return _Certified(stepdecide.Cert("not-object"), "result JSON is not an object")
    result = {str(k): v for k, v in cast(dict[object, object], raw).items()}
    unnamed = stepreuse.source_problem(result) if reused else None
    if unnamed is not None:
        return _Certified(stepdecide.Cert("read"), unnamed)
    tool_id = str(result.get("tool"))
    tool = ctx.reg.tools.get(tool_id)
    if tool is None:
        return _Certified(stepdecide.Cert("no-pin"),
                          f"result names tool {tool_id!r}, which has no [tool.*] pin in steps.toml", named=reused)
    cfg_raw = result.get("config")
    config: dict[str, str] = {}
    if isinstance(cfg_raw, dict):
        config = {str(k): str(v) for k, v in cast(dict[object, object], cfg_raw).items()}
    step_table: dict[str, object] = {"id": step.id, "scope": dict(step.scope) if step.scope is not None else {}}
    gil_off = ctx.gil_off(step.interpreter, result)
    cert_path = ctx.report_dir / "toolcerts" / f"{step.id}.toolcert.json"
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    def write(waivers: list[dict[str, str]]) -> None:
        cert = toolcert.build(step_table, result, interpreter=step.interpreter, gil_off=gil_off,
                              waivers=waivers, pin=tool.pin, run_id=ctx.run_id, time=now,
                              config=config, log_head=_log_head(ctx.root))
        toolcert.write(cert_path, cert)
        if ctx.signing_key is not None:
            sign.sign(cert_path, ctx.signing_key, "toolcert")

    try:
        write([])
        applied = _apply_overrides(ctx, step, cert_path, log)
        if applied:
            write(applied)
    except sign.SignError as e:
        return _Certified(stepdecide.Cert("read", "not-signed"), f"cannot sign the tool certificate: {e}", named=reused)
    except (toolcert.ToolcertError, ValueError, OSError) as e:
        return _Certified(stepdecide.Cert("read", "not-built"), f"cannot build the tool certificate: {e}", named=reused)
    ex = ctx.exec(step.id, _g8_argv(ctx, cert_path), log, "g8")
    waivers = _waivers_of(ex.lines)
    why: str | None = None
    if ex.problem is not None or ex.exit_code != 0:      # the words only: the program judges the same facts
        fails = [x for x in ex.lines if x.startswith("FAIL") or x.startswith("ERROR")]
        why = f"G8 refused the tool certificate: {ex.problem or (fails[0] if fails else _last_line(ex.lines))}"
    return _Certified(stepdecide.Cert("read", "written", _g8_run(ex, waivers)), why, cert_path, waivers, reused)


def _g8_run(ex: _Exec, waivers: Sequence[Mapping[str, str]]) -> stepdecide.G8Run:
    return stepdecide.G8Run(stopped=ex.problem is not None, zero=ex.exit_code == 0, waived=bool(waivers))


def _log_head(root: Path) -> str | None:
    from . import overrides
    with _LOG_LOCK:
        return overrides.log_head(root)


def _apply_overrides(ctx: _Ctx, step: Step, cert_path: Path, log: IO[str]) -> list[dict[str, str]]:
    """If overrides.toml has entries for this step: ask G8 which violations they cover, log an `applied`
    line for each (running the user's hooks) and return the waivers for the certificate."""
    from . import overrides
    entries, _ = overrides.load(ctx.root / "overrides.toml")
    mine = {o.key(): o for o in entries if o.step == step.id}
    if not mine:
        return []
    argv = [a for a in _g8_argv(ctx, cert_path) if a != "--no-waivers"]
    log.write("(probe: which overrides cover this certificate)\n")
    probe = ctx.exec(step.id, argv, log, "line")
    out: list[dict[str, str]] = []
    for w in _waivers_of(probe.lines):
        o = mine.get((w["step"], w["rule"], w["item"]))
        if o is None:
            continue
        with _LOG_LOCK:
            overrides.append_event(ctx.root, "applied", o, run_id=ctx.run_id)
        out.append({"step": o.step, "rule": o.rule, "item": o.item, "reason": o.reason,
                    "expires": o.expires.isoformat(), "bound_to": o.bound_to})
    return out


TIMING_RC: dict[str, int] = {"PASS": 0, "WAIVED": 0, "FAIL": 1}   # statuses of a step that ran in full


def _record_timings(outcomes: list[StepOutcome], release: bool, jobs: int, run_id: str) -> None:
    """Each step's run time into the timing ledger (timings.py). SKIP is not a run; any status other than a full
    pass or reject is recorded with rc 2, which keeps it out of the 5-run average. Never changes the result."""
    parts = (["release"] if release else []) + ([f"jobs={jobs}"] if jobs > 1 else [])
    for o in outcomes:
        if o.status == "SKIP" and not _process_error(o):
            continue
        timings.safe_record(timings.Run(f"step:{o.step}", ",".join(parts), o.elapsed_s,
                                        TIMING_RC.get(o.status, 2), note=f"run {run_id}"))


BUILD_FAILED = "build failed, step not run: "
NO_DECISION = "no decision: "


def _heartbeat_record(root: Path) -> dict[str, object] | None:
    """The receipt's `max_heartbeats` (decision 4): Lean's default, the policy ceiling and every limit a certificate
    sidecar declares (heartbeats.receipt_record). Never fails the run: an unreadable policy is recorded as such."""
    try:
        return heartbeats.receipt_record(root)
    except (OSError, ValueError) as e:
        return {"default": heartbeats.DEFAULT, "error": f"{type(e).__name__}: {e}"}


LEDGER_PREFIX = "runner:"   # pass-ledger step names of runner verdicts (G3 keeps its own entries)


def _process_error(o: StepOutcome) -> bool:
    """Something went wrong with the step or with the decision on it, whatever its status says; a cancel is the
    user's choice."""
    return (o.status == "ERROR" or o.fault or bool(o.undecided)) and not o.summary.startswith("cancelled")


def _own_error(o: StepOutcome) -> bool:
    """Something went wrong with the step itself. Without a decision its status says nothing about that."""
    return _process_error(o) and (o.fault or not o.undecided)


def _ledger_verdict(o: StepOutcome) -> str | None:
    """The pass-ledger verdict of a step outcome: PASS, FAIL, TIMEOUT or ERROR; None for a step that did not run
    to a verdict of its own (SKIP, REUSED, a cancel) or passed only with waivers (WAIVED is not a pass). A record-only
    step that is SKIP because something went wrong is ERROR here: that is what the ledger always kept of it."""
    if o.status in ("PASS", "FAIL"):
        return o.status
    if _process_error(o):
        return "TIMEOUT" if o.summary.startswith(TIMEOUT_REASON) else "ERROR"
    return None


def _ledger_inputs(ctx: _Ctx, step: Step, tree: str) -> list[passledger.Input]:
    """What a runner verdict depends on: the checkout's tree hash, the step's own registry entry, the run's
    configuration and the toolchain with its pinned kernel binaries."""
    tc = receipt.toolchain(ctx.root)
    return [("tree:checkout", tree),
            passledger.config_input("step", {"id": step.id, "command": step.command, "needs": step.needs,
                                             "scope": step.scope or {}, "kind": step.kind,
                                             "timeout_s": step.timeout_s or ctx.cfg.timeout_s}),
            passledger.config_input("run", {"target": ctx.cfg.target, "strict_types": ctx.cfg.strict_types,
                                            "no_waivers": ctx.cfg.no_waivers}),
            passledger.config_input("toolchain", {"toolchain": tc, "binaries": receipt.binaries(ctx.root, tc)})]


def _record_passledger(ctx: _Ctx, outcomes: Sequence[StepOutcome]) -> str | None:
    """Every step verdict of the run into the pass ledger (passledger.record), TIMEOUT and record-only included
    (neither is ever reused). Never in a release run (recording is not reuse: a release run signs with the release
    key, which keys/allowed_signers does not allow the pass ledger namespace, so its entries would never verify and
    would displace verifiable ones), never in a cold run, never for G0 or the preflight, never inside G0 (cold),
    never when G0 ran and did not pass, and only for a signed run whose tree did not change while it ran. Never
    raises, never changes the result. Returns a note for the report, or None when the run does not record."""
    if ctx.cfg.release or ctx.signing_key is None or passledger.cold():
        return None
    g0 = next((o for o in outcomes if o.step == G0_STEP), None)
    if g0 is not None and g0.status != "PASS":
        return "Pass ledger: nothing recorded (G0 did not pass, so no verdict of this run is trusted)."
    try:
        end = treehash.tree_hash(ctx.root, ctx.tree_exclude)
    except treehash.TreeHashError as e:
        return f"Pass ledger: nothing recorded (tree hash failed: {e})."
    if end != ctx.tree_hash_start:
        return "Pass ledger: nothing recorded (the tree changed while the run was going)."
    steps = {s.id: s for s in ctx.reg.steps}
    done: list[str] = []
    for o in outcomes:
        st = steps.get(o.step)
        verdict = _ledger_verdict(o)
        if st is None or verdict is None or o.step in (G0_STEP, PREFLIGHT_STEP) or o.step in ctx.late:
            continue
        try:
            p, _why = passledger.record(ctx.root, LEDGER_PREFIX + o.step, _ledger_inputs(ctx, st, end), verdict,
                                        record_only=st.kind == RECORD, release=ctx.cfg.release,
                                        fields={"run": ctx.run_id})
        except (passledger.LedgerError, sign.SignError, OSError) as e:
            return f"Pass ledger: recording stopped at {o.step} ({type(e).__name__}: {e})."
        if p is not None:
            done.append(f"{o.step} {verdict}")
    return f"Pass ledger: {len(done)} step verdict(s) recorded ({', '.join(done) or 'none'})."


def _record_step_reuse(ctx: _Ctx, outcomes: Sequence[StepOutcome]) -> list[str]:
    """What the reusable steps of this run leave for later runs (stepreuse.py). A verdict other than PASS marks its
    inputs, or the whole step when they are not known, in every kind of run, also when nothing may be signed (release,
    cold, unsigned, G0 failed, tree changed). A PASS, and beside the mark the signed verdict, is recorded under the
    rules of `_record_passledger`. A step that did not run in this run leaves nothing. Never raises."""
    by = {o.step: o for o in outcomes}
    g0 = by.get(G0_STEP)
    refused = ctx.cfg.release or ctx.signing_key is None or run_env(ctx.root, ctx.cfg).get(COLD_ENV) == "1" \
        or (g0 is not None and g0.status != "PASS")
    notes: list[str] = []
    for sid, mark in ctx.begun.items():
        o, copy = by.get(sid), ctx.copies.get(sid)
        if o is None:
            continue
        try:
            if o.status in ("PASS", "REUSED") or ((o.status == "ERROR" or o.undecided)
                                                  and o.summary.startswith("cancelled")):
                stepreuse.release(mark)
            else:
                notes.append("Step reuse, " + stepreuse.failed(mark, copy, "ERROR" if _process_error(o) else o.status) + ".")
            if copy is None or copy.inputs is None or refused \
                    or treehash.tree_hash(ctx.root, ctx.tree_exclude) != ctx.tree_hash_start:
                continue
            verdict = _ledger_verdict(o)
            if verdict is not None and (verdict != "PASS" or copy.result is not None):
                notes.append("Step reuse, " + stepreuse.record(copy, verdict, ctx.run_id) + ".")
        except Exception as e:   # noqa: BLE001  (what a later run may reuse never changes this run's result)
            notes.append(f"Step reuse, {sid}: not recorded ({type(e).__name__}: {e}).")
    for copy in ctx.copies.values():
        copy.close()
    return notes


def _capture_incidents(ctx: _Ctx, outcomes: Sequence[StepOutcome]) -> dict[str, str]:
    """A5 (v0.1.8.1 step 16): every process error of the run into the incident log, as a draft: a step that
    timed out, was killed, could not start or ended ERROR otherwise, and a failed build (once), a record-only step that
    is SKIP for such a reason included. A FAIL is a verdict, not an incident, and a cancel is the user's choice: neither
    is recorded. If the program that decides failed during the run, that is one more incident, once, and hides none of
    the others. Never raises, never changes the result. Returns the ids recorded, by step, that one under ""."""
    phase = "release" if ctx.cfg.release else "gate"
    ids: dict[str, str] = {}
    build_seen = False
    for o in outcomes:
        if not _own_error(o):
            continue
        rc, said = o.exit_code, o.summary.removesuffix(o.undecided)
        category: str | None = None
        if said.startswith(BUILD_FAILED):
            if build_seen:
                continue
            build_seen = True
            what, kind = f"build failed before any step ran: {said[len(BUILD_FAILED):]}", "build"
        elif said.startswith(TIMEOUT_REASON):
            what, kind, category = f"step {o.step} TIMEOUT: {said}", phase, "E-RES"
        elif rc is not None and (rc < 0 or rc >= 128):
            sig = -rc if rc < 0 else rc - 128
            what, kind, category = f"step {o.step} killed by signal {sig} (exit code {rc})", phase, "E-RES"
        elif said.startswith("cannot start"):
            what, kind, category = f"step {o.step} did not start: {said}", phase, "E-LAUNCH"
        else:
            what, kind = f"step {o.step} ERROR: {said}", phase
        got = incidents.capture(source="runner", phase=kind, what=what[:600], category=category, step=o.step,
                                run_id=ctx.run_id, exit_code=rc, refs=[f"run {ctx.run_id}"])
        if got is not None:
            ids[o.step] = got
    if ctx.decider.problem:
        first = next((o.step for o in outcomes if o.undecided), None)   # None: only the exit code had no decision
        got = incidents.capture(source="runner", phase=phase, step=first, run_id=ctx.run_id, refs=[f"run {ctx.run_id}"],
                                what=f"{f'step {first} and those after it have' if first else 'the exit code has'} "
                                     f"{NO_DECISION}{ctx.decider.missing}"[:600])
        if got is not None:
            ids[""] = got
    return ids


INCIDENT_SYNC_BRANCH = "origin/main"


def _sync_incidents(root: Path) -> str | None:
    """Hook A, before any step: the `Fixes-Incident:` trailers of the checkout's origin/main into the incident
    log as fixed lines (incidents.sync, idempotent). Never raises and never fails the run: a checkout with no git
    or no origin/main gets a note, nothing else. Returns the note for the report, or None when nothing was
    written and nothing went wrong."""
    if incidents.disabled():
        return None
    try:
        has = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "--quiet",
                              f"{INCIDENT_SYNC_BRANCH}^{{commit}}"], capture_output=True, check=False, timeout=60)
        if has.returncode != 0:
            return None   # not a git checkout, or no origin/main: nothing to sync
        written, warnings = incidents.sync(root, INCIDENT_SYNC_BRANCH)
    except Exception as e:   # noqa: BLE001  (the incident log never changes a run's result)
        return f"Incident sync against {INCIDENT_SYNC_BRANCH} not done ({type(e).__name__}: {str(e)[:200]})."
    for w in warnings:
        print(f"incident log: {w}", file=sys.stderr)
    if not written and not warnings:
        return None
    return (f"Incident sync against {INCIDENT_SYNC_BRANCH}: {len(written)} fixed line(s) written"
            + (f" ({', '.join(written)})" if written else "")
            + (f"; {len(warnings)} trailer(s) naming an id not in the log, skipped" if warnings else "") + ".")


def _settle_incidents(ctx: _Ctx, outcomes: Sequence[StepOutcome], recorded: Mapping[str, str]) -> str | None:
    """Hook B and the run's incident line: every open or fixed incident of a step that PASSED in this run is
    verified ("run <run_id> step <step> PASS"), every verified one of a step that went wrong again is reopened
    (incidents.settle; not for a step that only lacks a decision), then the status line. Not called for planted-fault
    runs (cfg.incidents False). Never raises. `recorded` maps a step to the incident recorded for it in this run."""
    if incidents.disabled():
        return None
    passed = [o.step for o in outcomes if o.status == "PASS"]
    errored: dict[str, str | None] = {o.step: recorded.get(o.step) for o in outcomes
                                      if _own_error(o)}
    verified, reopened = incidents.settle(source="runner", run_id=ctx.run_id, passed=passed, errored=errored)
    try:
        lines, _ = incidents.read_lines()
        brief = incidents.status_brief(incidents.lifecycles(lines))
    except Exception as e:   # noqa: BLE001
        brief = f"incident status unavailable ({type(e).__name__})"
    return (f"Incident log: {brief}. This run verified {', '.join(verified) or 'none'} and reopened "
            f"{', '.join(reopened) or 'none'}.")


def _step_copy(ctx: _Ctx, step: Step, argv: list[str], log: IO[str]) -> tuple[stepreuse.Prepared | None, list[str]]:
    """The copy a reusable step runs in, with its command, or (None, argv) for any other step. When the copy cannot
    be made the step runs in the checkout as it always did, and nothing is reused for it; if it fails, the whole step is
    marked (stepreuse.failed)."""
    if step.id not in stepreuse.SPECS:
        return None, argv
    try:
        # neither {root} nor {target} nor {results}: such a command reads files that are not in the copy
        shown = _subst(step.command, {"python": _python(), "result": "<result>"}, f"steps.toml step {step.id!r}")
        config = {"id": step.id, "command": [*shown, *argv[len(step.command):]], "needs": step.needs,
                  "scope": step.scope or {}, "kind": step.kind, "interpreter": step.interpreter,
                  "timeout_s": step.timeout_s or ctx.cfg.timeout_s,
                  "tools": {n: ctx.reg.tools[n].pin for n in step.needs if n in ctx.reg.tools}}
        copy = stepreuse.prepare(ctx.root, step.id, _python(), config, run_env(ctx.root, ctx.cfg),
                                 want_inputs=ctx.signing_key is not None)
    except Exception as e:   # noqa: BLE001  (reuse is an extra: without it the step runs as before)
        log.write(f"REUSE {step.id} runs in the checkout: no copy could be made ({type(e).__name__}: {e})\n")
        return None, argv
    with ctx.lock:
        ctx.copies[step.id] = copy
    return copy, argv


def _reuse_step(ctx: _Ctx, step: Step, copy: stepreuse.Prepared, result_path: Path, log: IO[str], t0: float,
                ) -> StepOutcome | None:
    """The REUSED outcome of a step whose inputs equal those of a signed PASS and whose restored certificate G8
    accepts now, or None: it runs (the log and the report say why)."""
    a = stepreuse.look(copy, cold=run_env(ctx.root, ctx.cfg).get(COLD_ENV) == "1", decides=step.kind != RECORD,
                       program=ctx.decider)
    why = a.text
    if a.decision == stepreuse.REUSE:
        result_path.write_bytes(stepreuse.with_source(a.result, a.source))
        c = _certify(ctx, step, result_path, log, reused=True)
        cert = c.path
        accepted = ctx.decider.ask([stepdecide.Restored(c.named, c.facts)])[0] == "accept"
        # unchanged so far: at the end of the run _settle_reuse asks again, with the inputs taken once more
        if ctx.decider.ask([stepdecide.Final(a.decision, accepted, True)])[0] == "REUSED":
            summary = f"REUSED {step.id}: not run. {a.text}"
            log.write(f"{summary}\nREUSE {step.id} reused: {a.text}\n")
            elapsed = time.monotonic() - t0
            ctx.emit({"kind": "end", "step": step.id, "status": "REUSED", "text": summary, "elapsed_s": elapsed})
            return StepOutcome(step.id, "REUSED", round(elapsed, 3), None, summary, cert, [])
        why = c.why or ("the restored certificate was not judged" if ctx.decider.problem else
                        "G8 accepted the restored certificate only with waivers")
        why += ctx.undecided("ERROR")
        for f in (result_path, *([cert, sign.sig_path(cert)] if cert is not None else [])):
            f.unlink(missing_ok=True)           # nothing of the refused reuse may pass for the run that follows
    line = f"RUN {step.id}: {why}"
    log.write(f"{line}\nREUSE {step.id} runs: {why}\n")
    ctx.emit({"kind": "line", "step": step.id, "text": line})
    return None


def _settle_reuse(ctx: _Ctx, outcomes: dict[str, StepOutcome]) -> None:
    """After every step: the inputs of each reused step once more. One that changed meanwhile makes the step an
    ERROR, so the run fails, and takes its certificate away. The step did not run and did not fail: nothing is
    recorded or marked for it, and the PASS it came from stays a source for the inputs it was made with. ERROR of a
    record-only step would count as one that ran; with other inputs nothing is known to have run, so it gets the
    answer for that."""
    for sid, o in outcomes.items():
        copy, step = ctx.copies.get(sid), ctx.reg.step(sid)
        if copy is None or step is None or o.status != "REUSED":
            continue
        try:
            diff = stepreuse.changed(copy, ctx.root)
        except Exception as e:   # noqa: BLE001  (what cannot be compared counts as changed)
            diff = [f"{type(e).__name__}: {e}"]
        status = ctx.decider.ask([stepdecide.Final(stepreuse.REUSE, True, not diff)])[0]
        if status == "REUSED":
            continue
        if step.kind == RECORD:
            status = ctx.verdict(stepdecide.Step(True, "crashed"))
        ctx.late.add(sid)
        o.status, o.undecided = status, ctx.undecided(status)
        o.fault = bool(diff) or not o.undecided
        o.summary = ("inputs changed during the run after the verdict was reused: " + ", ".join(diff[:6])
                     if diff else "the verdict was reused") + o.undecided
        if o.toolcert is not None:
            sign.sig_path(o.toolcert).unlink(missing_ok=True)
            o.toolcert.unlink(missing_ok=True)
            o.toolcert = None
        ctx.emit({"kind": "end", "step": sid, "status": cast("Status", status), "text": o.summary, "elapsed_s": o.elapsed_s})


def _run_step(ctx: _Ctx, step: Step) -> StepOutcome:
    if ctx.cancel.is_set():
        return _not_started(ctx, step, "canceled", "cancelled before it started")
    t0 = time.monotonic()
    ctx.emit({"kind": "start", "step": step.id, "text": step.title})
    argv = _subst(step.command, ctx.values(step), f"steps.toml step {step.id!r}")
    if step.strict and not ctx.cfg.strict_types:
        argv.append("--no-strict")
    if step.release_arg and ctx.cfg.release:
        argv.append("--release")
    result_path = Path(ctx.values(step)["result"]) if step.is_tool_step else None
    log_path = ctx.report_dir / "logs" / f"{step.id}.log"
    with open(log_path, "w", encoding="utf-8") as log:
        copy, argv = _step_copy(ctx, step, argv, log)
        if copy is not None and result_path is not None:
            taken = _reuse_step(ctx, step, copy, result_path, log, t0)
            if taken is not None:
                return taken
        if step.id in stepreuse.SPECS:
            try:
                mark = stepreuse.begin(ctx.root, step.id, ctx.run_id)
            except stepreuse.ReuseError as e:
                log.write(f"not run: {e}\n")
                return _not_started(ctx, step, "no-mark", f"not run: {e}", time.monotonic() - t0)
            with ctx.lock:
                ctx.begun[step.id] = mark
        ex = ctx.exec(step.id, argv, log, "line", step.timeout_s, copy)
        if not ex.started:
            return _not_started(ctx, step, "no-start", _says(ex), time.monotonic() - t0)
        if copy is not None and copy.inputs is not None and result_path is not None and ex.exit_code == 0:
            try:
                diff = stepreuse.changed(copy, copy.tree)
                copy.result = result_path.read_bytes() if not diff else None
            except Exception as e:   # noqa: BLE001  (not kept for reuse; the step's own verdict stands)
                diff = [f"{type(e).__name__}: {e}"]
            if diff:
                log.write(f"REUSE {step.id} not kept: inputs changed while it ran: {', '.join(diff[:6])}\n")
        # a tool step owes a certificate, for a reused verdict as for a fresh one; one that was stopped has none
        c = _certify(ctx, step, result_path, log) if result_path is not None and ex.problem is None else \
            _Certified(stepdecide.Cert())
    status = ctx.verdict(stepdecide.Step(
        step.kind == RECORD, "ran", stopped=ex.problem is not None, exit=stepdecide.exit_word(ex.exit_code),
        reused_line=_reused_line(ex) is not None, tool=result_path is not None, cert=c.facts))
    summary = _says(ex)
    if c.why is not None:
        summary = (f"{c.why} ({summary})" if c.facts.result == "missing" else
                   c.why if ex.exit_code == 0 else f"{summary}; {c.why}")
    elif status == "WAIVED":
        summary = f"{summary}; {len(c.waivers)} G8 violation(s) waived, not passed"
    undecided = ctx.undecided(status)
    summary += undecided
    # without a decision the status does not say that the program of the step broke; for the records only
    fault = bool(undecided) and (ex.problem is not None or ex.exit_code not in (0, 1))
    elapsed = time.monotonic() - t0
    ctx.emit({"kind": "end", "step": step.id, "status": status, "text": summary, "elapsed_s": elapsed})
    return StepOutcome(step.id, status, round(elapsed, 3), ex.exit_code, summary, c.path, c.waivers, fault,
                       undecided)


def _run_g8_step(ctx: _Ctx, step: Step) -> StepOutcome:
    """The registry's g8 step: G8 over every tool certificate this run wrote; SKIP when there is none."""
    certs = sorted((ctx.report_dir / "toolcerts").glob("*.toolcert.json"))
    canceled = ctx.cancel.is_set()
    if canceled or not certs:
        status = ctx.verdict(stepdecide.G8Step(canceled))
        undecided = ctx.undecided(status)
        summary = ("cancelled before it started" if canceled else
                   "no tool run certificates in this run (select a tool step); not tested, not passed") + undecided
        if not canceled:
            ctx.emit({"kind": "end", "step": step.id, "status": status, "text": summary, "elapsed_s": 0.0})
        return StepOutcome(step.id, status, 0.0, None, summary, None, [], undecided=undecided)
    t0 = time.monotonic()
    ctx.emit({"kind": "start", "step": step.id, "text": step.title})
    bad: list[str] = []                      # for the summary
    runs: list[stepdecide.G8Run] = []
    waivers: list[dict[str, str]] = []
    code: int | None = 0
    with open(ctx.report_dir / "logs" / f"{step.id}.log", "w", encoding="utf-8") as log:
        for c in certs:
            ex = ctx.exec(step.id, _g8_argv(ctx, c), log, "g8", step.timeout_s)
            said = _waivers_of(ex.lines)
            waivers += said
            runs.append(_g8_run(ex, said))
            if ex.problem is not None or ex.exit_code != 0:
                bad.append(c.name)
                code = ex.exit_code if ex.problem is None else None
    status = ctx.verdict(stepdecide.G8Step(False, runs))
    undecided = ctx.undecided(status)
    summary = (f"G8 refused {len(bad)} of {len(certs)} certificate(s): {', '.join(bad)}" if bad
               else f"G8 accepted {len(certs)} certificate(s)" + (f", {len(waivers)} waiver(s)" if waivers else "")
               ) + undecided
    elapsed = time.monotonic() - t0
    ctx.emit({"kind": "end", "step": step.id, "status": status, "text": summary, "elapsed_s": elapsed})
    return StepOutcome(step.id, status, round(elapsed, 3), code, summary, None, waivers, undecided=undecided)


def _prepare_report_dir(d: Path) -> None:
    for sub, pat in (("results", "*.result.json"), ("toolcerts", "*.toolcert.json"), ("logs", "*.log")):
        (d / sub).mkdir(parents=True, exist_ok=True)
        for old in (d / sub).glob(pat):
            old.unlink()


BUDGET_ENV = "CUSTODES_BUDGET_GB"   # membudget exports the gigabytes reserved for the job (tools/timed.sh --budget)


POOL_GB = 64   # the machine's memory pool for a run when the budget scheduler names none (WSL limit, 19 Dec 2026)


def run_budget_gb() -> int:
    """The memory the run may use: the reservation the budget scheduler made for it, else POOL_GB."""
    v = os.environ.get(BUDGET_ENV, "")
    try:
        g = int(float(v))
    except ValueError:
        return POOL_GB
    return g if g > 0 else POOL_GB


def schedule_order(steps: Sequence[Step], cheap_first: bool = False) -> list[Step]:
    """The order ready steps start in: run_first steps (G0) first, then longest estimate first (est_s, then file
    order), so the long steps take the first slots and the short ones fill in around them; the run lasts about as
    long as its longest chain."""
    pos = {s.id: i for i, s in enumerate(steps)}
    if cheap_first:   # fail-fast: every cheap step before any long one (smoke.schedule_key)
        return sorted(steps, key=lambda s: smoke.schedule_key(s, pos[s.id]))
    return sorted(steps, key=lambda s: (not s.run_first, -s.est_s, pos[s.id]))


def _run_pool(ctx: _Ctx, steps: Sequence[Step], outcomes: dict[str, StepOutcome],
              budget_gb: int | None = None) -> None:   # None: no memory limit
    """Run `steps` with ctx.jobs slots: a step starts once every step it names in `after` (among `steps`) has
    ended, longest estimate first, and, when a budget is known, only while the declared mem_gb of the running
    steps plus its own fits in it (a step alone always starts, so an oversized one cannot stall the run). A step
    takes `threads` of the ctx.jobs slots (at most all of them), so a step that runs several processes is not
    starved by steps started beside it."""
    if not steps:
        return
    ids = {s.id for s in steps}
    pending = schedule_order(steps, smoke.fail_fast_on(ctx.cfg))
    running: dict[concurrent.futures.Future[StepOutcome], Step] = {}
    done: set[str] = set()

    def slots(s: Step) -> int:
        return min(s.threads, ctx.jobs)

    def fits(s: Step) -> bool:
        if not running:
            return True
        if sum(slots(r) for r in running.values()) + slots(s) > ctx.jobs:
            return False
        if budget_gb is None or s.mem_gb is None:
            return True
        return sum(r.mem_gb or 0 for r in running.values()) + s.mem_gb <= budget_gb

    with concurrent.futures.ThreadPoolExecutor(max_workers=ctx.jobs, thread_name_prefix="custodiet-step") as ex:
        while pending or running:
            for s in list(pending):
                if sum(slots(r) for r in running.values()) >= ctx.jobs:
                    break
                if all(a in done or a not in ids for a in s.after) and fits(s):
                    pending.remove(s)
                    running[ex.submit(_run_step, ctx, s)] = s
            if not running:   # unreachable with an acyclic `after` (load_registry checks); never spin
                raise RunnerError("scheduler: no step can start: " + ", ".join(s.id for s in pending))
            finished, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in finished:
                s = running.pop(f)
                try:
                    outcomes[s.id] = f.result()
                except (RunnerError, OSError) as e:
                    outcomes[s.id] = _not_started(ctx, s, "crashed", f"runner error: {e}")
                done.add(s.id)
                smoke.on_outcome(ctx, s, outcomes[s.id])   # fail-fast: the first failed deciding step stops the run


def _run_wave(ctx: _Ctx, wave: Sequence[Step], outcomes: dict[str, StepOutcome]) -> None:
    if not wave:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=ctx.jobs, thread_name_prefix="custodiet-step") as ex:
        futs = {ex.submit(_run_step, ctx, s): s for s in wave}
        for f in concurrent.futures.as_completed(futs):
            s = futs[f]
            try:
                outcomes[s.id] = f.result()
            except (RunnerError, OSError) as e:
                outcomes[s.id] = _not_started(ctx, s, "crashed", f"runner error: {e}")


def _builds_needed(root: Path, steps: Sequence[Step]) -> list[tuple[str, list[str], Path]]:
    """What the selected steps declare they read (`builds` in steps.toml): the Lean library ("lean") and the
    release CLI ("cli"). Built once, before every wave, so no step reads a build output while another step
    rebuilds it (2026-12-16: G5 read Custodes.olean while a parallel `lake build` rewrote it, and the self-test
    ran a day-old custodiet that did not know the newest certificate kinds)."""
    out: list[tuple[str, list[str], Path]] = []
    want = {b for s in steps for b in s.builds}
    lean = root / "lean"
    if "lean" in want and ((lean / "lakefile.lean").is_file() or (lean / "lakefile.toml").is_file()):
        out.append(("Lean library", ["lake", "build", "Custodes", "custodes-policy", "custodes-budget",
                                     "custodes-decide"], lean))
    rust = root / "rust"
    if "cli" in want and (rust / "Cargo.toml").is_file():
        out.append(("release CLI", list(CLI_BUILD), rust))
    return out


def _share_lake_packages(ctx: _Ctx, lean: Path) -> None:
    """Before the Lean build: a worktree without .lake/packages gets the machine's shared, read-only folder for
    its dependency key (custodes_cert/lakepkgs.py) when that folder is ready, so the build copies and rebuilds no
    dependency. Never populates (that is `python3 -m custodes_cert.lakepkgs ensure lean`) and never touches a
    real .lake/packages folder; when nothing is linked, Lake fetches in-tree as before."""
    from . import lakepkgs
    pk = lean / ".lake" / "packages"
    if not (lean / "lake-manifest.json").is_file() or (pk.exists() and not pk.is_symlink()):
        return
    try:
        lakepkgs.ensure(lean, link_only=True,
                        say=lambda s: ctx.emit({"kind": "build", "step": "", "text": f"Lake packages: {s}"}))
    except (lakepkgs.LakePkgsError, OSError) as e:
        ctx.emit({"kind": "build", "step": "", "text": f"Lake packages: not shared: {e}"})


def _build(ctx: _Ctx, steps: Sequence[Step]) -> str | None:
    """Run every needed build in order. Returns None, or why a build failed (then no step runs)."""
    for what, argv, cwd in _builds_needed(ctx.root, steps):
        if argv[:2] == ["lake", "build"]:
            _share_lake_packages(ctx, cwd)
        why = _build_one(what, argv, cwd, run_env(ctx.root, ctx.cfg), ctx.emit)
        if why is not None:
            return why
    return None


def _build_one(what: str, argv: Sequence[str], cwd: Path, env: dict[str, str],
               emit: Callable[[Event], None]) -> str | None:
    emit({"kind": "build", "step": "", "text": f"{what}: {' '.join(argv)}"})
    t0 = time.monotonic()
    try:
        r = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, errors="replace",
                           timeout=BUILD_TIMEOUT_S, check=False)
    except FileNotFoundError:
        return f"{what}: {argv[0]} was not found"
    except subprocess.TimeoutExpired:
        return f"{what}: `{' '.join(argv)}` did not finish within {BUILD_TIMEOUT_S} s"
    if r.returncode != 0:
        tail = " | ".join((r.stdout + r.stderr).strip().splitlines()[-3:])
        return f"{what}: `{' '.join(argv)}` exited {r.returncode}: {tail}"
    emit({"kind": "build", "step": "", "text": f"{what}: built ({time.monotonic() - t0:.1f} s)"})
    return None


def _decision_program(root: Path, cfg: RunConfig, emit: Callable[[Event], None]) -> stepdecide.Program:
    """The program for the decisions of a run, before anything else starts. A run in the checkout this file lies in
    brings it up to date first (cargo does nothing when it is); without cargo the one that is there counts if its
    decision table is the expected one. In every other place it has to be there already. Raises NoDecisions."""
    exe = stepdecide.own_program()
    if exe is not None and exe.is_relative_to(root.resolve()):
        env = run_env(root, cfg)
        if shutil.which(CLI_BUILD[0], path=env["PATH"]) is not None:
            why = _build_one("step decisions", CLI_BUILD, exe.parents[2], env, emit)
            if why is not None:
                raise NoDecisions(f"no step was started: the program custodiet, which decides on every step, cannot be "
                                  f"built: {why}. {stepdecide.HOW_IN_CHECKOUT}")
    program = stepdecide.Program(exe)
    program.ask([stepdecide.Exit()])
    if program.problem:
        raise NoDecisions(f"no step was started: {program.missing}")
    return program


PREFLIGHT_STEP = "preflight"


def _heavy(s: Step) -> bool:
    """A step that builds, runs alone, replays kernels or declares a disk need (disk_gb): it never starts without
    the preflight (and so never without its disk hold)."""
    return bool(s.builds) or s.exclusive or s.id == "g3" or s.disk_gb is not None


def _preflight(reg: Registry, cfg: RunConfig, root: Path, pre: Step, selected: list[str],
               on_event: Callable[[Event], None] | None) -> tuple[StepOutcome, list[str]]:
    """The preflight step, in process, before any build or step (docs/plans/V0.1.8.1_PLAN.md, "Preflight").
    Raises PreflightRefused (exit 2, the first named reason) if a check fails."""
    t0 = time.monotonic()
    if on_event is not None:
        on_event({"kind": "start", "step": pre.id, "text": pre.title})
    steps = [s for s in reg.steps if s.id in selected and s.id != pre.id]
    plans = [preflight.StepPlan(s.id, tuple(s.command) + (("--release",) if s.release_arg and cfg.release else ()),
                                s.timeout_s, s.disk_gb) for s in steps]
    report_dir = cfg.report_dir if cfg.report_dir.is_absolute() else root / cfg.report_dir
    g3 = reg.step("g3") if "g3" in selected else None
    settings: preflight.G3Settings | None = None
    if g3 is not None:
        tgt = Path(cfg.target) if Path(cfg.target).is_absolute() else root / cfg.target
        settings = preflight.g3_settings(root, tgt, plans[[s.id for s in steps].index("g3")].argv, cfg.release,
                                         g3.timeout_s or cfg.timeout_s,
                                         preflight.run_variant(cfg.release, max(1, min(cfg.jobs, MAX_JOBS))))
    env = run_env(root, cfg)
    res = preflight.Result()
    res.checks = preflight.general_checks(preflight.RunPlan(
        root=root, steps=plans, release=cfg.release, cold=cfg.cold, signs=sign.enabled(root),
        kinds=preflight.signing_kinds(g3 is not None, cfg.release, env), run_timeout_s=cfg.timeout_s,
        report_dir=report_dir, budget_gb=settings.budget_g if settings is not None else None, lock_held=True,
        env=env))
    if settings is not None:
        res.checks += preflight.g3_checks(settings, env)
    lines = res.lines()
    elapsed = round(time.monotonic() - t0, 3)
    if not res.ok:
        if on_event is not None:
            on_event({"kind": "end", "step": pre.id, "status": "ERROR", "text": res.summary(), "elapsed_s": elapsed})
        head = (res.holds[0] + "\n") if res.holds else ""   # a disk hold leads the message (HOLD: ...)
        raise PreflightRefused(head + "preflight refused the run before any step started:\n  "
                               + "\n  ".join(res.findings))
    if on_event is not None:
        on_event({"kind": "end", "step": pre.id, "status": "PASS", "text": res.summary(), "elapsed_s": elapsed})
    # not in the decision table: with a finding there is no run at all, so PASS is the only verdict this step can have
    return StepOutcome(pre.id, "PASS", elapsed, 0, res.summary(), None, []), lines


def run(reg: Registry, cfg: RunConfig, root: Path, *,
        on_event: Callable[[Event], None] | None = None,
        cancel: threading.Event | None = None) -> RunReport:
    """Run the selected steps and write report.md and report.json. Raises ConfigError for a bad selection,
    PreflightRefused when the registry has a `preflight` step, it is selected or a heavy step is, and a check
    fails. While the run lasts it holds the checkout's battery lock."""
    root = root.resolve()
    pre = reg.step(PREFLIGHT_STEP)
    chosen = [s.id for s in reg.steps] if cfg.steps == "all" else list(dict.fromkeys(cfg.steps))
    _check_ids(chosen, reg, "step selection")
    if pre is None or not (pre.id in chosen or any(_heavy(s) for s in reg.steps if s.id in chosen)):
        return _run(reg, cfg, root, on_event=on_event, cancel=cancel, pre=None)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(preflight.battery_lock(root))
        except BlockingIOError:
            raise PreflightRefused(f"{preflight.R_LOCKED}: {preflight.lock_path(root)} is held; another battery "
                                   "writes in this checkout") from None
        done = _preflight(reg, cfg, root, pre, chosen + ([pre.id] if pre.id not in chosen else []), on_event)
        return _run(reg, cfg, root, on_event=on_event, cancel=cancel, pre=done)


def _run(reg: Registry, cfg: RunConfig, root: Path, *, on_event: Callable[[Event], None] | None,
         cancel: threading.Event | None, pre: tuple[StepOutcome, list[str]] | None) -> RunReport:
    selected = [s.id for s in reg.steps] if cfg.steps == "all" else list(dict.fromkeys(cfg.steps))
    if pre is not None and pre[0].step not in selected:
        selected.insert(0, pre[0].step)
    _check_ids(selected, reg, "step selection")
    if not selected:
        raise ConfigError("step selection is empty")
    if cfg.cold and not cfg.release:
        raise ConfigError("--cold is a release option: it needs --release (a cold release, v0.2)")
    if cfg.release:
        absent = [g for g in RELEASE_GATES if g not in selected]
        if absent:
            raise ConfigError("a release run must run every gate G0 to G8; not selected: " + ", ".join(absent))
        if not cfg.no_waivers:
            raise ConfigError("a release run refuses waivers; --release sets --no-waivers")
        unrecorded = [s.id for s in reg.steps if s.kind == RECORD and s.id not in selected]
        if unrecorded:
            raise ConfigError(f"a release run must run every record-only step ({R_RECORD_NOT_RUN}); not selected: "
                              + ", ".join(unrecorded))
    if cfg.no_waivers and not cfg.strict_types:
        raise ConfigError("--no-waivers (a release run) requires strict type checking; drop --no-strict")
    if cfg.timeout_s <= 0:
        raise ConfigError("timeout_s must be positive")
    # Signing (v0.1.8 step 4): enabled once the checkout has keys/allowed_signers; then every tool
    # certificate and report.json is signed, and a missing key stops the run before any step. A release
    # run requires it.
    key: Path | None = None
    if sign.enabled(root):
        try:
            key = sign.signing_key(root)
        except sign.SignError as e:
            raise ConfigError(f"signing is enabled for this checkout ({sign.ALLOWED_REL.as_posix()}) but {e}") from e
    elif cfg.release:
        raise ConfigError(f"a release run must be signed: this checkout has no {sign.ALLOWED_REL.as_posix()} "
                          "(see docs/plans/V0.1.8_PLAN.md, mechanism 3)")
    if cfg.release and key is not None:
        # fail fast on the key's declared public half; the binding check is on the signature (_sign_run)
        claimed = receipt.principal_of(key, root)
        if claimed != RELEASE_PRINCIPAL:
            raise ConfigError(f"{R_RELEASE_SIGNER}: the signing key {key.name} is principal {claimed!r}, "
                              f"not {RELEASE_PRINCIPAL} ({sign.ALLOWED_REL.as_posix()})")
    if cfg.release:
        # the release line of allowed_signers is trusted only through the pin outside the checkout
        pin = release_pin.problem(root)
        if pin is not None:
            raise ConfigError(f"{pin[0]}: {pin[1]}")
        # Phase 0 item 3: enforced here, at the point of effect, so a release launched by any script is refused
        # without a valid METT-TC checklist for this commit (launchcheck.py); non-release runs never read one
        why = launchcheck.release_problems(root, cfg.checklist)
        if why:
            raise PreflightRefused(f"{launchcheck.R_CHECKLIST}: " + "; ".join(why))
        # the smoke lane must have passed on exactly this tree; until v0.1.9.1 only the operator's checklist said so
        why = smoke.release_problems(root, cfg.smoke_receipt)
        if why:
            raise PreflightRefused(f"{smoke.R_SMOKE}: " + "; ".join(why))

    def early(ev: Event) -> None:
        if on_event is not None:
            on_event(ev)

    decider = _decision_program(root, cfg, early)
    report_dir = cfg.report_dir if cfg.report_dir.is_absolute() else root / cfg.report_dir
    _prepare_report_dir(report_dir)
    ctx = _Ctx(reg=reg, cfg=cfg, root=root, report_dir=report_dir, run_id=uuid.uuid4().hex,
               jobs=max(1, min(cfg.jobs, MAX_JOBS)), on_event=on_event,
               cancel=cancel if cancel is not None else threading.Event(), signing_key=key, decider=decider)
    started = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    ctx.forecast_note = _forecast_note(root)
    if cfg.incidents:
        ctx.incident_sync = _sync_incidents(root)
    if key is not None:
        ctx.tree_exclude = receipt.exclusions(root, report_dir)
        try:
            ctx.tree_hash_start = treehash.tree_hash(root, ctx.tree_exclude)
        except treehash.TreeHashError as e:
            raise ConfigError(f"signing is enabled but the tree hash cannot be taken: {e}") from e
    steps = [s for s in reg.steps if s.id in selected]
    outcomes: dict[str, StepOutcome] = {}
    if pre is not None:   # ran in process before this (run); its result goes into the report and the receipt
        outcomes[pre[0].step] = pre[0]
        (report_dir / "logs" / f"{pre[0].step}.log").write_text("\n".join(pre[1]) + "\n", encoding="utf-8")
    status = _tool_status(reg, root, [n for s in steps if s.id not in outcomes for n in s.needs])
    runnable: list[Step] = []
    for s in steps:
        if s.id in outcomes:
            continue
        missing = [n for n in s.needs if not status[n].available]
        if missing:
            skip_why = "; ".join(f"needs {n}: {status[n].reason}; set up with: {status[n].setup}" for n in missing)
            outcomes[s.id] = _not_started(ctx, s, "no-tool", skip_why)
        else:
            runnable.append(s)
    broken = _build(ctx, runnable) if runnable else None
    if broken is not None:
        for s in runnable:
            outcomes[s.id] = _not_started(ctx, s, "build-failed", f"{BUILD_FAILED}{broken}")
        return _write_reports(ctx, [outcomes[s.id] for s in steps], started)
    # execution order: every step in one pool, run_first steps (G0) first, then longest estimate first, each
    # starting once the steps it names in `after` have ended and its threads and mem_gb fit the run's pool; then
    # each exclusive step alone (none in the shipped registry since v0.1.8.2: a serial tail made a release take
    # the sum of those steps on top of the longest one); g8 last. G0 is no longer a barrier (F5): the other steps
    # start beside it, and their verdicts count only through the report, written after every step (G0 included)
    # has ended, so a G0 failure fails the run exactly as before (exit 1), whatever the others found.
    rest = [s for s in runnable if s.id != G8_STEP]
    _run_pool(ctx, [s for s in rest if not s.exclusive], outcomes, run_budget_gb())
    for s in rest:
        if s.exclusive:
            _run_wave(ctx, [s], outcomes)
    g8 = next((s for s in runnable if s.id == G8_STEP), None)
    if g8 is not None:
        outcomes[g8.id] = _run_g8_step(ctx, g8)
    _settle_reuse(ctx, outcomes)
    ordered = [outcomes[s.id] for s in steps]
    return _write_reports(ctx, ordered, started)


# -------------------------------------------------------------------------------------------- reports

def _target_rel(root: Path, target: str) -> str:
    """The run's target file relative to the checkout (POSIX), as the receipt records it."""
    t = Path(target)
    t = (t if t.is_absolute() else root / t).resolve()
    try:
        return t.relative_to(root.resolve()).as_posix()
    except ValueError:
        return t.as_posix()


def _exit_code(program: stepdecide.Program, outcomes: Sequence[StepOutcome], record: frozenset[str]) -> int:
    """The exit code of a run with these outcomes, `record` holding the ids of its record-only steps. A release run
    compares it with the code that the Lean policy computes from report.json (_release_policy)."""
    return int(program.ask([stepdecide.Exit([(o.status, o.step in record) for o in outcomes])])[0])


def _bottom_line(outcomes: Sequence[StepOutcome], code: int, record: frozenset[str] = frozenset()) -> str:
    recorded = [o for o in outcomes if o.step in record]
    # a record-only step that did not run (SKIP, REUSED) counts as such; one that ran is only listed, not judged
    line = _bottom_line_deciding([o for o in outcomes if o.step not in record or o.status in RECORD_NOT_RUN], code)
    if recorded:
        line += "; record-only, not deciding: " + ", ".join(f"{o.step} {o.status}" for o in recorded)
    return line


def _bottom_line_deciding(outcomes: Sequence[StepOutcome], code: int) -> str:
    n = len(outcomes)
    if n == 0:
        return "FAIL: no step ran"
    bad = [o.step for o in outcomes if o.status not in NO_FAILURE]
    skipped = [o.step for o in outcomes if o.status == "SKIP"]
    waived = [o.step for o in outcomes if o.status == "WAIVED"]
    extra = f"; {len(waived)} step(s) passed only with waivers ({', '.join(waived)})" if waived else ""
    if code == 1:
        return f"FAIL: {len(bad)} of {n} step(s) failed ({', '.join(bad)})" + \
            (f"; {len(skipped)} skipped ({', '.join(skipped)})" if skipped else "") + extra
    if code == 4:
        return (f"PASSED WITH WAIVERS: {len(waived)} step(s) passed only with waivers ({', '.join(waived)}); "
                f"a waived step is not a passed step") + \
            (f"; {len(skipped)} skipped ({', '.join(skipped)})" if skipped else "")
    if code == 3:
        return (f"PASSED WITH SKIPS: {n - len(skipped)} of {n} step(s) passed, {len(skipped)} skipped "
                f"({', '.join(skipped)}); a skipped step is not a passed step") + extra
    if code == 5:
        reused = [o.step for o in outcomes if o.status == "REUSED"]
        return (f"PASSED WITH REUSED VERDICTS: {len(reused)} step(s) reused rather than run "
                f"({', '.join(reused)}); REUSED is not PASS")
    return f"PASS: all {n} step(s) passed" + extra


def _typing_line(strict: bool) -> str:
    if strict:
        return "Typing mode: strict (mypy and Pyright in strict mode, the release standard)."
    return ("Typing mode: DEFAULT. mypy and Pyright ran in their default modes, which is weaker than the "
            "release standard (strict). A release run (--no-waivers) requires strict.")


def _release_policy(root: Path, report_json: Path, code: int) -> dict[str, object]:
    """Run the compiled Lean release policy on report.json. RELEASE only if the program prints RELEASE, exits 0
    and computes the same exit code as `_exit_code`; anything else (absent program, crash, timeout, unreadable
    output, disagreement) is REFUSE with the reason."""
    exe = root / POLICY_EXE
    out: dict[str, object] = {"program": str(POLICY_EXE), "decision": "REFUSE"}
    if not exe.is_file():
        out["detail"] = f"{POLICY_EXE} is not built (lake build custodes-policy); no decision, so no release"
        return out
    try:
        r = subprocess.run([str(exe), str(report_json)], capture_output=True, text=True, errors="replace",
                           timeout=POLICY_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        out["detail"] = f"the policy program did not run: {e}"
        return out
    lines = r.stdout.strip().splitlines()
    out["output"] = lines
    if len(lines) != 2 or not lines[0].startswith("CODE ") or r.returncode not in (0, 1):
        out["detail"] = (f"unreadable answer (exit {r.returncode}): "
                         + " | ".join(lines + r.stderr.strip().splitlines()[-2:]))
        return out
    lean_code = lines[0].removeprefix("CODE ")
    if lean_code != str(code):
        out["detail"] = f"the Lean exit code {lean_code} disagrees with the runner's {code}; refused until they agree"
        return out
    if lines[1] == "RELEASE" and r.returncode == 0:
        out["decision"] = "RELEASE"
        out["detail"] = ("all nine gates G0 to G8 and every other step PASS" if code == 0 else
                         "all nine gates G0 to G8 and every other step PASS or REUSED (warm release; REUSED is not "
                         "PASS)")
    elif lines[1].startswith("REFUSE ") and r.returncode == 1:
        _, step, why = (lines[1].split(" ", 2) + ["", ""])[:3]
        out["detail"] = f"step {step} is {why}"
    else:
        out["detail"] = f"inconsistent answer (exit {r.returncode}): {lines[1]}"
    return out


class ReleaseSignerRefused(RunnerError):
    """A release receipt whose signature is not by the release principal (A4): never written, never accepted."""


def _signer_facts(q: stepdecide.Receipt, path: Path, root: Path) -> tuple[stepdecide.Receipt, str]:
    """`q` with the facts about the signer of the release receipt at `path`, and the words for the first that does not
    hold. They are established in the order in which the program asks for them: every line of keys/allowed_signers is in
    the plain form (release_pin.signer_lines) and the file names the release principal exactly once, allowed the receipt namespace; that line's key has the fingerprint pinned outside
    the checkout (release_pin.problem); the signature verifies (custodes.receipt/1); the principal it verifies as is
    the release principal; the key inside the signature is the pinned one (release_pin.signer_key_problem); the
    receipt's own `signer` field names that same principal. After one that does not hold the later ones keep their bad
    defaults, since most cannot be asked without it. The words start with R_RELEASE_SIGNER, or with the named reason of
    release_pin (release_pin.REASONS)."""
    ns = sign.NAMESPACES["receipt"]
    if not sign.enabled(root):
        return q, f"{R_RELEASE_SIGNER}: no {sign.ALLOWED_REL.as_posix()} to verify against"
    q = replace(q, signers_file=True)
    try:
        entries = [e for e in release_pin.signer_lines(root) if e.principal == RELEASE_PRINCIPAL]
    except ValueError as e:
        return q, f"{release_pin.R_SIGNERS}: {e}"
    q = replace(q, plain_lines=True, release_lines=stepdecide.count_word(len(entries)))
    if len(entries) != 1:
        return q, (f"{R_RELEASE_SIGNER}: {sign.ALLOWED_REL.as_posix()} names {RELEASE_PRINCIPAL} on {len(entries)} "
                   "lines; exactly one is required")
    if ns not in entries[0].namespaces:
        return q, f"{R_RELEASE_SIGNER}: {RELEASE_PRINCIPAL} is not allowed the namespace {ns}"
    q = replace(q, namespace=True)
    pin = release_pin.problem(root)
    if pin is not None:
        return q, f"{pin[0]}: {pin[1]}"
    q = replace(q, pin=True)
    v = sign.verify(path, root, "receipt")
    if not v.ok:
        return q, f"{R_RELEASE_SIGNER}: {v.reason}"
    q = replace(q, signature=True)
    if v.principal != RELEASE_PRINCIPAL:
        return q, f"{R_RELEASE_SIGNER}: signed by {v.principal}, not {RELEASE_PRINCIPAL}"
    q = replace(q, principal=True)
    other = release_pin.signer_key_problem(path)
    if other is not None:
        return q, f"{other[0]}: {other[1]}"
    q = replace(q, key_in_signature=True)
    try:
        rec: object = receipt.load(path)
    except (OSError, ValueError) as e:
        return q, f"{R_RELEASE_SIGNER}: receipt unreadable: {e}"
    named = cast("dict[str, object]", rec).get("signer") if isinstance(rec, dict) else None
    if named != v.principal:
        return q, f"{R_RELEASE_SIGNER}: the receipt names signer {named!r}, its signature is by {v.principal}"
    return replace(q, signer_field=True), ""


ACCEPT = "ACCEPT"      # the one answer to `Receipt` that accepts


def release_receipt_problem(path: Path, root: Path, program: stepdecide.Program | None = None) -> str | None:
    """Why the receipt at `path` is not a release receipt signed by the release key, or None if it is. Asked is only
    about the signer (`_signer_facts`): the other facts have their good values here, and accept_receipt asks for them."""
    program = program or stepdecide.Program(stepdecide.own_program())
    q, why = _signer_facts(stepdecide.Receipt(True, report_wanted=False, problems=False, release="true"), path, root)
    said = program.ask([q])[0]
    return None if said == ACCEPT else program.missing or why or f"{R_RELEASE_SIGNER}: {said}"


def accept_receipt(report_dir: Path, root: Path, *, report: bool = True,
                   program: stepdecide.Program | None = None) -> list[str]:
    """Whether the runner accepts the receipt of `report_dir` for the checkout at `root`: every problem of
    receipt.problems, and, for a receipt that says it is a release, what speaks against its signer. Empty: accepted.
    Without a usable program (`program`; None: this installation's or checkout's) nothing is accepted.
    A non-release receipt is checked exactly as before (A4 adds nothing to it). The signed report.json the receipt
    names must be beside it: without the file nobody can compare it, and "accepted" would cover a report that was
    removed. Only a caller that reads the signed receipt alone (.custodiet/receipt.json is kept without its report)
    passes report=False."""
    program = program or stepdecide.Program(stepdecide.own_program())
    rp, jp = report_dir / "receipt.json", report_dir / "report.json"
    q, probs, signer = stepdecide.Receipt(report_wanted=report), list[str](), ""
    if rp.is_file():
        there = jp.is_file()
        probs = receipt.problems(rp, root, report_json=jp if report and there else None)
        q = replace(q, found=True, report_there=there, problems=bool(probs))
        try:
            rec: object = receipt.load(rp)
        except (OSError, ValueError):
            q = replace(q, release="unreadable")
        else:
            says = cast("dict[str, object]", rec).get("release") if isinstance(rec, dict) else None
            q = replace(q, release="not-object" if not isinstance(rec, dict) else
                        "true" if says is True else "false" if says is False else "unsaid")
            if q.release in ("true", "unsaid"):      # a release, or a receipt that does not say
                q, signer = _signer_facts(q, rp, root)
    said = program.ask([q])[0]
    if said == ACCEPT:
        return []
    if program.problem:
        return [f"receipt not accepted: {program.missing}", *probs]
    words = {"no-receipt": f"signature missing: no receipt.json in {report_dir}",
             "no-report": f"report missing: no report.json in {report_dir}, so the receipt's report_sha256 cannot be "
                          "checked",
             "unreadable": "receipt unreadable", "not-object": "the receipt is no JSON object, so it says nothing"}
    out: list[str] = []
    for name in said.removeprefix("REFUSE ").split(","):
        out += probs if name == "problems" else [(signer if name.startswith("release-") else words.get(name)) or name]
    return out


def _write_release_receipt(path: Path, rec: dict[str, object], key: Path, root: Path,
                           program: stepdecide.Program | None = None) -> None:
    """Write and sign a release receipt, then check it as accept_receipt would. A receipt that fails the release
    principal check is deleted with its signature before it is copied to .custodiet/: it is never written."""
    path.write_bytes(canonical(rec).encode())
    sp = sign.sign(path, key, "receipt")
    problem = release_receipt_problem(path, root, program)
    if problem is not None:
        path.unlink(missing_ok=True)
        sp.unlink(missing_ok=True)
        raise ReleaseSignerRefused(problem)
    latest = root / receipt.LATEST_REL
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, latest)
    shutil.copyfile(sp, sign.sig_path(latest))


def _sign_run(ctx: _Ctx, doc: dict[str, object], json_path: Path, outcomes: list[StepOutcome], started: str,
              finished: str, code: int, bottom: str, notes: list[str]) -> tuple[int, str]:
    """Sign report.json and write the signed receipt (custodes.receipt/1). A release run whose tree changed
    while it ran is refused: its verdicts would speak for a tree that no longer exists. Any signing failure
    makes the run fail (exit 1). Returns the (possibly changed) exit code and bottom line. Not in the decision table:
    it can only turn a code into 1, after the verdicts are settled."""
    assert ctx.signing_key is not None
    key = ctx.signing_key

    def rewrite() -> None:
        doc.update(exit_code=code, bottom_line=bottom, notes=notes)
        json_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        end_hash = treehash.tree_hash(ctx.root, ctx.tree_exclude)
        if end_hash != ctx.tree_hash_start:
            notes.append(f"The tree changed while the run was going (tree hash {ctx.tree_hash_start[:12]} at the "
                         f"start, {end_hash[:12]} at the end); the receipt speaks for the end state.")
            if ctx.cfg.release:
                code = 1
                bottom = "RELEASE REFUSED: the tree changed during the run. " + bottom
        notes.append("report.json is signed (report.json.sig, namespace custodes.runreport/1); the run receipt "
                     "is receipt.json (custodes.receipt/1), also kept as .custodiet/receipt.json.")
        rewrite()
        sign.sign(json_path, key, "runreport")
        policy = doc.get("policy")
        kinds = {s.id: s.kind for s in ctx.reg.steps}
        rec = receipt.build(
            root=ctx.root, run_id=ctx.run_id, started=started, finished=finished, release=ctx.cfg.release,
            exit_code=code, tree_hash_start=ctx.tree_hash_start, exclude=ctx.tree_exclude, report_json=json_path,
            steps=[{"step": o.step, "status": o.status, "exit_code": o.exit_code, "kind": kinds.get(o.step, "decide")}
                   for o in outcomes],
            policy=cast("dict[str, object]", policy) if isinstance(policy, dict) else None,
            signer=receipt.principal_of(key, ctx.root), max_heartbeats=_heartbeat_record(ctx.root),
            target=_target_rel(ctx.root, ctx.cfg.target), env=run_env(ctx.root, ctx.cfg))
        if ctx.cfg.release:
            # Phase 0 item 0.5: a release receipt binds the commit, the policy inputs and the built artifacts,
            # which the publish workflow checks (releasegate.py) before anything is uploaded
            rec.update(releasegate.receipt_fields(ctx.root, _target_rel(ctx.root, ctx.cfg.target), ctx.cfg.dists))
            _write_release_receipt(ctx.report_dir / "receipt.json", rec, key, ctx.root, ctx.decider)
        else:
            receipt.write_and_sign(ctx.report_dir / "receipt.json", rec, key, ctx.root)
    except ReleaseSignerRefused as e:
        code = 1
        bottom = f"RELEASE REFUSED: {e}. " + bottom
        notes.append(f"No receipt written: {e}.")
        rewrite()
        sign.sig_path(json_path).unlink(missing_ok=True)   # nothing of a refused release carries a signature
    except (sign.SignError, treehash.TreeHashError, OSError) as e:
        code = 1
        bottom = f"RUN NOT SIGNED: {e}. " + bottom
        notes.append(f"Signing failed: {e}.")
        rewrite()
        sign.sig_path(json_path).unlink(missing_ok=True)   # a signature over superseded bytes must not stay
    return code, bottom


def _forecast_note(root: Path) -> str | None:
    """The reuse forecast (tools/reuse_forecast.py) against this run's starting context: current, or stale with
    the fields that differ. Informational, never a gate; None when there is no forecast."""
    try:
        fc = reuseforecast.load_forecast()
        if fc is None:
            return None
        stale = reuseforecast.stale_fields(fc, reuseforecast.context(root))
    except Exception as e:   # noqa: BLE001  (a forecast never changes a run's result)
        return f"Reuse forecast: not compared ({type(e).__name__}: {e})."
    made = fc.get("made", "?")
    if stale:
        return (f"Reuse forecast of {made}: STALE (context differs: {', '.join(stale)}); the per-step reuse lines "
                "below are this run's actual decisions.")
    return f"Reuse forecast of {made}: current (same commit, tree, binaries, lock and ledger head as this run)."


def _reuse_notes(ctx: _Ctx, outcomes: list[StepOutcome]) -> dict[str, list[str]]:
    """Per step, the reuse decisions its log records (reused, reused by compat, recomputed, with reasons)."""
    out: dict[str, list[str]] = {}
    for o in outcomes:
        p = ctx.report_dir / "logs" / f"{o.step}.log"
        try:
            lines = reuseforecast.reuse_lines(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        if lines:
            out[o.step] = lines
    return out


def _write_reports(ctx: _Ctx, outcomes: list[StepOutcome], started: str) -> RunReport:
    record = frozenset(s.id for s in ctx.reg.steps if s.kind == RECORD)
    code = _exit_code(ctx.decider, outcomes, record)
    bottom = _bottom_line(outcomes, code, record)
    if ctx.decider.problem:
        bottom = f"FAIL: {NO_DECISION}{ctx.decider.missing}. {bottom}"
    ran = {o.step for o in outcomes}
    # the record-only steps a release must have run: all of the registry's (a release selects them all); in any
    # other run, those selected
    record_required = sorted(record if ctx.cfg.release else record & ran)
    waivers = [w for o in outcomes for w in o.waivers]
    gates_tested = any(o.step == G0_STEP for o in outcomes)
    notes: list[str] = []
    if not gates_tested:
        notes.append("G0 was not selected: the gates themselves were not tested in this run, so no gate "
                     "result here is backed by a test of that gate.")
    elif next(o for o in outcomes if o.step == G0_STEP).status != "PASS":
        notes.append("G0 did not pass: no other gate result of this run can be trusted.")
    if ctx.cancel.is_set():
        notes.append("The run was cancelled; steps that did not finish are ERROR or SKIP.")
    if ctx.forecast_note is not None:
        notes.append(ctx.forecast_note)
    reuse = _reuse_notes(ctx, outcomes)
    for o in outcomes:
        for ln in reuse.get(o.step, []):
            notes.append(f"Reuse, {o.step} ({o.elapsed_s:.0f} s): {ln}")
    titles = {s.id: s for s in ctx.reg.steps}
    finished = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    rd = ctx.report_dir
    md_path, json_path = rd / "report.md", rd / "report.json"

    def rel(p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return p.relative_to(rd).as_posix()
        except ValueError:
            return str(p)

    doc: dict[str, object] = {
        "schema": REPORT_SCHEMA, "run_id": ctx.run_id, "started": started, "finished": finished,
        "root": str(ctx.root), "exit_code": code, "bottom_line": bottom,
        # the run mode the release policy reads (Main.lean): cold for --cold or an inherited CUSTODES_COLD=1
        "cold": run_env(ctx.root, ctx.cfg).get(COLD_ENV) == "1",
        "typing_mode": "strict" if ctx.cfg.strict_types else "default", "strict_types": ctx.cfg.strict_types,
        "no_waivers": ctx.cfg.no_waivers, "release": ctx.cfg.release, "gates_tested": gates_tested, "notes": notes, "waivers": waivers,
        "config": {"steps": ctx.cfg.steps, "jobs": ctx.jobs, "timeout_s": ctx.cfg.timeout_s,
                   "target": ctx.cfg.target, "report_dir": str(rd)},
        "record_required": record_required,
        "steps": [{"step": o.step, "title": titles[o.step].title, "group": titles[o.step].group,
                   "kind": titles[o.step].kind, "status": o.status, "elapsed_s": o.elapsed_s, "exit_code": o.exit_code, "summary": o.summary,
                   "toolcert": rel(o.toolcert), "log": f"logs/{o.step}.log", "waivers": o.waivers,
                   "reuse": reuse.get(o.step, [])}
                  for o in outcomes],
    }
    json_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if ctx.cfg.release:
        policy = _release_policy(ctx.root, json_path, code)
        if policy["decision"] != "RELEASE":
            code = 1
            bottom = f"RELEASE REFUSED by the Lean policy: {policy['detail']}. " + bottom
        notes.append(f"Release policy (custodes-policy, compiled from lean/Custodes/Policy/Gate.lean): "
                     f"{policy['decision']}: {policy['detail']}.")
        doc.update(policy=policy, exit_code=code, bottom_line=bottom)
        json_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if ctx.signing_key is not None:
        code, bottom = _sign_run(ctx, doc, json_path, outcomes, started, finished, code, bottom, notes)
    else:
        notes.append(f"Signing is not enabled for this checkout (no {sign.ALLOWED_REL.as_posix()}): "
                     "nothing from this run is signed.")

    _record_timings(outcomes, ctx.cfg.release, ctx.jobs, ctx.run_id)
    try:
        ledger_note = _record_passledger(ctx, outcomes)
    except Exception as e:   # noqa: BLE001  (the pass ledger never changes a run's result)
        ledger_note = f"Pass ledger: not recorded ({type(e).__name__}: {e})."
    if ledger_note is not None:
        notes.append(ledger_note)
    notes += _record_step_reuse(ctx, outcomes)
    try:
        recorded = _capture_incidents(ctx, outcomes) if ctx.cfg.incidents else {}
    except Exception as e:   # noqa: BLE001  (the incident log never changes a run's result)
        recorded = {}
        print(f"incident log: not recorded ({type(e).__name__}: {e})", file=sys.stderr)
    if recorded:
        notes.append(f"Process errors recorded in the incident log ({incidents.SCHEMA}, drafts): "
                     + ", ".join(recorded.values()) + ".")
    if ctx.incident_sync:
        notes.append(ctx.incident_sync)
    if ctx.cfg.incidents:   # never for planted-fault runs (G0): they verify and reopen nothing
        try:
            settled = _settle_incidents(ctx, outcomes, recorded)
        except Exception as e:   # noqa: BLE001
            settled = None
            print(f"incident log: not settled ({type(e).__name__}: {e})", file=sys.stderr)
        if settled:
            notes.append(settled)

    md = ["# custodiet run report", "",
          f"**Bottom line: {bottom}** (exit {code})", ""]
    if waivers:
        md.append(f"**Waivers: {len(waivers)} G8 violation(s) WAIVED, not passed"
                  + (" (and refused: --no-waivers)" if ctx.cfg.no_waivers else "") + ":**")
        md += [f"- WAIVED [{w['step']}] {w['rule']} {w['item']}: reason: {w.get('reason', 'no reason given')}; "
               f"expires {w.get('expires', '?')}" for w in waivers]
    else:
        md.append("Waivers: none.")
    md += ["", _typing_line(ctx.cfg.strict_types), ""]
    md += [f"Note: {n}" for n in notes]
    md.append(f"Note: {RENUMBER_NOTE}")
    md += ["", f"Run {ctx.run_id}, {started} to {finished}, checkout {ctx.root}, jobs {ctx.jobs}.", "",
           "| Step | Group | Status | Time (s) | Exit | Summary |", "| --- | --- | --- | --- | --- | --- |"]
    for o in outcomes:
        summ = o.summary.replace("|", "/").replace("\n", " ")
        shown = f"{o.status} (record-only, not deciding)" if o.step in record else o.status
        md.append(f"| {o.step} | {titles[o.step].group} | {shown} | {o.elapsed_s:.1f} | "
                  f"{'' if o.exit_code is None else o.exit_code} | {summ} |")
    certs = [o for o in outcomes if o.toolcert is not None]
    if certs:
        md += ["", "Tool run certificates (custodes.toolcert/1), each checked by G8:", ""]
        md += [f"- {o.step}: {rel(o.toolcert)}" for o in certs]
    md += ["", "Logs: logs/<step>.log. Machine-readable: report.json (schema custodes.runreport/1).", ""]
    md_path.write_text("\n".join(md), encoding="utf-8")
    ctx.emit({"kind": "done", "text": bottom})
    return RunReport(outcomes=outcomes, exit_code=code, report_md=md_path, report_json=json_path,
                     strict_types=ctx.cfg.strict_types, waivers=waivers)


# ------------------------------------------------------------------------------------------------ CLI

def _print_event(ev: Event) -> None:
    kind = ev.get("kind")
    step = ev.get("step", "")
    if kind == "start":
        print(f"START   {step}: {ev.get('text', '')}", flush=True)
    elif kind == "end":
        print(f"{ev.get('status', ''):7} {step} ({ev.get('elapsed_s', 0.0):.1f} s): {ev.get('text', '')}", flush=True)
    elif kind == "g8":
        print(f"  [{step}] {ev.get('text', '')}", flush=True)
    elif kind == "build":
        print(f"BUILD   {ev.get('text', '')}", flush=True)
    elif kind == "done":
        print(f"\n{ev.get('text', '')}", flush=True)


def _list(reg: Registry, root: Path) -> int:
    status = tool_status(reg, root)
    for s in reg.steps:
        missing = [n for n in s.needs if not status[n].available]
        state = "ready" if not missing else "SKIP: " + "; ".join(
            f"{n}: {status[n].reason} (set up: {status[n].setup})" for n in missing)
        print(f"{s.id:22} {s.group:20} ~{s.est_s:>5} s  {state}")
    total = sum(s.est_s for s in reg.steps)
    print(f"{len(reg.steps)} steps, about {total} s in total if run one at a time")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet run", description="Run the steps of steps.toml and write a "
                                 "report. Exit: 0 all passed, 1 a step failed or a release was refused, 2 setup "
                                 "or config error, 3 passed but something was skipped, 4 passed only with "
                                 "waivers (not a pass), 5 passed with a reused verdict (not a pass).")
    ap.add_argument("--ci", action="store_true", help="non-interactive mode for CI (plain progress lines)")
    ap.add_argument("--config", help="a custodiet.toml with a [run] table (default: the checkout's, if any)")
    ap.add_argument("--steps", help="comma-separated step ids, or `all`")
    ap.add_argument("--jobs", type=int, help=f"steps at once (at most {MAX_JOBS})")
    ap.add_argument("--no-strict", action="store_true", help="type checkers in default mode (weaker)")
    ap.add_argument("--no-waivers", action="store_true", help="a waived G8 violation fails (release runs)")
    ap.add_argument("--release", action="store_true",
                    help="a release run: every gate G0 to G8 must be selected; implies --no-waivers. Warm by "
                         "default: verdicts from verified signed receipts and ledger entries are reused (REUSED)")
    ap.add_argument("--cold", action="store_true",
                    help="with --release only: a cold release (v0.2), CUSTODES_COLD=1, nothing reused; the policy "
                         "refuses any REUSED step")
    ap.add_argument("--fail-fast", action=argparse.BooleanOptionalAction,
                    help="stop at the first failed deciding step and say which (default: on for --release)")
    ap.add_argument("--report-dir", help="where report.md, report.json and the certificates go")
    ap.add_argument("--checklist", help="the METT-TC launch checklist a release run needs (or "
                                        f"${launchcheck.CHECKLIST_ENV})")
    ap.add_argument("--smoke-receipt", help="the receipt of the smoke lane a release run needs, passed on this tree "
                                            f"(or ${smoke.RECEIPT_ENV}; default: .custodiet/smoke-report/{smoke.RECEIPT_NAME})")
    ap.add_argument("--dists", help="a release run: the folder of built wheels and sdist the receipt binds by "
                                    "sha256 (the publish workflow uploads only these files)")
    ap.add_argument("--list", action="store_true", help="list the steps and whether their tools are present")
    ap.add_argument("--root", help="the checkout (default: $CUSTODES_ROOT, else found from here)")
    ap.add_argument("--accept-receipt", metavar="DIR",
                    help="check the receipt of a finished run in DIR as the runner accepts it (a release receipt "
                         "must be signed by the release key); exit 0 accepted, 1 refused")
    a = ap.parse_args(argv)
    try:
        root = find_root(Path(a.root) if a.root else None)
        if a.accept_receipt:
            probs = accept_receipt(Path(a.accept_receipt).resolve(), root)
            print("\n".join(probs) if probs else f"ACCEPTED: {Path(a.accept_receipt) / 'receipt.json'}")
            return 1 if probs else 0
        reg = load_registry(root)
        if a.list:
            return _list(reg, root)
        if a.config:
            cfg = load_config(Path(a.config), reg)
        else:
            default = root / "custodiet.toml"
            has_run = default.is_file() and "run" in _load_toml(default)
            cfg = load_config(default, reg) if has_run else RunConfig()
        if a.steps:
            ids = [x.strip() for x in str(a.steps).split(",") if x.strip()]
            cfg.steps = "all" if ids == ["all"] else ids
        if a.jobs is not None:
            if a.jobs < 1:
                raise ConfigError("--jobs must be at least 1")
            if a.jobs > MAX_JOBS:
                print(f"--jobs {a.jobs} capped at {MAX_JOBS}", file=sys.stderr)
            cfg.jobs = min(int(a.jobs), MAX_JOBS)
        if a.no_strict:
            cfg.strict_types = False
        if a.no_waivers or a.release:
            cfg.no_waivers = True
        if a.release:
            cfg.release = True
        if a.cold:
            cfg.cold = True        # only from the command line: the runner never sets it (v0.2 passes --cold)
        if a.fail_fast is not None:
            cfg.fail_fast = a.fail_fast
        if a.report_dir:
            cfg.report_dir = Path(a.report_dir).resolve()
        if a.checklist:
            cfg.checklist = Path(a.checklist).resolve()
        if a.smoke_receipt:
            cfg.smoke_receipt = Path(a.smoke_receipt).resolve()
        if a.dists:
            cfg.dists = Path(a.dists).resolve()
        rep = run(reg, cfg, root, on_event=_print_event)
    except RunnerError as e:
        held = str(e).startswith(preflight.R_HOLD)   # a disk hold: its HOLD line comes first, unprefixed
        print(str(e) if held else f"custodiet run: {e}", file=sys.stderr)
        if isinstance(e, PreflightRefused):   # a setup error: a process error the preflight caught in seconds
            first = str(e).splitlines()[0] if held else \
                next((x.strip() for x in str(e).splitlines()[1:] if x.strip()), str(e))
            incidents.capture(source="runner preflight", phase="release" if a.release else "gate",
                              what=f"preflight refused the run: {first}"[:600])
        elif isinstance(e, NoDecisions):          # such a failed build was an incident when a step's own build found it
            incidents.capture(source="runner", phase="build", what=str(e)[:600])
        return 2
    for o in rep.outcomes:
        if o.status in ("FAIL", "ERROR") or _process_error(o):
            print(f"\n--- {o.step}: {o.status}, last lines (full log: logs/{o.step}.log)")
            log = rep.report_md.parent / "logs" / f"{o.step}.log"
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:] if log.is_file() else []
            print("\n".join(tail))
    if rep.waivers:
        print(f"\nWAIVED: {len(rep.waivers)} G8 violation(s) waived, not passed (listed at the top of the report)")
    print(f"\nreport: {rep.report_md}\n        {rep.report_json}\nexit {rep.exit_code}")
    return rep.exit_code


if __name__ == "__main__":
    sys.exit(main())
