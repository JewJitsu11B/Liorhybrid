"""A custodiet workspace: run custodiet from a pip install, without a clone (v0.1.8.2 item 3).

    custodiet workspace init [DIR] [--force]    # DIR defaults to the current folder
    python -m custodes_cert.workspace check --layer validate|recheck|kernel [--root DIR]
    python -m custodes_cert.workspace exe       # the custodiet command this package runs (a [tool] probe)

`init` writes, from the package data in custodes_cert/data/workspace/:

    custodiet.toml   [workspace] (what makes the folder a workspace) and [run] (what `custodiet run` runs)
    steps.toml       the workspace's step registry: the checks a pip install can run, and two Lean steps
    targets/         the certificates to check; two examples to start with (det.json, a determinant, and
                     unitary.json, a unitary matrix, the one spec the Rust re-check covers so far)

`custodiet run`, `custodiet gui` and `custodiet run --list` find a workspace as they find a checkout (runner.find_root).
The Lean steps (`kernel`, `selftest_kernel`) need the Lean that `custodiet setup lean` installs; until then they
are SKIP with that setup line, and SKIP is never PASS (exit 3, "passed with skips").

Two rules keep a workspace from reporting a Lean result without Lean (runner.load_registry enforces them):
a step that is a Lean step (one of LEAN_STEPS, or a command that names the kernel) must list `lean` in its needs
(R_LEAN_UNDECLARED), and [tool.lean] must keep the shipped probe (R_LEAN_PROBE), so `lean` is available only
when `custodiet setup lean` finished. The kernel layer of `check` also refuses to run without that Lean.

Standard library only, Python 3.10 syntax (the runner itself reads TOML, so `custodiet run` needs 3.11 or newer);
it never imports tkinter."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from . import leansetup, schema

DATA = Path(__file__).resolve().parent / "data" / "workspace"
# the examples init copies into targets/, from the self-test's known-correct certificates: a determinant (Q.det) and
# a unitary matrix (QI.unitary, the spec the Rust re-check covers)
EXAMPLES = tuple(Path(__file__).resolve().parent / "selftest_certs" / n for n in ("det.json", "unitary.json"))
NO_RECHECK = "no independent re-check covers"   # api.recheck's message for a spec no re-check covers: no verdict
SCHEMA = "custodes.workspace/1"
CONFIG = "custodiet.toml"
REGISTRY = "steps.toml"
TARGETS = "targets"
# The shipped Lean steps: a workspace step with one of these ids, or with a command naming the kernel, is a Lean step.
LEAN_STEPS = ("kernel", "selftest_kernel")
KERNEL_WORDS = ("--kernel", "kernel", "lake", "lean", "leanchecker")
LEAN_PROBE = ["{python}", "-m", "custodes_cert.leansetup", "status"]
R_LEAN_UNDECLARED = "Lean step does not need lean"
R_LEAN_PROBE = "workspace lean probe replaced"
LAYERS = ("validate", "recheck", "kernel")


def is_workspace(d: Path) -> bool:
    """`d` holds a custodiet.toml with a [workspace] table of this schema (read as text: no TOML parser on 3.10)."""
    try:
        text = (d / CONFIG).read_text(encoding="utf-8")
    except OSError:
        return False
    lines = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    return "[workspace]" in lines and f'schema = "{SCHEMA}"' in lines


def is_lean_step(step_id: str, command: Sequence[str]) -> bool:
    return step_id in LEAN_STEPS or any(a in KERNEL_WORDS for a in command)


def registry_problems(steps: Sequence[tuple[str, Sequence[str], Sequence[str]]],
                      lean_probe: Sequence[str] | None) -> list[str]:
    """The workspace rules over (id, command, needs) of each step and the [tool.lean] version_cmd (None: absent)."""
    out: list[str] = []
    for sid, command, needs in steps:
        if is_lean_step(sid, command) and "lean" not in needs:
            out.append(f"{R_LEAN_UNDECLARED}: workspace step {sid!r} runs the Lean kernel but its needs "
                       f"{list(needs)} lack lean, so it would run (and could report PASS) without Lean")
    if lean_probe is not None and list(lean_probe) != LEAN_PROBE:
        out.append(f"{R_LEAN_PROBE}: [tool.lean] version_cmd is {list(lean_probe)}, not the shipped {LEAN_PROBE}; "
                   "only that probe says whether `custodiet setup lean` finished")
    return out


# ------------------------------------------------------------------------------------------------- init

def init(target: Path, force: bool = False) -> list[Path]:
    """Write the workspace files into `target`; the files written. Refuses to overwrite unless `force`."""
    plan: list[tuple[Path, Path]] = [(DATA / CONFIG, target / CONFIG), (DATA / REGISTRY, target / REGISTRY),
                                     *((e, target / TARGETS / e.name) for e in EXAMPLES)]
    clash = [d for _, d in plan if d.exists()]
    if clash and not force:
        raise FileExistsError("would overwrite " + ", ".join(str(c) for c in clash) + " (pass --force to replace)")
    for src, dst in plan:
        if not src.is_file():
            raise FileNotFoundError(f"package data {src} is missing: the install is incomplete")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    return [d for _, d in plan]


# ------------------------------------------------------------------------------------------------ check

def custodiet_exe() -> str | None:
    """The custodiet command: $CUSTODIET_EXE, next to this Python (a venv's bin/ or Scripts/), else on PATH."""
    env = os.environ.get("CUSTODIET_EXE")
    if env and Path(env).is_file():
        return env
    here = Path(sys.executable).parent
    for n in ("custodiet", "custodiet.exe"):
        if (here / n).is_file():
            return str(here / n)
    return shutil.which("custodiet")


def certificates(root: Path) -> list[Path]:
    return sorted(p for p in (root / TARGETS).rglob("*.json") if p.is_file()) if (root / TARGETS).is_dir() else []


def _kernel_one(path: Path, kroot: Path) -> tuple[str, str]:
    """(ACCEPT | REJECT | ERROR, why) from the kernel runner over the kernel root that `setup lean` made. What the runner
    could not store is passed on (ruling R040)."""
    from . import certstore
    env = leansetup.lean_env(dict(os.environ, CUSTODES_ROOT=str(kroot)), kroot)
    try:
        r = subprocess.run([sys.executable, "-m", "custodes_cert.run", str(path)], capture_output=True, text=True,
                           timeout=3600, env=env, cwd=kroot, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "ERROR", str(e)
    for line in r.stderr.splitlines():
        if certstore.NOT_STORED in line:
            print(line, file=sys.stderr)
    try:
        j: object = json.loads(r.stdout)
    except ValueError:
        return "ERROR", (r.stdout + r.stderr)[-300:]
    if not isinstance(j, dict):
        return "ERROR", "the kernel runner printed no JSON object"
    d = cast("dict[str, object]", j)
    return str(d.get("verdict", "ERROR")), str(d.get("reason") or d.get("result") or "")


def check(root: Path, layer: str) -> int:
    """Every certificate under targets/ through one layer. Exit 0 no refusal and at least one PASS, 1 one was
    refused, 2 an error, nothing to check, or no certificate got a verdict (never PASS on nothing). The re-check
    layer covers every certificate kind through the `custodiet` program of this version. A certificate that the
    program does not decide (for example because it is missing or older) and that no re-check script covers is
    NO VERDICT, listed, neither passed nor failed."""
    from . import api
    exe = custodiet_exe()
    if exe and not os.environ.get("CUSTODIET_EXE"):
        os.environ["CUSTODIET_EXE"] = exe   # api.recheck's Rust re-check: the command installed with this package
    certs = certificates(root)
    if not certs:
        print(f"ERROR: no certificates (*.json) under {root / TARGETS}; nothing was checked")
        return 2
    kroot = leansetup.kernel_root()
    if layer == "kernel":
        ok, why = leansetup.status()
        if not ok:
            print(f"ERROR: the kernel layer needs Lean: {why}")
            return 2
    passed = failed = errors = none = 0
    for p in certs:
        try:
            cert: object = schema.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"FAIL {p.relative_to(root)}: not JSON: {e}")
            failed += 1
            continue
        if layer == "validate":
            resp = api.validate(cert)
            v, why = str(resp["verdict"]), "; ".join(str(e) for e in resp["errors"])
        elif layer == "recheck":
            resp = api.recheck(cert)
            v, why = str(resp["verdict"]), "; ".join(str(e.get("message", e)) for e in resp["errors"])
        else:
            v, why = _kernel_one(p, kroot)
        rel = p.relative_to(root).as_posix()
        if layer == "recheck" and v not in ("PASS", "REJECT", "FAIL") and NO_RECHECK in why:
            none += 1
            print(f"NO VERDICT {rel}: {why[:300]}")
        elif v in ("PASS", "ACCEPT"):
            passed += 1
            print(f"PASS {rel}")
        elif v in ("REJECT", "FAIL"):
            failed += 1
            print(f"FAIL {rel}: {why[:300]}")
        else:
            errors += 1
            print(f"ERROR {rel}: {v} {why[:300]}")
    print(f"{layer}: PASS={passed} FAIL={failed} ERROR={errors} NO_VERDICT={none}")
    if failed:
        return 1
    if errors or passed == 0:
        if not errors:
            print(f"ERROR: no certificate under {root / TARGETS} got a {layer} verdict; nothing passed")
        return 2
    return 0


# ------------------------------------------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet workspace", description="A workspace for a pip install: the "
                                 "steps that need no clone, and the Lean steps once `custodiet setup lean` ran.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="write custodiet.toml, steps.toml and targets/ into DIR")
    i.add_argument("dir", nargs="?", default=".", help="the workspace folder (default: the current folder)")
    i.add_argument("--force", action="store_true", help="replace existing workspace files")
    c = sub.add_parser("check", help="every certificate under targets/ through one layer")
    c.add_argument("--layer", choices=LAYERS, required=True)
    c.add_argument("--root", default=".", help="the workspace (default: the current folder)")
    sub.add_parser("exe", help="print the custodiet command this package runs; exit 1 if there is none")
    a = ap.parse_args(argv)
    if a.cmd == "init":
        target = Path(a.dir).resolve()
        try:
            written = init(target, a.force)
        except (FileExistsError, FileNotFoundError, OSError) as e:
            print(f"custodiet workspace init: {e}", file=sys.stderr)
            return 2
        for w in written:
            print(f"wrote {w}")
        print(f"\nworkspace ready in {target}. Next:\n  cd {target}\n  custodiet run --ci          "
              "# the Lean steps are SKIP until Lean is set up (exit 3)\n  custodiet setup lean        "
              "# online once: elan, the pinned Lean, the Mathlib cache, the Custodes library")
        return 0
    if a.cmd == "exe":
        exe = custodiet_exe()
        print(exe or "no custodiet command found next to this Python or on PATH")
        return 0 if exe else 1
    root = Path(a.root).resolve()
    return check(root, a.layer)


if __name__ == "__main__":
    sys.exit(main())
