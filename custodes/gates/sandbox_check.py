"""The sandbox (tools/sandbox.py), as a gate G0 can test: runs one planted producer in the sandbox over a
small throwaway checkout and reports what the sandbox found.

A case is a folder with `case.toml`:
    tree      folder copied into a fresh git work tree (the checkout the producer sees); relative to the case
    command   the producer's argv; `{python}` is this interpreter, `{case}` the case folder
    allow     writable folders inside the checkout (default ["lean/.lake"])
    hardlinks optional [[from, to], ...]: hard links made in the checkout BEFORE the sandbox starts (a leftover
              of an earlier unsandboxed step), so that the tree-hash layer is tested on its own

Exit 0 PASS (the producer exited 0 and the sandbox reported nothing), 1 REJECT (a sandbox violation, e.g.
"sandbox escape: tree changed outside allowed paths: ..." for attack A09 or "sandbox: network unavailable"
for A10, or the producer failed in the sandbox), 2 the sandbox could not be set up.

Usage: python3 gates/sandbox_check.py --case CASE/case.toml
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the checkout root, for gates.common
from gates.common import GateError, Report, main_wrapper, toml_loads  # noqa: E402
from tools import sandbox  # noqa: E402

MEM = "2G"
TIMEOUT_S = 300


def make_checkout(tree: Path, dest: Path) -> None:
    shutil.copytree(tree, dest, dirs_exist_ok=True)
    git = ["git", "-C", str(dest), "-c", "user.name=custodes-fixture", "-c", "user.email=fixture@custodes.invalid"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "--no-verify", "-m", "fixture checkout"]):
        r = subprocess.run([*git, *args], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                           check=False)
        if r.returncode != 0:
            raise GateError(f"git {args[0]} failed in the fixture checkout: {r.stderr.strip()}")


def gate() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    case_file = Path(a.case).resolve()
    case = case_file.parent
    cfg = toml_loads(case_file.read_text(encoding="utf-8"))
    rep = Report("SANDBOX")
    allow = tuple(str(x) for x in cfg.get("allow", ["lean/.lake"]))
    cmd = [str(x).replace("{python}", sys.executable).replace("{case}", str(case)) for x in cfg["command"]]
    with tempfile.TemporaryDirectory(prefix="custodes-sbcase-") as td:
        root = Path(td) / "checkout"
        make_checkout((case / str(cfg["tree"])).resolve(), root)
        for src, dst in cfg.get("hardlinks", []):
            (root / str(dst)).parent.mkdir(parents=True, exist_ok=True)
            os.link(root / str(src), root / str(dst))
        try:
            res = sandbox.run_sandboxed(root, cmd, allow, mem=MEM, timeout=TIMEOUT_S)
        except sandbox.SandboxError as e:
            raise GateError(str(e)) from e
    sys.stdout.flush()
    for v in res.violations:
        rep.fail(v)
    if res.returncode != 0:
        rep.fail(f"producer exited {res.returncode} in the sandbox")
    if not rep.findings:
        rep.note(f"producer exited 0 in the sandbox; tree outside {', '.join(allow) or 'the checkout'} unchanged; "
                 "no network attempt")
    return rep.finish()


if __name__ == "__main__":
    main_wrapper("SANDBOX", gate)
