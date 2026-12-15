"""Which Python is this, and should it be 3.14t?

The `custodiet` command and `custodes_cert` run on any Python >= 3.10. Multithreading is worth having
anyway: exact arithmetic on large certificates is CPU-bound, and only the free-threaded build (no GIL) runs
Python threads on several cores at once. 3.14t is the version to use:
  - standard builds (3.10 to 3.14): everything works, one core at a time for Python code;
  - 3.13t: python-flint 0.9.0 and sympy work multithreaded, but the pinned numpy 2.5.3, scipy 1.18.1 and
    hypothesis 6.173.2 publish no 3.13t wheels, so the full checks cannot be installed there;
  - 3.14t: every pin installs, and the GIL stays off.

This module reports which case applies and offers to set up a 3.14t environment next to the current one:

    custodiet pyenv                 # report, and ask if an upgrade would help
    custodiet pyenv --yes           # set up the 3.14t environment without asking
    python -m custodes_cert.pyenv   # the same, without the Rust launcher

`custodiet selftest` runs the same check first. Nothing is ever changed without a yes (or --yes); with no
interactive terminal it only prints advice.
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import TypedDict

WANT = (3, 14)


def free_threaded_build() -> bool:
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def gil_enabled() -> bool:
    f = getattr(sys, "_is_gil_enabled", None)   # 3.13+ only; getattr gives Any
    if f is None:
        return True
    on: bool = f()
    return on


def has_flint() -> bool:
    try:
        importlib.import_module("flint")   # imported for the check only, not used here
        return True
    except ImportError:
        return False


class Status(TypedDict):
    version: str
    free_threaded: bool
    gil_enabled_now: bool
    flint: bool
    executable: str
    verdict: str
    advice: str


def status() -> Status:
    ft = free_threaded_build()
    v = sys.version_info[:2]
    flint = has_flint()
    if not ft:
        verdict, advice = "recommend", (
            "everything works, but Python code runs on one core at a time. Python 3.14t "
            "(free-threaded) runs exact arithmetic on several cores and is recommended.")
    elif v >= WANT:
        if gil_enabled():
            verdict, advice = "warn", (
                "Python 3.14t, but the GIL has been switched back on by an extension module that is not "
                "free-threading safe; check `pip list` against the pinned versions.")
        else:
            verdict, advice = "ok", "GIL off: multithreaded exact arithmetic works."
    else:
        verdict, advice = "upgrade", (
            "custodiet and python-flint work here with the GIL " + ("ON" if gil_enabled() else "off")
            + ", but the pinned numpy 2.5.3, scipy 1.18.1 and hypothesis 6.173.2 publish no 3.13t wheels, "
            "so the full checks need 3.14t. Upgrading to 3.14t is recommended.")
    return {"version": platform.python_version(), "free_threaded": ft, "gil_enabled_now": gil_enabled(),
            "flint": flint, "executable": sys.executable, "verdict": verdict, "advice": advice}


def find_314t() -> list[str] | None:
    """A command that runs a free-threaded 3.14, or None."""
    cands = [["python3.14t"], ["python3.14-nogil"]]
    if os.name == "nt":
        cands = [["py", "-3.14t"], ["python3.14t.exe"]] + cands
    for c in cands:
        if shutil.which(c[0]) is None:
            continue
        try:
            r = subprocess.run(c + ["-c", "import sys,sysconfig;print(sys.version_info[:2]==(3,14) and "
                                          "bool(sysconfig.get_config_var('Py_GIL_DISABLED')))"],
                               capture_output=True, text=True, timeout=60)
        except OSError:
            continue
        if r.returncode == 0 and r.stdout.strip() == "True":
            return c
    return None


HOW_TO_GET_314T = {
    "Linux": "Ubuntu/Debian: sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt-get install python3.14-nogil",
    "Windows": "Python install manager: `py install 3.14t`, or the python.org 3.14 installer with "
               "'Download free-threaded binaries' ticked",
    "Darwin": "the python.org 3.14 installer with 'Free-threaded Python' selected, or `brew install python-freethreading`",
}


def install_spec() -> str:
    """What to install into the new environment: the same version of this package, with [fast]."""
    if os.environ.get("CUSTODIET_INSTALL_SPEC"):
        return os.environ["CUSTODIET_INSTALL_SPEC"]
    try:
        from importlib.metadata import version
        return f"custodiet-scientiam[fast]=={version('custodiet-scientiam')}"
    except Exception:
        return "custodiet-scientiam[fast]"


def upgrade(venv: Path) -> int:
    py = find_314t()
    if not py:
        print("No free-threaded Python 3.14 (python3.14t) found. Install it first:")
        print("  " + HOW_TO_GET_314T.get(platform.system(), HOW_TO_GET_314T["Linux"]))
        print("then run `custodiet pyenv --yes` again.")
        return 2
    if venv.exists():
        print(f"{venv} already exists; refusing to overwrite it. Choose another place with --venv.")
        return 2
    print(f"Creating {venv} with {' '.join(py)} ...")
    if subprocess.run(py + ["-m", "venv", str(venv)]).returncode:
        return 2
    vpy = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    spec = install_spec()
    print(f"Installing {spec} ...")
    if subprocess.run([str(vpy), "-m", "pip", "install", "-q", spec]).returncode:
        print(f"pip install failed; {venv} is left in place for inspection.")
        return 2
    chk = subprocess.run([str(vpy), "-c", "import sys,flint;print(sys.version.split()[0], 'GIL', 'on' if sys._is_gil_enabled() else 'off')"],
                         capture_output=True, text=True)
    print("New environment:", chk.stdout.strip() or chk.stderr.strip())
    act = (f"{venv}\\Scripts\\Activate.ps1" if os.name == "nt" else f"source {venv}/bin/activate")
    print(f"Done. Use it with:  {act}")
    print("Your current environment was not changed.")
    return 0


def check(interactive: bool | None = None, assume_yes: bool = False, venv: Path | None = None,
          quiet_if_ok: bool = False) -> int:
    """Print the status; for 3.13t, offer the upgrade. Returns 0 unless an upgrade was attempted and failed."""
    s = status()
    if not (quiet_if_ok and s["verdict"] == "ok"):
        print(f"Python {s['version']} ({'free-threaded' if s['free_threaded'] else 'standard build'}): {s['advice']}")
    if s["verdict"] not in ("upgrade", "recommend") and not assume_yes:
        return 0
    venv = venv or Path.home() / ".venvs" / "custodiet-314t"
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if not assume_yes:
        if not interactive:
            print(f"To set up 3.14t: `custodiet pyenv --yes` (creates {venv}).")
            return 0
        try:
            ans = input(f"Set up a Python 3.14t environment at {venv} now? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            print("Keeping the current Python.")
            return 0
    return upgrade(venv)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="custodiet pyenv", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--yes", action="store_true", help="set up the 3.14t environment without asking")
    ap.add_argument("--venv", type=Path, help="where to create it (default ~/.venvs/custodiet-314t)")
    a = ap.parse_args(argv)
    return check(assume_yes=a.yes, venv=a.venv)


if __name__ == "__main__":
    sys.exit(main())
