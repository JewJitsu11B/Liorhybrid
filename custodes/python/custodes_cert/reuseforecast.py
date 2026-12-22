"""Reuse reporting: what a run reused, reused by compat or recomputed, and the forecast's execution context.

Informational only, never a gate (owner, 19 December 2026): a run reuses whatever is justified, recomputes whatever
is necessary, and reports both. Two parts:

  - `reuse_lines(log)`: the reuse decisions a step printed. G3 prints "REUSE G3 units: ..." and "REUSE G3 path B
    modules: ..." (custodes_cert/keycompat.py); the self-test prints its mode line ("mode: full (...)" or
    "mode: sampled (...)"). The runner adds them to every run report, per step, with the step's seconds.
  - `context(root)`: what a forecast (tools/reuse_forecast.py) is bound to: the commit, the checkout's tree hash,
    the environment (sha256 of the interpreter binary, of each Lean binary the checkout's toolchain resolves to,
    of the lock file, and of every locked distribution by installed content), and the ledger head. A run whose
    context differs marks the forecast stale (`stale_fields`); its report then shows only the actual decisions.

Standard library only (plus custodes_cert.treehash and declledger; git, elan)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from . import declledger, treehash

SCHEMA = "custodes.reuse-forecast/1"
LEAN_BINARIES = ("lean", "lake", "leanchecker", "leanexport", "nanoda_bin")
_MODE = re.compile(r"^\s*mode: (full|sampled) \((.*)\)", re.M)
_REUSE = re.compile(r"REUSE (\S+ .*)$", re.M)


def forecast_path() -> Path:
    """$CUSTODES_REUSE_FORECAST, else ~/.cache/custodes/forecast/latest.json (outside every checkout)."""
    env = os.environ.get("CUSTODES_REUSE_FORECAST")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "custodes" / "forecast" / "latest.json"


def reuse_lines(log: str) -> list[str]:
    """The reuse decisions a step's log records, in order."""
    out = [m.group(1).strip() for m in _REUSE.finditer(log)]
    out += [f"self-test mode {m.group(1)}: {m.group(2)}" for m in _MODE.finditer(log)]
    return out


def _sha_file(p: Path) -> str:
    try:
        return declledger.sha256_file(p)
    except OSError as e:
        return f"unreadable ({type(e).__name__})"


def _git(root: Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable ({type(e).__name__})"
    return r.stdout.strip() if r.returncode == 0 else f"unavailable (exit {r.returncode})"


def lean_binaries(project: Path) -> dict[str, str]:
    elan = shutil.which("elan") or str(Path.home() / ".elan" / "bin" / "elan")
    out: dict[str, str] = {}
    for b in LEAN_BINARIES:
        try:
            r = subprocess.run([elan, "which", b], cwd=project if project.is_dir() else None, capture_output=True,
                               text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            out[b] = f"not resolved ({type(e).__name__})"
            continue
        path = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
        out[b] = _sha_file(Path(path)) if path else f"not resolved (exit {r.returncode})"
    return out


def ledger_head(store: Path) -> Mapping[str, object]:
    hp = store / declledger.HEAD
    try:
        h = declledger.parse_head(hp.read_bytes())
    except (OSError, declledger.LedgerError) as e:
        return {"head": f"unavailable ({type(e).__name__})"}
    return {"counter": h.counter, "count": h.count, "head_id": h.head_id()}


def context(root: Path, packages: Mapping[str, str] | None = None, store: Path | None = None) -> dict[str, object]:
    """The execution context a forecast is bound to (see the module docstring). `packages`: the locked
    distributions by content (tools/selftest_sample.package_contents); None leaves that field out (the runner's
    staleness check compares the fields both sides have; the lock file's hash is always there)."""
    try:
        tree = treehash.tree_hash(root, ())
    except treehash.TreeHashError as e:
        tree = f"unavailable ({e})"
    st = store if store is not None else declledger.store_dir(root)
    ctx: dict[str, object] = {
        "commit": _git(root, "rev-parse", "HEAD"),
        "tree": tree,
        "interpreter": {"path": sys.executable, "sha256": _sha_file(Path(sys.executable).resolve()),
                        "version": sys.version},
        "lean_binaries": lean_binaries(root / "lean"),
        "lock": _sha_file(root / "tools" / "requirements-lock.txt"),
        "ledger": dict(ledger_head(st)),
    }
    if packages is not None:
        ctx["packages"] = hashlib.sha256(json.dumps(dict(sorted(packages.items()))).encode()).hexdigest()
    return ctx


def stale_fields(forecast: Mapping[str, object], now: Mapping[str, object]) -> list[str]:
    """The context fields that differ between a forecast and now (empty: the forecast is current)."""
    then = cast(Mapping[str, object], forecast.get("context") or {})
    both = (set(then) & set(now)) | {"commit", "tree", "ledger"}
    return sorted(k for k in both if k != "interpreter" and then.get(k) != now.get(k)) + (
        ["interpreter"] if cast(Mapping[str, object], then.get("interpreter") or {}).get("sha256")
        != cast(Mapping[str, object], now.get("interpreter") or {}).get("sha256") else [])


def load_forecast(p: Path | None = None) -> dict[str, object] | None:
    p = p or forecast_path()
    try:
        d: object = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, object], d) if isinstance(d, dict) and cast(dict[str, object], d).get(
        "schema") == SCHEMA else None
