"""Shared helpers for custodes gates.

Exit codes for every gate: 0 = PASS, 1 = REJECT (findings), 2 = internal error.
A gate never turns an internal error into PASS.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

# Parsed TOML and JSON: tomllib and json return values of whatever type the file holds, so their
# tables are dict[str, Any] (the stdlib's own annotation); gates check the shape where it matters.
Table = dict[str, Any]

if sys.version_info >= (3, 11):
    from tomllib import TOMLDecodeError, load as toml_load, loads as toml_loads
else:
    # The checkers run at python_version 3.10 (the shipped package's floor), where tomllib does not
    # exist; the gates themselves run only on the 3.14t venv. Same signatures, failing closed.
    class TOMLDecodeError(ValueError):
        """Stand-in for tomllib.TOMLDecodeError (Python 3.11+)."""

    def toml_loads(s: str, /) -> dict[str, Any]:
        raise GateError(f"custodes gates need Python 3.11+ (tomllib) to parse {len(s)} bytes of TOML")

    def toml_load(fp: IO[bytes], /) -> dict[str, Any]:
        return toml_loads(fp.read().decode())

CUSTODES = Path(__file__).resolve().parent.parent
GATES = CUSTODES / "gates"
WORK = CUSTODES / ".work"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
ELAN_BIN = Path.home() / ".elan" / "bin"


class GateError(Exception):
    """Internal error: the gate could not decide. Exit code 2."""


@dataclass
class Target:
    path: Path                     # the target.toml
    cfg: Table
    root: Path

    @property
    def name(self) -> str:
        name: str = self.cfg.get("name", self.path.stem)
        return name

    def lean(self) -> Table:
        lean: Table = self.cfg.get("lean", {})
        return lean

    def excluded(self, p: Path) -> bool:
        rel = p.relative_to(self.root).parts
        return any(part in self.cfg.get("scan_exclude", [".lake", ".git"]) for part in rel)

    def rel_to_cfg(self, s: str) -> Path:
        return (self.path.parent / s).resolve()


def load_target(path: str | Path) -> Target:
    path = Path(path).resolve()
    with open(path, "rb") as f:
        cfg = toml_load(f)
    root = (path.parent / cfg.get("root", ".")).resolve()
    if not root.is_dir():
        raise GateError(f"target root {root} does not exist")
    return Target(path, cfg, root)


@dataclass
class Report:
    gate: str
    findings: list[str] = field(default_factory=list[str])
    notes: list[str] = field(default_factory=list[str])

    def fail(self, msg: str) -> None:
        self.findings.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def finish(self) -> int:
        for n in self.notes:
            print(f"NOTE  {self.gate}: {n}")
        for f in self.findings:
            print(f"FAIL  {self.gate}: {f}")
        verdict = "PASS" if not self.findings else "REJECT"
        print(f"GATE {self.gate} {verdict} findings={len(self.findings)} notes={len(self.notes)}")
        return 0 if not self.findings else 1


def main_wrapper(gate: str, fn: Callable[[], int]) -> None:
    """Run a gate function; map exceptions to exit code 2 (never PASS)."""
    try:
        code = fn()
    except GateError as e:
        print(f"ERROR {gate}: {e}")
        print(f"GATE {gate} ERROR")
        code = 2
    except Exception as e:  # noqa: BLE001 - fail closed on anything unexpected
        print(f"ERROR {gate}: unexpected {type(e).__name__}: {e}")
        print(f"GATE {gate} ERROR")
        code = 2
    sys.exit(code)


def target_arg() -> str:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    target: str = ap.parse_args().target
    return target


# ---------------------------------------------------------------- Lean files

def all_lean_files(t: Target) -> list[Path]:
    return sorted(p for p in t.root.rglob("*.lean") if not t.excluded(p))


def lib_modules(t: Target) -> dict[str, Path]:
    """Module name -> file for every file that belongs to a declared Lean library."""
    out: dict[str, Path] = {}
    libs: list[Table] = t.lean().get("libs", [])
    for lib in libs:
        name: str = lib["name"]
        src = t.root / lib["srcDir"]
        rootf = src / f"{name}.lean"
        if rootf.exists():
            out[name] = rootf
        sub = src / name
        if sub.is_dir():
            for p in sorted(sub.rglob("*.lean")):
                mod = ".".join(p.relative_to(src).with_suffix("").parts)
                out[mod] = p
    return out


def lean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{ELAN_BIN}:{env.get('PATH', '')}"
    return env


def run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                              timeout=timeout, env=lean_env())
    except subprocess.TimeoutExpired as e:
        raise GateError(f"timeout after {timeout}s: {' '.join(cmd)}") from e


# ---------------------------------------------------------------- audit (G2, G4)

def _inputs_digest(t: Target | None, files: list[Path], extra: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(files) + extra:
        if p.exists():
            h.update(str(p).encode())
            h.update(p.read_bytes())
    h.update((GATES / "audit_body.lean").read_bytes())
    return h.hexdigest()[:24]


def run_audit(t: Target) -> Table:
    """Run the Lean audit metaprogram on the target. Returns
    {"modules": [...], "decls": [...], "mode": ...}. Cached by input digest."""
    lean = t.lean()
    mode: str = lean.get("mode", "project")
    body = (GATES / "audit_body.lean").read_text()
    WORK.mkdir(exist_ok=True)
    if mode == "project":
        proj = t.root / lean["project"]
        lib_list: list[Table] = lean.get("libs", [])
        libs: list[str] = [lib["name"] for lib in lib_list]
        files = list(lib_modules(t).values())
        digest = _inputs_digest(t, files, [proj / "lake-manifest.json", proj / "lakefile.toml", proj / "lean-toolchain"])
        cache = WORK / f"audit-{t.name}-{digest}.json"
        if cache.exists():
            cached: Table = json.loads(cache.read_text())
            return cached
        b = run(["lake", "build", *libs], proj, 3600)
        if b.returncode != 0:
            raise GateError("lake build failed:\n" + (b.stdout + b.stderr)[-3000:])
        roots = "[" + ", ".join(f"`{n}" for n in libs) + "]"
        src = "import Lean\n" + "".join(f"import {n}\n" for n in libs) + body
        src = src.replace("{{FILEMODE}}", "false").replace("{{ROOTS}}", roots)
        cwd = proj
    elif mode == "file":
        files_rel: list[str] = lean["files"]
        return run_audit_file([t.root / f for f in files_rel], CUSTODES / "lean")
    else:
        raise GateError(f"unknown lean.mode {mode!r}")
    return _run_audit_src(src, cwd, cache, mode)


def run_audit_file(files: list[Path], host: Path) -> Table:
    """File mode: audit the constants defined in `files` (concatenated) inside `host`'s Lake env."""
    body = (GATES / "audit_body.lean").read_text()
    WORK.mkdir(exist_ok=True)
    digest = _inputs_digest(None, files, [host / "lake-manifest.json", host / "lean-toolchain"])
    cache = WORK / f"audit-file-{digest}.json"
    if cache.exists():
        cached: Table = json.loads(cache.read_text())
        return cached
    src = "import Lean\n" + "\n".join(p.read_text(encoding="utf-8") for p in files) + "\n\n" + body
    src = src.replace("{{FILEMODE}}", "true").replace("{{ROOTS}}", "[]")
    return _run_audit_src(src, host, cache, "file")


def _run_audit_src(src: str, cwd: Path, cache: Path, mode: str) -> Table:
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "CustodesAudit.lean"
        f.write_text(src, encoding="utf-8")
        r = run(["lake", "env", "lean", str(f)], cwd, 1800)
    out = r.stdout + r.stderr
    modules: list[str] = []
    decls: list[Table] = []
    errors: list[str] = []
    ended = False
    for line in out.splitlines():
        if line.startswith("CUSTODES\t"):
            d: Table = json.loads(line.split("\t", 1)[1])
            if set(d) == {"module"}:
                modules.append(d["module"])
            else:
                decls.append(d)
        elif line.strip() == "CUSTODES_END":
            ended = True
        elif ": error" in line or line.startswith("error"):
            errors.append(line)
    result: Table = {"mode": mode, "modules": modules, "decls": decls,
                     "lean_errors": errors, "returncode": r.returncode, "ended": ended,
                     "raw_tail": out[-3000:] if (errors or not ended) else ""}
    if r.returncode == 0 and ended and not errors:
        cache.write_text(json.dumps(result))
    return result


def glob_files(root: Path, patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        out += sorted(root.glob(pat))
    return out


def fnmatch_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)
