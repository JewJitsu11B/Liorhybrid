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
from typing import IO, Any, cast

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


HAS_NO = ("lean_files", "declarations", "papers", "tags")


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

    def refuse_empty(self, rep: Report, what: str, count: int, why: str) -> None:
        """A gate that found nothing to check has checked nothing: a finding, unless the target says that it has none
        (`has_no = ["lean_files", "declarations", "papers", "tags"]`, any of them). A target that says so and has some is
        refused as well, since the statement would hide the day they are lost."""
        none: object = self.cfg.get("has_no", [])
        if not isinstance(none, list) or not all(x in HAS_NO for x in cast(list[object], none)):
            raise GateError(f"has_no must be a list of {', '.join(HAS_NO)}, got {none!r}")
        if count == 0 and what not in none:
            rep.fail(f"{why} (a target that has none says so: has_no = [\"{what}\"])")
        elif count and what in none:
            rep.fail(f"has_no names {what}: the target declares that it has none, and there are {count}")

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
    reused: list[str] = field(default_factory=list[str])   # units whose verdict came from a reuse receipt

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
        if self.reused and not self.findings:
            # exit 0, but the runner, run_gates and the self-test read this line: REUSED is not PASS (A27)
            print(f"REUSED {self.gate}: {len(self.reused)} unit(s) from signed reuse receipts, not run: "
                  f"{', '.join(self.reused[:8])}")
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

# The audit result is reused only through a signed audit receipt (v0.1.8 step 4, speed item 6; attacks A28,
# A29). The key is a full sha256 over (name, sha256) of every input that can change the audit: the audited
# sources, the project's Lake files, every dependency .olean, the Lean binary that runs, audit_body.lean and
# this file. Receipts live outside the checkout (AUDIT_STORE) and are signed by the battery key in namespace
# custodes.receipt/1; a receipt whose signature does not verify is an error, never a silent cache miss. Without
# signing (no keys/allowed_signers) nothing is reused: every audit runs cold. CUSTODES_COLD=1 (a cold release,
# G0) also runs cold: it reads no receipt, but stores the one it computed. CUSTODES_RECEIPT_WRITE=0 (G0) stores none.
AUDIT_STORE = Path(os.environ.get("CUSTODES_RECEIPT_STORE", str(Path.home() / ".cache" / "custodes" / "receipts")))
AUDIT_SCHEMA = "custodes.audit/1"


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lean_binary(cwd: Path) -> Path | None:
    r = subprocess.run(["elan", "which", "lean"], cwd=cwd, capture_output=True, text=True, env=lean_env(),
                       timeout=60)
    out = r.stdout.strip()
    return Path(out) if r.returncode == 0 and out else None


def audit_inputs(files: list[Path], extra: list[Path], proj: Path) -> list[list[str]]:
    """[[name, sha256], ...] of every input of one audit, sorted; absent files count as "absent"."""
    out: dict[str, str] = {}
    for p in files + extra:
        out[f"src:{p.resolve()}"] = _sha_file(p) if p.is_file() else "absent"
    pkgs = proj / ".lake" / "packages"
    if pkgs.is_dir():
        for o in sorted(pkgs.rglob("*.olean")):
            out[f"olean:{o.relative_to(pkgs).as_posix()}"] = _sha_file(o)
    lean = _lean_binary(proj)
    out["bin:lean"] = _sha_file(lean) if lean is not None and lean.is_file() else "absent"
    out["gate:audit_body.lean"] = _sha_file(GATES / "audit_body.lean")
    out["gate:common.py"] = _sha_file(Path(__file__).resolve())
    return sorted([k, v] for k, v in out.items())


def audit_key(inputs: list[list[str]]) -> str:
    return hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()


def _signing() -> Any:
    sys.path.insert(0, str(CUSTODES / "python"))
    from custodes_cert import sign
    return sign


def reuse_possible() -> bool:
    """Audit receipts are read only when signing is enabled and the run is not cold."""
    return os.environ.get("CUSTODES_COLD") != "1" and bool(_signing().enabled(CUSTODES))


def record_possible() -> bool:
    """Audit receipts are written when signing is enabled, in a cold run too, unless CUSTODES_RECEIPT_WRITE=0."""
    return os.environ.get("CUSTODES_RECEIPT_WRITE") != "0" and bool(_signing().enabled(CUSTODES))


def audit_receipt_lookup(key: str) -> Table | None:
    """The audit result for `key` from a verified receipt, or None (cold). Raises GateError for a receipt whose
    signature does not verify (A28)."""
    sign = _signing()
    if os.environ.get("CUSTODES_COLD") == "1" or not sign.enabled(CUSTODES):
        return None
    p = AUDIT_STORE / f"audit-{key}.json"
    if not p.is_file():
        return None
    v = sign.verify(p, CUSTODES, "receipt")
    if not v.ok:
        raise GateError(f"audit receipt signature invalid: {p} ({v.reason}); remove it and run again")
    doc: Table = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != AUDIT_SCHEMA or doc.get("key") != key:   # A29: the full key must match exactly
        return None
    result: Table = doc["result"]
    return result


def audit_receipt_store(key: str, inputs: list[list[str]], result: Table) -> None:
    """Sign and store a passing audit result. Without `record_possible` or a usable key, nothing is stored."""
    if not record_possible():
        return
    sign = _signing()
    try:
        k = sign.signing_key(CUSTODES)
    except sign.SignError:
        return
    AUDIT_STORE.mkdir(parents=True, exist_ok=True)
    p = AUDIT_STORE / f"audit-{key}.json"
    p.write_text(json.dumps({"schema": AUDIT_SCHEMA, "key": key, "inputs": inputs, "result": result},
                            sort_keys=True, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    sign.sign(p, k, "receipt")


def run_audit(t: Target) -> Table:
    """Run the Lean audit metaprogram on the target. Returns
    {"modules": [...], "decls": [...], "mode": ...}. Cached by input digest."""
    lean = t.lean()
    mode: str = lean.get("mode", "project")
    body = (GATES / "audit_body.lean").read_text()
    if mode == "project":
        proj = t.root / lean["project"]
        lib_list: list[Table] = lean.get("libs", [])
        libs: list[str] = [lib["name"] for lib in lib_list]
        files = list(lib_modules(t).values())
        key, inputs = "", []
        if reuse_possible() or record_possible():
            inputs = audit_inputs(sorted(files), [proj / "lake-manifest.json", proj / "lakefile.toml",
                                                  proj / "lean-toolchain"], proj)
            inputs += [["mode", "project"], ["libs", ",".join(libs)]]
            key = audit_key(inputs)
            cached = audit_receipt_lookup(key)
            if cached is not None:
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
    return _run_audit_src(src, cwd, key, inputs, mode)


def run_audit_file(files: list[Path], host: Path) -> Table:
    """File mode: audit the constants defined in `files` (concatenated) inside `host`'s Lake env."""
    body = (GATES / "audit_body.lean").read_text()
    key, inputs = "", []
    if reuse_possible() or record_possible():
        inputs = audit_inputs(list(files), [host / "lake-manifest.json", host / "lean-toolchain"], host)
        inputs += [["mode", "file"]]
        key = audit_key(inputs)
        cached = audit_receipt_lookup(key)
        if cached is not None:
            return cached
    src = "import Lean\n" + "\n".join(p.read_text(encoding="utf-8") for p in files) + "\n\n" + body
    src = src.replace("{{FILEMODE}}", "true").replace("{{ROOTS}}", "[]")
    return _run_audit_src(src, host, key, inputs, "file")


def _run_audit_src(src: str, cwd: Path, key: str, inputs: list[list[str]], mode: str) -> Table:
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
    if r.returncode == 0 and ended and not errors and key:
        audit_receipt_store(key, inputs, result)
    return result


def glob_files(root: Path, patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        out += sorted(root.glob(pat))
    return out


def fnmatch_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)
