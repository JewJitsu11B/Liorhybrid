"""Kernel runner. Verdicts: ACCEPT (exit 0), REJECT (exit 1: the kernel refused the certificate),
ERROR (exit 2: anything else — schema, shape, elaboration, timeout, axiom audit). Only ACCEPT is a
result; ERROR is never counted as one."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import emit, heartbeats, leansetup, schema

def _is_checkout(d: Path) -> bool:
    """A clone (gates/ and lean/), or the kernel root `custodiet setup lean` made (lean/ and its marker)."""
    return ((d / "gates").is_dir() and (d / "lean").is_dir()) or leansetup.is_kernel_root(d)


def _find_root() -> Path:
    """The custodes checkout: $CUSTODES_ROOT, else the source tree this file sits in, else the first
    folder upwards from the current directory holding gates/ and lean/ (the same lookup as the
    `custodes` CLI). A pip-installed copy has no Lean project of its own, so it needs one of these."""
    env = os.environ.get("CUSTODES_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve().parents[2]
    if _is_checkout(here):
        return here
    cwd = Path.cwd().resolve()
    for d in (cwd, *cwd.parents):
        if _is_checkout(d):
            return d
    return here


CUSTODES = _find_root()
LEAN_DIR = CUSTODES / "lean"
WORK = CUSTODES / ".work" / "certs"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
REJECT_MARKERS = ("evaluates to `false`", "evaluates to false", "Tactic `decide` failed to reduce",
                  "Tactic `decide` proved that the proposition", "decide failed")
EXIT = {"ACCEPT": 0, "REJECT": 1, "ERROR": 2}


def _sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _git_head() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CUSTODES, capture_output=True, text=True)
    return r.stdout.strip() or None


# The verdict and provenance records are JSON objects with mixed value types (printed by json.dumps).
def provenance() -> dict[str, Any]:
    vers: dict[str, str | None] = {}
    for mod in ("flint", "sympy"):
        try:
            v: str = __import__(mod).__version__   # __import__ returns Any: an optional third-party module
            vers[mod] = v
        except Exception:
            vers[mod] = None
    return {"toolchain": (LEAN_DIR / "lean-toolchain").read_text().strip(),
            "manifest_sha256": _sha(LEAN_DIR / "lake-manifest.json"),
            "git_head": _git_head(), "python": sys.version.split()[0], "libs": vers}


def lean_cmd() -> list[str]:
    env_path = os.environ.get("PATH", "")
    elan = str(Path.home() / ".elan" / "bin")
    os.environ["PATH"] = elan + os.pathsep + env_path if elan not in env_path else env_path
    # the kernel root of `custodiet setup lean` brings its own elan: ELAN_HOME and its bin/ first on PATH
    os.environ.update(leansetup.lean_env(os.environ, CUSTODES))
    return ["lake", "env", "lean"]


def auto_band(cert: schema.Cert, budget: int = 4096) -> int | None:
    """Row-band width keeping each band's product work (width·n²) under `budget`; None = single shot."""
    try:
        data = cert["data"]
        n = len(data.get("A") or data.get("L") or [])
    except Exception:
        return None
    if n * n * n <= budget * 4:
        return None
    return max(1, budget // max(1, n * n))


def run_cert(cert: object, timeout: int = 3600, band_rows: int | None = -1,
             engine: str = "auto", max_heartbeats: int | None = None) -> dict[str, Any]:
    """Emit and check one certificate. `max_heartbeats`: the limit its sidecar declares (heartbeats.declared);
    None checks it under Lean's default limit. A check that runs out of heartbeats is an ERROR whose reason starts
    with `heartbeats-exceeded`, never an ACCEPT."""
    # `cert` is parsed JSON and may not be an object at all (main passes whatever the file holds)
    c: schema.Cert | None = cert if schema.is_obj(cert) else None
    out: dict[str, Any] = {"verdict": "ERROR", "spec_id": c.get("spec_id") if c is not None else None,
                           "cert_sha256": c.get("sha256") if c is not None else None}
    if band_rows == -1:
        band_rows = auto_band(c) if c is not None else None
    out["band_rows"] = band_rows
    out["engine"] = engine
    out["max_heartbeats"] = max_heartbeats
    try:
        src, result = emit.emit(cert, band_rows, engine, max_heartbeats)
    except heartbeats.HeartbeatError as e:
        out["reason"] = str(e)
        return out
    except (schema.SchemaError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        out["reason"] = f"schema: {e}"
        return out
    assert c is not None  # emit refuses anything that is not an object
    src += f"\n#print axioms {result}\n"
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / f"{c['sha256'][:16]}.lean"
    f.write_text(src)
    out["lean_file"] = str(f.relative_to(CUSTODES))
    out["lean_sha256"] = hashlib.sha256(src.encode()).hexdigest()
    out["provenance"] = provenance()
    try:
        r = subprocess.run(lean_cmd() + [str(f)], cwd=LEAN_DIR, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        out["reason"] = f"timeout after {timeout}s"
        return out
    log = r.stdout + r.stderr
    errors = [ln for ln in log.splitlines() if ": error" in ln]
    if r.returncode != 0 or errors:
        out["returncode"] = r.returncode
        if heartbeats.exceeded(log):   # out of heartbeats is never a REJECT: the certificate was not refuted
            limit = (f"its declared limit of {max_heartbeats}" if max_heartbeats is not None
                     else f"Lean's default limit of {heartbeats.DEFAULT} (no max_heartbeats declared)")
            first = next((ln for ln in log.splitlines() if heartbeats.exceeded(ln)), "")
            out["reason"] = f"{heartbeats.R_EXCEEDED}: the check used more than {limit} heartbeats: {first}"
            return out
        out["verdict"] = "REJECT" if any(m in log for m in REJECT_MARKERS) else "ERROR"
        head = "\n".join(log.splitlines()[:12])
        out["reason"] = head or f"lean exited with code {r.returncode} and no output (killed? {r.returncode in (-9, 137)})"
        return out
    axioms: set[str]
    m = re.search(r"'" + re.escape(result) + r"' depends on axioms: \[([^\]]*)\]", log)
    if m:
        axioms = {a.strip() for a in m.group(1).split(",") if a.strip()}
    elif f"'{result}' does not depend on any axioms" in log:
        axioms = set()
    else:
        out["reason"] = "axiom audit output missing"
        return out
    out["axioms"] = sorted(axioms)
    if not axioms <= ALLOWED:
        out["reason"] = f"non-standard axioms: {sorted(axioms - ALLOWED)}"
        return out
    out["verdict"] = "ACCEPT"
    out["result"] = result
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m custodes_cert.run CERT.json  (a sidecar CERT.meta.toml may declare max_heartbeats)",
              file=sys.stderr)
        return 2
    try:
        cert = json.loads(Path(argv[0]).read_text())
    except Exception as e:  # malformed JSON is an ERROR, never a pass
        print(json.dumps({"verdict": "ERROR", "reason": f"json: {e}"}))
        return 2
    try:
        hb = heartbeats.declared(Path(argv[0]))
    except heartbeats.HeartbeatError as e:   # a bad declaration is refused, never replaced by the default
        print(json.dumps({"verdict": "ERROR", "reason": str(e)}))
        return 2
    v = run_cert(cert, max_heartbeats=hb)
    print(json.dumps(v, indent=1, ensure_ascii=False))
    code: int = EXIT[v["verdict"]]
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
