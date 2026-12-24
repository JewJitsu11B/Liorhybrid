"""Kernel runner. Verdicts: ACCEPT (exit 0), REJECT (exit 1: the certificate's check evaluates to false),
ERROR (exit 2: anything else — schema, shape, elaboration, timeout, axiom audit). Only ACCEPT is a
result; ERROR is never counted as one. The command line stores an accepted certificate (certstore.py)."""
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
# What a failed `decide +kernel` prints. It asks the kernel whether `check data` is `true`; when the kernel refuses,
# the elaborator evaluates the check again by its own rules, to explain the refusal. These texts show the value false:
REJECT_MARKERS = ("Tactic `decide` proved that the proposition", "evaluates to `false`", "evaluates to false")
# These leave the value open: the elaborator's own evaluation got stuck, or the text is the kernel's refusal of
# `Eq.refl true : check data = true` (for example "(kernel) application type mismatch ...
# decide (Finite.checkMonoid T e = true) = true"). settle_failure asks the kernel for the value.
UNSETTLED_MARKERS = ("Tactic `decide` failed to reduce", "decide failed",
                     "(kernel) application type mismatch", "(kernel) declaration type mismatch",
                     "(kernel) type mismatch")
UNSETTLED = "UNSETTLED"   # classify_failure's answer to such a text; never a verdict of this module
# Infrastructure and resource failures: never a REJECT, even when a refusal marker also appears in the log (the
# certificate was not refuted; the check did not finish or could not run). Out of heartbeats is handled before.
ERROR_MARKERS = ("(kernel) deterministic timeout", "(kernel) excessive memory consumption", "(kernel) deep recursion",
                 "(kernel) interrupted", "(kernel) unknown constant", "unknown package", "unknown module prefix",
                 "object file", "out of memory", "Stack overflow", "maximum recursion depth")
# Exit codes of a process killed by a signal (SIGKILL from the OOM killer, SIGTERM, SIGABRT, SIGSEGV), as Python
# reports them (negative) and as a shell reports them (128 + n).
KILLED_RETURNCODES = frozenset({-9, -15, -6, -11, 137, 143, 134, 139})
EXIT = {"ACCEPT": 0, "REJECT": 1, "ERROR": 2}
# A theorem of an emitted file that states a check, its proof on the same line or (row bands) on the next one.
_CHECK = re.compile(r"^theorem (\S+) : ([^\n]+) := by(?: |\n  )decide \+kernel$", re.M)


def classify_failure(log: str, returncode: int | None) -> tuple[str, str]:
    """(verdict, cause) of a Lean run that failed, from its text alone: REJECT when the text shows that the check is
    false, UNSETTLED when it is a refusal that leaves the value open (settle_failure settles it), both only without an
    infrastructure marker and without a kill signal; ERROR otherwise. `cause` names the marker or the condition that
    decided it."""
    if returncode in KILLED_RETURNCODES:
        return "ERROR", f"killed (exit code {returncode})"
    infra = next((m for m in ERROR_MARKERS if m in log), None)
    if infra is not None:
        return "ERROR", infra
    refusal = next((m for m in REJECT_MARKERS if m in log), None)
    if refusal is not None:
        return "REJECT", refusal
    unsettled = next((m for m in UNSETTLED_MARKERS if m in log), None)
    if unsettled is not None:
        return UNSETTLED, unsettled
    return "ERROR", "no refusal marker"


def _limit(max_heartbeats: int | None) -> str:
    """The heartbeat limit in force, in words."""
    return (f"its declared limit of {max_heartbeats}" if max_heartbeats is not None
            else f"Lean's default limit of {heartbeats.DEFAULT} (no max_heartbeats declared)")


def _heartbeats_reason(log: str, max_heartbeats: int | None) -> str:
    first = next((ln for ln in log.splitlines() if heartbeats.exceeded(ln)), "")
    return f"{heartbeats.R_EXCEEDED}: the check used more than {_limit(max_heartbeats)} heartbeats: {first}"


def _failed_check(src: str, f: Path, log: str) -> re.Match[str] | None:
    """The check theorem of `src` (the text of the file `f`) that holds the first error of `log`, if one does."""
    lines = [int(n) for n in re.findall(rf"^{re.escape(str(f))}:(\d+):\d+: error", log, re.M)]
    for m in _CHECK.finditer(src):
        at = src.count("\n", 0, m.start()) + 1
        if lines and at <= min(lines) <= at + m.group(0).count("\n"):
            return m
    return None


def _not_refuted(f: Path, timeout: int, lean_dir: Path, max_heartbeats: int | None) -> str | None:
    """None when Lean accepts `theorem refuted` of the file `f` with no axiom beyond ALLOWED, else why it does not."""
    try:
        r = subprocess.run(lean_cmd() + [str(f)], cwd=lean_dir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"timeout after {timeout}s"
    except OSError as e:
        return f"infrastructure: could not start Lean ({e})"
    answer = r.stdout + r.stderr
    if heartbeats.exceeded(answer):
        return _heartbeats_reason(answer, max_heartbeats)
    if r.returncode != 0 or ": error" in answer:
        verdict, cause = classify_failure(answer, r.returncode)
        first = next((ln for ln in answer.splitlines() if ": error" in ln), "no error line")
        if verdict == "ERROR":
            return f"{cause}: {first}"
        if verdict == UNSETTLED and not cause.startswith("(kernel)"):
            # Lean prints this text in place of the kernel's own error, also when the kernel ran out of heartbeats. A
            # closed check has a value, so when neither question was accepted a limit most likely stopped the kernel.
            return ("the kernel evaluated neither the check nor its negation to true; the likely cause is "
                    f"{_limit(max_heartbeats)} heartbeats: {first}")
        return f"the kernel refuses the negation too: {first}"
    m = re.search(r"refuted' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])", answer)
    if m is None:
        return "axiom audit output missing"
    beyond = {a.strip() for a in (m.group(1) or "").split(",") if a.strip()} - ALLOWED
    return f"non-standard axioms: {sorted(beyond)}" if beyond else None


def settle_failure(src: str, f: Path, log: str, returncode: int | None, timeout: int, lean_dir: Path,
                   max_heartbeats: int | None = None) -> dict[str, Any]:
    """The `verdict`, `cause` and `reason` of a failed Lean run of the file `f` (its text is `src`). A refusal whose
    text leaves the value of the check open is settled by a second question to the kernel, under the same limits:
    the same text up to the theorem that failed, then the negation of its statement (a file of the same name in the
    folder `refuted` beside `f`). Proved with no axiom beyond ALLOWED, the kernel evaluated the check to false: REJECT.
    Any other end is an ERROR, because the check was not evaluated. gates/famcheck_check.py counts a refusal by the
    same function."""
    verdict, cause = classify_failure(log, returncode)
    head = "\n".join(log.splitlines()[:12])
    if verdict != UNSETTLED:
        return {"verdict": verdict, "cause": cause, "reason": head or (
            f"lean exited with code {returncode} and no output (killed? {returncode in (-9, 137)})")}
    check = _failed_check(src, f, log)
    if check is None:
        cause = "the check was not evaluated: the refusal is not at a theorem that states a check"
        return {"verdict": "ERROR", "cause": cause, "reason": f"{cause}\n{head}"}
    name, statement = check.groups()
    second = f.parent / "refuted" / f.name   # not beside `f`: each .lean file there stands for one certificate checked
    second.parent.mkdir(exist_ok=True)
    second.write_text(f"{src[:check.start()]}theorem refuted : ¬ ({statement}) := by decide +kernel\n\n"
                      "#print axioms refuted\n", encoding="utf-8")
    why = _not_refuted(second, timeout, lean_dir, max_heartbeats)
    if why is None:
        cause = f"the kernel evaluated the check to false (theorem {name})"
        return {"verdict": "REJECT", "cause": cause, "reason": f"{cause}\n{head}"}
    return {"verdict": "ERROR", "cause": why, "reason": f"{why}\nthe check was not evaluated (theorem {name})\n{head}"}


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
    with `heartbeats-exceeded`, never an ACCEPT. A refusal may take a second Lean run (settle_failure); `timeout`
    limits each run."""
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
    except OSError as e:   # lake (or elan) missing or not executable: infrastructure, never a verdict
        out["reason"] = f"infrastructure: could not start Lean ({e})"
        return out
    log = r.stdout + r.stderr
    errors = [ln for ln in log.splitlines() if ": error" in ln]
    if r.returncode != 0 or errors:
        out["returncode"] = r.returncode
        if heartbeats.exceeded(log):   # out of heartbeats is never a REJECT: the certificate was not refuted
            out["reason"] = _heartbeats_reason(log, max_heartbeats)
            return out
        out.update(settle_failure(src, f, log, r.returncode, timeout, LEAN_DIR, max_heartbeats))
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
        cert = schema.loads(Path(argv[0]).read_text())
    except Exception as e:  # malformed JSON is an ERROR, never a pass
        print(json.dumps({"verdict": "ERROR", "reason": f"json: {e}"}))
        return 2
    try:
        hb = heartbeats.declared(Path(argv[0]))
    except heartbeats.HeartbeatError as e:   # a bad declaration is refused, never replaced by the default
        print(json.dumps({"verdict": "ERROR", "reason": str(e)}))
        return 2
    from . import certstore     # not at the top: certstore imports api, which imports this module
    pending = certstore.Pending(cert, Path(argv[0]), hb)
    v = run_cert(cert, max_heartbeats=hb)
    print(json.dumps(v, indent=1, ensure_ascii=False), flush=True)
    pending.finish(v)           # R040: an accepted certificate is stored now; a failure to store changes no verdict
    code: int = EXIT[v["verdict"]]
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
