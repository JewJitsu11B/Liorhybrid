"""Verification gate for the papers under docs/paper/ (PAPER_STANDARD.md §7, §9).

A paper directory is any docs/paper/<name>/ that has a falsify/ or src/ folder. For each one the gate requires:
  1. a stamp, verify_stamp.json, written by its tools/run_all.py after a run in which every job passed, whose
     source hash equals the hash of the paper's current .py, .lean and .bib files. run_all.py covers mypy, Pyright,
     beartype (which enforces the jaxtyping annotations), the SymPy/exact scripts, Lean 4 + Mathlib + PhysLean
     and the bibliography checks;
  2. for each falsification tool (Z3, Hypothesis, python-flint/Arb, SageMath, Cadabra, Pint, CrossHair) a folder
     falsify/<tool>/ holding at least one .py script, or an entry "- <tool>: <reason>" in falsify/NOT_APPLICABLE.md;
  3. for mutmut, falsify/mutmut/RESULTS.md, or a NOT_APPLICABLE.md entry;
  4. at least one script that imports jaxtyping and one that imports sympy, or a NOT_APPLICABLE.md entry.

Usage:
  python3 verify_gate.py                    check every paper; print the problems; exit 1 if there are any
  python3 verify_gate.py --hook             Stop-hook mode: read the hook JSON on stdin, print a hook decision
  python3 verify_gate.py --stamp DIR NJOBS  write DIR/verify_stamp.json (called by run_all.py after a full pass)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPERS = os.path.join(REPO, "docs", "paper")
STAMP = "verify_stamp.json"
SOURCE_EXT = (".py", ".lean", ".bib")
FALSIFY_DIRS = {"z3": "z3", "hypothesis": "hypothesis", "arb": "arb", "sage": "sage",
                "cadabra": "cadabra", "pint": "pint", "crosshair": "crosshair"}


def paper_dirs() -> list[str]:
    out: list[str] = []
    for name in sorted(os.listdir(PAPERS)):
        d = os.path.join(PAPERS, name)
        if os.path.isdir(d) and (os.path.isdir(os.path.join(d, "falsify")) or os.path.isdir(os.path.join(d, "src"))):
            out.append(d)
    return out


def source_files(d: str) -> list[str]:
    """Tracked and untracked (not ignored) .py/.lean/.bib files of a paper, relative to it."""
    r = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "--", "."], cwd=d,
                       capture_output=True, text=True, check=True)
    files = [f for f in r.stdout.splitlines()
             if f.endswith(SOURCE_EXT) and "__pycache__" not in f and os.path.isfile(os.path.join(d, f))]
    return sorted(set(files))


def source_hash(d: str) -> str:
    h = hashlib.sha256()
    for f in source_files(d):
        with open(os.path.join(d, f), "rb") as fh:
            h.update(f.encode() + b"\0" + hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def not_applicable(d: str) -> dict[str, str]:
    p = os.path.join(d, "falsify", "NOT_APPLICABLE.md")
    if not os.path.isfile(p):
        return {}
    out: dict[str, str] = {}
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"\s*-\s*([A-Za-z]+)\s*:\s*(\S.*)", line)
            if m:
                out[m.group(1).lower()] = m.group(2).strip()
    return out


def imports_somewhere(d: str, module: str) -> bool:
    pat = re.compile(rf"^\s*(import|from)\s+{module}\b", re.M)
    for f in source_files(d):
        if f.endswith(".py"):
            with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                if pat.search(fh.read()):
                    return True
    return False


def problems(d: str) -> list[str]:
    name = os.path.relpath(d, REPO)
    na = not_applicable(d)
    out: list[str] = []
    sp = os.path.join(d, STAMP)
    if not os.path.isfile(sp):
        out.append(f"{name}: no {STAMP}; run tools/run_all.py until every job passes")
    else:
        with open(sp, encoding="utf-8") as fh:
            stamp = json.load(fh)
        if stamp.get("source_hash") != source_hash(d):
            out.append(f"{name}: sources changed since the last full pass ({stamp.get('time', '?')}); "
                       f"rerun tools/run_all.py")
    r = subprocess.run(["git", "ls-files", "-o", "--exclude-standard", "--", "."], cwd=d,
                       capture_output=True, text=True, check=True)
    untracked = [f for f in r.stdout.splitlines() if f.endswith(SOURCE_EXT) and "__pycache__" not in f]
    if untracked:
        out.append(f"{name}: untracked sources not covered by run_all.py (commit them, then rerun): "
                   + ", ".join(untracked[:8]) + (" …" if len(untracked) > 8 else ""))
    for tool, sub in FALSIFY_DIRS.items():
        fd = os.path.join(d, "falsify", sub)
        has = os.path.isdir(fd) and any(f.endswith(".py") for f in os.listdir(fd))
        if not has and tool not in na:
            out.append(f"{name}: {tool} not run (no falsify/{sub}/*.py and no NOT_APPLICABLE.md entry)")
    if not os.path.isfile(os.path.join(d, "falsify", "mutmut", "RESULTS.md")) and "mutmut" not in na:
        out.append(f"{name}: mutmut not run (no falsify/mutmut/RESULTS.md and no NOT_APPLICABLE.md entry)")
    for mod in ("jaxtyping", "sympy"):
        if mod not in na and not imports_somewhere(d, mod):
            out.append(f"{name}: no script uses {mod} and no NOT_APPLICABLE.md entry")
    return out


def write_stamp(d: str, njobs: int) -> None:
    with open(os.path.join(d, STAMP), "w", encoding="utf-8") as fh:
        json.dump({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "jobs_passed": njobs,
                   "source_hash": source_hash(d), "files": len(source_files(d))}, fh, indent=1)
        fh.write("\n")


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--stamp"]:
        write_stamp(os.path.abspath(args[1]), int(args[2]))
        return
    found = [p for d in paper_dirs() for p in problems(d)]
    if args[:1] == ["--hook"]:
        raw = sys.stdin.read()
        payload: dict[str, object] = json.loads(raw) if raw.strip() else {}
        if not found:
            return
        msg = ("Verification incomplete (docs/paper_standard/verify_gate.py):\n- " + "\n- ".join(found)
               + "\nRun the missing tools and tools/run_all.py before stopping (CLAUDE.md, PAPER_STANDARD.md §7).")
        if payload.get("stop_hook_active"):
            print(json.dumps({"systemMessage": msg}))   # already blocked once in this stop cycle: warn, don't loop
        else:
            print(json.dumps({"decision": "block", "reason": msg}))
        return
    for p in found:
        print("FAIL", p)
    print(f"PASS {len(paper_dirs())} paper(s) checked / FAIL {len(found)}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
