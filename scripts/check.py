#!/usr/bin/env python3
"""Standard checks for math code and software code.

The seven standard tools:
  mypy        static type checker
  pyright     second static type checker (stricter inference)
  beartype    runtime type checking of annotations
  jaxtyping   runtime tensor shape/dtype checking
  SymPy       exact symbolic verification
  Lean 4      machine-checked proofs (with Mathlib)
  PhysLean    Lean physics library (built as a dependency of CalChecks)

Usage:
  python scripts/check.py [all|math|software] [--all-files] [--base REF] [--no-lean]

  all       (default) every check below
  math      types on changed files, SymPy suite, Lean/Mathlib/PhysLean build
  software  types on changed files, pytest under beartype + jaxtyping, SymPy suite

Type checks run on the Python files changed relative to the merge base with
origin/main (plus uncommitted and untracked files); --all-files checks the whole
repository instead. Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYMPY_DIR = ROOT / "canonicalization" / "python"
SYMPY_EXTRA = [ROOT / "media" / "self_attention" / "checks", ROOT / "media" / "exceptional_chain" / "checks"]
LEAN_DIR = ROOT / "canonicalization" / "lean"
LEAN_STRICT = [LEAN_DIR / "CalChecks", LEAN_DIR / "CalChecks.lean"]
LEAN_OTHER = [ROOT / "lean4"]
SKIP_DIRS = {".git", ".lake", "__pycache__", "node_modules", ".vs"}

results: list[tuple[str, str, str]] = []   # (check, status, detail)


def run(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> tuple[int, str]:
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout


def record(name: str, ok: bool | None, detail: str = "") -> None:
    status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    results.append((name, status, detail))
    print(f"[{status}] {name} {detail}", flush=True)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True).stdout


def changed_py(base: str) -> list[Path]:
    mb = git("merge-base", base, "HEAD").strip()
    names = set()
    if mb:
        names |= set(git("diff", "--name-only", mb, "HEAD").split())
    names |= set(git("diff", "--name-only", "HEAD").split())
    names |= set(git("ls-files", "--others", "--exclude-standard").split())
    return sorted(ROOT / n for n in names if n.endswith(".py") and (ROOT / n).exists())


def all_py() -> list[Path]:
    out = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        out += [Path(dp) / f for f in fns if f.endswith(".py")]
    return sorted(out)


# ------------------------------------------------------------------ static types
def check_types(files: list[Path]) -> None:
    if not files:
        record("mypy", None, "(no Python files to check)")
        record("pyright", None, "(no Python files to check)")
        return
    rel = [str(f.relative_to(ROOT)) for f in files]
    if shutil.which("mypy"):
        code, out = run(["mypy", "--ignore-missing-imports", "--follow-imports=silent",
                         "--explicit-package-bases", "--no-error-summary", *rel])
        n = len([l for l in out.splitlines() if ": error:" in l])
        if code: print(out)
        record("mypy", code == 0, f"({len(rel)} files, {n} errors)")
    else:
        record("mypy", False, "(not installed)")
    if shutil.which("pyright"):
        code, out = run(["pyright", *rel])
        if code: print(out)
        tail = out.strip().splitlines()[-1] if out.strip() else ""
        record("pyright", code == 0, f"({len(rel)} files; {tail})")
    else:
        record("pyright", False, "(not installed)")


# ------------------------------------------------------------------ runtime types
def check_runtime(files: list[Path], all_files: bool) -> None:
    """pytest with every function of the touched packages wrapped by jaxtyping + beartype."""
    pkgs = sorted({f.relative_to(ROOT).parts[0] for f in files
                   if len(f.relative_to(ROOT).parts) > 1
                   and (ROOT / f.relative_to(ROOT).parts[0] / "__init__.py").exists()
                   and f.relative_to(ROOT).parts[0] != "tests"})
    if not pkgs:
        record("beartype + jaxtyping (pytest)", None, "(no package code changed)")
        return
    tests = sorted((ROOT / "tests").glob("test_*.py"))
    if not all_files:
        pat = re.compile(r"^\s*(from|import)\s+(%s)\b" % "|".join(map(re.escape, pkgs)), re.M)
        tests = [t for t in tests if pat.search(t.read_text(errors="ignore"))]
    if not tests:
        record("beartype + jaxtyping (pytest)", None, f"(no tests import {', '.join(pkgs)})")
        return
    code, out = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                     "-o", "addopts=", f"--jaxtyping-packages={','.join(pkgs)},beartype.beartype",
                     *[str(t.relative_to(ROOT)) for t in tests]])
    print(out[-4000:])
    tail = out.strip().splitlines()[-1] if out.strip() else ""
    record("beartype + jaxtyping (pytest)", code == 0, f"(packages: {', '.join(pkgs)}; {tail})")


# ------------------------------------------------------------------ SymPy
def check_sympy() -> None:
    scripts = sorted(SYMPY_DIR.glob("check_*.py"))
    for d in SYMPY_EXTRA:
        scripts += sorted(d.glob("check_*.py"))
    bad = []
    for s in scripts:
        code, out = run([sys.executable, s.name], cwd=s.parent)
        if code:
            print(out[-3000:]); bad.append(s.name)
    record("SymPy suite", not bad, f"({len(scripts) - len(bad)}/{len(scripts)} scripts pass"
           + (f"; failed: {', '.join(bad)})" if bad else ")"))


# ------------------------------------------------------------------ Lean / Mathlib / PhysLean
def strip_lean_comments(src: str) -> str:
    out, i, depth = [], 0, 0
    while i < len(src):
        if src.startswith("/-", i):
            depth += 1; i += 2; continue
        if depth and src.startswith("-/", i):
            depth -= 1; i += 2; continue
        if not depth and src.startswith("--", i):
            j = src.find("\n", i); i = len(src) if j < 0 else j; continue
        if not depth:
            out.append(src[i])
        i += 1
    return "".join(out)


def check_lean(skip_build: bool) -> None:
    banned = re.compile(r"\b(sorry|admit|native_decide)\b|^\s*axiom\s", re.M)

    def scan(paths: list[Path]) -> list[str]:
        hits = []
        for base in paths:
            fs = [base] if base.is_file() else sorted(base.rglob("*.lean")) if base.exists() else []
            for f in fs:
                body = strip_lean_comments(f.read_text(errors="ignore"))
                for m in banned.finditer(body):
                    line = body.count("\n", 0, m.start()) + 1
                    hits.append(f"{f.relative_to(ROOT)}:{line}: {m.group(0).strip()}")
        return hits

    hits = scan(LEAN_STRICT)
    if hits: print("\n".join(hits))
    record("Lean source scan, CalChecks (no sorry/admit/native_decide/axiom)", not hits,
           f"({len(hits)} hits)" if hits else "")
    other = scan(LEAN_OTHER)
    if other:
        print("\n".join(other))
        results.append(("Lean source scan, lean4/ (not built)", "WARN", f"({len(other)} hits)"))
        print(f"[WARN] Lean source scan, lean4/ ({len(other)} hits)")
    if skip_build:
        record("Lean build (Mathlib + PhysLean)", None, "(--no-lean)")
        return
    lake = shutil.which("lake") or str(Path.home() / ".elan/bin/lake")
    if not Path(lake).exists():
        record("Lean build (Mathlib + PhysLean)", False, "(lake not installed)")
        return
    env = dict(os.environ, PATH=str(Path(lake).parent) + os.pathsep + os.environ.get("PATH", ""))
    if not (LEAN_DIR / ".lake/packages/mathlib/.lake/build").exists():
        run([lake, "exe", "cache", "get"], cwd=LEAN_DIR, env=env)
    code, out = run([lake, "build", "CalChecks"], cwd=LEAN_DIR, env=env)
    sorry = "declaration uses 'sorry'" in out
    if code or sorry: print(out[-6000:])
    record("Lean build (Mathlib + PhysLean)", code == 0 and not sorry,
           "(sorry warning in build)" if sorry else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", nargs="?", default="all", choices=["all", "math", "software"])
    ap.add_argument("--all-files", action="store_true", help="type-check the whole repository")
    ap.add_argument("--base", default="origin/main", help="base ref for changed files")
    ap.add_argument("--no-lean", action="store_true", help="skip the Lean build (source scan still runs)")
    a = ap.parse_args()

    files = all_py() if a.all_files else changed_py(a.base)
    check_types(files)
    if a.group in ("all", "software"):
        check_runtime(files, a.all_files)
    check_sympy()
    if a.group in ("all", "math"):
        check_lean(a.no_lean)

    print("\n=== standard checks ===")
    for name, status, detail in results:
        print(f"{status:5} {name} {detail}")
    return 1 if any(s == "FAIL" for _, s, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
