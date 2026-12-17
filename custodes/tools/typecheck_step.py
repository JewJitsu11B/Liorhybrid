"""Type checking tool step (steps.toml ids `mypy` and `pyright`).

Usage: python tools/typecheck_step.py {mypy|pyright} --result FILE [--no-strict]

Runs the checker over the configuration in pyproject.toml ([tool.mypy] / [tool.pyright]) from the
checkout root, and writes the tool step result JSON (docs/plans/ALL_GREEN_PLAN.md, "Tool step result
format") to FILE. scope_actual.files is the list of files the checker itself reports it analysed, each
with its sha256, never the declaration:
  mypy     the `Found source: BuildSource(path=...)` lines of its own -v log, cross-checked against the
           "checked N source files" count of its summary;
  pyright  the project files of its own --dependencies listing (with --verbose), cross-checked against
           "Found N source files" and the --stats line "Total files checked: N".
A mismatch between a list and the checker's own count is a failure: the analysed set is then unknown.

--no-strict runs the checker in its default mode instead (the runner's "Strict type checking" toggle):
mypy with the inverse of every --strict flag on its command line over the same pyproject config; Pyright
with a temporary config equal to [tool.pyright] except typeCheckingMode = "standard". The mode is recorded in
result.mode. Exit: 0 no type errors, 1 type errors or an unknown analysed set, 2 could not run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
CHECKERS = ("mypy", "pyright")

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, object]:
        return tomllib.loads(path.read_text(encoding="utf-8"))
else:
    def load_toml(path: Path) -> dict[str, object]:
        raise SystemExit(f"typecheck_step.py needs Python 3.11+ to read {path.name}")


class StepError(Exception):
    """The checker could not be run or its output could not be read (exit 2)."""


def table(v: object) -> dict[str, object]:
    if not isinstance(v, dict):
        return {}
    return {str(k): x for k, x in cast("dict[object, object]", v).items()}


def str_list(v: object) -> list[str]:
    return [str(x) for x in cast("list[object]", v)] if isinstance(v, list) else []


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def glob_re(pat: str) -> re.Pattern[str]:
    """A posix glob with `**` (any number of directories) as a regex, on Python 3.10 too."""
    out, i = "", 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pat.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pat[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pat[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pat[i]), i + 1
    return re.compile(out + r"\Z")


def declared_files(root: Path, step_id: str) -> list[str]:
    """The files steps.toml declares for this step (paths minus exclude), relative posix paths."""
    reg = load_toml(root / "steps.toml")
    steps = reg.get("step")
    entry: dict[str, object] = {}
    if isinstance(steps, list):
        for s in cast("list[object]", steps):
            t = table(s)
            if t.get("id") == step_id:
                entry = t
    scope = table(entry.get("scope"))
    pats = [glob_re(p) for p in str_list(scope.get("paths"))]
    excl = [glob_re(p) for p in str_list(scope.get("exclude"))]
    out: set[str] = set()
    for p in root.rglob("*.py"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(r.match(rel) for r in pats) and not any(r.match(rel) for r in excl):
            out.add(rel)
    return sorted(out)


def version(py: str, checker: str) -> str:
    r = subprocess.run([py, "-m", checker, "--version"], capture_output=True, text=True, check=False)
    m = re.search(rf"{checker} (\d[\w.]*)", r.stdout + r.stderr)
    if r.returncode != 0 or m is None:
        raise StepError(f"{checker} --version failed: {(r.stdout + r.stderr).strip()[:200]}")
    return m.group(1)


def rel_in_root(root: Path, path: str, cwd: Path) -> str | None:
    p = Path(path)
    p = (p if p.is_absolute() else cwd / p).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


# mypy's own inverse of every flag --strict (and warn_unreachable) turns on: given on the command line they
# override pyproject's `strict = true` while every scope setting (files, exclude, paths) stays as configured.
MYPY_DEFAULT_MODE = ["--allow-any-generics", "--allow-subclassing-any", "--allow-untyped-calls",
                     "--allow-untyped-defs", "--allow-incomplete-defs", "--no-check-untyped-defs",
                     "--allow-untyped-decorators", "--no-warn-redundant-casts", "--no-warn-unused-ignores",
                     "--no-warn-return-any", "--implicit-reexport", "--no-strict-equality", "--no-extra-checks",
                     "--no-warn-unused-configs", "--no-warn-unreachable"]


def run_mypy(py: str, root: Path, strict: bool, tmp: Path) -> tuple[list[str], list[str], dict[str, int], int, int]:
    """(command, analysed files, errors per file, error count, exit code)."""
    cmd = [py, "-m", "mypy", "-v", "--config-file", str(root / "pyproject.toml"), "--no-incremental",
           "--cache-dir", str(tmp / "mypy_cache"), *([] if strict else MYPY_DEFAULT_MODE)]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, errors="replace", check=False)
    if r.returncode not in (0, 1):
        raise StepError(f"mypy exited {r.returncode} (a blocking error, nothing was type checked): "
                        f"{(r.stdout.strip() or r.stderr.strip()[-400:])[:600]}")
    files: list[str] = []
    for m in re.finditer(r"Found source:\s+BuildSource\(path='([^']+)'", r.stderr):
        rel = rel_in_root(root, m.group(1), root)
        if rel is None:
            raise StepError(f"mypy analysed a file outside the checkout: {m.group(1)}")
        files.append(rel)
    errs: dict[str, int] = {}
    for line in r.stdout.splitlines():
        em = re.match(r"^(.+?\.pyi?):\d+(?::\d+)?: error: ", line)
        if em:
            rel = rel_in_root(root, em.group(1), root) or em.group(1)
            errs[rel] = errs.get(rel, 0) + 1
    summ = re.search(r"(?:Found (\d+) errors? in \d+ files? \(checked (\d+) source files?\)|"
                     r"Success: no issues found in (\d+) source files?)", r.stdout)
    if summ is None:
        raise StepError(f"mypy printed no summary line: {r.stdout.strip()[-300:]}")
    n_err = int(summ.group(1)) if summ.group(1) else 0
    checked = int(summ.group(2) or summ.group(3))
    if checked != len(set(files)):
        raise StepError(f"mypy reports {checked} source files checked but its log lists {len(set(files))}")
    return cmd, sorted(set(files)), errs, n_err, r.returncode


def run_pyright(py: str, root: Path, strict: bool, tmp: Path) -> tuple[list[str], list[str], dict[str, int], int, int]:
    project, base = str(root), root
    if not strict:
        pcfg = table(table(load_toml(root / "pyproject.toml").get("tool")).get("pyright"))
        cfg: dict[str, object] = {k: v for k, v in pcfg.items() if k != "typeCheckingMode"}
        cfg["typeCheckingMode"] = "standard"
        # pyright ignores absolute include/exclude paths: re-root them relative to the temporary config
        up = os.path.relpath(root, tmp)

        def reroot(p: str) -> str:
            return f"{up}/{p}"
        for k in ("include", "exclude", "extraPaths"):
            cfg[k] = [reroot(p) for p in str_list(pcfg.get(k))]
        if "stubPath" in pcfg:
            cfg["stubPath"] = reroot(str(pcfg["stubPath"]))
        cfg["extraPaths"] = [*str_list(cfg.get("extraPaths")), up]
        (tmp / "pyrightconfig.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        project, base = str(tmp / "pyrightconfig.json"), tmp
    cmd = [py, "-m", "pyright", "--pythonpath", py, "-p", project, "--verbose", "--stats", "--dependencies"]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, errors="replace", check=False)
    out = r.stdout + r.stderr
    if r.returncode not in (0, 1):
        raise StepError(f"pyright exited {r.returncode}: {out.strip()[-400:]}")
    found = re.search(r"^Found (\d+) source files?", out, re.M)
    total = re.search(r"Total files checked: (\d+)", out)
    summ = re.search(r"^(\d+) errors?, \d+ warnings?, \d+ informations?", out, re.M)
    if found is None or total is None or summ is None:
        raise StepError("pyright output lacks its source-file count, stats or summary")
    errs: dict[str, int] = {}
    for m in re.finditer(r"^  (/.+?\.pyi?):\d+:\d+ - error: ", out, re.M):
        rel = rel_in_root(root, m.group(1), root) or m.group(1)
        errs[rel] = errs.get(rel, 0) + 1
    # dependency listing: a path at column 0 followed by " Imports  N files"
    lines = out.splitlines()
    files: set[str] = set()
    for i, line in enumerate(lines[:-1]):
        if line and not line[0].isspace() and lines[i + 1].startswith(" Imports"):
            rel = rel_in_root(root, line.strip(), base)
            if rel is not None and rel.endswith(".py") and "site-packages" not in rel:
                files.add(rel)
    n_found, n_total = int(found.group(1)), int(total.group(1))
    if not (len(files) == n_found == n_total):
        raise StepError(f"pyright: {len(files)} project files in its dependency listing, but it reports "
                        f"{n_found} source files found and {n_total} checked; the analysed set is unknown")
    return cmd, sorted(files), errs, int(summ.group(1)), r.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("checker", choices=CHECKERS)
    ap.add_argument("--result", required=True, help="write the tool step result JSON here")
    ap.add_argument("--no-strict", action="store_true", help="default mode (weaker than the release standard)")
    a = ap.parse_args(argv)
    checker, strict = str(a.checker), not bool(a.no_strict)
    py = sys.executable
    gil = getattr(sys, "_is_gil_enabled", None)
    gil_off = not bool(gil()) if callable(gil) else False
    try:
        ver = version(py, checker)
        declared = declared_files(ROOT, checker)
        with tempfile.TemporaryDirectory(prefix=f"custodes-{checker}-") as td:
            runner = run_mypy if checker == "mypy" else run_pyright
            cmd, files, errs, n_err, rc = runner(py, ROOT, strict, Path(td))
    except (StepError, OSError) as e:
        print(f"{checker} step: could not run: {e}", file=sys.stderr)
        return 2
    mode = "strict" if strict else "default"
    clean = [f for f in files if errs.get(f, 0) == 0]
    res: dict[str, object] = {
        "tool": checker, "version": ver, "command": cmd,
        "scope_actual": {"files": {f: sha256(ROOT / f) for f in files}},
        "coverage": {"checked": len(files), "in_scope": len(declared)},
        "result": {"pass": len(clean), "fail": len(files) - len(clean), "errors": n_err, "exit": rc,
                   "mode": mode},
        "faults": [],
        "config": {"pyproject.toml": sha256(ROOT / "pyproject.toml")},
        "gil_off": gil_off if checker == "mypy" else False,
    }
    Path(a.result).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    missing = sorted(set(declared) - set(files))
    extra = sorted(set(files) - set(declared))
    print(f"{checker} {ver} ({mode} mode): {len(files)} files analysed, {len(declared)} declared in steps.toml"
          + (f"; NOT ANALYSED {missing[:5]}" if missing else "") + (f"; EXTRA {extra[:5]}" if extra else ""))
    worst = sorted(errs.items(), key=lambda kv: -kv[1])[:10]
    for f, n in worst:
        print(f"  {n:5} error(s)  {f}")
    print(f"{checker}: {n_err} error(s) in {len(files) - len(clean)} of {len(files)} files; "
          f"PASS={len(clean)} FAIL={len(files) - len(clean)}")
    return 0 if n_err == 0 and rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
