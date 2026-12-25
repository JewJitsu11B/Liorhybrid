"""Beartype tool step (steps.toml id `beartype`), and the claw activation the test suite uses.

Usage: python tools/beartype_step.py --result FILE [--registry steps.toml] [--from-parts DIR --parts N]
       python tools/beartype_step.py --part K/N --part-out FILE

Parts (v0.1.8.2, optimization F2): the suite runs as N runner steps at once (steps beartype_part1..N), each
`--part K/N` running its share of tests/test_*.py (tools/pytest_parts.py: by measured seconds) under the claw,
with its own record directory, and writing its counts, command and records to --part-out. The beartype step then
merges them (--from-parts): it recomputes the partition and refuses parts that did not run exactly their files,
so together they ran the whole suite once; the certificate's command is the suite's (SUITE_ARGS), with each
part's command under part_commands. With a part result missing, the step runs the whole suite itself.

As a library (loaded by tests/conftest.py by file path, never imported by the shipped package):
  activate(root)  turns on beartype.claw for the project's own code, custodes_cert, gates, tools and the
                  python/ scripts (CLAW_PACKAGES), in this process, before any of them is imported.
                  CUSTODES_BEARTYPE_CLAW=0 turns it off: the planted fault of this step.
  site_dir(root)  a temporary directory holding a sitecustomize.py that does the same in every Python
                  subprocess the suite starts (prepended to PYTHONPATH by the conftest).
  When CUSTODES_BEARTYPE_RECORD names a directory, every process with the claw on writes there, at exit, the
  modules the claw actually decorated (loaded by beartype's own loader), with the sha256 of each file.

As a step: runs `python -m pytest tests/ -m "not lean_kernel" -q` (SUITE_ARGS, the suite pytest_scripts runs)
out of process with the claw on and a record directory, and
writes the tool step result JSON (docs/plans/ALL_GREEN_PLAN.md, "Tool step result format") to FILE.
scope_actual.files is the set of project files the claw decorated in that run, gathered from the records,
never from a glob; a decorated scratch copy (the suite copies python/ to a temporary directory) counts for its
checkout file only when the bytes are identical. Then the planted fault: tests/test_beartype_claw.py run with
the claw off must fail. Exit: 0 suite green and fault caught, 1 otherwise, 2 could not run."""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import cast

ROOT = Path(__file__).resolve().parent.parent
CLAW_ENV = "CUSTODES_BEARTYPE_CLAW"          # "0": claw off (planted fault); anything else or unset: on
RECORD_ENV = "CUSTODES_BEARTYPE_RECORD"      # directory for the per-process records of decorated modules
ACTIVE_ENV = "CUSTODES_BEARTYPE_CLAW_PID"    # pid of the process that turned the claw on (no double activation)
LOADER = "BeartypeSourceFileLoader"          # beartype.claw's loader (loads every source module once on)
MARKER = "__claw_state_beartype__"           # global the claw injects into each module it transformed
TOP_PACKAGES = ("custodes_cert", "gates", "tools")
FAMILIES = ["runtime_types"]
FAULT_TEST = "tests/test_beartype_claw.py"
# the suite as pytest_scripts runs it: the lean_kernel tests (Lean toolchain, kernels, G3) are the pytest_lean
# step's, and run without the claw (v0.1.8.2: the whole suite under the claw hit the N2 test's 12 min of G3)
SUITE_ARGS = ["tests/", "-m", "not lean_kernel"]


def claw_packages(root: Path) -> tuple[str, ...]:
    """The module names the claw covers: the three project packages and every top-level python/ script."""
    scripts = sorted(p.stem for p in (root / "python").glob("*.py"))
    return (*TOP_PACKAGES, *scripts)


def claw_off() -> bool:
    return os.environ.get(CLAW_ENV, "1") == "0"


def gil_enabled() -> bool:
    if sys.version_info >= (3, 13):
        return sys._is_gil_enabled()
    return True   # interpreters before 3.13 always run with the GIL


def is_decorated(mod: object) -> bool:
    """The claw's loader loads every source module once it is on, but injects MARKER (and its checker
    imports) only into the modules it transformed, i.e. the covered ones."""
    spec = getattr(mod, "__spec__", None)
    return type(getattr(spec, "loader", None)).__name__ == LOADER and MARKER in getattr(mod, "__dict__", {})


_covered_names: tuple[str, ...] = ()   # the covered module names, set by activate()
_SEEN: dict[str, str] = {}          # module name -> file, of every transformed module seen in this process


def covered(name: str) -> bool:
    return any(name == n or name.startswith(n + ".") for n in _covered_names)


def decorated() -> list[tuple[str, str]]:
    """(module name, file) of every covered module now in sys.modules that beartype.claw transformed."""
    out: list[tuple[str, str]] = []
    for name, mod in list(sys.modules.items()):
        origin = getattr(getattr(mod, "__spec__", None), "origin", None)
        if covered(name) and is_decorated(mod) and isinstance(origin, str):
            out.append((name, origin))
    return sorted(out)


def snapshot() -> None:
    """Remember the transformed modules now loaded. Tests that import a script and then drop it from
    sys.modules (to import it fresh next time) would otherwise be missing from the record written at exit;
    tests/conftest.py calls this before every test's teardown."""
    _SEEN.update(decorated())


def write_record(record_dir: str) -> None:
    snapshot()
    mods: list[dict[str, str]] = []
    for name, origin in sorted(_SEEN.items()):
        p = Path(origin)
        mods.append({"name": name, "file": str(p),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""})
    rec = {"pid": os.getpid(), "argv": list(sys.argv), "gil_enabled": gil_enabled(), "modules": mods}
    d = Path(record_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{os.getpid()}-{time.monotonic_ns()}.json").write_text(json.dumps(rec), encoding="utf-8")


def activate(root: Path) -> str:
    """Turn the claw on in this process. Returns "off" (CUSTODES_BEARTYPE_CLAW=0), "already" (this process
    turned it on before) or "new". Refuses when a covered module was imported first: it would run unchecked."""
    if claw_off():
        return "off"
    if os.environ.get(ACTIVE_ENV) == str(os.getpid()):
        return "already"
    global _covered_names
    names = claw_packages(root)
    _covered_names = names
    early = sorted(m for m in sys.modules if covered(m))
    if early:
        raise RuntimeError(f"beartype.claw activated after project modules were imported: {early[:10]}")
    from beartype import BeartypeConf
    from beartype.claw import beartype_packages
    # warning_cls_on_decorator_exception=None: a function the claw cannot decorate is an error, not a warning
    # on stderr (which would also change the byte-identical script outputs the suite pins) and not a silently
    # unchecked function. is_pep484_tower=True: an int is accepted where float is annotated (and float or int
    # where complex is), the PEP 484 rule mypy and Pyright apply, so run time and static types agree.
    beartype_packages(names, conf=BeartypeConf(warning_cls_on_decorator_exception=None, is_pep484_tower=True))
    os.environ[ACTIVE_ENV] = str(os.getpid())
    rec = os.environ.get(RECORD_ENV)
    if rec:
        atexit.register(write_record, rec)
    return "new"


SITE = '''\
# generated by tools/beartype_step.py for one pytest run: beartype.claw in every Python subprocess
import os as _os
if _os.environ.get({claw_env!r}, "1") != "0":
    import importlib.util as _u
    _spec = _u.spec_from_file_location("custodes_beartype_claw", {step!r})
    if _spec is not None and _spec.loader is not None:
        import sys as _sys
        _mod = _sys.modules["custodes_beartype_claw"] = _u.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _mod.activate(_mod.Path({root!r}))
'''


def site_dir(root: Path) -> Path:
    """A new temporary directory with the sitecustomize.py above (the caller removes it)."""
    d = Path(tempfile.mkdtemp(prefix="custodes-beartype-site-"))
    (d / "sitecustomize.py").write_text(SITE.format(claw_env=CLAW_ENV, step=str(Path(__file__).resolve()),
                                                    root=str(root)), encoding="utf-8")
    return d


# ---- the step -----------------------------------------------------------------------------------------

class StepError(Exception):
    """pytest could not be run or its output could not be read (exit 2)."""


if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, object]:
        return tomllib.loads(path.read_text(encoding="utf-8"))
else:
    def load_toml(path: Path) -> dict[str, object]:
        raise StepError(f"beartype_step.py needs Python 3.11+ to read {path.name}")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def glob_re(pat: str) -> re.Pattern[str]:
    """A posix glob with `**` (any number of directories) as a regex (as tools/typecheck_step.py)."""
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


def declared_files(root: Path, registry: Path, step_id: str) -> list[str]:
    """The files the registry declares for this step (paths minus exclude), relative posix paths."""
    reg = load_toml(registry)
    entry: dict[str, object] = {}
    steps = reg.get("step")
    for s in cast("list[object]", steps) if isinstance(steps, list) else []:
        if isinstance(s, dict) and cast("dict[str, object]", s).get("id") == step_id:
            entry = cast("dict[str, object]", s)
    scope = entry.get("scope")
    sc = cast("dict[str, object]", scope) if isinstance(scope, dict) else {}

    def strs(v: object) -> list[str]:
        return [str(x) for x in cast("list[object]", v)] if isinstance(v, list) else []
    pats = [glob_re(p) for p in strs(sc.get("paths"))]
    excl = [glob_re(p) for p in strs(sc.get("exclude"))]
    out: set[str] = set()
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if any(r.match(rel) for r in pats) and not any(r.match(rel) for r in excl):
                out.add(rel)
    return sorted(out)


def checkout_path(root: Path, name: str, file: str) -> str:
    """The checkout file a decorated module corresponds to (relative posix path): the file itself when it is
    inside the checkout, else the same relative place in the tree it was copied from (python/ for the scripts
    and custodes_cert, the root for gates and tools)."""
    f = Path(file).resolve()
    try:
        return f.relative_to(root.resolve()).as_posix()
    except ValueError:
        pass
    depth = name.count(".") + (1 if f.name == "__init__.py" else 0)
    rel = f.relative_to(f.parents[depth]).as_posix()
    return rel if name.split(".")[0] in ("gates", "tools") else f"python/{rel}"


def parse_pytest(out: str) -> tuple[int, int, int, int]:
    """(passed, failed, skipped, errors) from pytest's final -q summary line."""
    line = next((ln for ln in reversed(out.splitlines()) if re.search(r"\d+ (passed|failed|error)", ln)), None)
    if line is None:
        raise StepError(f"pytest printed no summary line: {out.strip()[-300:]}")

    def n(word: str) -> int:
        m = re.search(rf"(\d+) {word}", line)
        return int(m.group(1)) if m else 0
    return n("passed"), n("failed"), n("skipped"), n("errors?")


def run_pytest(py: str, root: Path, args: list[str], env: dict[str, str]) -> tuple[list[str], str, int]:
    cmd = [py, "-m", "pytest", *args, "-q"]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, errors="replace", env=env, check=False)
    if r.returncode not in (0, 1):
        raise StepError(f"pytest exited {r.returncode}: {(r.stdout + r.stderr).strip()[-600:]}")
    return cmd, r.stdout + r.stderr, r.returncode


PART_SCHEMA = "custodes.beartype-part/1"


def parts_module() -> ModuleType:
    """tools/pytest_parts.py, by file path (this file is also loaded by file path, by tests/conftest.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("custodes_pytest_parts", ROOT / "tools" / "pytest_parts.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def claw_env(record_dir: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in (CLAW_ENV, ACTIVE_ENV, RECORD_ENV)}
    env[RECORD_ENV] = str(record_dir)
    return env


def read_records(record_dir: Path) -> list[dict[str, object]]:
    return [cast("dict[str, object]", json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(record_dir.glob("*.json"))]


def failure_text(out: str, limit: int = 150) -> list[str]:
    """The failure and error sections of pytest's output (assertion messages and tracebacks), at most `limit` lines,
    so a failure that appears only under load or the claw can be read from the step's log instead of rerun
    (smoke runs of 20 December 2026 printed only the test name). Empty when pytest printed none."""
    lines = out.splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(r"^=+ (FAILURES|ERRORS) =+$", ln)), None)
    if start is None:
        return []
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"^=+ (warnings summary|short test summary info) ", lines[i])),
               len(lines))
    return [ln[:300] for ln in lines[start:end]][:limit]


def run_part(spec: str, out_path: Path) -> int:
    """Run part K of N of the suite under the claw; write counts, command, files and records to out_path."""
    pp = parts_module()
    k, n = pp.parse_part(spec)
    files: list[str] = pp.partition(n, ROOT)[k - 1]
    with tempfile.TemporaryDirectory(prefix="custodes-beartype-part-") as td:
        cmd, out, rc = run_pytest(sys.executable, ROOT, [*files, *SUITE_ARGS[1:]], claw_env(Path(td) / "records"))
        records = read_records(Path(td) / "records")
    passed, failed, skipped, errors = parse_pytest(out)
    doc = {"schema": PART_SCHEMA, "part": k, "parts": n, "files": files, "command": cmd, "exit": rc,
           "pass": passed, "fail": failed, "skipped": skipped, "errors": errors, "records": records,
           "failing": [ln for ln in out.splitlines() if ln.startswith(("FAILED ", "ERROR "))],
           "failure_text": failure_text(out)}
    out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"beartype part {k}/{n}: {len(files)} files: {passed} passed, {failed} failed, {skipped} skipped, "
          f"{errors} errors (exit {rc})")
    for ln in cast("list[str]", doc["failing"]):
        print(f"  {ln}")
    for ln in cast("list[str]", doc["failure_text"]):
        print(f"    | {ln}")
    return 0 if rc == 0 and failed == 0 and errors == 0 else 1


def merge_parts(folder: Path, n: int) -> tuple[list[str], str, int, list[dict[str, object]], list[list[str]]]:
    """(suite command, summary line, exit, records, part commands) from the N part results in `folder`. Refuses
    (StepError) a part that ran other files than the partition gives it now, so together the parts are exactly
    the suite, each file once."""
    pp = parts_module()
    want: list[list[str]] = pp.partition(n, ROOT)
    tot = [0, 0, 0, 0]
    codes: list[int] = []
    records: list[dict[str, object]] = []
    cmds: list[list[str]] = []
    for k in range(1, n + 1):
        p = folder / f"beartype_part{k}.json"
        doc = cast("dict[str, object]", json.loads(p.read_text(encoding="utf-8")))
        if doc.get("schema") != PART_SCHEMA or doc.get("part") != k or doc.get("parts") != n:
            raise StepError(f"{p.name} is not part {k}/{n} of this run")
        if doc.get("files") != want[k - 1]:
            raise StepError(f"{p.name} ran other files than part {k}/{n} of the suite (the partition changed?)")
        for i, key in enumerate(("pass", "fail", "skipped", "errors")):
            tot[i] += int(str(doc.get(key, 0)))
        codes.append(int(str(doc.get("exit", 2))))
        records += cast("list[dict[str, object]]", doc.get("records", []))
        cmds.append([str(x) for x in cast("list[object]", doc.get("command", []))])
    every = sorted(f for part in want for f in part)
    if every != pp.test_files(ROOT):
        raise StepError("the parts do not cover the suite")
    rc = max(codes) if any(codes) else 0
    summary = f"{tot[0]} passed, {tot[1]} failed, {tot[2]} skipped, {tot[3]} errors"
    return [sys.executable, "-m", "pytest", *SUITE_ARGS, "-q"], summary, rc, records, cmds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--result", help="write the tool step result JSON here")
    ap.add_argument("--registry", default=str(ROOT / "steps.toml"), help="the step registry (default steps.toml)")
    ap.add_argument("--part", help="run only part K/N of the suite (with --part-out)")
    ap.add_argument("--part-out", help="write the part's result here")
    ap.add_argument("--from-parts", help="folder holding beartype_part1..N.json of this run")
    ap.add_argument("--parts", type=int, default=6, help="number of parts (default 6)")
    a = ap.parse_args(argv)
    if a.part:
        if not a.part_out:
            print("beartype step: --part needs --part-out", file=sys.stderr)
            return 2
        try:
            return run_part(str(a.part), Path(a.part_out))
        except (StepError, OSError, ValueError) as e:
            print(f"beartype step: could not run part {a.part}: {e}", file=sys.stderr)
            return 2
    if not a.result:
        print("beartype step: --result is required", file=sys.stderr)
        return 2
    py = sys.executable
    t0 = time.monotonic()
    part_cmds: list[list[str]] = []
    try:
        from importlib.metadata import version as dist_version
        ver = dist_version("beartype")
        declared = declared_files(ROOT, Path(a.registry), "beartype")
        folder = Path(a.from_parts) if a.from_parts else None
        have_parts = folder is not None and all((folder / f"beartype_part{k}.json").is_file()
                                                for k in range(1, a.parts + 1))
        with tempfile.TemporaryDirectory(prefix="custodes-beartype-") as td:
            env = claw_env(Path(td) / "records")
            if have_parts:
                assert folder is not None
                cmd, summary_line, rc, records, part_cmds = merge_parts(folder, int(a.parts))
                out = summary_line
            else:
                if folder is not None:
                    print(f"beartype step: part results missing in {folder}: running the whole suite here")
                cmd, out, rc = run_pytest(py, ROOT, SUITE_ARGS, env)
                records = read_records(Path(td) / "records")
            env_off = dict(env, **{CLAW_ENV: "0"})
            env_off.pop(RECORD_ENV)
            _, out_off, rc_off = run_pytest(py, ROOT, [FAULT_TEST], env_off)
    except (StepError, OSError, ValueError) as e:
        print(f"beartype step: could not run: {e}", file=sys.stderr)
        return 2
    passed, failed, skipped, errors = parse_pytest(out)
    files: dict[str, str] = {}
    copies_differing: set[str] = set()
    modules: set[str] = set()
    for rec in records:
        for m in cast("list[dict[str, str]]", rec.get("modules", [])):
            modules.add(m["name"])
            rel = checkout_path(ROOT, m["name"], m["file"])
            cur = ROOT / rel
            if cur.is_file() and sha256(cur) == m["sha256"]:
                files[rel] = m["sha256"]
            else:
                copies_differing.add(f"{m['name']} ({m['file']})")
    main_rec = [r for r in records if any("pytest" in str(x) for x in cast("list[object]", r.get("argv", [])))]
    gil_off = bool(main_rec) and not any(bool(r.get("gil_enabled")) for r in records)
    off_failed = parse_pytest(out_off)[1]
    caught = rc_off == 1 and off_failed > 0
    res: dict[str, object] = {
        "tool": "beartype", "version": ver, "command": cmd,
        **({"part_commands": part_cmds} if part_cmds else {}),
        "scope_actual": {"files": dict(sorted(files.items())), "families": FAMILIES},
        "coverage": {"checked": len(files), "in_scope": len(declared)},
        "result": {"pass": passed, "fail": failed + errors, "skipped": skipped, "exit": rc,
                   "processes": len(records), "modules": len(modules),
                   "copies_differing": sorted(copies_differing)},
        "faults": [{"id": "beartype_claw_off", "caught": caught,
                    "why": f"{FAULT_TEST} with {CLAW_ENV}=0: exit {rc_off}, {off_failed} failed "
                           f"(the claw must be what raises on a wrong-typed call)"}],
        "gil_off": gil_off,
    }
    Path(a.result).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    missing = sorted(set(declared) - set(files))
    extra = sorted(set(files) - set(declared))
    print(f"beartype {ver}: claw decorated {len(files)} checkout files in {len(records)} processes, "
          f"{len(declared)} declared in the registry" + (f"; NOT DECORATED {missing[:5]}" if missing else "")
          + (f"; EXTRA {extra[:5]}" if extra else ""))
    print(f"pytest under the claw: {passed} passed, {failed} failed, {skipped} skipped, {errors} errors (exit {rc}); "
          f"GIL off: {gil_off}; planted fault (claw off) caught: {caught}; {time.monotonic() - t0:.0f} s")
    ok = rc == 0 and failed == 0 and errors == 0 and caught and gil_off
    print(f"beartype: PASS={passed} FAIL={failed + errors}")
    for ln in out.splitlines():   # name every failing test, so a failure in the log can be traced and audited
        if ln.startswith(("FAILED ", "ERROR ")):
            print(f"  {ln}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
