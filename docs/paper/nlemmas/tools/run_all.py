"""Run every verification check of the n-lemmas paper in parallel and print one summary table.

Usage: python3 tools/run_all.py [--jobs N] [--lean-jobs K]      (from docs/paper/nlemmas)

Jobs:
  - every check script (git-tracked .py outside src/, cheatsheet/, tools/, and the helper modules), plain and under
    beartype (tools/bt_run.py); a job passes when it exits 0 and, if it prints a PASS/FAIL line, FAIL is 0;
  - mypy and Pyright over all scripts (0 errors);
  - every Lean file (exit 0, no error lines, every `#print axioms` ⊆ {propext, Classical.choice, Quot.sound});
  - the SageMath scripts under the Sage interpreter (skipped, and reported, if Sage is not installed);
  - the bibliography checks (check_bib.py, check_refs.py).
Lean jobs use a lot of memory, so at most --lean-jobs of them run at once; everything else fills the remaining slots.
Exit 0 iff every job passes; then verify_stamp.json records the pass for docs/paper_standard/verify_gate.py.
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(ROOT)))
LEAN_DIR = os.path.join(REPO, "canonicalization", "lean")
SAGE_BIN = "/opt/miniforge/envs/sage/bin"
STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
HELPERS = {"falsify/hypothesis/nl_core.py", "falsify/hypothesis/props_sec2.py", "falsify/hypothesis/props_oy.py",
           "falsify/hypothesis/props_appc.py", "falsify/z3/zcommon.py",
           "falsify/cadabra/cdbcommon.py", "falsify/crosshair/helpers.py"}
PASSLINE = re.compile(r"PASS\s*[=:]?\s*(\d+)\s*/?\s*,?\s*FAIL\s*[=:]?\s*(\d+)")


@dataclass
class Job:
    name: str
    cmd: list[str]
    cwd: str
    kind: str            # "py", "lean", "static", "bib"
    env: dict[str, str] | None = None


@dataclass
class Result:
    job: Job
    ok: bool
    summary: str
    seconds: float
    tail: str


def tracked(pattern: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = [f for f in out.split() if f]
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", pattern], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout
    return sorted(set(files) | {f for f in untracked.split() if f})


def scripts() -> list[str]:
    return [f for f in tracked("*.py")
            if not f.startswith(("src/", "cheatsheet/", "tools/")) and f not in HELPERS and "/__pycache__/" not in f]


def judge_py(rc: int, out: str) -> tuple[bool, str]:
    lines = [m for m in PASSLINE.finditer(out)]
    if lines:
        p, f = int(lines[-1].group(1)), int(lines[-1].group(2))
        return rc == 0 and f == 0, f"PASS {p} / FAIL {f} (rc {rc})"
    return rc == 0, f"rc {rc} (no PASS line)"


def judge_lean(rc: int, out: str) -> tuple[bool, str]:
    errors = [ln for ln in out.splitlines() if re.search(r":\d+:\d+: error", ln)]
    printed = re.findall(r"depends on axioms: \[([^\]]*)\]", out)
    bad = [a for a in printed if not {x.strip() for x in a.split(",") if x.strip()} <= STD_AXIOMS]
    nonax = len(re.findall(r"does not depend on any axioms", out))
    ok = rc == 0 and not errors and not bad and "sorryAx" not in out
    return ok, f"{len(printed) + nonax} printed, {len(bad)} non-standard, {len(errors)} errors (rc {rc})"


def judge_static(rc: int, out: str) -> tuple[bool, str]:
    last = [ln for ln in out.strip().splitlines() if ln.strip()]
    return rc == 0, (last[-1] if last else f"rc {rc}")


def run(job: Job, sem: threading.Semaphore | None) -> Result:
    t0 = time.time()
    if sem is not None:
        sem.acquire()
    try:
        env = dict(os.environ)
        if job.env:
            env.update(job.env)
        p = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, text=True, env=env, timeout=3600)
        out = p.stdout + p.stderr
        rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT", -9
    finally:
        if sem is not None:
            sem.release()
    judge = {"py": judge_py, "lean": judge_lean, "static": judge_static, "bib": judge_py}[job.kind]
    ok, summary = judge(rc, out)
    return Result(job, ok, summary, time.time() - t0, "\n".join(out.strip().splitlines()[-6:]))


def build_jobs() -> list[Job]:
    jobs: list[Job] = []
    bt = os.path.join(ROOT, "tools", "bt_run.py")
    sage_ok = os.path.exists(os.path.join(SAGE_BIN, "sage"))
    for f in scripts():
        d, b = os.path.split(os.path.join(ROOT, f))
        if f.startswith("falsify/sage/"):
            if not sage_ok:
                continue
            env = {"PATH": SAGE_BIN + ":" + os.environ.get("PATH", "")}
            jobs.append(Job(f, [os.path.join(SAGE_BIN, "python"), b], d, "py", env))
            jobs.append(Job(f + " [beartype]", [os.path.join(SAGE_BIN, "python"), bt, b], d, "py", env))
        else:
            jobs.append(Job(f, [sys.executable, b], d, "py"))
            jobs.append(Job(f + " [beartype]", [sys.executable, bt, b], d, "py"))
    allpy = [f for f in tracked("*.py") if not f.startswith(("src/", "cheatsheet/")) and "/__pycache__/" not in f]
    jobs.append(Job("mypy (all scripts)", ["mypy", "--ignore-missing-imports", "--follow-imports=silent", *allpy], ROOT, "static"))
    jobs.append(Job("pyright (all scripts)", ["pyright", *allpy], ROOT, "static"))
    for f in tracked("*.lean"):
        jobs.append(Job(f, ["lake", "env", "lean", os.path.relpath(os.path.join(ROOT, f), LEAN_DIR)], LEAN_DIR, "lean",
                        {"PATH": os.path.expanduser("~/.elan/bin") + ":" + os.environ.get("PATH", "")}))
    jobs.append(Job("check_bib.py", [sys.executable, os.path.join(ROOT, "tools", "check_bib.py")], ROOT, "bib"))
    jobs.append(Job("check_refs.py", [sys.executable, os.path.join(REPO, "docs", "paper_standard", "check_refs.py"), "references.bib"], ROOT, "bib"))
    if not sage_ok:
        print("note: SageMath not installed; falsify/sage/ skipped")
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--lean-jobs", type=int, default=3)
    a = ap.parse_args()
    jobs = build_jobs()
    lean_sem = threading.Semaphore(a.lean_jobs)
    # longest first: Lean files, then everything else
    jobs.sort(key=lambda j: (j.kind != "lean", j.kind != "static"))
    print(f"{len(jobs)} jobs on {a.jobs} workers (at most {a.lean_jobs} Lean at once)", flush=True)
    results: list[Result] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run, j, lean_sem if j.kind == "lean" else None) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            results.append(r)
            print(f"{'PASS' if r.ok else 'FAIL'}  {r.seconds:7.1f}s  {r.job.name}: {r.summary}", flush=True)
    bad = [r for r in results if not r.ok]
    for r in bad:
        print(f"\n--- FAILED: {r.job.name}\n{r.tail}")
    print(f"\n{len(results) - len(bad)} of {len(results)} jobs passed in {time.time() - t0:.0f}s")
    print(f"PASS {len(results) - len(bad)} / FAIL {len(bad)}")
    if not bad:  # record the full pass for the verification gate (docs/paper_standard/verify_gate.py)
        subprocess.run([sys.executable, os.path.join(REPO, "docs", "paper_standard", "verify_gate.py"),
                        "--stamp", ROOT, str(len(results))], check=True)
        print(f"wrote {os.path.join(ROOT, 'verify_stamp.json')}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
