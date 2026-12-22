"""Mutation testing tool step (steps.toml id `mutmut`).

Usage: python tools/mutmut_step.py --result FILE [--jobs N] [--stage DIR [--incremental]] [--no-fault] [--only GLOB ...]

Stage (v0.1.8.2): each run stages into a private folder made for it beside its result file
(<result dir>/mutmut-stage-<unique>/, with stage/ and stage_fault/ inside), deleted when the step ends. The
shared ~/.cache/custodes-mutmut/stage is gone: two runs staging into it at once overwrote each other's tree and
results (19 Dec 2026 release: 452 killed of 2,276, most "not checked", planted fault missed; 2,407 killed on 18
Dec). --stage DIR names a folder to keep (needed by --incremental); it is never deleted.

ERROR, not FAIL, when the run says nothing about the tests: when more than half of the selected mutants (or of
the planted run's) are "not checked", or the stage cannot be made or read, the step exits 2 and names the cause
(full disk, a stage another process changed, killed workers). A FAIL is kept for surviving mutants of a run that
did check them.

--only limits the run to the mutants matching the globs (mutmut names, e.g. 'custodes_cert.schema.*');
scope_actual.files and coverage then hold only the files and mutants those globs select. The planted
fault compares against gates.g8_scope, so a subset that leaves it out cannot catch the fault.

Runs tools/mutmut_run.sh (mutmut over python/custodes_cert and gates/, in a staged tree; config in
pyproject.toml [tool.mutmut]) and writes the tool step result JSON (docs/plans/ALL_GREEN_PLAN.md, "Tool step
result format") to FILE.

scope_actual.files is the set of files mutmut itself mutated: one `<file>.meta` per mutated file in the
stage's mutants/ tree, mapped back to the checkout path, each with the sha256 of the checkout file. A staged
file whose bytes differ from the checkout's is a failure (the run tested something else).

Every mutant is one of: killed (a test failed, or it timed out or crashed: the suite noticed), equivalent
(listed in tools/mutmut_equivalent.toml, and its diff there is still exactly the diff mutmut shows for that
id: a stale entry counts for nothing), or a survivor (survived, no tests, suspicious, not checked, skipped).
coverage = {checked: killed + equivalent, in_scope: all mutants}; result pass only when survivors == 0.

faults[0] is the planted check: a second stage with one real assertion deleted from a mutation test
(PLANT_FILE, PLANT_LINE), run on the mutants of one function only (PLANT_GLOB); it is caught when some
mutant killed in the real run survives in the planted one, and that function's kill count drops. --no-fault skips it (the fault is then reported as not caught, and the step fails).

--incremental keeps the stage's earlier results (only with --stage; only valid when no source file changed
since; the default is a fresh run). Exit: 0 every mutant killed or equivalent and the fault caught, 1 otherwise,
2 could not run."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

if sys.version_info >= (3, 11):
    import tomllib

    def load_toml(path: Path) -> dict[str, object]:
        return tomllib.loads(path.read_text(encoding="utf-8"))
else:
    def load_toml(path: Path) -> dict[str, object]:
        raise SystemExit(f"mutmut_step.py needs Python 3.11+ to read {path.name}")

ROOT = Path(__file__).resolve().parent.parent
EQUIV = ROOT / "tools" / "mutmut_equivalent.toml"
NOT_CHECKED = "not checked"
NOT_CHECKED_SHARE = 0.5   # above this share of "not checked" mutants a run is unusable: ERROR, never FAIL
# staged top-level folder -> checkout folder
STAGED = {"custodes_cert": "python/custodes_cert", "gates": "gates"}

KILLED = {"killed", "timeout", "segfault", "caught by type check"}
SURVIVOR = {"survived", "no tests", "suspicious", "not checked", "skipped"}

# The planted fault: one assertion of tests/test_mut_g8_scope.py deleted. It is the only test that pins the
# exact text of match()'s refusal below Python 3.13, so the mutants that rewrite that text must then survive.
# (The first anchor, the coverage message, stopped working once test_mut_g8_gate.py pinned it as well: a
# planted fault has to sit on an assertion that is the sole killer of some mutant.)
PLANT_FILE = "tests/test_mut_g8_scope.py"
PLANT_LINE = ("    assert str(ei.value) == \"pattern 'gates/**' needs PurePosixPath.full_match (Python 3.13+)\""
              "   # PLANTED-FAULT ANCHOR")
PLANT_GLOB = "gates.g8_scope.x_match__mutmut_*"


class StepError(Exception):
    """mutmut could not be run or its output could not be read (exit 2)."""


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def version(py: str) -> str:
    r = subprocess.run([py, "-m", "mutmut", "--version"], capture_output=True, text=True, check=False)
    m = re.search(r"version (\d[\w.]*)", r.stdout + r.stderr)
    if r.returncode != 0 or m is None:
        raise StepError(f"mutmut --version failed: {(r.stdout + r.stderr).strip()[:200]}")
    return m.group(1)


def gil_off_in_mutmut(py: str) -> bool:
    """The GIL state after mutmut and its native dependencies are imported, in a fresh process."""
    code = ("import sys, mutmut.__main__, libcst, coverage, setproctitle; "
            "print(sys._is_gil_enabled())")
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, check=False)
    return r.returncode == 0 and r.stdout.strip() == "False"


def run_stage(stage: Path, jobs: int, fresh: bool, globs: list[str], plant: str | None) -> tuple[list[str], int, str]:
    cmd = ["bash", str(ROOT / "tools" / "mutmut_run.sh"), "--stage", str(stage), "--jobs", str(jobs)]
    if fresh:
        cmd.append("--fresh")
    if plant is not None:
        cmd += ["--plant-delete", plant]
    cmd += globs
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors="replace", check=False)
    tail = (r.stdout + r.stderr).strip().splitlines()
    summary = next((ln for ln in reversed(tail) if ln.startswith("wall_s=")), "")
    if not (stage / "results.txt").is_file():
        raise StepError(f"mutmut wrote no results (exit {r.returncode}): {' | '.join(tail[-5:])[:600]}")
    return cmd, r.returncode, summary


def selected(name: str, globs: list[str]) -> bool:
    return not globs or any(fnmatch.fnmatchcase(name, g) for g in globs)


def statuses(stage: Path, globs: list[str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (stage / "results.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s+(\S+__mutmut_\d+): (.+)$", line)
        if m and selected(m.group(1), globs or []):
            out[m.group(1)] = m.group(2).strip()
    if not out:
        raise StepError(f"no selected mutant lines in {stage / 'results.txt'}")
    unknown = sorted({s for s in out.values() if s not in KILLED | SURVIVOR})
    if unknown:
        raise StepError(f"unknown mutant status(es) {unknown}")
    return out


def mutated_files(stage: Path, modules: set[str] | None = None) -> dict[str, str]:
    """checkout path -> sha256, for every file mutmut mutated (has a .meta in the stage's mutants/);
    with `modules`, only the files of those modules (dotted names, as mutmut prefixes its mutants)."""
    files: dict[str, str] = {}
    for meta in sorted((stage / "mutants").rglob("*.py.meta")):
        staged_rel = meta.relative_to(stage / "mutants").as_posix()[: -len(".meta")]
        top, _, rest = staged_rel.partition("/")
        if top not in STAGED:
            raise StepError(f"mutmut mutated {staged_rel}, outside the staged scope")
        dotted = staged_rel[: -len(".py")].replace("/", ".").removesuffix(".__init__")
        if modules is not None and dotted not in modules:
            continue
        rel = f"{STAGED[top]}/{rest}"
        src = ROOT / rel
        if not src.is_file():
            raise StepError(f"mutated file {rel} is not in the checkout")
        h = sha256(src)
        if sha256(stage / staged_rel) != h:
            raise StepError(f"staged {staged_rel} differs from the checkout's {rel}: the run is stale")
        files[rel] = h
    if not files:
        raise StepError("mutmut mutated no file")
    return files


def mutant_diff(stage: Path, py: str, name: str) -> str:
    """The changed lines mutmut shows for a mutant, whitespace-normalised: its stable description."""
    r = subprocess.run([py, "-m", "mutmut", "show", name], cwd=stage, capture_output=True, text=True,
                       errors="replace", check=False)
    lines = [ln for ln in r.stdout.splitlines() if re.match(r"^[-+](?![-+])", ln)]
    return "\n".join(ln[0] + " " + " ".join(ln[1:].split()) for ln in lines)


def equivalents(stage: Path, py: str, survivors: set[str], globs: list[str]) -> tuple[set[str], list[str]]:
    """(listed mutants that still survive with exactly the listed diff, problems with the list).
    Entries outside the selected globs are not judged (that run did not test them)."""
    if not EQUIV.is_file():
        return set(), []
    raw: object = load_toml(EQUIV).get("mutant", [])
    entries: list[object] = list(cast("list[object]", raw)) if isinstance(raw, list) else []
    good: set[str] = set()
    probs: list[str] = []
    for e in entries:
        ent: dict[str, object] = cast("dict[str, object]", e) if isinstance(e, dict) else {}
        mid, diff, reason = str(ent.get("id", "")), str(ent.get("diff", "")), str(ent.get("reason", ""))
        if not mid or not diff.strip() or len(reason.strip()) < 20:
            probs.append(f"equivalent entry {mid or '?'}: needs id, diff and a reason of 20+ characters")
            continue
        if not selected(mid, globs):
            continue
        if mid not in survivors:
            probs.append(f"equivalent entry {mid} is not a surviving mutant (stale or already killed)")
            continue
        want = "\n".join(ln[0] + " " + " ".join(ln[1:].split()) for ln in diff.strip().splitlines() if ln.strip())
        if mutant_diff(stage, py, mid) != want:
            probs.append(f"equivalent entry {mid}: its diff no longer matches the mutant (ids shifted)")
            continue
        good.add(mid)
    return good, probs


def module_of(name: str) -> str:
    return name.split(".x_")[0].split(".xǁ")[0]


def table(st: dict[str, str], equiv: set[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for n, s in st.items():
        row = out.setdefault(module_of(n), {"mutants": 0, "killed": 0, "equivalent": 0, "survived": 0})
        row["mutants"] += 1
        if s in KILLED:
            row["killed"] += 1
        elif n in equiv:
            row["equivalent"] += 1
        else:
            row["survived"] += 1
    return dict(sorted(out.items()))


def unusable(st: dict[str, str], what: str) -> None:
    """Raise StepError (ERROR) when most mutants of a run were never checked: such a run says nothing about the
    tests, so it must not read as surviving mutants (FAIL)."""
    n = sum(1 for s in st.values() if s == NOT_CHECKED)
    if st and n > NOT_CHECKED_SHARE * len(st):
        raise StepError(f"{what}: {n} of {len(st)} mutants not checked, so the run is unusable, not a test result "
                        f"(likely a full disk, a stage another process changed, or killed workers)")


def private_stage(result: Path) -> Path:
    """A folder for this run's stages, beside its result file and named uniquely; never shared."""
    import tempfile
    result.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="mutmut-stage-", dir=result.parent))


def planted_fault(py: str, jobs: int, real: dict[str, str], fault_stage: Path) -> dict[str, object]:
    fid = "mutmut_deleted_assertion"
    _, _, summary = run_stage(fault_stage, jobs, True, [PLANT_GLOB], f"{PLANT_FILE}:{PLANT_LINE}")
    # only the planted glob's mutants were run in this stage: the rest of its tens of thousands are "not checked" by
    # design, so judging the run by all of them called every planted run unusable (19 Dec 2026 release: 58,133 of
    # 58,145 "not checked", the step exited 2 and wrote no result)
    planted = statuses(fault_stage, [PLANT_GLOB])
    unusable(planted, "planted run")
    mods = {k: v for k, v in planted.items() if re.fullmatch(PLANT_GLOB.replace(".", r"\.").replace("*", ".*"), k)}
    flipped = sorted(k for k, v in mods.items() if v in SURVIVOR and real.get(k) in KILLED)
    k_real = sum(1 for k in mods if real.get(k) in KILLED)
    k_plant = sum(1 for v in mods.values() if v in KILLED)
    caught = bool(flipped) and k_plant < k_real
    return {"id": fid, "caught": caught,
            "why": f"deleted `{PLANT_LINE.strip()}` from {PLANT_FILE}: {PLANT_GLOB} killed {k_real} of "
                   f"{len(mods)} before, {k_plant} after; now surviving: {', '.join(flipped) or 'none'} "
                   f"({summary})"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--result", required=True, help="write the tool step result JSON here")
    ap.add_argument("--jobs", type=int, default=4, help="mutant workers (default 4)")
    ap.add_argument("--stage", help="stage in this folder and keep it (default: a private folder, deleted)")
    ap.add_argument("--incremental", action="store_true", help="reuse the stage's earlier results (needs --stage)")
    ap.add_argument("--no-fault", action="store_true", help="skip the planted check (the step then fails)")
    ap.add_argument("--only", nargs="+", default=[], metavar="GLOB",
                    help="run only the mutants matching these mutmut name globs")
    a = ap.parse_args(argv)
    if a.incremental and not a.stage:
        print("mutmut step: --incremental needs --stage (a private stage starts empty)", file=sys.stderr)
        return 2
    globs: list[str] = list(a.only)
    py = sys.executable
    gil = getattr(sys, "_is_gil_enabled", None)
    t0 = time.monotonic()
    import shutil
    work: Path | None = None
    try:
        if a.stage:
            stage = Path(a.stage).resolve()
            fault_stage = stage.parent / f"{stage.name}_fault"
        else:
            work = private_stage(Path(a.result).resolve())
            stage, fault_stage = work / "stage", work / "stage_fault"
        ver = version(py)
        gil_off = (not bool(gil()) if callable(gil) else False) and gil_off_in_mutmut(py)
        cmd, rc, summary = run_stage(stage, a.jobs, not a.incremental, globs, None)
        st = statuses(stage, globs)
        unusable(st, "mutation run")
        files = mutated_files(stage, {module_of(n) for n in st} if globs else None)
        surv = {n for n, s in st.items() if s in SURVIVOR}
        equiv, eprobs = equivalents(stage, py, surv, globs)
        fault = {"id": "mutmut_deleted_assertion", "caught": False, "why": "skipped (--no-fault)"} \
            if a.no_fault else planted_fault(py, a.jobs, st, fault_stage)
    except (StepError, OSError) as e:
        print(f"mutmut step: could not run: {e}", file=sys.stderr)
        return 2
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
    killed = sum(1 for s in st.values() if s in KILLED)
    survivors = sorted(surv - equiv)
    per_module = table(st, equiv)
    ok = not survivors and not eprobs and bool(fault["caught"])
    res: dict[str, object] = {
        "tool": "mutmut", "version": ver, "command": cmd,
        "scope_actual": {"files": files, "families": ["mutation"]},
        "coverage": {"checked": killed + len(equiv), "in_scope": len(st)},
        "result": {"pass": killed + len(equiv), "fail": len(survivors), "exit": 0 if ok else 1,
                   "killed": killed, "equivalent": len(equiv), "survivors": survivors[:200],
                   "equivalent_list_problems": eprobs, "per_module": per_module, "run": summary},
        "faults": [fault],
        "config": {"pyproject.toml": sha256(ROOT / "pyproject.toml"),
                   "tools/mutmut_equivalent.toml": sha256(EQUIV) if EQUIV.is_file() else None},
        "gil_off": gil_off,
    }
    Path(a.result).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"mutmut {ver}: {len(files)} files mutated, {len(st)} mutants: {killed} killed, {len(equiv)} equivalent, "
          f"{len(survivors)} surviving; planted fault caught: {fault['caught']}; mutmut exit {rc}; "
          f"{time.monotonic() - t0:.0f} s")
    for mod, row in per_module.items():
        print(f"  {mod:32} {row['mutants']:6} mutants {row['killed']:6} killed {row['equivalent']:4} equivalent "
              f"{row['survived']:6} surviving")
    for p in eprobs:
        print(f"  equivalent list: {p}")
    print(f"mutmut: PASS={killed + len(equiv)} FAIL={len(survivors)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
