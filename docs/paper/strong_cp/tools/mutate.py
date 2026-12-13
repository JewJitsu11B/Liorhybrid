"""Mutation testing of a check script with mutmut's operators, applied to the WHOLE module.

mutmut 3 only mutates code inside functions (it routes calls through trampolines), but most checks of this paper
run at module level. This driver takes mutmut's own mutation list (mutmut.mutation.file_mutation.create_mutations,
the same operators `mutmut run` uses, including module-level nodes), writes each mutant as a complete copy of the
script into a scratch directory, runs it, and classifies it:

  killed    exit status != 0 (a check FAILed, or the mutant crashed, e.g. on the 4 GiB memory cap), or the run timed out
  survived  exit status 0: every check still PASSes although the computation was changed. A survivor is
            further split by comparing its standard output with the unmutated script's:
              output  the printed text differs (a label, a printed value or a count changed; the paper cites the
                      printed lines, so the mutant is caught by the byte-identical output rule)
              silent  the printed text is byte-identical: the mutant is invisible, and must be killed by a stronger
                      check or justified as equivalent

Usage: python3 tools/mutate.py <script.py> [--python EXE] [--sample N] [--seed S] [--timeout SEC] [--jobs J]
       [--scratch DIR] [--root DIR]
--sample N tests a seeded random sample of N mutants (default: all). Prints every survivor with its location and
the mutated source line, then `MUTANTS n KILLED k SURVIVED s TIMEOUT t SCORE p%`. Always run on a scratch copy
(the default scratch directory is a fresh temporary directory; the script itself is never modified).
"""
from __future__ import annotations

import argparse
import os
import random
import resource
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import libcst as cst
from mutmut.mutation.file_mutation import create_mutations, deep_replace


@dataclass
class Outcome:
    idx: int
    line: int
    status: str        # killed / survived / timeout
    before: str
    after: str
    stdout: str = ""


def render(module: cst.Module, original: cst.CSTNode, mutated: cst.CSTNode) -> str:
    new = deep_replace(module, original, mutated)
    assert isinstance(new, cst.Module)
    return new.code


MEM_LIMIT = 4 * 1024**3   # address-space cap per mutant: a mutant that blows up fails with MemoryError (killed)


def _cap_memory() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))


def run_one(idx: int, code: str, line: int, before: str, script: str, src_dir: str, scratch: str, python: str,
            timeout: int) -> Outcome:
    top = os.path.join(scratch, f"m{idx}")
    d = os.path.join(top, os.path.relpath(os.path.dirname(script), src_dir))
    shutil.copytree(src_dir, top, ignore=shutil.ignore_patterns("mutants", "__pycache__", ".mypy_cache", ".hypothesis", ".git", "*.pdf", "*.aux", "*.log"))
    target = os.path.join(d, os.path.basename(script))
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(code)
    after = code.splitlines()[line - 1] if 0 < line <= len(code.splitlines()) else ""
    try:
        r = subprocess.run([python, os.path.basename(script)], cwd=d, capture_output=True, text=True, timeout=timeout,
                           preexec_fn=_cap_memory)
        status = "survived" if r.returncode == 0 else "killed"
        out = r.stdout
    except subprocess.TimeoutExpired:
        status = "timeout"; out = ""
    shutil.rmtree(top, ignore_errors=True)
    return Outcome(idx, line, status, before.strip(), after.strip(), out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--scratch", default="")
    ap.add_argument("--root", default="", help="directory to copy for each mutant (default: the script's own)")
    a = ap.parse_args()
    script = os.path.abspath(a.script)
    src_dir = os.path.abspath(a.root) if a.root else os.path.dirname(script)
    code = open(script, encoding="utf-8").read()
    scratch = a.scratch or tempfile.mkdtemp(prefix="mut_")
    with open(os.path.join(scratch, "setup.cfg"), "w", encoding="utf-8") as fh:  # mutmut reads its config from cwd
        fh.write("[mutmut]\nsource_paths=.\n")
    os.chdir(scratch)
    module, mutations, _, _ = create_mutations(script, code)
    base = run_one(-1, code, 0, "", script, src_dir, scratch, a.python, a.timeout)
    if base.status != "survived":
        print(f"BASELINE FAILS ({base.status}): the unmutated script does not exit 0 under {a.python}; aborting")
        sys.exit(2)
    idxs = list(range(len(mutations)))
    if a.sample and a.sample < len(idxs):
        idxs = sorted(random.Random(a.seed).sample(idxs, a.sample))
    lines = code.splitlines()
    jobs: list[tuple[int, str, int, str]] = []
    for i in idxs:
        m = mutations[i]
        ln = m.source_span.start_line if m.source_span else 0
        jobs.append((i, render(module, m.original_node, m.mutated_node), ln, lines[ln - 1] if ln else ""))
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        outs = list(ex.map(lambda j: run_one(j[0], j[1], j[2], j[3], script, src_dir, scratch, a.python, a.timeout), jobs))
    surv = [o for o in outs if o.status == "survived"]
    silent = [o for o in surv if o.stdout == base.stdout]
    for o in surv:
        kind = "silent" if o.stdout == base.stdout else "output"
        print(f"SURVIVED [{kind}] #{o.idx} line {o.line}\n   - {o.before}\n   + {o.after}")
    k = sum(1 for o in outs if o.status == "killed")
    t = sum(1 for o in outs if o.status == "timeout")
    n = len(outs)
    score = 100.0 * (k + t) / n if n else 100.0
    print(f"{os.path.basename(script)}: of {len(mutations)} mutants tested {n}"
          + (f" (seeded sample, seed {a.seed})" if a.sample and a.sample < len(mutations) else " (all)"))
    print(f"MUTANTS {n} KILLED {k} SURVIVED {len(surv)} TIMEOUT {t} SCORE {score:.1f}%")
    so = 100.0 * (n - len(silent)) / n if n else 100.0
    print(f"SURVIVORS: OUTPUT {len(surv) - len(silent)} SILENT {len(silent)}"
          f"  (score counting output changes as caught: {so:.1f}%)")


if __name__ == "__main__":
    main()
