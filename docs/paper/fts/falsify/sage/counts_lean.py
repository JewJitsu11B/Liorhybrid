"""Second count of the Lean library figures printed in "Machine verification" (Matrix p. 19, Category p. 17-18).

Printed: "library CalChecks, 1029 theorems and lemmas in source, of which 589 are the Category modules
CalChecks/Category/{Closure, Hyperbolic, Galois, Monoidal, Wedge, Holonomy, Bell, Necessity, Observers, PlanesReps,
HolonomyPaths, Common, Transpose, CausalPaths}.lean".
Counted here at the committed revision (git HEAD, read-only, so that concurrent edits do not move the numbers):
`theorem` / `lemma` declarations outside comments, by a regular expression (an independent method from whatever
produced the printed figures). The 1029 is reproduced only when the CalChecks/StrongCP modules (imported by
CalChecks.lean) are excluded; that discrepancy is recorded in FINDINGS.md and confirmed by a check below.
Run: python3 counts_lean.py   (from this folder; needs git)
"""
import os
import re
import subprocess
import sys

PASS = 0
FAIL = 0
EXPECTED_CHECKS: int = 11   # checks before the count check, the self-test included
HERE = os.path.dirname(os.path.abspath(__file__)) if os.path.basename(__file__) == "counts_lean.py" else os.getcwd()
ROOT = subprocess.run(["git", "-C", HERE, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
PRINTED_MODULES = ["Closure", "Hyperbolic", "Galois", "Monoidal", "Wedge", "Holonomy", "Bell", "Necessity", "Observers",
                   "PlanesReps", "HolonomyPaths", "Common", "Transpose", "CausalPaths"]
DECL = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|nonrec\s+|noncomputable\s+)*(?:theorem|lemma)\s", re.M)


def record(cond: bool, msg: str, tally: list[int]) -> str:
    """Count one claim in tally = [passes, fails]; return the line to print ("" for a pass)."""
    if cond:
        tally[0] += 1
        return ""
    tally[1] += 1
    return "FAIL: " + msg


def exit_code(fails: int) -> int:
    return 0 if fails == 0 else 1


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    t = [PASS, FAIL]
    line = record(cond, msg, t)
    PASS, FAIL = t
    if line:
        print(line)


def harness_selftest() -> bool:
    t = [0, 0]
    lines = [record(c, m, t) for c, m in ((True, "a"), (False, "b"), (True, "c"), (False, "d"))]
    return [t, lines, [exit_code(0), exit_code(1), exit_code(3)]] == [[2, 2], ["", "FAIL: b", "", "FAIL: d"], [0, 1, 1]]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True, check=True).stdout


def count_decls(src: str) -> int:
    src = re.sub(r"/-.*?-/", "", src, flags=re.S)
    src = re.sub(r"--[^\n]*", "", src)
    return len(DECL.findall(src))


def main() -> None:
    files = [f for f in git("ls-tree", "-r", "--name-only", "HEAD", "canonicalization/lean/CalChecks").split()
             if f.endswith(".lean")]
    counts = {f: count_decls(git("show", "HEAD:" + f)) for f in files}
    cat = {f: n for f, n in counts.items() if "/Category/" in f}
    strong = {f: n for f, n in counts.items() if "/StrongCP/" in f}
    total = sum(counts.values())
    mods = sorted(os.path.basename(f)[:-5] for f in cat)
    check(mods == sorted(PRINTED_MODULES), "the Category modules are exactly the 14 printed ones")
    check(sum(cat.values()) == 589, f"589 theorems/lemmas in the Category modules (got {sum(cat.values())})")
    check(total - sum(strong.values()) == 1029, "1029 = all CalChecks declarations minus the StrongCP modules")
    imports = git("show", "HEAD:canonicalization/lean/CalChecks.lean")
    check("import CalChecks.StrongCP" in imports, "CalChecks.lean imports the StrongCP modules (they are part of the library)")
    check(total != 1029, f"finding confirmed: the library CalChecks has {total} declarations in source, not 1029")
    check(total == 1174, "the whole library has 1174 = 1029 + 145 (StrongCP) theorems/lemmas [1/2]")
    check(sum(strong.values()) == 145, "the whole library has 1174 = 1029 + 145 (StrongCP) theorems/lemmas [2/2]")
    sample = "theorem a : True := trivial\n/- theorem b\n lemma c -/\n-- theorem d\n  lemma e : True := trivial\nprivate theorem f : True"
    check(count_decls(sample) == 3, "the declaration counter skips block and line comments (synthetic source: 3 of 6)")
    # negative controls: perturbed figures must be rejected
    check(sum(cat.values()) != 590, "negative control: 590 Category declarations rejected")
    check(total - sum(strong.values()) != 1030, "negative control: 1030 rejected")
    print(f"total {total}, Category {sum(cat.values())}, StrongCP {sum(strong.values())}")
    check(harness_selftest(), "harness self-test")
    check(PASS + FAIL == EXPECTED_CHECKS, f"{EXPECTED_CHECKS} checks were run")
    print(f"PASS {PASS} / FAIL {FAIL}")
    sys.exit(exit_code(FAIL))


if __name__ in ("__main__", "sage.all"):
    main()
