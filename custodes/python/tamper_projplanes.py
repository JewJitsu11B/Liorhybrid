#!/usr/bin/env python3
"""Planted-error tests for the ℂP² and ℍP² certificates (run by hand after a build; not a G6 check,
because it runs Lean). Each case is a small Lean file that imports the built modules and claims a
check on corrupted data (or a wrong value); the kernel must reject it, with an error raised by the
decision procedure at that line. Controls (uncorrupted) must be accepted. Then the independent Python
checks are run on corrupted copies of the Lean sources and must report FAIL.

Run from anywhere: python3 custodes/python/tamper_projplanes.py   (cases run one at a time; peak
memory about 6 GB). Prints PASS/FAIL counts.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN = ROOT / "lean"
ENV = dict(os.environ, PATH=f"{Path.home()}/.elan/bin:" + os.environ.get("PATH", ""))
PASS = FAIL = 0


def ok(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS:", msg)
    else:
        FAIL += 1
        print("FAIL:", msg)


HP2 = "import Custodes.Topology.HP2\nopen Custodes.Sparse Custodes.HP2\n"
CP2 = "import Custodes.Topology.CP2\nopen Custodes.Cert Custodes.CP2\nset_option maxRecDepth 1000000\n"

CASES = [
    # (name, header, body, expect_accept)
    ("HP2 control: F is a cycle", HP2, "example : cycleCheck F 13 = true := by decide +kernel", True),
    ("HP2: one facet coefficient of F negated", HP2,
     "example : cycleCheck (F.set 0 ((F.head!).1, -(F.head!).2)) 13 = true := by decide +kernel", False),
    ("HP2: one facet dropped from F", HP2, "example : cycleCheck F.tail 13 = true := by decide +kernel", False),
    ("HP2 control: cocycle on chunk 0", HP2,
     "example : cocycleCheck (F0.map Prod.fst) x4 4 = true := by decide +kernel", True),
    ("HP2: one value of x4 changed by +1", HP2,
     "example : cocycleCheck (F0.map Prod.fst) (x4.set 0 ((x4.head!).1, (x4.head!).2 + 1)) 4 = true := "
     "by decide +kernel", False),
    ("HP2: z4 coefficient negated", HP2,
     "example : cycleCheck (z4.set 0 ((z4.head!).1, -(z4.head!).2)) 5 = true := by decide +kernel", False),
    ("HP2: wrong pairing claimed (2)", HP2, "example : pair x4 z4 = 2 := by decide +kernel", False),
    ("HP2: wrong chunk cup value claimed", HP2, "example : cupPair x4 F0 4 = 1 := by decide +kernel", False),
    ("CP2 control: cup square", CP2, "example : dotL z4 xx = -1 := by decide +kernel", True),
    ("CP2: wrong cup square claimed (+1)", CP2, "example : dotL z4 xx = 1 := by decide +kernel", False),
    ("CP2 control: degree-0 certificate", CP2,
     "example : checkCohomZ 9 36 0 d0 d0t (List.replicate 9 []) [] R0 L0t P0 Q0 S0m r0 z0 x0 = true := "
     "by decide +kernel", True),
    ("CP2: degree-0 certificate with the cocycle corrupted", CP2,
     "example : checkCohomZ 9 36 0 d0 d0t (List.replicate 9 []) [] R0 L0t P0 Q0 S0m r0 z0 (x0.set 0 2) = true := "
     "by decide +kernel", False),
]


def run_case(name, header, body, accept):
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=LEAN, delete=False) as fh:
        fh.write(header + body + "\n")
        path = Path(fh.name)
    try:
        r = subprocess.run(["lake", "env", "lean", path.name], cwd=LEAN, env=ENV, capture_output=True,
                           text=True, timeout=3600)
    finally:
        path.unlink()
    out = r.stdout + r.stderr
    errors = [l for l in out.splitlines() if ": error" in l]
    if accept:
        ok(r.returncode == 0 and not errors, f"{name}: accepted")
    else:
        # rejected, and by the decision procedure (not a parse or name error)
        by_decide = bool(re.search(r"decide|evaluat|false", out, re.I)) and not re.search(
            r"unknown (identifier|constant)|unexpected token|expected", out)
        ok(r.returncode != 0 and errors and by_decide, f"{name}: rejected by the kernel check")
        if not (r.returncode != 0 and by_decide):
            print(out[-800:])


def python_side():
    """Corrupt copies of the Lean sources; the independent checks must FAIL."""
    for script, rel, pat, rep in [
        ("check_hp2_sparse.py", "lean/Custodes/Topology/HP2/Data.lean",
         None, None),
        ("check_projplanes.py", "lean/Custodes/Topology/CP2/Deg2.lean",
         "def x2 : List ℤ := [(.ofNat 0), (.ofNat 1)", "def x2 : List ℤ := [(.ofNat 0), (.ofNat 2)"),
    ]:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "custodes"
            shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".lake", ".git", "__pycache__", ".work"))
            f = dst / rel
            s = f.read_text()
            if rep is None:  # negate the first coefficient of F0
                m = re.search(r"(def F0 : Chain := \[\n  \(\[[\d, ]+\], )(\(\.ofNat 1\)|\(\.negSucc 0\))", s)
                new = "(.negSucc 0)" if m.group(2) == "(.ofNat 1)" else "(.ofNat 1)"
                s2 = s[:m.start(2)] + new + s[m.end(2):]
            else:
                s2 = s.replace(pat, rep, 1)
            ok(s2 != s, f"{script}: corruption applied")
            f.write_text(s2)
            r = subprocess.run(["python3", str(dst / "python" / script)], capture_output=True, text=True,
                               env=dict(os.environ, CUSTODES_TARGET_ROOT=str(dst)), timeout=1800)
            ok(r.returncode != 0 and "FAIL" in r.stdout, f"{script} reports FAIL on the corrupted copy")


if __name__ == "__main__":
    for c in CASES:
        run_case(*c)
    python_side()
    print(f"PASS={PASS} FAIL={FAIL}")
    raise SystemExit(1 if FAIL else 0)
