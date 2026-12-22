#!/usr/bin/env python3
"""Sabotage the Rust shape arms of the Boolean certificates (rust/custodes-cert/src/spec.rs, `B.sat_unsat` and
`B.arrow_base`) and require tests/sat_arms.rs to catch it.

    python tools/rust_sat_sabotage.py

As tools/rust_spec_sabotage.py does for the other families: for each case the Rust workspace is copied to
rust_sabotage_tmp/ (beside rust/, so the test still finds the Python corpus at ../..), one condition of spec.rs is
changed, and `cargo test --offline -p custodes-cert --test sat_arms` must FAIL with a line naming the planted case
aimed at that condition. The copy is deleted afterwards (build directory .work/rust_sabotage_target, reused).
Covered: an arm made too loose (literal 0, variable range, step id order, hint order, the IIA encoding) and an arm
made too strict (a value check: the last step must be the empty clause, which would hide sat_no_empty from the
kernel).

Prints one line per check and `PASS=<n> FAIL=<m>`; exit 0 iff FAIL=0.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import sabotage_tmp as sbt  # noqa: E402  (unique names for the sabotage copies)
RUST = ROOT / "rust"
TMP = ROOT / sbt.stem("rust")
TARGET = ROOT / ".work" / "rust_sabotage_target"
npass = nfail = 0

CASES: list[tuple[str, str, str, str]] = [
    # (label, original text in spec.rs, weakened text, a substring of the FAIL line the test must print)
    ("literal 0 accepted", "        if x == 0 {\n            return err(format!(\"{what}: literal 0",
     "        if false {\n            return err(format!(\"{what}: literal 0", "[literal 0 in the CNF]: refused"),
    ("variable range unchecked", "        if x.unsigned_abs() > nvars {", "        if false {",
     "[CNF variable 4 for nvars = 3]: refused"),
    ("step ids need not increase", "Some(id) if id > prev && id <= SAT_MAX_STEP_ID => id,",
     "Some(id) if id >= prev && id <= SAT_MAX_STEP_ID => id,", "[step ids decreasing]: refused"),
    ("hint order unchecked", "Some(h) if h > 0 && h < id => {}", "Some(h) if h > 0 => {}",
     "[hint to a later step]: refused"),
    ("IIA encoding widened", 'if data["iia_mode"].as_str() != Some("all") {',
     'if data["iia_mode"].as_str().is_none() {', "[chain IIA encoding]: refused"),
    ("value check added: the last step must be the empty clause", "        prev = id;\n    }\n    Ok(())",
     "        prev = id;\n    }\n    if steps.last().and_then(|s| s.as_array()).is_some_and(|s| "
     "s[1].as_array().is_some_and(|c| !c.is_empty())) {\n        return err(\"the last step is not the empty "
     "clause\");\n    }\n    Ok(())", "sat/sat_no_empty.json: form is valid"),
]


def ok(name: str, cond: bool, detail: str = "") -> None:
    global npass, nfail
    if cond:
        npass += 1
        print(f"ok   {name}")
    else:
        nfail += 1
        print(f"FAIL {name}{': ' + detail if detail else ''}")


def main() -> int:
    t0 = time.time()
    src = (RUST / "custodes-cert" / "src" / "spec.rs").read_text(encoding="utf-8")
    env = {**os.environ, "CARGO_TARGET_DIR": str(TARGET), "CARGO_BUILD_JOBS": "8",
           "PATH": str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ.get("PATH", "")}
    for label, old, new, want in CASES:
        ok(f"sabotage [{label}]: target text present exactly once", src.count(old) == 1)
        try:
            shutil.rmtree(TMP, ignore_errors=True)
            shutil.copytree(RUST, TMP, ignore=shutil.ignore_patterns("target"))
            (TMP / "custodes-cert" / "src" / "spec.rs").write_text(src.replace(old, new), encoding="utf-8",
                                                                    newline="\n")
            r = subprocess.run(["cargo", "test", "--offline", "-p", "custodes-cert", "--test", "sat_arms", "--",
                                "--nocapture"], cwd=TMP, env=env, capture_output=True, text=True, timeout=900)
            out = r.stdout + r.stderr
            hit = [ln for ln in out.splitlines() if ln.startswith("FAIL") and want in ln]
            ok(f"sabotage [{label}]: caught, cargo test fails on {want!r}", r.returncode != 0 and bool(hit),
               out[-600:])
        finally:
            shutil.rmtree(TMP, ignore_errors=True)
        ok(f"sabotage [{label}]: temporary copy deleted", not TMP.exists())
    print(f"PASS={npass} FAIL={nfail}  ({time.time() - t0:.1f} s)")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
