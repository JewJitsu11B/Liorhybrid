#!/usr/bin/env python3
"""Sabotage the Rust shape arms (rust/custodes-cert/src/spec.rs) and require tests/spec_arms.rs to catch it.

    python tools/rust_spec_sabotage.py

For each case the Rust workspace is copied to rust_sabotage_tmp/ (beside rust/, so the test still finds the
Python corpus at ../..), one condition of spec.rs is changed, and `cargo test --offline -p custodes-cert --test
spec_arms` must FAIL with a line naming the planted case aimed at that condition. The copy is deleted afterwards
(the build directory is .work/rust_sabotage_target, reused between cases). Covered: an arm made too loose
(voting alternative range, coalition mask repeats, moderation verdict set, IIS row order and point count,
marginal table sums, and one condition of each Q.marg_* arm) and an arm made too strict (a value check: d != x
on the defeaters, nonnegative IIS Farkas entries, p != p_prime on the nonidentified claim; each would hide a
value corruption from the kernel).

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
    ("voting alternative range widened",
     'let a = int_in(a, &format!("{what} entry"), 0, n - 1)?;',
     'let a = int_in(a, &format!("{what} entry"), 0, 99)?;', "[alternative 3 for n = 3]: refused"),
    ("coalition mask repeats allowed", "if !seen.insert(m) {", "if false && !seen.insert(m) {",
     "[mask repeated]: refused"),
    ("moderation verdict set widened", 'Some("accept" | "reject" | "abstain")', "Some(_)",
     "[unknown verdict]: refused"),
    ("value check added: defeater d != x",
     'int_in(&p[1], &format!("defeaters[{k}] d"), 0, n - 1)?;',
     'if int_in(&p[1], &format!("defeaters[{k}] d"), 0, n - 1)? == x {\n            return err("self-defeater");\n'
     '        }', "vote_self_defeater.json: form is valid"),
    # minimal infeasibility (Q.lp_iis)
    ("IIS row order loosened to nondecreasing", "if let Some(p) = prev.filter(|&p| r <= p) {",
     "if let Some(p) = prev.filter(|&p| r < p) {", "[row repeated]: refused"),
    ("IIS point count loosened", 'let Some(ps) = data["points"].as_array().filter(|p| p.len() == k) else {',
     'let Some(ps) = data["points"].as_array().filter(|p| p.len() <= k) else {', "[one point for two rows]: refused"),
    ("value check added: IIS Farkas entries nonnegative", 'vec_of(data, "farkas", dec_q, m)?;',
     'if vec_of(data, "farkas", dec_q, m)?.iter().any(|x| *x < Q::zero()) {\n'
     '                return err("negative Farkas entry");\n            }',
     "iis/iis_negative_farkas_feasible.json: form is valid"),
    # marginal problems (Q.marg_*): the shared tables, then one per arm
    ("marginal table sum unchecked", "t.iter().fold(Q::zero(), |a, x| a + x) != Q::one()", "false",
     "[table sums to 4/5]: refused"),
    ("marg_upper bound not decoded", 'q_at(&data["u"], "u")?;', "", "[u not canonical]: refused"),
    ("marg_lower bound not decoded", 'q_at(&data["l"], "l")?;', "", "[l not canonical]: refused"),
    ("marg_verdict verdict set widened", "MARG_VERDICTS.contains(&v)", "!v.is_empty()", "[verdict maybe]: refused"),
    ("marg_nonidentified p_prime length unchecked", 'vec_of(data, "p_prime", dec_q, c)?;', "",
     "[p_prime too short]: refused"),
    ("marg_no_joint key set widened", 'keys(data, &["vars", "scopes", "tables", "y"], &[])?;',
     'keys(data, &["vars", "scopes", "tables", "y"], &["c"])?;', "[c on the no-joint claim]: refused"),
    ("value check added: marg_nonidentified p != p_prime", 'vec_of(data, "p", dec_q, c)?;',
     'if vec_of(data, "p", dec_q, c)? == vec_of(data, "p_prime", dec_q, c)? {\n'
     '                return err("p and p_prime are the same joint");\n            }',
     "xor_nonidentified/p_prime_equals_p: form is valid"),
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
            r = subprocess.run(["cargo", "test", "--offline", "-p", "custodes-cert", "--test", "spec_arms", "--",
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
