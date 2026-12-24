#!/usr/bin/env python3
"""Sabotage the Rust shape arms and the Rust exact re-checks, and require their tests to catch it.

    python tools/rust_spec_sabotage.py [--only spec|recheck] [--case SUBSTRING]

Two groups of cases. For each case the Rust workspace is copied to rust_sabotage_tmp/ (beside rust/, so the tests
still find the Python corpus at ../..), one condition is changed, and the named test must FAIL with a line naming
the planted case aimed at that condition. The copy is deleted afterwards (the build directory is
.work/rust_sabotage_target, reused between cases).

* spec (rust/custodes-cert/src/spec.rs, test `-p custodes-cert --test spec_arms`): an arm made too loose (voting
  alternative range, coalition mask repeats, moderation verdict set, IIS row order and point count, marginal table
  sums, and one condition of each Q.marg_* arm) and an arm made too strict (a value check: d != x on the
  defeaters, nonnegative IIS Farkas entries, p != p_prime on the nonidentified claim; each would hide a value
  corruption from the kernel).
* recheck (rust/custodes-check/src/recheck/*.rs, test `-p custodes-check --test recheck_corpus`, v0.1.9 step 0):
  at least one condition of the re-check of every family, and of most specs, disabled or weakened; the planted
  fault aimed at it must then be accepted or refused for another reason, and the test must say so.

Prints one line per check and `PASS=<n> FAIL=<m>`; exit 0 iff FAIL=0. CARGO_BUILD_JOBS is taken from the
environment (default 8).
"""
from __future__ import annotations

import argparse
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

SPEC_RS = "custodes-cert/src/spec.rs"
SPEC_TEST = ["-p", "custodes-cert", "--test", "spec_arms"]
RECHECK_TEST = ["-p", "custodes-check", "--test", "recheck_corpus"]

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

R = "custodes-check/src/recheck/"
RECHECK_CASES: list[tuple[str, str, str, str, str]] = [
    # (label, file under rust/, original text, sabotaged text, a substring of the FAIL line the test must print)
    # F0
    ("unique_solve: A x = b unchecked", R + "linalg.rs", "find(|&i| ax[i] != rhs[i])",
     "find(|&i| false && ax[i] != rhs[i])", "planted [unique_solve: x not a solution]"),
    ("inverse: A B = 1 unchecked", R + "linalg.rs", "first_diff(&mat_mul(&a, &b, n), &eye(n))",
     "first_diff(&mat_mul(&a, &b, n), &eye(n)).filter(|_| false)", "planted [inverse: B not the inverse]"),
    ("det: L U = P A unchecked", R + "linalg.rs", "first_diff(&mat_mul(&l, &u, n), &pa)",
     "first_diff(&mat_mul(&l, &u, n), &pa).filter(|_| false)", "planted [det: L U != A]"),
    ("det: swaps ignored", R + "linalg.rs", "pi.swap(ij[0], ij[1]);", "let _ = ij;", "det_pivot"),
    ("posdef: pivot sign unchecked", R + "linalg.rs", "find(|(_, p)| **p <= Q::zero())",
     "find(|(_, p)| false && **p <= Q::zero())", "planted [posdef: negative pivot]"),
    ("nullity: P N = 1 unchecked", R + "linalg.rs", "first_diff(&mat_mul(&pm, &nm, k), &eye(k))",
     "first_diff(&mat_mul(&pm, &nm, k), &eye(k)).filter(|_| false)", "planted [nullity: P N != 1]"),
    ("singular: A x = 0 unchecked", R + "linalg.rs", "find(|&i| !ax[i].is_zero())",
     "find(|&i| false && !ax[i].is_zero())", "planted [singular: x not in the kernel]"),
    ("unitary: A Ah = 1 unchecked", R + "linalg.rs", "first_diff(&cmat_mul(&a, &cherm(&a), n), &ceye(n))",
     "first_diff(&cmat_mul(&a, &cherm(&a), n), &ceye(n)).filter(|_| false)", "planted [unitary: not unitary]"),
    ("posdef_qi: imaginary pivots allowed", R + "linalg.rs", "!(p.im.is_zero() && p.re > Q::zero())",
     "!(p.re > Q::zero())", "planted [posdef_qi: imaginary pivot]"),
    ("spin: L = image of M unchecked", R + "linalg.rs", "if want != QI::real(lam[mu][nu].clone()) {",
     "if false && want != QI::real(lam[mu][nu].clone()) {", "planted [spin: L not the image of M]"),
    ("spin: orthochronous unchecked", R + "linalg.rs", "if lam[0][0] <= Q::zero() {", "if false {",
     "planted [spin: L not orthochronous]"),
    ("monoid: associativity unchecked", R + "linalg.rs", "if t[t[a][b]][c] != t[a][t[b][c]] {", "if false {",
     "planted [monoid: not associative]"),
    # F1
    ("lp_optimal: dual objective unchecked", R + "lp.rs", "if by != v {", "if false {",
     "planted [lp_optimal: b.y != v]"),
    ("lp_optimal: primal feasibility unchecked", R + "lp.rs",
     "if let Some(w) = feasible(&a, &b, &x, None, None) {\n        return fail(\"primal_infeasible\", w);\n    }\n"
     "    if let Some((i, t)) = y.iter()",
     "if let Some(w) = feasible(&a, &b, &x, None, None).filter(|_| false) {\n"
     "        return fail(\"primal_infeasible\", w);\n    }\n    if let Some((i, t)) = y.iter()",
     "planted [lp_optimal: x infeasible]"),
    ("Farkas: yT A >= 0 unchecked", R + "lp.rs", "find(|&j| ya[j] < Q::zero())",
     "find(|&j| false && ya[j] < Q::zero())", "planted [lp_infeasible: Farkas invalid]"),
    ("lp_unbounded: c.r > 0 weakened to >= 0", R + "lp.rs", "if cr <= Q::zero() {", "if cr < Q::zero() {",
     "planted [lp_unbounded: c.r = 0]"),
    ("lp_iis: Farkas support unchecked", R + "lp.rs", "!rows.contains(i) && !y[*i].is_zero()",
     "false && !rows.contains(i) && !y[*i].is_zero()", "planted [lp_iis: Farkas outside the rows]"),
    ("lp_iis: deletion points unchecked", R + "lp.rs", "feasible(&a, &b, x, Some(&rows), Some(*r))",
     "feasible(&a, &b, x, Some(&rows), Some(*r)).filter(|_| false)", "planted [lp_iis: deletion point infeasible]"),
    # F2
    ("games: pure deviations unchecked", R + "games.rs", "if u[i][h] > u[i][g] {", "if false && u[i][h] > u[i][g] {",
     "planted [pure_nash: not an equilibrium]"),
    ("games: eps tolerance widened", R + "games.rs", "if dv > &base + eps {", "if dv > &base + eps + Q::one() {",
     "planted [eps_nash: eps too small]"),
    ("dominated: strictness dropped", R + "games.rs", "if *ua >= um {", "if *ua > um {",
     "planted [dominated: mu does not dominate]"),
    ("undominated: best response unchecked", R + "games.rs", "if vb > va {", "if false {",
     "planted [undominated: a not a best response]"),
    ("pareto: strict improvement dropped", R + "games.rs", "u.iter().any(|r| r[p] < r[q])", "true",
     "pareto_efficient"),
    ("correlated: incentive constraints unchecked", R + "games.rs", "if gain > Q::zero() {", "if false {",
     "planted [correlated: incentive violated]"),
    ("zero_sum: zero-sum unchecked", R + "games.rs", "u[1][h] != -u[0][h].clone()",
     "false && u[1][h] != -u[0][h].clone()", "planted [zero_sum: not zero-sum]"),
    ("interval_accept: deviations unchecked", R + "games.rs", "if hi[i][h] > lo[i][gp] {", "if false {",
     "planted [interval_accept: a deviation may pay]"),
    ("interval_reject: always a sure deviation", R + "games.rs", "if hi[i][gp] < lo[i][g.dev(&p, i, a)] {",
     "if true {", "planted [interval_reject: no deviation surely pays]"),
    ("interval box: emptiness unchecked", R + "games.rs", "find(|&h| lo[i][h] > hi[i][h])", "find(|_| false)",
     "empty box]"),
    ("interval_abstain: no-witness unchecked", R + "games.rs", "if g.deviation(&un, &p).is_none() {", "if false {",
     "planted [interval_abstain: no witness is Nash]"),
    # coalitions
    ("coop_member: blocking unchecked", R + "coop.rs", "if v[s] > xs {", "if false {", "planted [coop_member: blocked]"),
    ("coop_empty: balance unchecked", R + "coop.rs", "if !c.is_one() {", "if false {",
     "planted [coop_empty: not balanced]"),
    ("coop_empty: strict gap weakened", R + "coop.rs", "if w <= v[full] {", "if w < v[full] {",
     "planted [coop_empty: no strict gap]"),
    ("coop_empty: weight sign unchecked", R + "coop.rs", "find(|(_, w)| **w < Q::zero())",
     "find(|(_, w)| false && **w < Q::zero())", "planted [coop_empty: negative weight]"),
    # moderation
    ("moderation: consistency unchecked", R + "moderation.rs", "if !xle(&Some(self.vals[a].clone()), &rhs) {",
     "if false {", "inconsistent values]"),
    ("moderation: triangle unchecked", R + "moderation.rs",
     "if !xle(&self.d[x][z], &xadd(&self.d[x][y], &self.d[y][z])) {", "if false {", "triangle broken]"),
    ("moderation: lower bound unchecked", R + "moderation.rs", "if lc != *l {", "if false {",
     "planted [mod_conditional: L off]"),
    ("moderation: contrast verdict reversed", R + "moderation.rs", "} else if xlt(&u1, &Some(&l2 + &tau)) {",
     "} else if !xlt(&u1, &Some(&l2 + &tau)) {", "mod_contrast"),
    # voting
    ("condorcet: majority unchecked", R + "voting.rs", "find(|&y| y != x && p.margin(x, y) <= 0)",
     "find(|&y| false && y != x && p.margin(x, y) <= 0)", "planted [condorcet: x not the winner]"),
    ("no_condorcet: defeater margin unchecked", R + "voting.rs", "if p.margin(x, w[x]) > 0 {", "if false {",
     "planted [no_condorcet: not a defeater]"),
    ("no_condorcet: missing defeater allowed", R + "voting.rs", "if w[x] == x {", "if false {",
     "planted [no_condorcet: defeater missing]"),
    ("winner sets unchecked", R + "voting.rs", "if w.contains(&x) != is_max(score, x) {", "if false {",
     "planted [plurality: wrong winners]"),
    ("borda: stated scores unchecked", R + "voting.rs", "if said != s {", "if false {",
     "planted [borda: scores wrong]"),
    ("margin: losses not subtracted", R + "voting.rs", "sup(x, y) - sup(y, x)", "sup(x, y)",
     "planted [condorcet: x not the winner]"),
    ("manipulable: gain unchecked", R + "voting.rs", "(Some(a), Some(c)) => prefers(&sincere, a, c),",
     "(Some(_), Some(_)) => true,", "planted [manipulable: no gain]"),
    ("not_manipulable: misreports not enumerated", R + "voting.rs", "perms(p.n).into_iter().find(",
     "perms(p.n).into_iter().take(0).find(", "planted [not_manipulable: voter 0 can gain]"),
    ("manipulation: tie-break validity unchecked", R + "voting.rs", "if !valid(&t, p.n) {", "if false {",
     "planted [manipulable: invalid tie-break]"),
    # marginal problems
    ("marginal: upper dual unchecked", R + "marginal.rs", "if upper { cf[j] > ym[j] } else { ym[j] > cf[j] }",
     "if upper { false } else { ym[j] > cf[j] }", "planted [marg_upper: dual infeasible]"),
    ("marginal: joint against the tables unchecked", R + "marginal.rs", "find(|&r| mp[r] != self.q[r])",
     "find(|&r| false && mp[r] != self.q[r])", "planted [marg_upper: attaining joint off a table]"),
    ("marg_nonidentified: distinct targets unchecked", R + "marginal.rs", "if a == b {", "if false {",
     "planted [marg_nonidentified: same target]"),
    ("marg_verdict: verdict unchecked", R + "marginal.rs", "if said != v {", "if false {",
     "planted [marg_verdict: verdict wrong]"),
    ("marg_no_joint: y.q < 0 weakened", R + "marginal.rs", "if yq >= Q::zero() {", "if yq > Q::zero() {",
     "planted [marg_no_joint: y.q not negative]"),
    # F3b
    ("rup: running out of hints accepted", R + "sat.rs", "        }\n    }\n    false\n}",
     "        }\n    }\n    true\n}", "planted [sat_unsat: hint dropped]"),
    ("sat: empty clause not required", R + "sat.rs", "if !empty {", "if false {",
     "planted [sat_unsat: no empty clause]"),
    ("arrow CNF: one IIA clause direction dropped", R + "sat.rs",
     "f.push(vec![lit(r1, x, y), neg(lit(r2, x, y))]);", "", "arrow CNF 2x3"),
    # evolutionary stability and exact potentials
    ("game_ess: replies not compared", R + "evolution.rs", "if b != tied {", "if false {",
     "planted [game_ess: a best reply left out]"),
    ("game_ess: pivots unchecked", R + "evolution.rs", "dv.iter().find(|p| **p <= Q::zero())", "dv.iter().find(|_| false)",
     "planted [game_ess: a mixture that others enter]"),
    ("game_ess: above the diagonal unread", R + "evolution.rs", "for j in i..m {", "for j in i..=i {",
     "planted [game_ess: an entry above the diagonal]"),
    ("game_not_ess: second condition unchecked", R + "evolution.rs", "(first == own && second >= other)", "first == own",
     "planted [game_not_ess: y ties and loses against itself]"),
    ("game_potential: only player 0 checked", R + "evolution.rs", "for i in 0..q.len() {", "for i in 0..1 {",
     "planted [game_potential: off for player 1 alone]"),
    ("game_potential: maximum unchecked", R + "evolution.rs", "pot.iter().find(|v| *v > here)", "pot.iter().find(|_| false)",
     "planted [game_potential: p not a maximizer]"),
    ("game_no_potential: loop sum unchecked", R + "evolution.rs", "if total.is_zero() {", "if false {",
     "planted [game_no_potential: one payoff table for both]"),
    # imaging
    ("img_stack: scope unchecked", R + "imaging.rs", '(scope == "all_inputs",', '(false && scope == "all_inputs",',
     "planted [img_stack: measured error, all inputs]"),
    ("img_stack: factor unchecked", R + "imaging.rs", "if total > l[i] && !kernel[i].is_empty() {", "if false {",
     "planted [img_stack: a weight above the factor]"),
    ("img_stack: bound unchecked", R + "imaging.rs", "if bound != u {", "if false {", "planted [img_stack: U off]"),
    ("img_grid: cell start unchecked", R + "imaging.rs", "if s != before {", "if false {",
     "planted [img_grid: column gap]"),
    ("img_grid: level factor unchecked", R + "imaging.rs",
     "if f * Q::from_integer(part.into()) != Q::from_integer(size.into()) {", "if false {",
     "planted [img_grid: column factor off]"),
]


def ok(name: str, cond: bool, detail: str = "") -> None:
    global npass, nfail
    if cond:
        npass += 1
        print(f"ok   {name}")
    else:
        nfail += 1
        print(f"FAIL {name}{': ' + detail if detail else ''}")


def run_case(env: dict[str, str], label: str, rel: str, old: str, new: str, want: str, test: list[str]) -> None:
    src = (RUST / rel).read_text(encoding="utf-8")
    ok(f"sabotage [{label}]: target text present exactly once in {rel}", src.count(old) == 1)
    try:
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.copytree(RUST, TMP, ignore=shutil.ignore_patterns("target"))
        (TMP / rel).write_text(src.replace(old, new), encoding="utf-8", newline="\n")
        r = subprocess.run(["cargo", "test", "--offline", *test, "--", "--nocapture"], cwd=TMP, env=env,
                           capture_output=True, text=True, timeout=900)
        out = r.stdout + r.stderr
        hit = [ln for ln in out.splitlines() if ln.startswith("FAIL") and want in ln]
        ok(f"sabotage [{label}]: caught, cargo test fails on {want!r}", r.returncode != 0 and bool(hit), out[-600:])
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    ok(f"sabotage [{label}]: temporary copy deleted", not TMP.exists())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["spec", "recheck"])
    ap.add_argument("--case", default="", help="run only cases whose label contains this substring")
    args = ap.parse_args()
    t0 = time.time()
    env = {**os.environ, "CARGO_TARGET_DIR": str(TARGET), "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "8"),
           "PATH": str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ.get("PATH", "")}
    if args.only != "recheck":
        for label, old, new, want in CASES:
            if args.case in label:
                run_case(env, label, SPEC_RS, old, new, want, SPEC_TEST)
    if args.only != "spec":
        for label, rel, old, new, want in RECHECK_CASES:
            if args.case in label:
                run_case(env, label, rel, old, new, want, RECHECK_TEST)
    print(f"PASS={npass} FAIL={nfail}  ({time.time() - t0:.1f} s)")
    return 0 if nfail == 0 and npass > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
