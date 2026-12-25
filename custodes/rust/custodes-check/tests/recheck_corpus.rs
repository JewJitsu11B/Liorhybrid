//! The Rust exact re-check (`ExactRecheck`, reached as `custodiet cert recheck`) on every spec of the registry.
//! Prints `FAIL ...` lines and PASS/FAIL counts; any FAIL fails the test.
//! Run: cargo test -p custodes-check --test recheck_corpus -- --nocapture
//!
//! 1. Coverage: `RECHECKED` equals the registry `custodes_cert::spec::SPECS` (a spec without a Rust re-check
//!    fails here), and every spec has at least one corpus certificate the re-check agrees with.
//! 2. Corpus: every certificate under python/corpus, python/examples and python/custodes_cert/selftest_certs
//!    is decided: agreed with, or refused when its sidecar says `expected = "REJECT"`.
//! 3. Existing planted faults: every fault of python/faults/*/faults.toml is refused (by the form check or by
//!    the re-check, never agreed with), and so is every certificate the G5 and G6 fixtures plant for the kernel
//!    or the re-check to refuse.
//! 4. Planted faults per condition, built here from a valid certificate and re-sealed (so the sha256 and the
//!    form are right and only the mathematics is wrong): each is refused for the named reason of the condition
//!    it breaks. The unmutated base is the control and must be agreed with.
//!    The same for tests/fixtures/data_in_lean/planted.json, data of the wrong form (an index out of range, a
//!    table entry left out), which tests/test_data_in_lean.py puts before Lean with the Python decoder off.
//! 5. The Arrow CNF generated in Rust equals the DIMACS files the producer was given (python/corpus/sat/src).
use custodes_cert::spec::SPECS;
use custodes_cert::Certificate;
use custodes_check::{ExactRecheck, Recheck, RecheckOutcome, RECHECKED};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

struct T {
    pass: u32,
    fail: u32,
}
impl T {
    fn check(&mut self, name: &str, ok: bool) {
        if ok {
            self.pass += 1;
        } else {
            self.fail += 1;
            println!("FAIL {name}");
        }
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Every `*.json` under `dir`, recursively, sorted.
fn jsons(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())) {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "json") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn rc(c: &Certificate) -> RecheckOutcome {
    ExactRecheck.recheck(c)
}

/// The sidecar `<stem>.meta.toml` says the certificate's claim is false.
fn expected_reject(p: &Path) -> bool {
    let side = p.with_extension("meta.toml");
    side.is_file() && read(&side).lines().any(|l| l.trim() == "expected = \"REJECT\"")
}

/// (file, refused_by) for every [[fault]] of a faults.toml.
fn faults(toml: &Path) -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for line in read(toml).lines() {
        let line = line.trim();
        if line == "[[fault]]" {
            out.push((String::new(), Vec::new()));
        } else if let Some(f) = line.strip_prefix("file = ") {
            out.last_mut().unwrap().0 = f.trim_matches('"').to_string();
        } else if let Some(r) = line.strip_prefix("refused_by = ") {
            out.last_mut().unwrap().1 = r
                .trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .map(|s| s.trim().trim_matches('"').to_string())
                .collect();
        }
    }
    out
}

type Mutation = fn(&mut Map<String, Value>);

/// (label, base certificate in selftest_certs, mutation, reason the re-check must give). One per condition
/// the spec's re-check decides (conditions the form check already refuses are not repeated here).
const PLANTED: &[(&str, &str, Mutation, &str)] = &[
    // F0
    ("unique_solve: x not a solution", "unique_solve", |d| d["x"][0] = json!("3"), "not_a_solution"),
    ("unique_solve: B not a left inverse", "unique_solve", |d| d["B"][0][0] = json!("5"), "not_left_inverse"),
    ("inverse: B not the inverse", "inverse", |d| d["B"][0][0] = json!("1"), "not_inverse"),
    ("det: L U != A", "det", |d| d["U"][2][2] = json!("5/3"), "not_LU_factorization"),
    ("det: d off", "det", |d| d["d"] = json!("5"), "det_mismatch"),
    ("det pivot: a swap dropped", "det_pivot", |d| d["swaps"] = json!([[0, 1], [1, 2]]), "not_LU_factorization"),
    ("det pivot: sign of d flipped", "det_pivot", |d| d["d"] = json!("-96"), "det_mismatch"),
    ("posdef: L D Lt != A", "posdef", |d| d["dv"][0] = json!("3"), "not_LDL"),
    (
        "posdef: negative pivot",
        "posdef",
        |d| {
            d.insert("A".into(), json!([["-1"]]));
            d.insert("L".into(), json!([["1"]]));
            d.insert("dv".into(), json!(["-1"]));
        },
        "pivot_not_positive",
    ),
    ("nullity: N not in the kernel", "nullity_hodge", |d| d["N"] = json!([["1"], ["0"], ["1"]]), "N_not_in_kernel"),
    ("nullity: P N != 1", "nullity_hodge", |d| d["P"] = json!([["0", "0", "2"]]), "N_not_independent"),
    ("nullity: R (A Q) != 1", "nullity_hodge", |d| d["R"][0][0] = json!("1"), "AQ_not_independent"),
    ("singular: x not in the kernel", "singular", |d| d["x"][0] = json!("-206"), "x_not_in_kernel"),
    ("unitary: not unitary", "unitary", |d| d["A"][0][0] = json!(["1", "0"]), "not_unitary"),
    ("posdef_qi: L D Lh != A", "posdef_qi", |d| d["dv"][0] = json!(["3", "0"]), "not_LDL"),
    (
        "posdef_qi: negative pivot",
        "posdef_qi",
        |d| {
            d.insert("A".into(), json!([[["-1", "0"]]]));
            d.insert("L".into(), json!([[["1", "0"]]]));
            d.insert("dv".into(), json!([["-1", "0"]]));
        },
        "pivot_not_positive_real",
    ),
    // real part positive, so only the imaginary part breaks the condition
    (
        "posdef_qi: imaginary pivot",
        "posdef_qi",
        |d| {
            d.insert("A".into(), json!([[["1", "1"]]]));
            d.insert("L".into(), json!([[["1", "0"]]]));
            d.insert("dv".into(), json!([["1", "1"]]));
        },
        "pivot_not_positive_real",
    ),
    ("spin: det M != 1", "spin_boost", |d| d["M"][1][1] = json!(["1", "0"]), "det_not_one"),
    (
        "spin: L not Lorentz",
        "spin_boost",
        |d| {
            d["M"] = json!([[["1", "0"], ["0", "0"]], [["0", "0"], ["1", "0"]]]);
            d["L"] = json!([["2", "0", "0", "0"], ["0", "2", "0", "0"], ["0", "0", "2", "0"], ["0", "0", "0", "2"]]);
        },
        "not_lorentz",
    ),
    (
        "spin: L not orthochronous",
        "spin_boost",
        |d| {
            d["M"] = json!([[["1", "0"], ["0", "0"]], [["0", "0"], ["1", "0"]]]);
            d["L"] = json!([["-1", "0", "0", "0"], ["0", "-1", "0", "0"], ["0", "0", "1", "0"], ["0", "0", "0", "1"]]);
        },
        "not_orthochronous",
    ),
    (
        "spin: L not proper",
        "spin_boost",
        |d| {
            d["M"] = json!([[["1", "0"], ["0", "0"]], [["0", "0"], ["1", "0"]]]);
            d["L"] = json!([["1", "0", "0", "0"], ["0", "-1", "0", "0"], ["0", "0", "1", "0"], ["0", "0", "0", "1"]]);
        },
        "not_proper",
    ),
    (
        "spin: L not the image of M",
        "spin_boost",
        |d| {
            d["L"] = json!([["1", "0", "0", "0"], ["0", "1", "0", "0"], ["0", "0", "1", "0"], ["0", "0", "0", "1"]]);
        },
        "lambda_mismatch",
    ),
    ("monoid: not associative", "monoid_z4", |d| d["T"][1][1] = json!(3), "not_associative"),
    ("monoid: e not an identity", "monoid_z4", |d| d["e"] = json!(1), "not_identity"),
    // F1
    ("lp_optimal: x infeasible", "lp_optimal", |d| d["x"] = json!(["2", "1"]), "primal_infeasible"),
    ("lp_optimal: y negative", "lp_optimal", |d| d["y"] = json!(["-1", "1"]), "dual_infeasible"),
    ("lp_optimal: y below c", "lp_optimal", |d| d["y"] = json!(["0", "0"]), "dual_infeasible"),
    ("lp_optimal: v off", "lp_optimal", |d| d["v"] = json!("3"), "objective_mismatch"),
    ("lp_optimal: b.y != v", "lp_optimal", |d| d["y"] = json!(["1", "1"]), "dual_objective_mismatch"),
    ("lp_infeasible: Farkas invalid", "lp_infeasible", |d| d["y"] = json!(["1", "0"]), "farkas_invalid"),
    ("lp_unbounded: x infeasible", "lp_unbounded", |d| d["x"] = json!(["5", "0"]), "primal_infeasible"),
    ("lp_unbounded: A r > 0", "lp_unbounded", |d| d["r"] = json!(["1", "0"]), "ray_invalid"),
    ("lp_unbounded: c.r = 0", "lp_unbounded", |d| d["r"] = json!(["0", "0"]), "ray_invalid"),
    ("lp_unbounded: r negative", "lp_unbounded", |d| d["r"] = json!(["-1", "-1"]), "ray_invalid"),
    (
        "lp_iis: Farkas outside the rows",
        "lp_iis",
        |d| {
            d["rows"] = json!([0, 1]);
            d["points"] = json!([["0", "0"], ["3", "0"]]);
        },
        "farkas_outside_rows",
    ),
    ("lp_iis: Farkas invalid", "lp_iis", |d| d["farkas"] = json!(["1", "0", "0"]), "farkas_invalid"),
    ("lp_iis: deletion point infeasible", "lp_iis", |d| d["points"][0] = json!(["5", "0"]), "point_invalid"),
    // F2
    ("pure_nash: not an equilibrium", "game_pure_nash", |d| d["p"] = json!([0, 0]), "not_nash"),
    (
        "no_pure_nash: an equilibrium exists",
        "game_no_pure_nash",
        |d| d["u"][0] = json!(["1", "1", "1", "1"]),
        "pure_nash_exists",
    ),
    (
        "mixed_nash: profitable deviation",
        "game_mixed_nash",
        |d| d["sigma"][0] = json!(["1", "0"]),
        "profitable_deviation",
    ),
    (
        "mixed_nash: not a distribution",
        "game_mixed_nash",
        |d| d["sigma"][0] = json!(["1/2", "1/4"]),
        "not_a_distribution",
    ),
    ("eps_nash: eps too small", "game_eps_nash", |d| d["eps"] = json!("0"), "profitable_deviation"),
    ("dominated: mu does not dominate", "game_dominated", |d| d["mu"] = json!(["1", "0"]), "not_dominated"),
    ("dominated: mu not a distribution", "game_dominated", |d| d["mu"] = json!(["1/2", "1/4"]), "not_a_distribution"),
    ("undominated: a not a best response", "game_undominated", |d| d["a"] = json!(0), "not_best_response"),
    (
        "undominated: beta not a distribution",
        "game_undominated",
        |d| d["beta"] = json!(["2", "0", "0", "-1"]),
        "not_a_distribution",
    ),
    ("pareto_efficient: dominated profile", "game_pareto_efficient", |d| d["p"] = json!([1, 1]), "pareto_dominated"),
    (
        "pareto_dominated: q does not dominate",
        "game_pareto_dominated",
        |d| d["q"] = json!([0, 1]),
        "not_pareto_dominating",
    ),
    (
        "correlated: incentive violated",
        "game_correlated",
        |d| d["pi"] = json!(["1/2", "0", "0", "1/2"]),
        "not_correlated",
    ),
    (
        "correlated: pi not a distribution",
        "game_correlated",
        |d| d["pi"] = json!(["0", "1/3", "1/3", "1/2"]),
        "not_correlated",
    ),
    (
        "not_correlated: pi is correlated",
        "game_not_correlated",
        |d| d["pi"] = json!(["0", "1/3", "1/3", "1/3"]),
        "is_correlated",
    ),
    ("zero_sum: not zero-sum", "game_zero_sum_value", |d| d["u"][1][0] = json!("-1"), "not_zero_sum"),
    ("zero_sum: v above the guarantee", "game_zero_sum_value", |d| d["v"] = json!("1/4"), "value_not_guaranteed"),
    ("zero_sum: v below a row", "game_zero_sum_value", |d| d["v"] = json!("1/10"), "value_exceeded"),
    (
        "zero_sum: sigma not a distribution",
        "game_zero_sum_value",
        |d| d["sigma"][0] = json!(["2/5", "2/5"]),
        "not_a_distribution",
    ),
    ("interval_accept: a deviation may pay", "game_interval_accept", |d| d["p"] = json!([0, 0]), "not_accept"),
    ("interval_accept: empty box", "game_interval_accept", |d| d["lo"][0][3] = json!("2"), "empty_box"),
    ("interval_reject: no deviation surely pays", "game_interval_reject", |d| d["p"] = json!([1, 1]), "not_reject"),
    ("interval_reject: empty box", "game_interval_reject", |d| d["lo"][0][3] = json!("2"), "empty_box"),
    (
        "interval_abstain: yes witness not Nash",
        "game_interval_abstain",
        |d| d["u_yes"] = d["u_no"].clone(),
        "yes_witness_not_nash",
    ),
    (
        "interval_abstain: no witness is Nash",
        "game_interval_abstain",
        |d| d["u_no"] = d["u_yes"].clone(),
        "no_witness_is_nash",
    ),
    (
        "interval_abstain: witness outside the box",
        "game_interval_abstain",
        |d| d["u_yes"][0][2] = json!("5"),
        "witness_outside_box",
    ),
    ("coop_member: blocked", "coop_core_member", |d| d["x"] = json!(["0", "1", "0"]), "blocked"),
    ("coop_member: not efficient", "coop_core_member", |d| d["x"] = json!(["1", "0", "1"]), "not_efficient"),
    ("coop_member: v(empty) nonzero", "coop_core_member", |d| d["v"][0] = json!("1"), "v_empty_nonzero"),
    ("coop_empty: not balanced", "coop_core_empty", |d| d["lambda"][2] = json!([6, "1"]), "not_balanced"),
    (
        "coop_empty: negative weight",
        "coop_core_empty",
        |d| {
            d["lambda"] = json!([[1, "-1"], [3, "1"], [5, "1"], [6, "0"]]);
        },
        "negative_weight",
    ),
    ("coop_empty: no strict gap", "coop_core_empty", |d| d["v"][7] = json!("3/2"), "no_strict_gap"),
    ("coop_empty: v(empty) nonzero", "coop_core_empty", |d| d["v"][0] = json!("1"), "v_empty_nonzero"),
    // F4 moderation
    ("mod_conditional: verdict wrong", "mod_conditional", |d| d["verdict"] = json!("reject"), "verdict_mismatch"),
    ("mod_conditional: L off", "mod_conditional", |d| d["L"] = json!("3"), "bound_mismatch"),
    ("mod_conditional: U off", "mod_conditional", |d| d["U"] = json!("5"), "bound_mismatch"),
    ("mod_conditional: U infinite", "mod_conditional", |d| d["U"] = json!("inf"), "bound_mismatch"),
    (
        "mod_conditional: inconsistent values",
        "mod_conditional",
        |d| d["stratum"]["vals"] = json!(["2", "9"]),
        "inconsistent",
    ),
    ("mod_conditional: triangle broken", "mod_conditional", |d| d["stratum"]["d"][0][4] = json!("9"), "not_a_metric"),
    ("mod_conditional: diagonal nonzero", "mod_conditional", |d| d["stratum"]["d"][1][1] = json!("1"), "not_a_metric"),
    (
        "mod_contrast: strata swapped",
        "mod_contrast",
        |d| {
            let s = d["strata"].as_array().unwrap().clone();
            d["strata"] = json!([s[1], s[0]]);
        },
        "bound_mismatch",
    ),
    ("mod_contrast: verdict wrong", "mod_contrast", |d| d["verdict"] = json!("reject"), "verdict_mismatch"),
    (
        "mod_contrast: second stratum inconsistent",
        "mod_contrast",
        |d| d["strata"][1]["vals"] = json!(["1", "9"]),
        "inconsistent",
    ),
    // F3 voting
    ("condorcet: x not the winner", "vote_condorcet_winner", |d| d["x"] = json!(1), "not_condorcet_winner"),
    ("condorcet: invalid ballot", "vote_condorcet_winner", |d| d["ballots"][0] = json!([0, 1, 1]), "invalid_ballot"),
    (
        "no_condorcet: not a defeater",
        "vote_no_condorcet",
        |d| d["defeaters"] = json!([[0, 1], [1, 0], [2, 1]]),
        "not_a_defeater",
    ),
    (
        "no_condorcet: defeater missing",
        "vote_no_condorcet",
        |d| d["defeaters"] = json!([[0, 2], [1, 0]]),
        "missing_defeater",
    ),
    ("plurality: wrong winners", "vote_plurality", |d| d["winners"] = json!([1]), "winner_set_mismatch"),
    ("plurality: a tie winner left out", "vote_plurality", |d| d["counts"] = json!([3, 3, 2]), "winner_set_mismatch"),
    ("borda: wrong winners", "vote_borda", |d| d["winners"] = json!([0]), "winner_set_mismatch"),
    ("borda: scores wrong", "vote_borda", |d| d["scores"] = json!([6, 7, 3]), "scores_mismatch"),
    ("copeland: wrong winners", "vote_copeland", |d| d["winners"] = json!([0]), "winner_set_mismatch"),
    ("manipulable: no gain", "vote_manipulable", |d| d["misreport"] = json!([0, 1, 2]), "not_a_gain"),
    ("manipulable: invalid misreport", "vote_manipulable", |d| d["misreport"] = json!([0, 0, 1]), "invalid_misreport"),
    ("manipulable: invalid tie-break", "vote_manipulable", |d| d["tiebreak"] = json!([0, 1]), "invalid_tiebreak"),
    ("manipulable: voter out of range", "vote_manipulable", |d| d["voter"] = json!(5), "voter_out_of_range"),
    ("not_manipulable: voter 0 can gain", "vote_not_manipulable", |d| d["voter"] = json!(0), "manipulable"),
    // marginal problems
    ("marg_upper: dual infeasible", "marg_upper", |d| d["y"][3] = json!("1/2"), "dual_infeasible"),
    ("marg_upper: bound below y.q", "marg_upper", |d| d["u"] = json!("1/2"), "bound_mismatch"),
    (
        "marg_upper: attaining joint off a table",
        "marg_upper",
        |d| d["p_star"] = json!(["1/5", "2/5", "0", "2/5"]),
        "attain_invalid",
    ),
    (
        "marg_upper: joint does not attain",
        "marg_upper",
        |d| d["p_star"] = json!(["0", "3/5", "2/5", "0"]),
        "attain_mismatch",
    ),
    ("marg_lower: dual infeasible", "marg_lower", |d| d["y"] = json!(["0", "0", "0", "1"]), "dual_infeasible"),
    (
        "marg_lower: attaining joint negative",
        "marg_lower",
        |d| d["p_star"] = json!(["-1/5", "4/5", "3/5", "-1/5"]),
        "attain_invalid",
    ),
    ("marg_verdict: verdict wrong", "marg_verdict", |d| d["verdict"] = json!("accept"), "verdict_mismatch"),
    ("marg_verdict: U off", "marg_verdict", |d| d["U"] = json!("1/2"), "bound_mismatch"),
    ("marg_nonidentified: same target", "marg_nonidentified", |d| d["p_prime"] = d["p"].clone(), "same_target"),
    (
        "marg_nonidentified: p_prime off the tables",
        "marg_nonidentified",
        |d| {
            d["p_prime"] = json!(["1", "0", "0", "0", "0", "0", "0", "0"]);
        },
        "attain_invalid",
    ),
    ("marg_no_joint: Farkas vector off", "marg_no_joint", |d| d["y"][0] = json!("-5"), "farkas_invalid"),
    (
        "marg_no_joint: y.q not negative",
        "marg_no_joint",
        |d| {
            d["y"] = json!(["0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0", "0"]);
        },
        "farkas_invalid",
    ),
    // F3b
    (
        "sat_unsat: no empty clause",
        "sat_unsat",
        |d| {
            let mut l = d["lrat"].as_array().unwrap().clone();
            l.pop();
            d["lrat"] = json!(l);
        },
        "no_empty_clause",
    ),
    (
        "sat_unsat: hint dropped",
        "sat_unsat",
        |d| {
            let mut h = d["lrat"][0][2].as_array().unwrap().clone();
            h.pop();
            d["lrat"][0][2] = json!(h);
        },
        "rup_failed",
    ),
    (
        "arrow_base: hint dropped",
        "arrow_base",
        |d| {
            let mut h = d["lrat"][0][2].as_array().unwrap().clone();
            h.pop();
            d["lrat"][0][2] = json!(h);
        },
        "rup_failed",
    ),
    (
        "arrow_base: no empty clause",
        "arrow_base",
        |d| {
            let l: Vec<Value> = d["lrat"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|s| !s[1].as_array().unwrap().is_empty())
                .cloned()
                .collect();
            d["lrat"] = json!(l);
        },
        "no_empty_clause",
    ),
    // evolutionary stability and exact potentials: one row per condition on the numbers
    ("game_ess: x sums to 3/2", "game_ess", |d| d["x"][0] = json!("1"), "x_is_dist"),
    ("game_ess: a better reply", "game_ess", |d| d["A"][0][1] = json!("4"), "x_best_reply"),
    (
        "game_ess: a best reply left out",
        "game_ess",
        |d| {
            d["B"] = json!([0]);
            d["L"] = json!([]);
            d["dv"] = json!([]);
        },
        "best_replies_listed",
    ),
    ("game_ess: pivot off", "game_ess", |d| d["dv"][0] = json!("1"), "ldl_product"),
    (
        "game_ess: factor not unit",
        "game_ess",
        |d| {
            d["L"][0][0] = json!("2");
            d["dv"][0] = json!("1/2");
        },
        "l_unit_lower",
    ),
    (
        "game_ess: an entry above the diagonal",
        "game_ess",
        |d| {
            d["A"] = json!([["0", "0", "0"], ["0", "-2", "-1"], ["0", "-1", "-1"]]);
            d["x"] = json!(["1", "0", "0"]);
            d["B"] = json!([0, 1, 2]);
            d["L"] = json!([["1", "1"], ["0", "1"]]);
            d["dv"] = json!(["1", "1"]);
        },
        "l_unit_lower",
    ),
    (
        "game_ess: a mixture that others enter",
        "game_ess",
        |d| {
            d["A"] = json!([["1", "0"], ["0", "1"]]);
            d["dv"][0] = json!("-2");
        },
        "pivots_positive",
    ),
    ("game_not_ess: x sums to 4/3", "game_not_ess", |d| d["x"][0] = json!("2/3"), "x_is_dist"),
    ("game_not_ess: y sums to 2", "game_not_ess", |d| d["y"][0] = json!("2"), "y_is_dist"),
    ("game_not_ess: y is x", "game_not_ess", |d| d["y"] = d["x"].clone(), "y_differs"),
    (
        "game_not_ess: y ties and loses against itself",
        "game_not_ess",
        |d| {
            d["A"] = json!([["-1", "2"], ["0", "1"]]);
            d["x"] = json!(["1/2", "1/2"]);
        },
        "y_refutes",
    ),
    ("game_potential: one entry off", "game_potential", |d| d["pot"][0] = json!("-7"), "potential_exact"),
    ("game_potential: off for player 1 alone", "game_potential", |d| d["u"][1][0] = json!("-5"), "potential_exact"),
    (
        "game_potential: off for player 2 alone",
        "game_potential",
        |d| {
            d["s"] = json!([2, 2, 2]);
            d["u"] = json!([vec!["0"; 8], vec!["0"; 8], ["1", "0", "0", "0", "0", "0", "0", "0"]]);
            d["pot"] = json!(vec!["0"; 8]);
            d["p"] = json!([0, 0, 0]);
        },
        "potential_exact",
    ),
    (
        "game_ess: the product off outside the diagonal alone",
        "game_ess",
        |d| {
            d["A"] = json!([["0", "0", "0"], ["0", "-1", "2"], ["0", "2", "-1"]]);
            d["x"] = json!(["1", "0", "0"]);
            d["B"] = json!([0, 1, 2]);
            d["L"] = json!([["1", "0"], ["0", "1"]]);
            d["dv"] = json!(["1", "1"]);
        },
        "ldl_product",
    ),
    (
        "game_ess: a strategy too many among the best replies",
        "game_ess",
        |d| {
            d["A"] = json!([["0", "0"], ["-1", "-3"]]);
            d["x"] = json!(["1", "0"]);
        },
        "best_replies_listed",
    ),
    ("game_potential: p not a maximizer", "game_potential", |d| d["p"] = json!([0, 0]), "p_maximizes"),
    (
        "game_no_potential: one payoff table for both",
        "game_no_potential",
        |d| d["u"][1] = d["u"][0].clone(),
        "loop_sum_nonzero",
    ),
    ("game_no_potential: one player moves twice", "game_no_potential", |d| d["j"] = json!(0), "loop_sum_nonzero"),
    // imaging: one row per condition on the numbers
    ("img_stack: a weight above the factor", "img_stack", |d| d["kernel"][0][0] = json!("2"), "factor_understated"),
    (
        "img_stack: error of another stage called proved",
        "img_stack",
        |d| d["e_source"][0] = json!("proved"),
        "source_not_supported",
    ),
    (
        "img_stack: a stage without an error of its own, measured",
        "img_stack",
        |d| {
            d["kind"][0] = json!("exact");
            d["e_source"][0] = json!("measured");
            d["scope"] = json!("listed_inputs");
        },
        "source_not_supported",
    ),
    (
        "img_stack: rounding with a declared error",
        "img_stack",
        |d| d["e_source"][1] = json!("declared"),
        "source_not_supported",
    ),
    (
        "img_stack: rounding without error",
        "img_stack",
        |d| {
            d["e"][1] = json!("0");
            d["U"] = json!("7/2");
        },
        "rounding_error_understated",
    ),
    (
        "img_stack: rounding with an error just below 1/2",
        "img_stack",
        |d| {
            d["e"][1] = json!("499/1000");
            d["U"] = json!("3999/1000");
        },
        "rounding_error_understated",
    ),
    (
        "img_stack: measured error, all inputs",
        "img_stack",
        |d| d["e_source"][0] = json!("measured"),
        "scope_exceeds_evidence",
    ),
    ("img_stack: U off", "img_stack", |d| d["U"] = json!("9/2"), "bound_mismatch"),
    ("img_stack: measured error above the bound", "img_stack", |d| d["M"] = json!("9/2"), "measured_exceeds_bound"),
    ("img_stack: dominant stage wrong", "img_stack", |d| d["dominant"] = json!(1), "dominant_mismatch"),
    ("img_stack: verdict wrong", "img_stack", |d| d["verdict"] = json!("abstain"), "verdict_mismatch"),
    ("img_grid: column gap", "img_grid", |d| d["x0"][1] = json!(5), "tile_gap"),
    (
        "img_grid: empty column",
        "img_grid",
        |d| {
            d["x0"] = json!([0, 4, 4, 8]);
            d["x1"] = json!([4, 4, 8, 10]);
        },
        "tile_empty",
    ),
    ("img_grid: last column short", "img_grid", |d| d["x1"][2] = json!(9), "grid_end_mismatch"),
    ("img_grid: last column beyond the image", "img_grid", |d| d["x1"][2] = json!(11), "grid_end_mismatch"),
    (
        "img_grid: columns out of order",
        "img_grid",
        |d| {
            d["x0"] = json!([4, 0, 8]);
            d["x1"] = json!([8, 4, 10]);
        },
        "tile_gap",
    ),
    ("img_grid: rows overlap", "img_grid", |d| d["y0"][1] = json!(3), "tile_overlap"),
    ("img_grid: column factor off", "img_grid", |d| d["fx"][0] = json!("3"), "level_factor_mismatch"),
    ("img_grid: row factor off", "img_grid", |d| d["fy"][0] = json!("2"), "level_factor_mismatch"),
];

#[test]
fn recheck_every_spec() {
    let mut t = T { pass: 0, fail: 0 };
    let py = root().join("python");

    // 1. coverage
    let reg: Vec<&str> = SPECS.iter().map(|(s, _)| *s).collect();
    let have: Vec<&str> = RECHECKED.iter().map(|(s, _)| *s).collect();
    for s in &reg {
        t.check(&format!("coverage [{s}]: registry spec has a Rust re-check"), have.contains(s));
    }
    for s in &have {
        t.check(&format!("coverage [{s}]: re-checked spec is in the registry"), reg.contains(s));
    }

    // 2. corpus
    let mut agreed: Vec<String> = Vec::new();
    let mut n_corpus = 0;
    for dir in [py.join("corpus"), py.join("examples"), py.join("custodes_cert").join("selftest_certs")] {
        for p in jsons(&dir) {
            let c = match Certificate::from_json(&read(&p)) {
                Ok(c) => c,
                Err(e) => {
                    t.check(&format!("corpus {}: validates: {}", p.display(), e.0), false);
                    continue;
                }
            };
            n_corpus += 1;
            let out = rc(&c);
            if expected_reject(&p) {
                t.check(
                    &format!("corpus {} (expected REJECT): refused, got {out:?}", p.display()),
                    matches!(out, RecheckOutcome::Disagrees(_)),
                );
            } else {
                t.check(
                    &format!("corpus {} ({}): agreed, got {out:?}", p.display(), c.spec_id),
                    out == RecheckOutcome::Agrees,
                );
                agreed.push(c.spec_id.clone());
            }
        }
    }
    println!("corpus certificates decided: {n_corpus}");
    for s in &reg {
        t.check(&format!("coverage [{s}]: some corpus certificate is agreed with"), agreed.iter().any(|a| a == s));
    }

    // 3. existing planted faults
    let mut n_faults = 0;
    for fam in std::fs::read_dir(py.join("faults")).unwrap() {
        let dir = fam.unwrap().path();
        let toml = dir.join("faults.toml");
        if !toml.is_file() {
            continue;
        }
        for (file, by) in faults(&toml) {
            n_faults += 1;
            let res = Certificate::from_json(&read(&dir.join(&file)));
            let name = format!("fault {}/{file} (refused_by {by:?})", dir.display());
            match res {
                Err(e) => t.check(&format!("{name}: refused by the form check ({})", e.0), true),
                Ok(c) => {
                    let out = rc(&c);
                    t.check(
                        &format!("{name}: re-check refuses, got {out:?}"),
                        matches!(out, RecheckOutcome::Disagrees(_)),
                    );
                }
            }
        }
    }
    let gates = root().join("gates").join("fixtures");
    for g in ["g5", "g6"] {
        for case in std::fs::read_dir(gates.join(g)).unwrap() {
            let case = case.unwrap().path();
            let cname = case.file_name().unwrap().to_string_lossy().to_string();
            let refuse = cname.contains("kernel_rejects") || (g == "g6" && cname.starts_with("fail_"));
            if !refuse || !case.join("certs").is_dir() {
                continue;
            }
            for p in jsons(&case.join("certs")) {
                if let Ok(c) = Certificate::from_json(&read(&p)) {
                    n_faults += 1;
                    let out = rc(&c);
                    t.check(
                        &format!(
                            "fixture {g}/{cname}/{}: re-check refuses, got {out:?}",
                            p.file_name().unwrap().to_string_lossy()
                        ),
                        matches!(out, RecheckOutcome::Disagrees(_)),
                    );
                }
            }
        }
    }
    println!("existing planted faults refused: {n_faults}");

    // 4. planted faults per condition
    let base_dir = py.join("custodes_cert").join("selftest_certs");
    let mut controls: Vec<&str> = Vec::new();
    for (label, base, f, want) in PLANTED {
        let b = Certificate::from_json(&read(&base_dir.join(format!("{base}.json")))).unwrap();
        if !controls.contains(base) {
            controls.push(base);
            t.check(&format!("control [{base}]: the unmutated base is agreed with"), rc(&b) == RecheckOutcome::Agrees);
        }
        let mut d = b.data.clone();
        f(&mut d);
        match Certificate::from_json(&Certificate::make(&b.spec_id, &b.field, d).to_json()) {
            Err(e) => t.check(&format!("planted [{label}]: form is valid (got {})", e.0), false),
            Ok(c) => {
                let out = rc(&c);
                let ok = matches!(&out, RecheckOutcome::Disagrees(m) if m.starts_with(&format!("{want}:")));
                t.check(&format!("planted [{label}]: refused as {want}, got {out:?}"), ok);
            }
        }
    }
    let specs_planted: Vec<String> = PLANTED
        .iter()
        .map(|(_, b, _, _)| Certificate::from_json(&read(&base_dir.join(format!("{b}.json")))).unwrap().spec_id)
        .collect();
    for s in &reg {
        t.check(&format!("coverage [{s}]: at least one planted fault"), specs_planted.iter().any(|p| p == s));
    }
    println!("planted faults per condition: {}", PLANTED.len());

    // a rounding stage may name a measured error, below 1/2 as well, for a claim about the listed inputs
    let mut c = Certificate::from_json(&read(&base_dir.join("img_stack.json"))).unwrap();
    c.data["e_source"][1] = json!("measured");
    c.data["e"][1] = json!("0");
    c.data["U"] = json!("7/2");
    c.data["scope"] = json!("listed_inputs");
    t.check("img_stack: a measured rounding error of 0 is agreed with", rc(&c) == RecheckOutcome::Agrees);

    // 5. the Arrow CNF against the producer's DIMACS files
    for (n, m, file) in [(2, 3, "arrow_2x3_all.cnf"), (3, 3, "arrow_3x3_all.cnf")] {
        let text = read(&py.join("corpus").join("sat").join("src").join(file));
        let mut clauses: Vec<Vec<i64>> = Vec::new();
        let mut cur = Vec::new();
        for tok in text.lines().filter(|l| !l.starts_with('c') && !l.starts_with('p')).flat_map(str::split_whitespace) {
            let x: i64 = tok.parse().unwrap();
            if x == 0 {
                clauses.push(std::mem::take(&mut cur));
            } else {
                cur.push(x);
            }
        }
        let ours: Vec<Vec<i64>> = custodes_check::arrow_cnf_dimacs(n, m);
        t.check(&format!("arrow CNF {n}x{m} equals {file} ({} clauses)", clauses.len()), ours == clauses);
    }

    println!("PASS={} FAIL={}", t.pass, t.fail);
    assert_eq!(t.fail, 0, "{} checks failed", t.fail);
}

/// Data whose form is wrong: Lean refuses each `bad` (tests/test_data_in_lean.py) and so does the re-check; the
/// same data without the fault, `good`, is agreed with. The certificates are built in memory, so `from_json` has
/// not looked at them first.
#[test]
fn recheck_refuses_what_lean_refuses_in_the_data() {
    let file: Value =
        serde_json::from_str(&read(&root().join("tests/fixtures/data_in_lean/planted.json"))).expect("planted.json");
    let cases = file["cases"].as_array().expect("cases");
    assert!(cases.len() >= 49, "{} cases", cases.len());
    let mut wrong = Vec::new();
    for c in cases {
        let id = c["spec_id"].as_str().expect("spec_id");
        let field = SPECS.iter().find(|(s, _)| *s == id).expect("a spec of the registry").1;
        for (which, agrees) in [("good", true), ("bad", false)] {
            let data = c[which].as_object().expect("data").clone();
            let out = rc(&Certificate::make(id, field, data));
            let ok = if agrees {
                out == RecheckOutcome::Agrees
            } else {
                matches!(&out, RecheckOutcome::Disagrees(m) if m.starts_with("malformed: "))
            };
            if !ok {
                wrong.push(format!("{} ({which}): {out:?}", c["name"]));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
