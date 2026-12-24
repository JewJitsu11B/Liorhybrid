//! The shape-only arms of `spec::check_data` for the v0.1.8.1 families (coalitions, moderation, collective
//! decision, minimal infeasibility, marginal problems), for evolutionary stability and exact potentials and for
//! imaging, against the Python corpus and planted faults. Prints PASS/FAIL counts; any FAIL fails the test.
//! Run: cargo test -p custodes-cert --test spec_arms -- --nocapture
//!
//! 1. Every corpus certificate of the six families validates in Rust (same canonical bytes, same sha256,
//!    same form). The older corpora (lp, games) are swept too, as a control.
//! 2. The Python planted faults (python/faults/{voting,coop,iis,evolution,imaging}/faults.toml): a fault whose `refused_by`
//!    names "schema" must be refused by Rust (the arm mirrors the Python decoder); every other fault must be
//!    ACCEPTED here, because its corruption is a value the kernel judges, and refusing it in the schema
//!    would hide it from the kernel. The marginal family keeps its planted faults in python/check_marginal.py
//!    (`corrupt` and `PLANTED`, no faults.toml); all ten are value faults, rebuilt here and required to be
//!    ACCEPTED for the same reason.
//! 3. Planted shape faults built here from a valid corpus certificate (re-sealed, so the sha256 is right and
//!    only the form is wrong), each refused with a named reason; the unmutated certificate is the control.
use custodes_cert::spec::SPECS;
use custodes_cert::{dec_q, enc_q, Certificate};
use custodes_core::Q;
use num_traits::Zero;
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

fn jsons(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    v.sort();
    v
}

/// (file, refused_by) for every [[fault]] of a faults.toml written by gen_*_corpus.py (one key per line).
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

/// Re-seal `base` with its data changed by `f`, then parse it back: the form is all that differs.
fn mutate(base: &Certificate, f: impl Fn(&mut Map<String, Value>)) -> Result<Certificate, String> {
    let mut d = base.data.clone();
    f(&mut d);
    Certificate::from_json(&Certificate::make(&base.spec_id, &base.field, d).to_json()).map_err(|e| e.0)
}

fn rat(v: &Value) -> Q {
    dec_q(v).unwrap()
}

fn rat_vec(v: &Value) -> Vec<Q> {
    v.as_array().unwrap().iter().map(rat).collect()
}

fn enc_vec(v: &[Q]) -> Value {
    Value::Array(v.iter().map(|x| Value::String(enc_q(x))).collect())
}

/// A chain with one weight of 1/n in each place: stage i lists `sizes[i]` weights, its factor is 1.
fn many_weights(sizes: &[usize]) -> Map<String, Value> {
    let n = sizes.len();
    let kernel: Vec<Vec<String>> =
        sizes.iter().map(|k| vec![enc_q(&Q::new(1.into(), (*k as i64).into())); *k]).collect();
    let data = json!({"n": n, "d0": "0", "kind": vec!["exact"; n], "e_source": vec!["proved"; n], "e": vec!["0"; n],
        "L": vec!["1"; n], "kernel": kernel, "U": "0", "M": "0", "t": "1", "dominant": 0, "scope": "all_inputs",
        "verdict": "pass"});
    data.as_object().unwrap().clone()
}

/// `corrupt` of python/check_marginal.py, one named corruption (values only; the form is untouched).
fn marg_corrupt(d: &mut Map<String, Value>, how: &str) {
    let fifth = Q::new(1.into(), 5.into());
    match how {
        "dual_cell_off" => {
            let mut y = rat_vec(&d["y"]);
            let i = (0..y.len()).fold(0, |b, j| if y[j] > y[b] { j } else { b });
            y[i] -= Q::new(1.into(), rat(&d["u"]).denom().clone());
            d.insert("y".into(), enc_vec(&y));
        }
        "u_unit_below" => {
            let u = rat(&d["u"]);
            let below = &u - Q::new(1.into(), u.denom().clone());
            d.insert("u".into(), Value::String(enc_q(&below)));
        }
        "p_star_entry_off" => {
            let mut p = rat_vec(&d["p_star"]);
            let i = p.iter().position(|x| *x > Q::zero()).unwrap();
            let n = p.len();
            p[i] -= &fifth;
            p[(i + 1) % n] += &fifth;
            d.insert("p_star".into(), enc_vec(&p));
        }
        "p_star_negative" => {
            let mut p = rat_vec(&d["p_star"]);
            p[0] -= &fifth;
            p[1] += &fifth;
            p[2] += &fifth;
            p[3] -= &fifth;
            d.insert("p_star".into(), enc_vec(&p));
        }
        "inconsistent_tables" | "tables_disagree" => d["tables"][1] = json!(["1/8", "3/8", "1/8", "3/8"]),
        "p_prime_equals_p" => {
            let p = d["p"].clone();
            d.insert("p_prime".into(), p);
        }
        "verdict_to_accept" => {
            d.insert("verdict".into(), json!("accept"));
        }
        "tables_consistent" => d["tables"][2] = json!(["1/2", "0", "0", "1/2"]),
        "farkas_y_off" => {
            let y0 = rat(&d["y"][0]) - Q::new(5.into(), 1.into());
            d["y"][0] = Value::String(enc_q(&y0));
        }
        _ => panic!("unknown corruption {how}"),
    }
}

type Mutation = (&'static str, &'static str, Box<dyn Fn(&mut Map<String, Value>)>);

#[test]
fn spec_arms() {
    let mut t = T { pass: 0, fail: 0 };
    let r = root();
    let py = r.join("python");

    // 1. corpora
    let mut seen: Vec<String> = Vec::new();
    for fam in ["voting", "coop", "moderation", "iis", "marginal", "evolution", "imaging", "lp", "games"] {
        let files = jsons(&py.join("corpus").join(fam));
        t.check(&format!("corpus {fam}: nonempty"), !files.is_empty());
        for p in files {
            match Certificate::from_json(&read(&p)) {
                Ok(c) => seen.push(c.spec_id),
                Err(e) => t.check(&format!("corpus {} validates in Rust: {}", p.display(), e.0), false),
            }
        }
    }
    let single = ["Q.lp_iis", "Q.game_ess", "Q.game_not_ess", "Q.game_potential", "Q.game_no_potential"];
    let new_family = |s: &str| {
        ["Q.vote_", "Q.coop_", "Q.mod_", "Q.marg_", "Q.img_"].iter().any(|p| s.starts_with(p)) || single.contains(&s)
    };
    for (id, _) in SPECS.iter().filter(|(s, _)| new_family(s)) {
        t.check(&format!("{id}: some corpus certificate exercises its arm"), seen.iter().any(|s| s == id));
    }

    // 2. the Python planted faults
    for fam in ["voting", "coop", "iis", "evolution", "imaging"] {
        let dir = py.join("faults").join(fam);
        let fs = faults(&dir.join("faults.toml"));
        t.check(&format!("faults {fam}: manifest read"), fs.len() >= 10);
        for (file, layers) in fs {
            let res = Certificate::from_json(&read(&dir.join(&file)));
            if layers.iter().any(|l| l == "schema") {
                t.check(&format!("fault {fam}/{file}: refused by the Rust arm (schema layer)"), res.is_err());
            } else {
                t.check(
                    &format!(
                        "fault {fam}/{file}: form is valid, so the value corruption reaches the kernel ({:?})",
                        res.as_ref().err().map(|e| &e.0)
                    ),
                    res.is_ok(),
                );
            }
        }
    }

    // 2b. the marginal planted faults of python/check_marginal.py (PLANTED), rebuilt by the same corruptions
    let mdir = py.join("corpus").join("marginal");
    let marg_planted = [
        ("sixty_forty_upper", "dual_cell_off"),
        ("sixty_forty_upper", "u_unit_below"),
        ("sixty_forty_upper", "p_star_entry_off"),
        ("sixty_forty_lower", "p_star_negative"),
        ("xor_upper", "inconsistent_tables"),
        ("xor_nonidentified", "p_prime_equals_p"),
        ("sixty_forty_tie", "verdict_to_accept"),
        ("specker_no_joint", "tables_consistent"),
        ("specker_no_joint", "farkas_y_off"),
        ("xor_threeway_point", "tables_disagree"),
    ];
    for (name, how) in marg_planted {
        let base = Certificate::from_json(&read(&mdir.join(format!("{name}.json")))).unwrap();
        let before = base.data.clone();
        let res = mutate(&base, |d| marg_corrupt(d, how));
        let changed = res.as_ref().is_ok_and(|c| c.data != before);
        t.check(
            &format!(
                "marginal value fault {name}/{how}: form is valid, so the value corruption reaches the kernel ({:?})",
                res.as_ref().err()
            ),
            res.is_ok() && changed,
        );
    }

    // 3. planted shape faults
    let load = |fam: &str, name: &str| Certificate::from_json(&read(&py.join("corpus").join(fam).join(name))).unwrap();
    let cases: Vec<(Certificate, Vec<Mutation>)> = vec![
        (
            load("voting", "borda_vs_condorcet_borda.json"),
            vec![
                (
                    "n = 7",
                    "n must be an integer in [1, 6]",
                    Box::new(|d| {
                        d.insert("n".into(), json!(7));
                    }),
                ),
                (
                    "n = 0",
                    "n must be an integer in [1, 6]",
                    Box::new(|d| {
                        d.insert("n".into(), json!(0));
                    }),
                ),
                (
                    "n a string",
                    "n must be an integer",
                    Box::new(|d| {
                        d.insert("n".into(), json!("3"));
                    }),
                ),
                (
                    "alternative 3 for n = 3",
                    "ballots[0] entry must be an integer in [0, 2]",
                    Box::new(|d| {
                        d["ballots"][0][2] = json!(3);
                    }),
                ),
                (
                    "negative alternative",
                    "ballots[1] entry must be an integer in [0, 2]",
                    Box::new(|d| {
                        d["ballots"][1][0] = json!(-1);
                    }),
                ),
                (
                    "ballot longer than n",
                    "ballots[0] must be a list of at most n = 3",
                    Box::new(|d| {
                        d["ballots"][0] = json!([0, 1, 2, 0]);
                    }),
                ),
                (
                    "no ballots",
                    "ballots must be a list of 1 to 100",
                    Box::new(|d| {
                        d.insert("ballots".into(), json!([]));
                    }),
                ),
                (
                    "negative count",
                    "counts[0] must be an integer in [0, 100]",
                    Box::new(|d| {
                        d["counts"][0] = json!(-1);
                    }),
                ),
                (
                    "counts too short",
                    "counts must give one multiplicity per ballot",
                    Box::new(|d| {
                        d.insert("counts".into(), json!([3]));
                    }),
                ),
                (
                    "101 voters",
                    "counts expand to 101 voters",
                    Box::new(|d| {
                        d.insert("counts".into(), json!([51, 50]));
                    }),
                ),
                (
                    "no voters",
                    "counts expand to 0 voters; at least 1 is needed",
                    Box::new(|d| {
                        d.insert("counts".into(), json!([0, 0]));
                    }),
                ),
                (
                    "winner repeated",
                    "winners: an alternative appears twice",
                    Box::new(|d| {
                        d.insert("winners".into(), json!([1, 1]));
                    }),
                ),
                (
                    "winner out of range",
                    "winners entry must be an integer in [0, 2]",
                    Box::new(|d| {
                        d.insert("winners".into(), json!([5]));
                    }),
                ),
                (
                    "scores of length 2",
                    "scores must list n = 3 integers",
                    Box::new(|d| {
                        d.insert("scores".into(), json!([6, 7]));
                    }),
                ),
                (
                    "negative score",
                    "scores[0] must be an integer",
                    Box::new(|d| {
                        d["scores"][0] = json!(-6);
                    }),
                ),
                (
                    "unknown key",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("tiebreak".into(), json!([0, 1, 2]));
                    }),
                ),
                (
                    "winners missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("winners");
                    }),
                ),
            ],
        ),
        (
            load("voting", "condorcet_paradox_no_winner.json"),
            vec![
                (
                    "defeater key repeated",
                    "defeaters: an alternative has two entries",
                    Box::new(|d| {
                        d.insert("defeaters".into(), json!([[0, 2], [0, 1], [2, 1]]));
                    }),
                ),
                (
                    "defeater out of range",
                    "defeaters[0] d must be an integer in [0, 2]",
                    Box::new(|d| {
                        d["defeaters"][0][1] = json!(3);
                    }),
                ),
                (
                    "defeater not a pair",
                    "defeaters[1] must be an [x, d] pair",
                    Box::new(|d| {
                        d["defeaters"][1] = json!([1]);
                    }),
                ),
                (
                    "no defeaters",
                    "defeaters must be a list of 1 to n = 3",
                    Box::new(|d| {
                        d.insert("defeaters".into(), json!([]));
                    }),
                ),
            ],
        ),
        (
            load("voting", "borda_manipulation.json"),
            vec![
                (
                    "unknown rule",
                    "rule must be one of",
                    Box::new(|d| {
                        d.insert("rule".into(), json!("approval"));
                    }),
                ),
                (
                    "dictator index without the dictator rule",
                    "the key dictator must be present exactly",
                    Box::new(|d| {
                        d.insert("dictator".into(), json!(0));
                    }),
                ),
                (
                    "dictator rule without its index",
                    "the key dictator must be present exactly",
                    Box::new(|d| {
                        d.insert("rule".into(), json!("dictator"));
                    }),
                ),
                (
                    "voter 100",
                    "voter must be an integer in [0, 99]",
                    Box::new(|d| {
                        d.insert("voter".into(), json!(100));
                    }),
                ),
                (
                    "negative voter",
                    "voter must be an integer",
                    Box::new(|d| {
                        d.insert("voter".into(), json!(-1));
                    }),
                ),
                (
                    "tie-break entry out of range",
                    "tiebreak entry must be an integer in [0, 2]",
                    Box::new(|d| {
                        d["tiebreak"][0] = json!(7);
                    }),
                ),
                (
                    "misreport too long",
                    "misreport must be a list of at most n = 3",
                    Box::new(|d| {
                        d.insert("misreport".into(), json!([0, 2, 1, 0]));
                    }),
                ),
                (
                    "misreport missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("misreport");
                    }),
                ),
            ],
        ),
        (
            load("voting", "dictatorship_not_manipulable.json"),
            vec![
                (
                    "dictator 100",
                    "dictator must be an integer in [0, 2]",
                    Box::new(|d| {
                        d.insert("dictator".into(), json!(100));
                    }),
                ),
                (
                    "dictator 3 of 3 voters",
                    "dictator must be an integer in [0, 2]",
                    Box::new(|d| {
                        d.insert("dictator".into(), json!(3));
                    }),
                ),
                (
                    "dictator 2 of 2 counted voters",
                    "dictator must be an integer in [0, 1]",
                    Box::new(|d| {
                        d.insert("counts".into(), json!([1, 0, 1]));
                        d.insert("dictator".into(), json!(2));
                    }),
                ),
                (
                    "a misreport on the not-manipulable claim",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("misreport".into(), json!([0, 1, 2]));
                    }),
                ),
            ],
        ),
        (
            load("coop", "majority_three_empty.json"),
            vec![
                (
                    "n = 9",
                    "n must be an integer in [1, 8]",
                    Box::new(|d| {
                        d.insert("n".into(), json!(9));
                    }),
                ),
                (
                    "v of 7 entries",
                    "v: expected length 8",
                    Box::new(|d| {
                        d["v"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "mask 0",
                    "lambda[0] mask must be an integer in [1, 7]",
                    Box::new(|d| {
                        d["lambda"][0][0] = json!(0);
                    }),
                ),
                (
                    "mask 8",
                    "lambda[0] mask must be an integer in [1, 7]",
                    Box::new(|d| {
                        d["lambda"][0][0] = json!(8);
                    }),
                ),
                (
                    "mask repeated",
                    "lambda: mask 5 appears twice",
                    Box::new(|d| {
                        d["lambda"][0][0] = json!(5);
                    }),
                ),
                (
                    "weight not canonical",
                    "lambda[0] weight",
                    Box::new(|d| {
                        d["lambda"][0][1] = json!("2/4");
                    }),
                ),
                (
                    "empty lambda",
                    "lambda must be a nonempty list",
                    Box::new(|d| {
                        d.insert("lambda".into(), json!([]));
                    }),
                ),
                (
                    "x on the empty-core claim",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("x".into(), json!(["0"]));
                    }),
                ),
            ],
        ),
        (
            load("coop", "glove_one_left_two_right.json"),
            vec![
                (
                    "x of 2 entries",
                    "x: expected length 3",
                    Box::new(|d| {
                        d["x"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "x entry a float string",
                    "x: ",
                    Box::new(|d| {
                        d["x"][0] = json!("0.5");
                    }),
                ),
            ],
        ),
        (
            load("evolution", "rps_win_counts_more.json"),
            vec![
                (
                    "payoff a decimal",
                    "A: ",
                    Box::new(|d| {
                        d["A"][0][1] = json!("-1.0");
                    }),
                ),
                (
                    "payoff not reduced",
                    "A: ",
                    Box::new(|d| {
                        d["A"][2][1] = json!("4/2");
                    }),
                ),
                (
                    "table not square",
                    "A must be square",
                    Box::new(|d| {
                        d["A"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "empty table",
                    "A: empty matrix",
                    Box::new(|d| {
                        d.insert("A".into(), json!([]));
                    }),
                ),
                (
                    "17 strategies",
                    "A must have 1 to 16 rows",
                    Box::new(|d| {
                        d.insert("A".into(), json!(vec![vec!["0"; 17]; 17]));
                    }),
                ),
                (
                    "mixture short",
                    "x: expected length 3, got 2",
                    Box::new(|d| {
                        d["x"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "no best reply",
                    "B must list at least one of the strategies 0 to 2",
                    Box::new(|d| {
                        d.insert("B".into(), json!([]));
                    }),
                ),
                (
                    "best replies unordered",
                    "B must list at least one of the strategies 0 to 2",
                    Box::new(|d| {
                        d.insert("B".into(), json!([1, 0, 2]));
                    }),
                ),
                (
                    "best reply repeated",
                    "B must list at least one of the strategies 0 to 2",
                    Box::new(|d| {
                        d.insert("B".into(), json!([0, 1, 1]));
                    }),
                ),
                (
                    "best reply out of range",
                    "B must list at least one of the strategies 0 to 2",
                    Box::new(|d| {
                        d["B"][2] = json!(3);
                    }),
                ),
                (
                    "best reply negative",
                    "B must list at least one of the strategies 0 to 2",
                    Box::new(|d| {
                        d["B"][0] = json!(-1);
                    }),
                ),
                (
                    "best reply left out, factors kept",
                    "L: expected 1 rows, got 2",
                    Box::new(|d| {
                        d["B"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "factor row short",
                    "L: expected 2 columns, got 1",
                    Box::new(|d| {
                        d["L"] = json!([["1"], ["1/2"]]);
                    }),
                ),
                (
                    "pivot missing",
                    "dv: expected length 2, got 1",
                    Box::new(|d| {
                        d["dv"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "pivot not reduced",
                    "dv: ",
                    Box::new(|d| {
                        d["dv"][1] = json!("6/8");
                    }),
                ),
                (
                    "extra key",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("y".into(), json!(["1", "0", "0"]));
                    }),
                ),
            ],
        ),
        (
            load("evolution", "rps_uniform_not_stable.json"),
            vec![
                (
                    "second mixture short",
                    "y: expected length 3, got 2",
                    Box::new(|d| {
                        d["y"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "second mixture a number",
                    "y: ",
                    Box::new(|d| {
                        d["y"][0] = json!(1);
                    }),
                ),
                (
                    "row short",
                    "A: ragged matrix",
                    Box::new(|d| {
                        d["A"][1].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "second mixture missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("y");
                    }),
                ),
                (
                    "data of the other kind",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("B".into(), json!([0]));
                    }),
                ),
            ],
        ),
        (
            load("evolution", "three_drivers.json"),
            vec![
                (
                    "potential short",
                    "pot: expected length 8, got 7",
                    Box::new(|d| {
                        d["pot"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "potential not reduced",
                    "pot: ",
                    Box::new(|d| {
                        d["pot"][0] = json!("-24/2");
                    }),
                ),
                (
                    "payoffs of one player missing",
                    "u: expected 3 rows, got 2",
                    Box::new(|d| {
                        d["u"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "strategy out of range",
                    "p must list one in-range strategy per player",
                    Box::new(|d| {
                        d["p"][1] = json!(2);
                    }),
                ),
                (
                    "profile short",
                    "p must list one in-range strategy per player",
                    Box::new(|d| {
                        d["p"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "extra key",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("i".into(), json!(0));
                    }),
                ),
            ],
        ),
        (
            load("evolution", "jordan.json"),
            vec![
                (
                    "player out of range",
                    "j out of range",
                    Box::new(|d| {
                        d["j"] = json!(3);
                    }),
                ),
                (
                    "first player out of range",
                    "i out of range",
                    Box::new(|d| {
                        d["i"] = json!(3);
                    }),
                ),
                (
                    "strategy of the second player out of range",
                    "b out of range",
                    Box::new(|d| {
                        d["b"] = json!(2);
                    }),
                ),
                (
                    "strategy of the first player out of range",
                    "a out of range",
                    Box::new(|d| {
                        d["a"] = json!(2);
                    }),
                ),
                (
                    "player negative",
                    "j must be a non-negative integer",
                    Box::new(|d| {
                        d["j"] = json!(-1);
                    }),
                ),
                (
                    "profile out of range",
                    "p must list one in-range strategy per player",
                    Box::new(|d| {
                        d["p"][2] = json!(2);
                    }),
                ),
                (
                    "payoff a decimal",
                    "u: ",
                    Box::new(|d| {
                        d["u"][0][0] = json!("0.5");
                    }),
                ),
                (
                    "table short",
                    "u: ragged matrix",
                    Box::new(|d| {
                        d["u"][2].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "second change missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("b");
                    }),
                ),
            ],
        ),
        (
            load("imaging", "stack_pass.json"),
            vec![
                (
                    "one stage more than the limit",
                    "n must be an integer in [1, 64]",
                    Box::new(|d| {
                        d.insert("n".into(), json!(65));
                    }),
                ),
                (
                    "n larger than the lists",
                    "kind must be a list of 4 to 4 entries",
                    Box::new(|d| {
                        d.insert("n".into(), json!(4));
                    }),
                ),
                (
                    "unknown kind",
                    "kind[1] must be one of exact, round, other",
                    Box::new(|d| {
                        d["kind"][1] = json!("rounding");
                    }),
                ),
                (
                    "unknown source",
                    "e_source[0] must be one of proved, declared, measured",
                    Box::new(|d| {
                        d["e_source"][0] = json!("assumed");
                    }),
                ),
                (
                    "unknown scope",
                    "scope must be one of all_inputs, listed_inputs",
                    Box::new(|d| {
                        d.insert("scope".into(), json!("all"));
                    }),
                ),
                (
                    "verdict of another family",
                    "verdict must be one of pass, fail, abstain",
                    Box::new(|d| {
                        d.insert("verdict".into(), json!("accept"));
                    }),
                ),
                (
                    "negative stage error",
                    "e[0] must be nonnegative",
                    Box::new(|d| {
                        d["e"][0] = json!("-1");
                    }),
                ),
                (
                    "negative factor",
                    "L[2] must be nonnegative",
                    Box::new(|d| {
                        d["L"][2] = json!("-1");
                    }),
                ),
                (
                    "negative budget",
                    "t must be nonnegative",
                    Box::new(|d| {
                        d.insert("t".into(), json!("-5"));
                    }),
                ),
                (
                    "stage error a decimal",
                    "e[1]: ",
                    Box::new(|d| {
                        d["e"][1] = json!("0.5");
                    }),
                ),
                (
                    "weight not reduced",
                    "kernel[2]: ",
                    Box::new(|d| {
                        d["kernel"][2][1] = json!("2/4");
                    }),
                ),
                (
                    "weight list missing",
                    "kernel must be a list of 3 to 3 entries",
                    Box::new(|d| {
                        d["kernel"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "weights not a list",
                    "kernel[0] must be a list of weights",
                    Box::new(|d| {
                        d["kernel"][0] = json!("1");
                    }),
                ),
                (
                    "negative bound of the chain",
                    "U must be nonnegative",
                    Box::new(|d| {
                        d.insert("U".into(), json!("-1"));
                    }),
                ),
                (
                    "negative margin",
                    "M must be nonnegative",
                    Box::new(|d| {
                        d.insert("M".into(), json!("-1"));
                    }),
                ),
                (
                    "one weight too many in one stage",
                    "kernel holds more than 400 weights",
                    Box::new(|d| {
                        *d = many_weights(&[401]);
                    }),
                ),
                (
                    "one weight too many in all stages together",
                    "kernel holds more than 400 weights",
                    Box::new(|d| {
                        *d = many_weights(&[1, 200, 200]);
                    }),
                ),
                (
                    "dominant past the last possible stage",
                    "dominant must be an integer in [0, 63]",
                    Box::new(|d| {
                        d.insert("dominant".into(), json!(64));
                    }),
                ),
                (
                    "extra key",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("color".into(), json!("red"));
                    }),
                ),
            ],
        ),
        (
            load("imaging", "grid_small.json"),
            vec![
                (
                    "width zero",
                    "W must be an integer in [1, 9007199254740991]",
                    Box::new(|d| {
                        d.insert("W".into(), json!(0));
                    }),
                ),
                (
                    "height above 2^53 - 1",
                    "H must be an integer in [1, 9007199254740991]",
                    Box::new(|d| {
                        d.insert("H".into(), json!(1u64 << 53));
                    }),
                ),
                (
                    "end of a row missing",
                    "y1 must be a list of 2 to 2 entries",
                    Box::new(|d| {
                        d["y1"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "no column",
                    "x0 must be a list of 1 to 4096 entries",
                    Box::new(|d| {
                        d.insert("x0".into(), json!([]));
                    }),
                ),
                (
                    "start of a column negative",
                    "x0[0] must be an integer in [0, 9007199254740991]",
                    Box::new(|d| {
                        d["x0"][0] = json!(-1);
                    }),
                ),
                (
                    "level without a column",
                    "lw[0] must be an integer in [1, 9007199254740991]",
                    Box::new(|d| {
                        d["lw"][0] = json!(0);
                    }),
                ),
                (
                    "height of a level missing",
                    "lh must be a list of 1 to 1 entries",
                    Box::new(|d| {
                        d.insert("lh".into(), json!([]));
                    }),
                ),
                (
                    "33 levels",
                    "lw must be a list of 0 to 32 entries",
                    Box::new(|d| {
                        d.insert("lw".into(), json!(vec![1; 33]));
                    }),
                ),
                (
                    "level factor not reduced",
                    "fx: ",
                    Box::new(|d| {
                        d["fx"][0] = json!("4/2");
                    }),
                ),
                (
                    "level factor missing",
                    "fy: expected length 1, got 0",
                    Box::new(|d| {
                        d["fy"].as_array_mut().unwrap().pop();
                    }),
                ),
            ],
        ),
        (
            load("moderation", "dose_cond_accept.json"),
            vec![
                (
                    "n = 13",
                    "n must be an integer in [1, 12]",
                    Box::new(|d| {
                        d.insert("n".into(), json!(13));
                    }),
                ),
                (
                    "x = n",
                    "x must be an integer in [0, 4]",
                    Box::new(|d| {
                        d.insert("x".into(), json!(5));
                    }),
                ),
                (
                    "negative tau",
                    "tau must be nonnegative",
                    Box::new(|d| {
                        d.insert("tau".into(), json!("-1"));
                    }),
                ),
                (
                    "negative L",
                    "L must be nonnegative",
                    Box::new(|d| {
                        d.insert("L".into(), json!("-1/2"));
                    }),
                ),
                (
                    "negative U",
                    "U must be nonnegative",
                    Box::new(|d| {
                        d.insert("U".into(), json!("-3"));
                    }),
                ),
                (
                    "unknown verdict",
                    "verdict must be one of",
                    Box::new(|d| {
                        d.insert("verdict".into(), json!("ambiguous"));
                    }),
                ),
                (
                    "d not square",
                    "stratum.d must be an 5 x 5 table",
                    Box::new(|d| {
                        d["stratum"]["d"][0].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "negative distance",
                    "stratum.d entry must be nonnegative",
                    Box::new(|d| {
                        d["stratum"]["d"][0][1] = json!("-1");
                    }),
                ),
                (
                    "point out of range",
                    "stratum.pts entry must be an integer in [0, 4]",
                    Box::new(|d| {
                        d["stratum"]["pts"][0] = json!(5);
                    }),
                ),
                (
                    "pts and vals of different lengths",
                    "pts and vals must be lists of equal length",
                    Box::new(|d| {
                        d["stratum"]["vals"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "negative observation",
                    "stratum.vals entry must be nonnegative",
                    Box::new(|d| {
                        d["stratum"]["vals"][0] = json!("-2");
                    }),
                ),
                (
                    "extra key in the stratum",
                    "stratum: unknown data key",
                    Box::new(|d| {
                        d["stratum"]["k"] = json!(2);
                    }),
                ),
            ],
        ),
        (
            load("moderation", "dose_contrast_accept.json"),
            vec![
                (
                    "one stratum",
                    "strata must be a list of exactly two strata",
                    Box::new(|d| {
                        d["strata"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "negative L2",
                    "L2 must be nonnegative",
                    Box::new(|d| {
                        d.insert("L2".into(), json!("-1"));
                    }),
                ),
                (
                    "U1 neither inf nor rational",
                    "U1: ",
                    Box::new(|d| {
                        d.insert("U1".into(), json!("infinity"));
                    }),
                ),
                (
                    "33 observations",
                    "pts and vals must be lists of equal length in [1, 32]",
                    Box::new(|d| {
                        d["strata"][1]["pts"] = json!(vec![0; 33]);
                        d["strata"][1]["vals"] = json!(vec!["1"; 33]);
                    }),
                ),
            ],
        ),
        (
            load("iis", "farkas_two_rows_iis.json"),
            vec![
                (
                    "rows empty",
                    "rows must be a nonempty list of row indices",
                    Box::new(|d| {
                        d.insert("rows".into(), json!([]));
                    }),
                ),
                (
                    "row index m",
                    "rows[1] must be an integer in [0, 2)",
                    Box::new(|d| {
                        d["rows"][1] = json!(2);
                    }),
                ),
                (
                    "row index a bool",
                    "rows[0] must be an integer in [0, 2)",
                    Box::new(|d| {
                        d["rows"][0] = json!(false);
                    }),
                ),
                (
                    "rows decreasing",
                    "rows must be strictly increasing",
                    Box::new(|d| {
                        d.insert("rows".into(), json!([1, 0]));
                    }),
                ),
                (
                    "row repeated",
                    "rows must be strictly increasing",
                    Box::new(|d| {
                        d.insert("rows".into(), json!([1, 1]));
                    }),
                ),
                (
                    "farkas too short",
                    "farkas: expected length 2",
                    Box::new(|d| {
                        d["farkas"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "one point for two rows",
                    "points must list one point per row of rows (2 points)",
                    Box::new(|d| {
                        d["points"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "point of length 3",
                    "points[1]: expected length 2",
                    Box::new(|d| {
                        d["points"][1].as_array_mut().unwrap().push(json!("0"));
                    }),
                ),
                (
                    "point entry not canonical",
                    "points[0]: ",
                    Box::new(|d| {
                        d["points"][0][0] = json!("0/1");
                    }),
                ),
                (
                    "b too long",
                    "b: expected length 2",
                    Box::new(|d| {
                        d["b"].as_array_mut().unwrap().push(json!("1"));
                    }),
                ),
                (
                    "Farkas vector also under the name y",
                    "unknown data key",
                    Box::new(|d| {
                        let y = d["farkas"].clone();
                        d.insert("y".into(), y);
                    }),
                ),
                (
                    "points missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("points");
                    }),
                ),
            ],
        ),
        (
            load("marginal", "sixty_forty_upper.json"),
            vec![
                (
                    "no variables",
                    "vars must list 1 to 10 arities",
                    Box::new(|d| {
                        d.insert("vars".into(), json!([]));
                    }),
                ),
                (
                    "eleven variables",
                    "vars must list 1 to 10 arities",
                    Box::new(|d| {
                        d.insert("vars".into(), json!([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]));
                    }),
                ),
                (
                    "arity 65",
                    "an arity must be an integer in [1, 64]",
                    Box::new(|d| {
                        d["vars"][0] = json!(65);
                    }),
                ),
                (
                    "arity 0",
                    "an arity must be an integer in [1, 64]",
                    Box::new(|d| {
                        d["vars"][1] = json!(0);
                    }),
                ),
                (
                    "4096 joint cells",
                    "the joint has 4096 cells, more than 1024",
                    Box::new(|d| {
                        d.insert("vars".into(), json!([64, 64]));
                    }),
                ),
                (
                    "scope variable 10",
                    "a scope variable must be an integer in [0, 9]",
                    Box::new(|d| {
                        d["scopes"][1][0] = json!(10);
                    }),
                ),
                (
                    "scope variable past vars",
                    "scope [2] must list distinct variables in range",
                    Box::new(|d| {
                        d["scopes"][1][0] = json!(2);
                    }),
                ),
                (
                    "scope variable repeated",
                    "scope [0, 0] must list distinct variables",
                    Box::new(|d| {
                        d["scopes"][0] = json!([0, 0]);
                    }),
                ),
                (
                    "empty scope",
                    "scope [] must list distinct variables",
                    Box::new(|d| {
                        d["scopes"][0] = json!([]);
                    }),
                ),
                (
                    "no scopes",
                    "scopes must be a list of 1 to 32 scopes",
                    Box::new(|d| {
                        d.insert("scopes".into(), json!([]));
                        d.insert("tables".into(), json!([]));
                    }),
                ),
                (
                    "one table for two scopes",
                    "one table per scope",
                    Box::new(|d| {
                        d["tables"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "table of 3 cells",
                    "the table of scope [1] must have 2 cells",
                    Box::new(|d| {
                        d["tables"][1] = json!(["1/5", "2/5", "2/5"]);
                    }),
                ),
                (
                    "table sums to 4/5",
                    "the table of scope [0] must be nonnegative and sum to one",
                    Box::new(|d| {
                        d["tables"][0] = json!(["2/5", "2/5"]);
                    }),
                ),
                (
                    "negative table cell",
                    "the table of scope [1] must be nonnegative and sum to one",
                    Box::new(|d| {
                        d["tables"][1] = json!(["-1/5", "6/5"]);
                    }),
                ),
                (
                    "table cell not canonical",
                    "tables[0]: ",
                    Box::new(|d| {
                        d["tables"][0][0] = json!("4/10");
                    }),
                ),
                (
                    "c too short",
                    "c: expected length 4",
                    Box::new(|d| {
                        d["c"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "u not canonical",
                    "u: ",
                    Box::new(|d| {
                        d.insert("u".into(), json!("4/10"));
                    }),
                ),
                (
                    "y too long",
                    "y: expected length 4",
                    Box::new(|d| {
                        d["y"].as_array_mut().unwrap().push(json!("0"));
                    }),
                ),
                (
                    "p_star too short",
                    "p_star: expected length 4",
                    Box::new(|d| {
                        d["p_star"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "u missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("u");
                    }),
                ),
                (
                    "l on the upper claim",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("l".into(), json!("0"));
                    }),
                ),
            ],
        ),
        (
            load("marginal", "sixty_forty_lower.json"),
            vec![
                (
                    "l not canonical",
                    "l: ",
                    Box::new(|d| {
                        d.insert("l".into(), json!("0/3"));
                    }),
                ),
                (
                    "y too short on the lower claim",
                    "y: expected length 4",
                    Box::new(|d| {
                        d["y"].as_array_mut().unwrap().pop();
                    }),
                ),
            ],
        ),
        (
            load("marginal", "sixty_forty_abstain.json"),
            vec![
                (
                    "verdict maybe",
                    "verdict must be one of",
                    Box::new(|d| {
                        d.insert("verdict".into(), json!("maybe"));
                    }),
                ),
                (
                    "tau not canonical",
                    "tau: ",
                    Box::new(|d| {
                        d.insert("tau".into(), json!("0.1"));
                    }),
                ),
                (
                    "y_lower too short",
                    "y_lower: expected length 4",
                    Box::new(|d| {
                        d["y_lower"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "p_upper too long",
                    "p_upper: expected length 4",
                    Box::new(|d| {
                        d["p_upper"].as_array_mut().unwrap().push(json!("0"));
                    }),
                ),
                (
                    "U missing",
                    "missing data key",
                    Box::new(|d| {
                        d.remove("U");
                    }),
                ),
            ],
        ),
        (
            load("marginal", "xor_nonidentified.json"),
            vec![
                (
                    "p_prime too short",
                    "p_prime: expected length 8",
                    Box::new(|d| {
                        d["p_prime"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "p not canonical",
                    "p: ",
                    Box::new(|d| {
                        d["p"][0] = json!("2/8");
                    }),
                ),
            ],
        ),
        (
            load("marginal", "specker_no_joint.json"),
            vec![
                (
                    "y too short on the no-joint claim",
                    "y: expected length 12",
                    Box::new(|d| {
                        d["y"].as_array_mut().unwrap().pop();
                    }),
                ),
                (
                    "c on the no-joint claim",
                    "unknown data key",
                    Box::new(|d| {
                        d.insert("c".into(), json!(vec!["0"; 8]));
                    }),
                ),
            ],
        ),
    ];
    for (base, ms) in cases {
        let ctl = mutate(&base, |_| {});
        t.check(&format!("control {}: the unmutated certificate validates", base.spec_id), ctl.is_ok());
        for (label, reason, f) in ms {
            match mutate(&base, f) {
                Ok(_) => t.check(&format!("planted {} [{label}]: refused", base.spec_id), false),
                Err(e) => t.check(
                    &format!("planted {} [{label}]: refused for {reason:?}, got {e:?}", base.spec_id),
                    e.contains(reason),
                ),
            }
        }
    }

    // 4. at the edges of the vote rules: the last voter may be the dictator; 1 and 100 voters are allowed
    let vote = load("voting", "dictatorship_not_manipulable.json");
    for (dictator, counts) in [(2, None), (0, Some([0, 1, 0])), (3, Some([2, 1, 1])), (99, Some([98, 1, 1]))] {
        let ok = mutate(&vote, |d| {
            d.insert("dictator".into(), json!(dictator));
            if let Some(c) = counts {
                d.insert("counts".into(), json!(c));
            }
        });
        t.check(
            &format!("dictator {dictator} with counts {counts:?}: form is valid ({:?})", ok.as_ref().err()),
            ok.is_ok(),
        );
    }

    // 5. the most weights a chain may list, 400 in all, in one stage and in several
    let chain = load("imaging", "stack_pass.json");
    for sizes in [vec![400], vec![100; 4]] {
        let ok = mutate(&chain, |d| *d = many_weights(&sizes));
        t.check(&format!("{sizes:?} weights: form is valid ({:?})", ok.as_ref().err()), ok.is_ok());
    }

    println!("PASS={} FAIL={}", t.pass, t.fail);
    assert_eq!(t.fail, 0);
}
