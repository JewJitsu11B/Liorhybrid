//! The shape-only arms of `spec::check_data` for the v0.1.8.1 families (coalitions, moderation, collective
//! decision), against the Python corpus and planted faults. Prints PASS/FAIL counts; any FAIL fails the test.
//! Run: cargo test -p custodes-cert --test spec_arms -- --nocapture
//!
//! 1. Every corpus certificate of the three families validates in Rust (same canonical bytes, same sha256,
//!    same form). The older corpora (lp, games) are swept too, as a control.
//! 2. The Python planted faults (python/faults/{voting,coop}/faults.toml): a fault whose `refused_by` names
//!    "schema" must be refused by Rust (the arm mirrors the Python decoder); every other fault must be
//!    ACCEPTED here, because its corruption is a value the kernel judges, and refusing it in the schema
//!    would hide it from the kernel.
//! 3. Planted shape faults built here from a valid corpus certificate (re-sealed, so the sha256 is right and
//!    only the form is wrong), each refused with a named reason; the unmutated certificate is the control.
use custodes_cert::spec::SPECS;
use custodes_cert::Certificate;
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

type Mutation = (&'static str, &'static str, Box<dyn Fn(&mut Map<String, Value>)>);

#[test]
fn spec_arms() {
    let mut t = T { pass: 0, fail: 0 };
    let r = root();
    let py = r.join("python");

    // 1. corpora
    let mut seen: Vec<String> = Vec::new();
    for fam in ["voting", "coop", "moderation", "lp", "games"] {
        let files = jsons(&py.join("corpus").join(fam));
        t.check(&format!("corpus {fam}: nonempty"), !files.is_empty());
        for p in files {
            match Certificate::from_json(&read(&p)) {
                Ok(c) => seen.push(c.spec_id),
                Err(e) => t.check(&format!("corpus {} validates in Rust: {}", p.display(), e.0), false),
            }
        }
    }
    for (id, _) in
        SPECS.iter().filter(|(s, _)| s.starts_with("Q.vote_") || s.starts_with("Q.coop_") || s.starts_with("Q.mod_"))
    {
        t.check(&format!("{id}: some corpus certificate exercises its arm"), seen.iter().any(|s| s == id));
    }

    // 2. the Python planted faults
    for fam in ["voting", "coop"] {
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
                    "dictator must be an integer in [0, 99]",
                    Box::new(|d| {
                        d.insert("dictator".into(), json!(100));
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

    println!("PASS={} FAIL={}", t.pass, t.fail);
    assert_eq!(t.fail, 0);
}
