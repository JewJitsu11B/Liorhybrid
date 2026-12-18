//! The shape-only arms of `spec::check_data` for the Boolean certificates (field B, family F3b: `B.sat_unsat`,
//! `B.arrow_base`), against the Python corpus and planted faults. Prints PASS/FAIL counts; any FAIL fails the test.
//! Run: cargo test -p custodes-cert --test sat_arms -- --nocapture
//!
//! 1. Every certificate of python/corpus/sat/ and python/corpus/sat/satisfiable/ validates in Rust (same canonical
//!    bytes, same sha256, same form). The satisfiable ones are well formed: their refusal is the kernel's.
//! 2. The Python planted faults (python/faults/sat/faults.toml): a fault whose `refused_by` names "schema" must be
//!    refused here (the arm mirrors the Python decoder); every other fault must be ACCEPTED, because its corruption
//!    (a hint short, a flipped step literal, the empty clause missing, a weakened CNF) is for the kernel to judge,
//!    and refusing it in the schema would hide it from the kernel.
//! 3. Planted shape faults built here from a valid corpus certificate (re-sealed, so the sha256 is right and only
//!    the form is wrong), each refused with a named reason; the unmutated certificate is the control.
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

/// (file, refused_by) for every [[fault]] of a faults.toml written by gen_sat_corpus.py (one key per line).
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

type Case = (&'static str, fn(&mut Map<String, Value>), &'static str);

#[test]
fn sat_arms() {
    let mut t = T { pass: 0, fail: 0 };
    let r = root();
    let py = r.join("python");

    // 1. corpus
    let corpus = py.join("corpus/sat");
    let mut files = jsons(&corpus);
    files.extend(jsons(&corpus.join("satisfiable")));
    t.check("corpus: 8 certificates found", files.len() == 8);
    for p in &files {
        let res = Certificate::from_json(&read(p));
        let name = format!("{}: validates", p.display());
        match res {
            Ok(c) => t.check(&name, c.field == "B" && c.spec_id.starts_with("B.")),
            Err(e) => {
                println!("  {}", e.0);
                t.check(&name, false)
            }
        }
    }

    // 2. the Python planted faults
    let fdir = py.join("faults/sat");
    let fl = faults(&fdir.join("faults.toml"));
    t.check("faults: at least 12 planted", fl.len() >= 12);
    for (file, by) in &fl {
        let res = Certificate::from_json(&read(&fdir.join(file)));
        if by.iter().any(|b| b == "schema") {
            t.check(&format!("sat/{file}: refused (a schema fault)"), res.is_err());
        } else {
            let detail = res.as_ref().err().map(|e| e.0.clone()).unwrap_or_default();
            t.check(&format!("sat/{file}: form is valid (its corruption is the kernel's) {detail}"), res.is_ok());
        }
    }

    // 3. planted shape faults
    let poc = Certificate::from_json(&read(&corpus.join("poc_3var.json"))).unwrap();
    let arrow = Certificate::from_json(&read(&corpus.join("arrow_2x3.json"))).unwrap();
    t.check("control: poc_3var re-sealed unchanged validates", mutate(&poc, |_| {}).is_ok());
    t.check("control: arrow_2x3 re-sealed unchanged validates", mutate(&arrow, |_| {}).is_ok());
    let sat_cases: [Case; 16] = [
        ("literal 0 in the CNF", |d| d["cnf"][0] = json!([1, 0, 2]), "literal 0"),
        ("literal 0 in a step", |d| d["lrat"][0][1] = json!([0]), "literal 0"),
        ("CNF variable 4 for nvars = 3", |d| d["cnf"][0] = json!([1, 4]), "variable 4 outside 1..3"),
        ("step variable -4 for nvars = 3", |d| d["lrat"][0][1] = json!([-4]), "variable 4 outside 1..3"),
        ("first step id inside the input clauses", |d| d["lrat"][0][0] = json!(4), "must be an integer above 4"),
        ("step ids decreasing", |d| d["lrat"][1][0] = json!(5), "must be an integer above 5"),
        ("step id a string", |d| d["lrat"][0][0] = json!("5"), "must be an integer above 4"),
        ("hint 0", |d| d["lrat"][0][2] = json!([0, 1]), "must be a positive clause id"),
        ("negative (RAT) hint", |d| d["lrat"][0][2] = json!([-1, 2]), "must be a positive clause id"),
        ("hint to the step's own id", |d| d["lrat"][0][2] = json!([1, 5]), "does not refer to an earlier id"),
        ("hint to a later step", |d| d["lrat"][0][2] = json!([1, 6]), "does not refer to an earlier id"),
        ("nvars 0", |d| d["nvars"] = json!(0), "nvars must be an integer in [1, 1048576]"),
        ("empty CNF", |d| d["cnf"] = json!([]), "cnf must be a list of 1 to"),
        ("no steps", |d| d["lrat"] = json!([]), "lrat must be a list of 1 to"),
        ("step not a triple", |d| d["lrat"][0] = json!([5, [2]]), "must be [id, [literals], [hints]]"),
        (
            "unknown key",
            |d| {
                d.insert("comment".into(), json!("x"));
            },
            "unknown data key",
        ),
    ];
    for (name, f, want) in sat_cases {
        let res = mutate(&poc, f);
        let msg = res.as_ref().err().cloned().unwrap_or_default();
        t.check(&format!("[{name}]: refused ({want}) got {msg:?}"), res.is_err() && msg.contains(want));
    }
    let arrow_cases: [Case; 7] = [
        ("4 voters", |d| d["voters"] = json!(4), "voters must be an integer in [1, 3]"),
        ("0 alternatives", |d| d["alts"] = json!(0), "alts must be an integer in [1, 3]"),
        ("chain IIA encoding", |d| d["iia_mode"] = json!("chain"), "iia_mode must be one of"),
        (
            "variable 109 for 2 voters and 3 alternatives",
            |d| d["lrat"][0][1] = json!([109]),
            "variable 109 outside 1..108",
        ),
        ("step id 0", |d| d["lrat"][0][0] = json!(0), "must be an integer above 0"),
        (
            "missing iia_mode",
            |d| {
                d.remove("iia_mode");
            },
            "missing data key",
        ),
        (
            "a cnf key on the Arrow claim",
            |d| {
                d.insert("cnf".into(), json!([[1]]));
            },
            "unknown data key",
        ),
    ];
    for (name, f, want) in arrow_cases {
        let res = mutate(&arrow, f);
        let msg = res.as_ref().err().cloned().unwrap_or_default();
        t.check(&format!("[{name}]: refused ({want}) got {msg:?}"), res.is_err() && msg.contains(want));
    }
    // the field is B and nothing else
    let mut wrong = arrow.clone();
    wrong.field = "Q".into();
    let resealed = Certificate::make(&wrong.spec_id, &wrong.field, wrong.data.clone()).to_json();
    let res = Certificate::from_json(&resealed);
    t.check("[B.arrow_base under field Q]: refused", res.is_err_and(|e| e.0.contains("does not match spec")));

    println!("sat_arms: PASS={} FAIL={}", t.pass, t.fail);
    assert_eq!(t.fail, 0, "{} sat arm checks failed", t.fail);
}
