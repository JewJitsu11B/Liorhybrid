//! Independent checks of the Rust crates against the Python producer and the Lean data, with
//! planted failures that must be caught. Prints PASS/FAIL counts; any FAIL fails the test.
//! Run: cargo test -p custodes-check --test protocol -- --nocapture
use custodes_cert::{canonical, dec_q, Certificate};
use custodes_check::{leansrc, Certifiable, ExactRecheck, Recheck, RecheckOutcome, Unitary};
use custodes_core::{q, Mat, QI, SU};
use serde_json::{json, Value};
use std::path::PathBuf;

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

fn qi(re: (i64, i64), im: (i64, i64)) -> QI {
    QI::new(q(re.0, re.1), q(im.0, im.1))
}

#[test]
fn protocol() {
    let mut t = T { pass: 0, fail: 0 };
    let r = root();

    // 1. Every Python-produced certificate validates in Rust: same canonical bytes, same sha256.
    let mut n = 0;
    for e in std::fs::read_dir(r.join("python/examples")).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "json") {
            n += 1;
            let res = Certificate::from_json(&std::fs::read_to_string(&p).unwrap());
            t.check(&format!("python cert {} validates in Rust", p.display()), res.is_ok());
        }
    }
    t.check("found the 11 Python example certificates", n == 11);

    // 2. A certificate built in Rust from the matrix hashes to the Python certificate's sha256.
    let py = Certificate::from_json(&std::fs::read_to_string(r.join("python/examples/unitary.json")).unwrap()).unwrap();
    let a = custodes_cert::dec_mat_qi(&py.data["A"]).unwrap();
    t.check("Rust-built QI.unitary cert has the Python sha256", Unitary(a.clone()).certificate().sha256 == py.sha256);
    t.check("exact re-check agrees on unitary.json", ExactRecheck.recheck(&py) == RecheckOutcome::Agrees);

    // 3. Canonical JSON matches Python's json.dumps(sort_keys, compact, ensure_ascii=False) on escapes.
    let o = json!({"b": ["x\"y\\z", "tab\there", "nl\n", "ctl\u{01}\u{1f}", "\u{7f}", "é∀ℚ"], "a": {"z": 1, "A": -2, "é": 0}, "Z": []});
    let want = "{\"Z\":[],\"a\":{\"A\":-2,\"z\":1,\"é\":0},\"b\":[\"x\\\"y\\\\z\",\"tab\\there\",\"nl\\n\",\"ctl\\u0001\\u001f\",\"\u{7f}\",\"é∀ℚ\"]}";
    t.check("canonical JSON equals Python's bytes", canonical(&o) == want);

    // 4. Planted: corrupted or non-canonical certificates must be refused.
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(r.join("python/examples/unitary.json")).unwrap()).unwrap();
    v["data"]["A"][0][0][0] = "4/5".into();
    t.check("planted: tampered entry fails sha256", Certificate::from_json(&v.to_string()).is_err());
    let mut v2: Value =
        serde_json::from_str(&std::fs::read_to_string(r.join("python/examples/unitary.json")).unwrap()).unwrap();
    v2["data"]["A"][0][0][0] = json!(0.6);
    t.check("planted: float refused", Certificate::from_json(&v2.to_string()).is_err());
    for bad in ["2/4", "1/1", "-0", "+1", "1.5", "01", "1/0", "1/-2", "", "/2"] {
        t.check(&format!("planted: non-canonical rational {bad:?} refused"), dec_q(&json!(bad)).is_err());
    }
    for good in ["0", "-3", "3/5", "-12/13", "123456789012345678901234567890"] {
        t.check(&format!("canonical rational {good:?} accepted"), dec_q(&json!(good)).is_ok());
    }

    // 5. Planted: a non-unitary matrix is caught by the exact re-check.
    let bad = Mat::from_rows(vec![
        vec![qi((3, 5), (0, 1)), qi((4, 5), (0, 1))],
        vec![qi((0, 1), (0, 1)), qi((3, 5), (0, 1))],
    ])
    .unwrap();
    let rc = ExactRecheck.recheck(&Unitary(bad.clone()).certificate());
    t.check("planted: non-unitary matrix disagrees", matches!(rc, RecheckOutcome::Disagrees(_)));
    t.check("planted: non-unitary matrix refused by SU::new", SU::new(bad).is_err());
    let phase = Mat::from_rows(vec![
        vec![qi((0, 1), (1, 1)), qi((0, 1), (0, 1))],
        vec![qi((0, 1), (0, 1)), qi((1, 1), (0, 1))],
    ])
    .unwrap();
    t.check("planted: unitary with det i refused by SU::new", phase.is_unitary() && SU::new(phase).is_err());

    // 6. The torus, read from the Lean sources.
    let nerve = leansrc::torus(&r).unwrap();
    t.check(
        "torus: 9 vertices, 27 edges, 18 triangles",
        nerve.n == 9 && nerve.edges.len() == 27 && nerve.tris.len() == 18,
    );
    t.check("torus: Euler characteristic 0", nerve.euler() == 0);
    t.check("torus: every triangle's edges are edges", nerve.closed());
    let paths: Vec<_> = ["torus_x", "torus_y", "torus_xy"].iter().map(|p| leansrc::path(&r, p).unwrap()).collect();
    t.check("torus: x, y, diagonal stay on edges", paths.iter().all(|p| nerve.on_edges(0, p)));
    let want = [("su2_g1", ["6/5", "6/5", "-14/25"]), ("su2_g2", ["6/5", "6/5", "2"])];
    for (b, w) in want {
        let g = leansrc::su_table(&r, b, 2).unwrap();
        t.check(
            &format!("{b}: every entry in SU(2) and flat on all 18 triangles"),
            g.cocycle_failures(&nerve).is_empty(),
        );
        for (p, wv) in paths.iter().zip(w) {
            let tr = g.hol(0, p).mat().trace();
            t.check(&format!("{b}: Wilson loop {wv}"), tr.im == q(0, 1) && custodes_cert::enc_q(&tr.re) == wv);
        }
    }

    // 7. Planted: replacing one transition breaks flatness and changes a Wilson loop.
    let mut g = leansrc::su_table(&r, "su2_g1", 2).unwrap();
    let (&k, _) = g.table.iter().next().unwrap();
    let swap = SU::new(
        Mat::from_rows(vec![
            vec![qi((0, 1), (0, 1)), qi((-1, 1), (0, 1))],
            vec![qi((1, 1), (0, 1)), qi((0, 1), (0, 1))],
        ])
        .unwrap(),
    )
    .unwrap();
    g.table.insert(k, swap);
    t.check("planted: altered transition breaks the cocycle condition", !g.cocycle_failures(&nerve).is_empty());

    println!("PASS={} FAIL={}", t.pass, t.fail);
    assert_eq!(t.fail, 0);
}
