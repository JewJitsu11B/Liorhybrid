//! A key beside the five of the envelope is refused: the hash does not cover it, so it could be added to a sealed
//! certificate (v0.1.9.1; the Python reader refuses it in schema.checked).
use custodes_cert::Certificate;

const DET: &str = include_str!("../../../python/examples/det.json");

#[test]
fn a_key_the_hash_does_not_cover_is_refused() {
    Certificate::from_json(DET).unwrap();
    let mut v: serde_json::Value = serde_json::from_str(DET).unwrap();
    v["note"] = "read by nobody".into();
    let e = Certificate::from_json(&v.to_string()).expect_err("an unknown envelope key was accepted");
    assert!(e.0.contains("note"), "{}", e.0);
}
