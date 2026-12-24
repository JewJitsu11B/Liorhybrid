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

/// serde_json keeps the last of two values under one key, so the seal still holds over a text whose reader sees the first.
#[test]
fn a_key_written_twice_is_refused() {
    for (at, twice) in
        [("{", "\"spec_id\": \"Q.other\","), ("\"data\": {", "\"A\": [],"), ("\"data\": {", "\"\\u0041\": [],")]
    {
        let i = DET.find(at).unwrap() + at.len();
        let text = format!("{}{twice}{}", &DET[..i], &DET[i..]);
        let same: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(same, serde_json::from_str::<serde_json::Value>(DET).unwrap());
        let e = Certificate::from_json(&text).expect_err("a key written twice was accepted");
        assert!(e.0.contains("written twice"), "{}", e.0);
    }
}
