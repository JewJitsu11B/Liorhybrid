//! `custodiet cert check` takes an ACCEPT of the kernel runner only with a list of axiom names (v0.1.9.1). An answer
//! without the list, or with entries that are no text, was read as "no axioms". The runner is a shell script here; no
//! Lean runs.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

/// (what the runner's record says about axioms, the exit code due, a part of what is printed)
const CASES: [(&str, i32, &str); 9] = [
    (r#", "axioms": []"#, 0, "kernel checked C.result"),
    (r#", "axioms": ["propext", "Quot.sound"]"#, 0, "propext"),
    (r#", "axioms": ["sorryAx"]"#, 2, "non-standard axiom sorryAx"),
    ("", 2, "axiom"),
    (r#", "axioms": null"#, 2, "axiom"),
    (r#", "axioms": "sorryAx""#, 2, "axiom"),
    (r#", "axioms": {"sorryAx": 1}"#, 2, "axiom"),
    (r#", "axioms": ["propext", ["sorryAx"]]"#, 2, "axiom"),
    (r#", "axioms": [{"name": "sorryAx"}]"#, 2, "axiom"),
];

#[test]
fn an_accept_without_a_readable_axiom_list_is_an_error() {
    let d = std::env::temp_dir().join(format!("custodiet-axiom-list-{}", std::process::id()));
    for sub in ["gates", "lean", "python"] {
        std::fs::create_dir_all(d.join(sub)).unwrap();
    }
    let cert = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/examples/det.json");
    let text = std::fs::read_to_string(&cert).unwrap();
    let sha = text.split("\"sha256\"").nth(1).and_then(|s| s.split('"').nth(1)).unwrap();
    let mut wrong = Vec::new();
    for (i, (axioms, code, said)) in CASES.iter().enumerate() {
        let fake = d.join(format!("runner{i}.sh"));
        let record = format!(r#"{{"verdict": "ACCEPT", "cert_sha256": "{sha}", "result": "C.result"{axioms}}}"#);
        std::fs::write(&fake, format!("#!/bin/sh\necho '{record}'\n")).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_custodiet"))
            .args(["--non-interactive", "--root"])
            .arg(&d)
            .args(["cert", "check"])
            .arg(&cert)
            .env("CUSTODES_PYTHON", &fake)
            .env("CUSTODES_LIBRARY", "off")
            .output()
            .unwrap();
        let all = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if out.status.code() != Some(*code) || !all.contains(said) {
            wrong.push(format!("{axioms:?}: exit {:?}, {}", out.status.code(), all.trim()));
        }
    }
    std::fs::remove_dir_all(&d).unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
