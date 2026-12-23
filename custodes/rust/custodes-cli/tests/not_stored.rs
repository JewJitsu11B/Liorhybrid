//! `custodiet cert check` passes on what the kernel runner says about a certificate it accepted and could not store
//! (ruling R040). The runner is a shell script here; no Lean runs.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

#[test]
fn an_accepted_certificate_that_was_not_stored_is_not_passed_over() {
    let d = std::env::temp_dir().join(format!("custodiet-not-stored-{}", std::process::id()));
    for sub in ["gates", "lean", "python"] {
        std::fs::create_dir_all(d.join(sub)).unwrap();
    }
    let cert = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/examples/det.json");
    let text = std::fs::read_to_string(&cert).unwrap();
    let sha = text.split("\"sha256\"").nth(1).and_then(|s| s.split('"').nth(1)).unwrap();
    let fake = d.join("runner.sh");
    let said = "custodes_cert.run: ACCEPTED BUT NOT STORED: PermissionError. To store it, run: x";
    std::fs::write(
        &fake,
        format!(
            "#!/bin/sh\n[ \"$FAIL\" ] && echo '{said}' >&2\necho 'custodes_cert.run: another line' >&2\n\
             echo '{{\"verdict\": \"ACCEPT\", \"cert_sha256\": \"{sha}\", \"result\": \"C.result\", \"axioms\": []}}'\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    for (fail, want) in [("1", format!("{said}\n")), ("", String::new())] {
        let out = Command::new(env!("CARGO_BIN_EXE_custodiet"))
            .args(["--non-interactive", "--root"])
            .arg(&d)
            .args(["cert", "check"])
            .arg(&cert)
            .env("CUSTODES_PYTHON", &fake)
            .env("CUSTODES_LIBRARY", "off")
            .env("FAIL", fail)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
        assert!(String::from_utf8_lossy(&out.stdout).contains("kernel checked C.result"));
        assert_eq!(String::from_utf8_lossy(&out.stderr), want);
    }
    std::fs::remove_dir_all(&d).unwrap();
}
