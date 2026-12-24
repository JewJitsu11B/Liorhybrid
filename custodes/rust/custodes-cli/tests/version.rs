//! `custodiet --version` prints the version of the package (pyproject.toml, which may have four parts), and the help
//! text states no count that a new certificate would make untrue (v0.1.9.1).
use std::path::Path;
use std::process::Command;

fn run(args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_custodiet")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn the_version_is_the_packages() {
    let toml = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pyproject.toml")).unwrap();
    let want = toml.lines().find_map(|l| l.strip_prefix("version = \"")).and_then(|l| l.split('"').next()).unwrap();
    for flag in ["--version", "-V"] {
        assert_eq!(run(&[flag]), (Some(0), format!("custodiet {want}\n")), "{flag}");
    }
}

#[test]
fn the_help_names_the_flag_and_no_count_of_certificates() {
    let (code, help) = run(&["--help"]);
    assert_eq!(code, Some(0));
    assert!(help.contains("--version"));
    let selftest: String = help.lines().skip_while(|l| !l.contains("selftest [OPTIONS]")).take(5).collect();
    assert!(selftest.contains("certificate") && !selftest.chars().any(|c| c.is_ascii_digit()), "{selftest}");
}
