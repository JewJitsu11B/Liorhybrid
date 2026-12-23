//! `custodiet run` hands on the exit code of the runner: 0 to 5, where 5 is a run that passed with a reused verdict.
//! Any other end is an error, 2. The built program is started here with a stand-in for Python that ends as it is told.
//! The unit test of `exit_code` names the highest code itself; only this one sees the number that `main` gives for `run`.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

/// It answers the import check, writes down the call that follows, and ends with the code END or is killed.
const STAND_IN: &str = r#"#!/bin/sh
[ "$1" = -c ] && exit 0
echo "$*" >> calls
[ "$END" = killed ] && kill -9 $$
exit "$END"
"#;

// One test for all of it: a second one that starts processes meanwhile could hold the new files open ("text file busy").
#[test]
fn run_hands_on_0_to_5_and_turns_any_other_end_into_2() {
    // The program looks for Python beside itself first. The search path, the working folder and the environment hold
    // nothing else, so that no real run can start from here.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("run_exit_code");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let program = dir.join("custodiet");
    fs::copy(env!("CARGO_BIN_EXE_custodiet"), &program).unwrap();
    let python = dir.join("python");
    fs::write(&python, STAND_IN).unwrap();
    fs::set_permissions(&python, fs::Permissions::from_mode(0o755)).unwrap();

    let ends = [("0", 0), ("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5), ("6", 2), ("255", 2), ("killed", 2)];
    for (end, want) in ends {
        let mut c = Command::new(&program);
        c.args(["--non-interactive", "run", "--ci"]).current_dir(&dir);
        c.env_clear().env("PATH", &dir).env("END", end);
        assert_eq!(c.status().unwrap().code(), Some(want), "the runner's end: {end}");
    }
    let calls = fs::read_to_string(dir.join("calls")).unwrap();
    assert_eq!(calls, "-m custodes_cert.runner --ci\n".repeat(ends.len()));
}
