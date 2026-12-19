// Fake Rust re-checks: match arms
pub fn recheck(s: &str) -> bool {
    match s {
        "Q.good" | "Q.no_lean" | "Q.no_recheck" | "Q.no_z3" | "Q.no_rust_form" | "Q.no_fault" | "Q.no_conditions" | "Q.cond_uncovered" | "Q.low_kill" | "Q.survivor" | "Q.unmeasured" => true,
        _ => false,
    }
}

#[test]
fn named_but_not_an_arm() {
    assert!(!recheck("Q.no_rust_recheck"));
}
