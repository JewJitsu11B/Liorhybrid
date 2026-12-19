// Fake Rust re-checks: the RECHECKED table
fn yes() -> bool {
    true
}

pub const RECHECKED: [(&str, fn() -> bool); 11] = [
    ("Q.good", yes),
    ("Q.no_lean", yes),
    ("Q.no_recheck", yes),
    ("Q.no_z3", yes),
    ("Q.no_rust_form", yes),
    ("Q.no_fault", yes),
    ("Q.no_conditions", yes),
    ("Q.cond_uncovered", yes),
    ("Q.low_kill", yes),
    ("Q.survivor", yes),
    ("Q.unmeasured", yes),
];

#[test]
fn named_but_not_in_the_table() {
    assert!(!RECHECKED.iter().any(|(s, _)| *s == "Q.no_rust_recheck"));
    let _ = ("Q.no_rust_recheck", yes);   // a tuple outside the table is not an entry
}
