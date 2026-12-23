//! Coalitions on F1 (`lean/Custodes/Games/Core.lean`): `v` indexed by bitmask, bit i for player i.
use super::util::*;
use custodes_core::Q;
use num_traits::{One, Zero};

/// `Q.coop_core_member`: `v(empty) = 0`, `sum x = v(N)`, no coalition blocks x.
pub fn core_member(d: &D) -> R<()> {
    let (n, v, x) = (nat(d, "n")?, vq(d, "v")?, vq(d, "x")?);
    if !v[0].is_zero() {
        return fail("v_empty_nonzero", format!("v(empty) = {}", v[0]));
    }
    let full = (1usize << n) - 1;
    let total = sum(&x);
    if total != v[full] {
        return fail("not_efficient", format!("sum x = {total}, v(N) = {}", v[full]));
    }
    for s in 1..=full {
        let xs = (0..n).filter(|i| s >> i & 1 == 1).fold(Q::zero(), |acc, i| acc + &x[i]);
        if v[s] > xs {
            return fail("blocked", format!("coalition mask {s} has v = {} > its share {xs}", v[s]));
        }
    }
    Ok(())
}

/// `Q.coop_core_empty`: `v(empty) = 0`, lambda balanced (nonnegative, every player's coalitions weigh 1),
/// and `v(N) < sum lambda_S v(S)` strictly.
pub fn core_empty(d: &D) -> R<()> {
    let (n, v) = (nat(d, "n")?, vq(d, "v")?);
    if !v[0].is_zero() {
        return fail("v_empty_nonzero", format!("v(empty) = {}", v[0]));
    }
    let full = (1usize << n) - 1;
    let mut lam = vec![Q::zero(); full + 1];
    for p in list(get(d, "lambda")?, "lambda")? {
        let p = list(p, "lambda")?;
        lam[natv(&p[0], "lambda mask")?] = qv(&p[1])?;
    }
    if let Some((s, w)) = lam.iter().enumerate().find(|(_, w)| **w < Q::zero()) {
        return fail("negative_weight", format!("lambda(mask {s}) = {w}"));
    }
    for i in 0..n {
        let c = (1..=full).filter(|s| s >> i & 1 == 1).fold(Q::zero(), |acc, s| acc + &lam[s]);
        if !c.is_one() {
            return fail("not_balanced", format!("player {i}'s coalitions weigh {c}, not 1"));
        }
    }
    let w = (1..=full).fold(Q::zero(), |acc, s| acc + &lam[s] * &v[s]);
    if w <= v[full] {
        return fail("no_strict_gap", format!("sum lambda v = {w} is not > v(N) = {}", v[full]));
    }
    Ok(())
}
