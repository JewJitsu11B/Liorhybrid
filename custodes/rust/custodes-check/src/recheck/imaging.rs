//! Imaging (`lean/Custodes/Imaging/Verdict.lean`, `Grid.lean`): the error bound of a chain of image stages with its
//! verdict, and the cut of an image into tiles with the factors of its pyramid levels. The reasons, and the order in
//! which they are tested, are those of `python/check_imaging_specs.py`.
use super::util::*;
use custodes_core::Q;
use num_traits::{One, Signed, Zero};

fn half() -> Q {
    Q::new(1.into(), 2.into())
}

/// The texts of a list of words.
fn words<'a>(d: &'a D, k: &str) -> R<Vec<&'a str>> {
    list(get(d, k)?, k)?.iter().map(|v| v.as_str().map_or_else(|| fail("malformed", k), Ok)).collect()
}

/// `checkStack`: stage i has the kind `kind[i]`, the own error `e[i]` with its source, the factor `L[i]` and the
/// weights `kernel[i]` (none listed when empty).
pub fn stack(d: &D) -> R<()> {
    let (kind, source) = (words(d, "kind")?, words(d, "e_source")?);
    let (e, l, kernel) = (vq(d, "e")?, vq(d, "L")?, mq(d, "kernel")?);
    let (start, u, m, t) = (q(d, "d0")?, q(d, "U")?, q(d, "M")?, q(d, "t")?);
    let (dominant, scope, verdict) = (nat(d, "dominant")?, str_of(d, "scope")?, str_of(d, "verdict")?);
    let n = e.len();

    // from the last stage to the first: what each one adds is its own error times the factors after it
    let (mut later, mut terms) = (Q::one(), vec![Q::zero(); n]);
    for i in (0..n).rev() {
        terms[i] = &e[i] * &later;
        later *= &l[i];
    }
    let bound = start * later + sum(&terms);
    if bound != u {
        return fail("bound_mismatch", format!("U reported {u}, recomputed {bound}"));
    }
    for i in 0..n {
        let total = kernel[i].iter().fold(Q::zero(), |s, w| s + w.abs());
        if total > l[i] && !kernel[i].is_empty() {
            return fail("factor_understated", format!("stage {i} has L = {}, its weights add up to {total}", l[i]));
        }
    }
    for i in 0..n {
        if kind[i] == "round" && source[i] == "proved" && e[i] < half() {
            return fail(
                "rounding_error_understated",
                format!("stage {i} rounds, which costs up to 1/2, e = {}", e[i]),
            );
        }
    }
    if let (true, Some(i)) = (scope == "all_inputs", source.iter().position(|s| *s == "measured")) {
        return fail("scope_exceeds_evidence", format!("the error of stage {i} is known on listed inputs only"));
    }
    for i in 0..n {
        let known = match kind[i] {
            "exact" => source[i] == "proved",
            "round" => source[i] != "declared",
            _ => source[i] != "proved",
        };
        if !known {
            return fail("source_not_supported", format!("stage {i} of kind {}, error {}", kind[i], source[i]));
        }
    }
    if m > u {
        return fail("measured_exceeds_bound", format!("M = {m} is above U = {u}"));
    }
    let first = (0..n).find(|&i| terms.iter().all(|x| *x <= terms[i]));
    if first != Some(dominant) {
        return fail("dominant_mismatch", format!("reported stage {dominant}, the first largest summand is {first:?}"));
    }
    let decided = if u < t {
        "pass"
    } else if t < m {
        "fail"
    } else {
        "abstain"
    };
    if verdict != decided {
        return fail("verdict_mismatch", format!("reported {verdict}, decided {decided}"));
    }
    Ok(())
}

/// `chainOK 0 size`: each cell starts where the one before it ends, none is empty, and the last one ends at `size`.
fn axis(what: &str, size: usize, starts: &[usize], ends: &[usize]) -> R<()> {
    let mut before = 0;
    for (i, (&s, &t)) in starts.iter().zip(ends).enumerate() {
        if s != before {
            let reason = if s > before { "tile_gap" } else { "tile_overlap" };
            return fail(reason, format!("{what} {i} starts at {s}, the one before ends at {before}"));
        }
        if s >= t {
            return fail("tile_empty", format!("{what} {i} runs from {s} to {t}"));
        }
        before = t;
    }
    if before != size {
        return fail("grid_end_mismatch", format!("the last {what} ends at {before}, the size is {size}"));
    }
    Ok(())
}

/// `checkGrid`: the columns run from `x0[i]` to `x1[i]`, the rows from `y0[i]` to `y1[i]`; level k has `lw[k]` columns
/// and `lh[k]` rows, and the factors `fx[k]`, `fy[k]`.
pub fn grid(d: &D) -> R<()> {
    let (w, h) = (nat(d, "W")?, nat(d, "H")?);
    axis("tile column", w, &nats(d, "x0")?, &nats(d, "x1")?)?;
    axis("tile row", h, &nats(d, "y0")?, &nats(d, "y1")?)?;
    let (lw, lh, fx, fy) = (nats(d, "lw")?, nats(d, "lh")?, vq(d, "fx")?, vq(d, "fy")?);
    for k in 0..lw.len() {
        for (name, f, size, part) in [("fx", &fx[k], w, lw[k]), ("fy", &fy[k], h, lh[k])] {
            if f * Q::from_integer(part.into()) != Q::from_integer(size.into()) {
                return fail("level_factor_mismatch", format!("level {k} has {name} = {f}, not {size}/{part}"));
            }
        }
    }
    Ok(())
}
