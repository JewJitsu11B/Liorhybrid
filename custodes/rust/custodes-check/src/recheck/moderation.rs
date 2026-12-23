//! F4 moderation (`lean/Custodes/Inference/Moderation.lean`): Kan bounds on a Lawvere metric space of
//! points, with `None` for the distance infinity.
use super::util::*;
use custodes_core::Q;
use num_traits::Zero;
use serde_json::Value;

type X = Option<Q>;

fn ext(v: &Value) -> R<X> {
    if v.as_str() == Some("inf") {
        Ok(None)
    } else {
        qv(v).map(Some)
    }
}

fn show(x: &X) -> String {
    x.as_ref().map_or("inf".into(), |q| q.to_string())
}

fn xadd(a: &X, b: &X) -> X {
    match (a, b) {
        (Some(a), Some(b)) => Some(a + b),
        _ => None,
    }
}

fn xle(a: &X, b: &X) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a <= b,
        (_, None) => true,
        (None, Some(_)) => false,
    }
}

fn xlt(a: &X, b: &X) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a < b,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

struct Stratum {
    d: Vec<Vec<X>>,
    pts: Vec<usize>,
    vals: Vec<Q>,
}

impl Stratum {
    fn new(v: &Value, what: &str) -> R<Self> {
        let Some(o) = v.as_object() else { return fail("malformed", what) };
        let d = list(get(o, "d")?, "d")?.iter().map(|r| list(r, "d")?.iter().map(ext).collect()).collect::<R<_>>()?;
        Ok(Stratum { d, pts: nats(o, "pts")?, vals: vq(o, "vals")? })
    }

    /// `ok` and `consistentQ`.
    fn check(&self, what: &str) -> R<()> {
        let n = self.d.len();
        for x in 0..n {
            if self.d[x][x] != Some(Q::zero()) {
                return fail("not_a_metric", format!("{what}: d({x}, {x}) = {}", show(&self.d[x][x])));
            }
        }
        for x in 0..n {
            for y in 0..n {
                if matches!(&self.d[x][y], Some(t) if *t < Q::zero()) {
                    return fail("not_a_metric", format!("{what}: d({x}, {y}) < 0"));
                }
                for z in 0..n {
                    if !xle(&self.d[x][z], &xadd(&self.d[x][y], &self.d[y][z])) {
                        return fail("not_a_metric", format!("{what}: triangle fails at {x}, {y}, {z}"));
                    }
                }
            }
        }
        if let Some((k, v)) = self.vals.iter().enumerate().find(|(_, v)| **v < Q::zero()) {
            return fail("not_a_metric", format!("{what}: value {k} = {v} < 0"));
        }
        for a in 0..self.vals.len() {
            for b in 0..self.vals.len() {
                let rhs = xadd(&Some(self.vals[b].clone()), &self.d[self.pts[b]][self.pts[a]]);
                if !xle(&Some(self.vals[a].clone()), &rhs) {
                    return fail(
                        "inconsistent",
                        format!("{what}: observation {a} exceeds observation {b} plus distance"),
                    );
                }
            }
        }
        Ok(())
    }

    /// The exact lower bound at x: the largest `max(val - d(x, pt), 0)` (0 when d is infinite).
    fn lower(&self, x: usize) -> Q {
        let mut best: Option<Q> = None;
        for (a, v) in self.vals.iter().enumerate() {
            let t = match &self.d[x][self.pts[a]] {
                None => Q::zero(),
                Some(dd) => {
                    let s = v - dd;
                    if s > Q::zero() {
                        s
                    } else {
                        Q::zero()
                    }
                }
            };
            if best.as_ref().is_none_or(|b| t > *b) {
                best = Some(t);
            }
        }
        best.unwrap_or_else(Q::zero)
    }

    /// The exact upper bound at x: the smallest `val + d(pt, x)`.
    fn upper(&self, x: usize) -> X {
        let mut best: X = None;
        for (a, v) in self.vals.iter().enumerate() {
            let t = xadd(&Some(v.clone()), &self.d[self.pts[a]][x]);
            if xlt(&t, &best) {
                best = t;
            }
        }
        best
    }
}

fn bounds(s: &Stratum, x: usize, l: &Q, u: &X, tag: &str) -> R<()> {
    let (lc, uc) = (s.lower(x), s.upper(x));
    if lc != *l {
        return fail("bound_mismatch", format!("{tag}: L reported {l}, recomputed {lc}"));
    }
    if uc != *u {
        return fail("bound_mismatch", format!("{tag}: U reported {}, recomputed {}", show(u), show(&uc)));
    }
    Ok(())
}

/// `Q.mod_conditional`: accept iff tau < L, reject iff U < tau, abstain otherwise.
pub fn conditional(d: &D) -> R<()> {
    let (x, tau) = (nat(d, "x")?, q(d, "tau")?);
    let s = Stratum::new(get(d, "stratum")?, "stratum")?;
    let (l, u) = (q(d, "L")?, ext(get(d, "U")?)?);
    if tau < Q::zero() {
        return fail("tau_negative", tau);
    }
    s.check("stratum")?;
    bounds(&s, x, &l, &u, "stratum")?;
    let v = if tau < l {
        "accept"
    } else if xlt(&u, &Some(tau.clone())) {
        "reject"
    } else {
        "abstain"
    };
    let said = str_of(d, "verdict")?;
    if said != v {
        return fail("verdict_mismatch", format!("reported {said}, decided {v}"));
    }
    Ok(())
}

/// `Q.mod_contrast`: accept iff U2 + tau < L1, reject iff U1 < L2 + tau, abstain otherwise.
pub fn contrast(d: &D) -> R<()> {
    let (x, tau) = (nat(d, "x")?, q(d, "tau")?);
    let st = list(get(d, "strata")?, "strata")?;
    let (s1, s2) = (Stratum::new(&st[0], "strata[0]")?, Stratum::new(&st[1], "strata[1]")?);
    let (l1, u1, l2, u2) = (q(d, "L1")?, ext(get(d, "U1")?)?, q(d, "L2")?, ext(get(d, "U2")?)?);
    if tau < Q::zero() {
        return fail("tau_negative", tau);
    }
    s1.check("strata[0]")?;
    s2.check("strata[1]")?;
    bounds(&s1, x, &l1, &u1, "strata[0]")?;
    bounds(&s2, x, &l2, &u2, "strata[1]")?;
    let v = if xlt(&xadd(&u2, &Some(tau.clone())), &Some(l1.clone())) {
        "accept"
    } else if xlt(&u1, &Some(&l2 + &tau)) {
        "reject"
    } else {
        "abstain"
    };
    let said = str_of(d, "verdict")?;
    if said != v {
        return fail("verdict_mismatch", format!("reported {said}, decided {v}"));
    }
    Ok(())
}
