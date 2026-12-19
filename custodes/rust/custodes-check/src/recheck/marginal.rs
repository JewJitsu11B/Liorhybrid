//! Marginal problems (`lean/Custodes/Inference/MarginalBounds.lean`). Joint cells in mixed radix with variable
//! 0 fastest; a scope's cells in mixed radix over its listed variables, first fastest; the marginalization
//! matrix M has row (scope, cell) and column g equal to 1 iff g restricts to that cell.
use super::util::*;
use custodes_core::Q;
use num_traits::{One, Zero};

struct Mg {
    m: Vec<Vec<Q>>,
    q: Vec<Q>,
    c: usize,
}

impl Mg {
    fn new(d: &D) -> R<Self> {
        let ar = nats(d, "vars")?;
        let sc: Vec<Vec<usize>> =
            list(get(d, "scopes")?, "scopes")?.iter().map(|s| natsv(s, "scope")).collect::<R<_>>()?;
        let tables = mq(d, "tables")?;
        let c: usize = ar.iter().product();
        let val = |g: usize, i: usize| g / ar[..i].iter().product::<usize>() % ar[i];
        let mut m = Vec::new();
        for s in &sc {
            let cells: usize = s.iter().map(|&v| ar[v]).product();
            for o in 0..cells {
                m.push(
                    (0..c)
                        .map(|g| {
                            let loc = s.iter().rev().fold(0, |acc, &v| val(g, v) + ar[v] * acc);
                            if loc == o {
                                Q::one()
                            } else {
                                Q::zero()
                            }
                        })
                        .collect(),
                );
            }
        }
        Ok(Mg { m, q: tables.concat(), c })
    }

    /// `p >= 0`, `M p = q`, `sum p = 1`.
    fn joint(&self, p: &[Q], what: &str) -> R<()> {
        if let Some((j, x)) = p.iter().enumerate().find(|(_, x)| **x < Q::zero()) {
            return fail("attain_invalid", format!("{what}[{j}] = {x} < 0"));
        }
        let mp = mat_vec(&self.m, p);
        if let Some(r) = (0..mp.len()).find(|&r| mp[r] != self.q[r]) {
            return fail(
                "attain_invalid",
                format!("{what} gives marginal cell {r} = {}, the table says {}", mp[r], self.q[r]),
            );
        }
        let s = sum(p);
        if !s.is_one() {
            return fail("attain_invalid", format!("{what} has total mass {s}"));
        }
        Ok(())
    }

    /// Sharp bound: dual (`yᵀ M >= cf` for upper, `<=` for lower), `y.q = bound`, an attaining joint.
    fn bound(&self, cf: &[Q], b: &Q, y: &[Q], p: &[Q], upper: bool, tag: &str) -> R<()> {
        let ym = vec_mat(y, &self.m, self.c);
        let bad = (0..self.c).find(|&j| if upper { cf[j] > ym[j] } else { ym[j] > cf[j] });
        if let Some(j) = bad {
            return fail("dual_infeasible", format!("{tag}: (yᵀ M)[{j}] = {} vs c[{j}] = {}", ym[j], cf[j]));
        }
        let yq = dot(y, &self.q);
        if yq != *b {
            return fail("bound_mismatch", format!("{tag}: y.q = {yq}, the bound is {b}"));
        }
        self.joint(p, tag)?;
        let cp = dot(cf, p);
        if cp != *b {
            return fail("attain_mismatch", format!("{tag}: c.p = {cp}, the bound is {b}"));
        }
        Ok(())
    }
}

/// `Q.marg_upper`.
pub fn upper(d: &D) -> R<()> {
    let g = Mg::new(d)?;
    g.bound(&vq(d, "c")?, &q(d, "u")?, &vq(d, "y")?, &vq(d, "p_star")?, true, "upper")
}

/// `Q.marg_lower`.
pub fn lower(d: &D) -> R<()> {
    let g = Mg::new(d)?;
    g.bound(&vq(d, "c")?, &q(d, "l")?, &vq(d, "y")?, &vq(d, "p_star")?, false, "lower")
}

/// `Q.marg_verdict`: both bounds, then accept iff tau < L, reject iff U < tau, abstain otherwise.
pub fn verdict(d: &D) -> R<()> {
    let g = Mg::new(d)?;
    let (cf, tau, l, u) = (vq(d, "c")?, q(d, "tau")?, q(d, "L")?, q(d, "U")?);
    g.bound(&cf, &l, &vq(d, "y_lower")?, &vq(d, "p_lower")?, false, "lower")?;
    g.bound(&cf, &u, &vq(d, "y_upper")?, &vq(d, "p_upper")?, true, "upper")?;
    let v = if tau < l {
        "accept"
    } else if u < tau {
        "reject"
    } else {
        "abstain"
    };
    let said = str_of(d, "verdict")?;
    if said != v {
        return fail("verdict_mismatch", format!("reported {said}, decided {v} (L = {l}, U = {u}, tau = {tau})"));
    }
    Ok(())
}

/// `Q.marg_nonidentified`: two joints in the class with different targets.
pub fn nonidentified(d: &D) -> R<()> {
    let g = Mg::new(d)?;
    let (cf, p, p2) = (vq(d, "c")?, vq(d, "p")?, vq(d, "p_prime")?);
    g.joint(&p, "p")?;
    g.joint(&p2, "p_prime")?;
    let (a, b) = (dot(&cf, &p), dot(&cf, &p2));
    if a == b {
        return fail("same_target", format!("c.p = c.p_prime = {a}"));
    }
    Ok(())
}

/// `Q.marg_no_joint`: a Farkas vector, `yᵀ M >= 0` and `y.q < 0`.
pub fn no_joint(d: &D) -> R<()> {
    let g = Mg::new(d)?;
    let y = vq(d, "y")?;
    let ym = vec_mat(&y, &g.m, g.c);
    if let Some(j) = (0..g.c).find(|&j| ym[j] < Q::zero()) {
        return fail("farkas_invalid", format!("(yᵀ M)[{j}] = {} < 0", ym[j]));
    }
    let yq = dot(&y, &g.q);
    if yq >= Q::zero() {
        return fail("farkas_invalid", format!("y.q = {yq} is not < 0"));
    }
    Ok(())
}
