//! F2: finite strategic games (`lean/Custodes/Games/{Normal,Correlated,ZeroSum,Interval}.lean`). Profiles are
//! indexed in mixed radix, player 0 most significant (`Custodes.Games.ofTable`).
use super::util::*;
use custodes_core::Q;
use num_traits::{One, Zero};

struct G {
    s: Vec<usize>,
    np: usize,
}

impl G {
    fn new(d: &D) -> R<Self> {
        let s = nats(d, "s")?;
        let np = s.iter().product();
        Ok(G { s, np })
    }
    fn index(&self, p: &[usize]) -> usize {
        p.iter().zip(&self.s).fold(0, |acc, (x, k)| acc * k + x)
    }
    fn profile(&self, mut g: usize) -> Vec<usize> {
        let mut p = vec![0; self.s.len()];
        for i in (0..self.s.len()).rev() {
            p[i] = g % self.s[i];
            g /= self.s[i];
        }
        p
    }
    fn dev(&self, p: &[usize], i: usize, a: usize) -> usize {
        let mut q = p.to_vec();
        q[i] = a;
        self.index(&q)
    }
    /// `None` when `p` is a pure equilibrium of `u`, else the first profitable deviation.
    fn deviation(&self, u: &[Vec<Q>], p: &[usize]) -> Option<String> {
        let g = self.index(p);
        for i in 0..self.s.len() {
            for a in 0..self.s[i] {
                let h = self.dev(p, i, a);
                if u[i][h] > u[i][g] {
                    return Some(format!("player {i} gains {} -> {} by playing {a}", u[i][g], u[i][h]));
                }
            }
        }
        None
    }
    /// Probability of profile `g` under independent mixtures.
    fn prob(&self, sigma: &[Vec<Q>], g: usize) -> Q {
        self.profile(g).iter().enumerate().fold(Q::one(), |acc, (j, &x)| acc * &sigma[j][x])
    }
    fn payoff(&self, u: &[Vec<Q>], sigma: &[Vec<Q>], i: usize) -> Q {
        (0..self.np).fold(Q::zero(), |acc, g| acc + self.prob(sigma, g) * &u[i][g])
    }
    fn with_pure(sigma: &[Vec<Q>], i: usize, a: usize) -> Vec<Vec<Q>> {
        let mut t = sigma.to_vec();
        t[i] = (0..sigma[i].len()).map(|b| if b == a { Q::one() } else { Q::zero() }).collect();
        t
    }
    fn mixed(&self, sigma: &[Vec<Q>]) -> R<()> {
        for (i, row) in sigma.iter().enumerate() {
            if let Some(w) = not_dist(row) {
                return fail("not_a_distribution", format!("sigma[{i}]: {w}"));
            }
        }
        Ok(())
    }
    /// No pure deviation of any player beats sigma by more than eps.
    fn eps(&self, u: &[Vec<Q>], sigma: &[Vec<Q>], eps: &Q) -> R<()> {
        self.mixed(sigma)?;
        for i in 0..self.s.len() {
            let base = self.payoff(u, sigma, i);
            for a in 0..self.s[i] {
                let dv = self.payoff(u, &Self::with_pure(sigma, i, a), i);
                if dv > &base + eps {
                    return fail(
                        "profitable_deviation",
                        format!("player {i}: pure strategy {a} earns {dv} > {base} + eps {eps}"),
                    );
                }
            }
        }
        Ok(())
    }
}

fn prof(d: &D, k: &str) -> R<Vec<usize>> {
    nats(d, k)
}

/// `Q.game_pure_nash`.
pub fn pure_nash(d: &D) -> R<()> {
    let (g, u, p) = (G::new(d)?, mq(d, "u")?, prof(d, "p")?);
    match g.deviation(&u, &p) {
        Some(w) => fail("not_nash", w),
        None => Ok(()),
    }
}

/// `Q.game_no_pure_nash`: exhaustive.
pub fn no_pure_nash(d: &D) -> R<()> {
    let (g, u) = (G::new(d)?, mq(d, "u")?);
    for h in 0..g.np {
        let p = g.profile(h);
        if g.deviation(&u, &p).is_none() {
            return fail("pure_nash_exists", format!("profile {p:?} is a pure equilibrium"));
        }
    }
    Ok(())
}

/// `Q.game_mixed_nash`: `checkEpsNash` with eps = 0.
pub fn mixed_nash(d: &D) -> R<()> {
    let (g, u, sigma) = (G::new(d)?, mq(d, "u")?, mq(d, "sigma")?);
    g.eps(&u, &sigma, &Q::zero())
}

/// `Q.game_eps_nash`.
pub fn eps_nash(d: &D) -> R<()> {
    let (g, u, sigma, e) = (G::new(d)?, mq(d, "u")?, mq(d, "sigma")?, q(d, "eps")?);
    if e < Q::zero() {
        return fail("eps_negative", e);
    }
    g.eps(&u, &sigma, &e)
}

/// `Q.game_dominated`: mu a distribution, and strictly better than `a` against every profile.
pub fn dominated(d: &D) -> R<()> {
    let (g, u, mu) = (G::new(d)?, mq(d, "u")?, vq(d, "mu")?);
    let (i, a) = (nat(d, "i")?, nat(d, "a")?);
    if let Some(w) = not_dist(&mu) {
        return fail("not_a_distribution", format!("mu: {w}"));
    }
    for h in 0..g.np {
        let p = g.profile(h);
        let ua = &u[i][g.dev(&p, i, a)];
        let um = (0..g.s[i]).fold(Q::zero(), |acc, b| acc + &mu[b] * &u[i][g.dev(&p, i, b)]);
        if *ua >= um {
            return fail("not_dominated", format!("against profile {p:?}, strategy {a} earns {ua} >= mixture {um}"));
        }
    }
    Ok(())
}

/// `Q.game_undominated`: beta a belief over profiles to which `a` is a best response.
pub fn undominated(d: &D) -> R<()> {
    let (g, u, beta) = (G::new(d)?, mq(d, "u")?, vq(d, "beta")?);
    let (i, a) = (nat(d, "i")?, nat(d, "a")?);
    if let Some(w) = not_dist(&beta) {
        return fail("not_a_distribution", format!("beta: {w}"));
    }
    let ev = |b: usize| (0..g.np).fold(Q::zero(), |acc, h| acc + &beta[h] * &u[i][g.dev(&g.profile(h), i, b)]);
    let va = ev(a);
    for b in 0..g.s[i] {
        let vb = ev(b);
        if vb > va {
            return fail("not_best_response", format!("strategy {b} earns {vb} > {va} against beta"));
        }
    }
    Ok(())
}

/// `q` Pareto-dominates `p`: weakly better for everyone, strictly for someone.
fn pdom(u: &[Vec<Q>], q: usize, p: usize) -> bool {
    u.iter().all(|r| r[p] <= r[q]) && u.iter().any(|r| r[p] < r[q])
}

/// `Q.game_pareto_efficient`: exhaustive.
pub fn pareto_efficient(d: &D) -> R<()> {
    let (g, u, p) = (G::new(d)?, mq(d, "u")?, prof(d, "p")?);
    let gp = g.index(&p);
    if let Some(h) = (0..g.np).find(|&h| pdom(&u, h, gp)) {
        return fail("pareto_dominated", format!("profile {:?} Pareto-dominates {p:?}", g.profile(h)));
    }
    Ok(())
}

/// `Q.game_pareto_dominated`: q dominates p.
pub fn pareto_dominated(d: &D) -> R<()> {
    let (g, u, p, qq) = (G::new(d)?, mq(d, "u")?, prof(d, "p")?, prof(d, "q")?);
    if !pdom(&u, g.index(&qq), g.index(&p)) {
        return fail("not_pareto_dominating", format!("{qq:?} does not Pareto-dominate {p:?}"));
    }
    Ok(())
}

/// The first violated incentive constraint of `pi`, or why it is not a distribution.
fn corr_violation(g: &G, u: &[Vec<Q>], pi: &[Q]) -> Option<String> {
    if let Some(w) = not_dist(pi) {
        return Some(format!("pi: {w}"));
    }
    for i in 0..g.s.len() {
        for a in 0..g.s[i] {
            for a2 in 0..g.s[i] {
                let gain = (0..g.np)
                    .filter(|&h| g.profile(h)[i] == a)
                    .fold(Q::zero(), |acc, h| acc + &pi[h] * (&u[i][g.dev(&g.profile(h), i, a2)] - &u[i][h]));
                if gain > Q::zero() {
                    return Some(format!("player {i} told {a} gains {gain} by playing {a2}"));
                }
            }
        }
    }
    None
}

/// `Q.game_correlated`.
pub fn correlated(d: &D) -> R<()> {
    let (g, u, pi) = (G::new(d)?, mq(d, "u")?, vq(d, "pi")?);
    match corr_violation(&g, &u, &pi) {
        Some(w) => fail("not_correlated", w),
        None => Ok(()),
    }
}

/// `Q.game_not_correlated`: exhaustive over every incentive constraint.
pub fn not_correlated(d: &D) -> R<()> {
    let (g, u, pi) = (G::new(d)?, mq(d, "u")?, vq(d, "pi")?);
    match corr_violation(&g, &u, &pi) {
        Some(_) => Ok(()),
        None => fail("is_correlated", "pi is a correlated equilibrium"),
    }
}

/// `Q.game_zero_sum_value`.
pub fn zero_sum_value(d: &D) -> R<()> {
    let (g, u, sigma, v) = (G::new(d)?, mq(d, "u")?, mq(d, "sigma")?, q(d, "v")?);
    if let Some(h) = (0..g.np).find(|&h| u[1][h] != -u[0][h].clone()) {
        return fail(
            "not_zero_sum",
            format!("profile {:?}: u1 = {} != -u0 = {}", g.profile(h), u[1][h], -u[0][h].clone()),
        );
    }
    g.mixed(&sigma)?;
    for b in 0..g.s[1] {
        let w = g.payoff(&u, &G::with_pure(&sigma, 1, b), 0);
        if v > w {
            return fail("value_not_guaranteed", format!("column {b} holds player 0 to {w} < v = {v}"));
        }
    }
    for a in 0..g.s[0] {
        let w = g.payoff(&u, &G::with_pure(&sigma, 0, a), 0);
        if w > v {
            return fail("value_exceeded", format!("row {a} earns {w} > v = {v}"));
        }
    }
    Ok(())
}

fn box_ok(g: &G, lo: &[Vec<Q>], hi: &[Vec<Q>]) -> R<()> {
    for i in 0..g.s.len() {
        if let Some(h) = (0..g.np).find(|&h| lo[i][h] > hi[i][h]) {
            return fail(
                "empty_box",
                format!("player {i}, profile {:?}: lo {} > hi {}", g.profile(h), lo[i][h], hi[i][h]),
            );
        }
    }
    Ok(())
}

/// `Q.game_interval_accept`: every deviation's hi is at most lo at p.
pub fn interval_accept(d: &D) -> R<()> {
    let (g, lo, hi, p) = (G::new(d)?, mq(d, "lo")?, mq(d, "hi")?, prof(d, "p")?);
    box_ok(&g, &lo, &hi)?;
    let gp = g.index(&p);
    for i in 0..g.s.len() {
        for a in (0..g.s[i]).filter(|&a| a != p[i]) {
            let h = g.dev(&p, i, a);
            if hi[i][h] > lo[i][gp] {
                return fail(
                    "not_accept",
                    format!("player {i} deviating to {a}: hi {} > lo {} at p", hi[i][h], lo[i][gp]),
                );
            }
        }
    }
    Ok(())
}

/// `Q.game_interval_reject`: some deviation's lo beats hi at p.
pub fn interval_reject(d: &D) -> R<()> {
    let (g, lo, hi, p) = (G::new(d)?, mq(d, "lo")?, mq(d, "hi")?, prof(d, "p")?);
    box_ok(&g, &lo, &hi)?;
    let gp = g.index(&p);
    for i in 0..g.s.len() {
        for a in 0..g.s[i] {
            if hi[i][gp] < lo[i][g.dev(&p, i, a)] {
                return Ok(());
            }
        }
    }
    fail("not_reject", "no deviation's lower bound beats the upper bound at p")
}

/// `Q.game_interval_abstain`: u_yes in the box with p an equilibrium, u_no in the box with p not one.
pub fn interval_abstain(d: &D) -> R<()> {
    let (g, lo, hi, p) = (G::new(d)?, mq(d, "lo")?, mq(d, "hi")?, prof(d, "p")?);
    let (uy, un) = (mq(d, "u_yes")?, mq(d, "u_no")?);
    for (name, t) in [("u_yes", &uy), ("u_no", &un)] {
        for i in 0..g.s.len() {
            if let Some(h) = (0..g.np).find(|&h| t[i][h] < lo[i][h] || t[i][h] > hi[i][h]) {
                return fail("witness_outside_box", format!("{name}: player {i}, profile {:?}", g.profile(h)));
            }
        }
    }
    if let Some(w) = g.deviation(&uy, &p) {
        return fail("yes_witness_not_nash", w);
    }
    if g.deviation(&un, &p).is_none() {
        return fail("no_witness_is_nash", format!("p = {p:?} is an equilibrium of u_no"));
    }
    Ok(())
}
