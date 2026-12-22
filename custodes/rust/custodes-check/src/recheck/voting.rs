//! F3 collective decision (`lean/Custodes/Social/Voting.lean`). A ballot lists alternatives best first; the
//! profile is the ballots expanded by `counts` when given.
use super::util::*;

type Ballot = Vec<usize>;

struct P {
    n: usize,
    b: Vec<Ballot>,
}

fn idx(b: &Ballot, x: usize) -> usize {
    b.iter().position(|&y| y == x).unwrap_or(b.len())
}

fn prefers(b: &Ballot, x: usize, y: usize) -> bool {
    idx(b, x) < idx(b, y)
}

fn valid(b: &Ballot, n: usize) -> bool {
    b.len() == n && (1..b.len()).all(|k| !b[..k].contains(&b[k]))
}

impl P {
    fn new(d: &D) -> R<Self> {
        let n = nat(d, "n")?;
        let ballots: Vec<Ballot> =
            list(get(d, "ballots")?, "ballots")?.iter().map(|b| natsv(b, "ballot")).collect::<R<_>>()?;
        let b = match d.get("counts") {
            None => ballots,
            Some(c) => {
                let c = natsv(c, "counts")?;
                ballots.iter().zip(&c).flat_map(|(b, &k)| std::iter::repeat_n(b.clone(), k)).collect()
            }
        };
        let p = P { n, b };
        if let Some((k, bad)) = p.b.iter().enumerate().find(|(_, b)| !valid(b, n)) {
            return fail("invalid_ballot", format!("voter {k}: {bad:?} is not a ranking of all {n} alternatives"));
        }
        Ok(p)
    }
    fn margin(&self, x: usize, y: usize) -> i64 {
        let sup = |a, c| self.b.iter().filter(|b| prefers(b, a, c)).count() as i64;
        sup(x, y) - sup(y, x)
    }
    fn firsts(&self, x: usize) -> i64 {
        self.b.iter().filter(|b| b.first() == Some(&x)).count() as i64
    }
    fn borda(&self, x: usize) -> i64 {
        self.b.iter().map(|b| (self.n - 1).saturating_sub(idx(b, x)) as i64).sum()
    }
    fn copeland(&self, x: usize) -> i64 {
        let m: Vec<i64> = (0..self.n).map(|y| self.margin(x, y)).collect();
        m.iter().filter(|&&v| v > 0).count() as i64 - m.iter().filter(|&&v| v < 0).count() as i64
    }
}

fn is_max(score: &[i64], x: usize) -> bool {
    score.iter().all(|&s| s <= score[x])
}

fn winner_set(score: &[i64], w: &[usize]) -> R<()> {
    for x in 0..score.len() {
        if w.contains(&x) != is_max(score, x) {
            let why = if w.contains(&x) { "is listed but does not maximize" } else { "maximizes but is not listed" };
            return fail("winner_set_mismatch", format!("alternative {x} {why} (scores {score:?})"));
        }
    }
    Ok(())
}

/// `Q.vote_condorcet_winner`.
pub fn condorcet_winner(d: &D) -> R<()> {
    let (p, x) = (P::new(d)?, nat(d, "x")?);
    if let Some(y) = (0..p.n).find(|&y| y != x && p.margin(x, y) <= 0) {
        return fail("not_condorcet_winner", format!("{x} does not beat {y} (margin {})", p.margin(x, y)));
    }
    Ok(())
}

/// `Q.vote_no_condorcet`: every alternative has a defeater (different, beats or ties it).
pub fn no_condorcet(d: &D) -> R<()> {
    let p = P::new(d)?;
    let mut w: Vec<usize> = (0..p.n).collect();
    let mut seen = vec![false; p.n];
    for pair in list(get(d, "defeaters")?, "defeaters")? {
        let xy = natsv(pair, "defeaters")?;
        if !seen[xy[0]] {
            seen[xy[0]] = true;
            w[xy[0]] = xy[1];
        }
    }
    for x in 0..p.n {
        if w[x] == x {
            return fail("missing_defeater", format!("alternative {x} has no defeater"));
        }
        if p.margin(x, w[x]) > 0 {
            return fail("not_a_defeater", format!("{x} beats its stated defeater {} by {}", w[x], p.margin(x, w[x])));
        }
    }
    Ok(())
}

/// `Q.vote_plurality`.
pub fn plurality(d: &D) -> R<()> {
    let p = P::new(d)?;
    let s: Vec<i64> = (0..p.n).map(|x| p.firsts(x)).collect();
    winner_set(&s, &nats(d, "winners")?)
}

/// `Q.vote_borda`, with the optional scores compared to the recomputed ones.
pub fn borda(d: &D) -> R<()> {
    let p = P::new(d)?;
    let s: Vec<i64> = (0..p.n).map(|x| p.borda(x)).collect();
    winner_set(&s, &nats(d, "winners")?)?;
    if d.contains_key("scores") {
        let said: Vec<i64> = nats(d, "scores")?.iter().map(|&x| x as i64).collect();
        if said != s {
            return fail("scores_mismatch", format!("reported {said:?}, recomputed {s:?}"));
        }
    }
    Ok(())
}

/// `Q.vote_copeland`.
pub fn copeland(d: &D) -> R<()> {
    let p = P::new(d)?;
    let s: Vec<i64> = (0..p.n).map(|x| p.copeland(x)).collect();
    winner_set(&s, &nats(d, "winners")?)
}

enum Rule {
    Plurality,
    Borda,
    Copeland,
    Dictator(usize),
}

impl Rule {
    fn new(d: &D) -> R<Self> {
        Ok(match str_of(d, "rule")? {
            "plurality" => Rule::Plurality,
            "borda" => Rule::Borda,
            "copeland" => Rule::Copeland,
            _ => Rule::Dictator(nat(d, "dictator")?),
        })
    }
    /// The first alternative of the tie-break order that maximizes the rule's score.
    fn outcome(&self, p: &P, t: &Ballot) -> Option<usize> {
        let s: Vec<i64> = (0..p.n)
            .map(|x| match self {
                Rule::Plurality => p.firsts(x),
                Rule::Borda => p.borda(x),
                Rule::Copeland => p.copeland(x),
                Rule::Dictator(j) => i64::from(p.b.get(*j).and_then(|b| b.first()) == Some(&x)),
            })
            .collect();
        t.iter().copied().find(|&x| is_max(&s, x))
    }
}

/// Voter i's sincere ballot strictly prefers the outcome under misreport `m` to the sincere outcome.
fn gains(p: &P, r: &Rule, t: &Ballot, i: usize, m: &Ballot) -> bool {
    let sincere = p.b[i].clone();
    let before = r.outcome(p, t);
    let q = P { n: p.n, b: p.b.iter().enumerate().map(|(k, b)| if k == i { m.clone() } else { b.clone() }).collect() };
    match (r.outcome(&q, t), before) {
        (Some(a), Some(c)) => prefers(&sincere, a, c),
        _ => false,
    }
}

fn setup(d: &D) -> R<(P, Rule, Ballot, usize)> {
    let (p, r, t, i) = (P::new(d)?, Rule::new(d)?, nats(d, "tiebreak")?, nat(d, "voter")?);
    if !valid(&t, p.n) {
        return fail("invalid_tiebreak", format!("{t:?} is not a ranking of all {} alternatives", p.n));
    }
    if i >= p.b.len() {
        return fail("voter_out_of_range", format!("voter {i} of {}", p.b.len()));
    }
    Ok((p, r, t, i))
}

/// `Q.vote_manipulable`: the misreport is a valid ballot and voter i gains by it.
pub fn manipulable(d: &D) -> R<()> {
    let (p, r, t, i) = setup(d)?;
    let m = nats(d, "misreport")?;
    if !valid(&m, p.n) {
        return fail("invalid_misreport", format!("{m:?}"));
    }
    if !gains(&p, &r, &t, i, &m) {
        return fail("not_a_gain", format!("voter {i} does not gain by reporting {m:?}"));
    }
    Ok(())
}

fn perms(n: usize) -> Vec<Ballot> {
    if n == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    let mut cur = Vec::new();
    fn go(n: usize, cur: &mut Ballot, out: &mut Vec<Ballot>) {
        if cur.len() == n {
            out.push(cur.clone());
            return;
        }
        for x in 0..n {
            if !cur.contains(&x) {
                cur.push(x);
                go(n, cur, out);
                cur.pop();
            }
        }
    }
    go(n, &mut cur, &mut out);
    out
}

/// `Q.vote_not_manipulable`: exhaustive over the n! valid misreports.
pub fn not_manipulable(d: &D) -> R<()> {
    let (p, r, t, i) = setup(d)?;
    if let Some(m) = perms(p.n).into_iter().find(|m| gains(&p, &r, &t, i, m)) {
        return fail("manipulable", format!("voter {i} gains by reporting {m:?}"));
    }
    Ok(())
}
