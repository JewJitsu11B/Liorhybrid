//! F3b Boolean certificates (`lean/Custodes/Social/{Rup,Arrow}.lean`): an LRAT (RUP-only) refutation checked
//! by unit propagation along the hints, and the Arrow CNF generated here from its definition. Literals are the
//! Lean codes `2 v` (positive) and `2 v + 1` (negative).
use super::util::*;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

type Clause = Vec<u64>;

fn neg(l: u64) -> u64 {
    l ^ 1
}

fn of_int(l: i64) -> u64 {
    if l > 0 {
        2 * l.unsigned_abs()
    } else {
        2 * l.unsigned_abs() + 1
    }
}

fn dimacs(v: &Value, what: &str) -> R<Clause> {
    list(v, what)?.iter().map(|x| x.as_i64().map(of_int).map_or_else(|| fail("malformed", what), Ok)).collect()
}

/// `checkRup`: assume the negation of every literal of `c`, then each hint must leave exactly one literal
/// not falsified (assumed true next) or none (a conflict, success). A missing hint id fails.
fn rup(db: &HashMap<u64, Clause>, c: &Clause, hints: &[u64]) -> bool {
    let mut sigma: HashSet<u64> = c.iter().map(|&l| neg(l)).collect();
    for h in hints {
        let Some(cl) = db.get(h) else { return false };
        let open: Vec<u64> = cl.iter().copied().filter(|&l| !sigma.contains(&neg(l))).collect();
        match open.as_slice() {
            [] => return true,
            [l] => {
                sigma.insert(*l);
            }
            _ => return false,
        }
    }
    false
}

/// `Rup.check f steps`: every step a RUP consequence of the database before it, and some step empty.
fn check(f: Vec<Clause>, lrat: &[Value]) -> R<()> {
    let mut db: HashMap<u64, Clause> = f.into_iter().enumerate().map(|(i, c)| (i as u64 + 1, c)).collect();
    let mut empty = false;
    for s in lrat {
        let s = list(s, "lrat step")?;
        let id = s[0].as_u64().map_or_else(|| fail("malformed", "step id"), Ok)?;
        let c = dimacs(&s[1], "step clause")?;
        let hints: Vec<u64> = natsv(&s[2], "hints")?.iter().map(|&h| h as u64).collect();
        if !rup(&db, &c, &hints) {
            return fail("rup_failed", format!("step {id} is not a RUP consequence along its hints {hints:?}"));
        }
        empty |= c.is_empty();
        db.insert(id, c);
    }
    if !empty {
        return fail("no_empty_clause", "no step derives the empty clause");
    }
    Ok(())
}

/// `B.sat_unsat`: the refutation checked against the certificate's DIMACS CNF.
pub fn sat_unsat(d: &D) -> R<()> {
    let f = list(get(d, "cnf")?, "cnf")?.iter().map(|c| dimacs(c, "cnf clause")).collect::<R<_>>()?;
    check(f, list(get(d, "lrat")?, "lrat")?)
}

// ---------------------------------------------------------------- Arrow.arrowCNF, from its definition

fn above(l: &[usize], x: usize, y: usize) -> bool {
    let idx = |a| l.iter().position(|&b| b == a).unwrap_or(l.len());
    l.contains(&y) && idx(x) < idx(y)
}

/// All lists of length k over s, first position most significant.
fn all_lists<T: Clone>(s: &[T], k: usize) -> Vec<Vec<T>> {
    if k == 0 {
        return vec![vec![]];
    }
    let rest = all_lists(s, k - 1);
    s.iter().flat_map(|x| rest.iter().map(move |r| [vec![x.clone()], r.clone()].concat())).collect()
}

fn is_ranking(m: usize, l: &[usize]) -> bool {
    l.len() == m
        && (0..m).all(|x| l.contains(&x))
        && l.iter().all(|&x| x < m)
        && (1..l.len()).all(|k| !l[..k].contains(&l[k]))
}

pub fn arrow_cnf(n: usize, m: usize) -> Vec<Clause> {
    let alts: Vec<usize> = (0..m).collect();
    let rankings: Vec<Vec<usize>> = all_lists(&alts, m).into_iter().filter(|l| is_ranking(m, l)).collect();
    let profiles: Vec<Vec<Vec<usize>>> = all_lists(&rankings, n);
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|x| (x + 1..m).map(move |y| (x, y))).collect();
    let ord: Vec<(usize, usize)> = (0..m).flat_map(|x| (0..m).filter(move |&y| y != x).map(move |y| (x, y))).collect();
    let triples: Vec<(usize, usize, usize)> = (0..m)
        .flat_map(|x| (0..m).flat_map(move |y| (0..m).map(move |z| (x, y, z))))
        .filter(|&(x, y, z)| x != y && y != z && x != z && (m != 3 || (x < y && x < z)))
        .collect();
    let var = |r: usize, x: usize, y: usize| {
        (r * pairs.len() + pairs.iter().position(|&p| p == (x, y)).unwrap_or(pairs.len()) + 1) as u64
    };
    let lit = |r: usize, x: usize, y: usize| if x < y { 2 * var(r, x, y) } else { 2 * var(r, y, x) + 1 };
    let mut f: Vec<Clause> = Vec::new();
    for r in 0..profiles.len() {
        for &(x, y, z) in &triples {
            f.push(vec![neg(lit(r, x, y)), neg(lit(r, y, z)), neg(lit(r, z, x))]);
        }
    }
    for (r, p) in profiles.iter().enumerate() {
        for &(x, y) in &ord {
            if p.iter().all(|b| above(b, x, y)) {
                f.push(vec![lit(r, x, y)]);
            }
        }
    }
    for &(x, y) in &pairs {
        let sig = |p: &Vec<Vec<usize>>| p.iter().map(|b| above(b, x, y)).collect::<Vec<bool>>();
        let mut keys: Vec<Vec<bool>> = Vec::new();
        for p in &profiles {
            let k = sig(p);
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        for k in &keys {
            let mem: Vec<usize> = (0..profiles.len()).filter(|&r| sig(&profiles[r]) == *k).collect();
            for a in 0..mem.len() {
                for b in a + 1..mem.len() {
                    let (r1, r2) = (mem[a], mem[b]);
                    f.push(vec![neg(lit(r1, x, y)), lit(r2, x, y)]);
                    f.push(vec![lit(r1, x, y), neg(lit(r2, x, y))]);
                }
            }
        }
    }
    for i in 0..n {
        let mut c = Vec::new();
        for (r, p) in profiles.iter().enumerate() {
            for &(x, y) in &ord {
                if above(p.get(i).map_or(&[][..], |b| &b[..]), x, y) {
                    c.push(neg(lit(r, x, y)));
                }
            }
        }
        f.push(c);
    }
    f
}

/// `arrow_cnf` in DIMACS literals (`2 v` is `v`, `2 v + 1` is `-v`), for comparison with the producer's files.
pub fn arrow_cnf_dimacs(n: usize, m: usize) -> Vec<Vec<i64>> {
    arrow_cnf(n, m)
        .iter()
        .map(|c| c.iter().map(|&l| if l % 2 == 0 { (l / 2) as i64 } else { -((l / 2) as i64) }).collect())
        .collect()
}

/// `B.arrow_base`: the refutation checked against `arrowCNF voters alts` (iia_mode "all").
pub fn arrow_base(d: &D) -> R<()> {
    let (n, m) = (nat(d, "voters")?, nat(d, "alts")?);
    check(arrow_cnf(n, m), list(get(d, "lrat")?, "lrat")?)
}
