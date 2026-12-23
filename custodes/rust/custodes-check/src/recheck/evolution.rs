//! Evolutionary stability and exact potentials (`lean/Custodes/Games/Evolution.lean`, `Potential.lean`). The reasons, and
//! the order in which they are tested, are those of `python/check_evolution.py`. A profile is a list of strategies; the last
//! player changes first in a payoff table (`Custodes.Games.ofTable`).
use super::util::*;
use custodes_core::Q;
use num_traits::{One, Zero};

/// What `x` earns on average against `y`; `a[i][j]` is what strategy `i` earns against `j`.
fn earn(a: &[Vec<Q>], x: &[Q], y: &[Q]) -> Q {
    dot(x, &mat_vec(a, y))
}

/// `checkESS`: `x` earns as much against itself as every strategy of the list `B`, and more than every other one; and the
/// form `-z A z` in the directions from the first strategy of `B` to the others is `L diag(dv) L^T` with positive `dv`.
pub fn ess(d: &D) -> R<()> {
    let (a, x, b, l, dv) = (mq(d, "A")?, vq(d, "x")?, nats(d, "B")?, mq(d, "L")?, vq(d, "dv")?);
    let Some((&o, r)) = b.split_first() else { return fail("malformed", "B") };
    if let Some(why) = not_dist(&x) {
        return fail("x_is_dist", why);
    }
    let (own, against) = (earn(&a, &x, &x), mat_vec(&a, &x));
    if let Some(k) = (0..x.len()).find(|&k| against[k] > own) {
        return fail("x_best_reply", format!("strategy {k} earns {} against x, x earns {own}", against[k]));
    }
    let tied: Vec<usize> = (0..x.len()).filter(|&k| against[k] == own).collect();
    if b != tied {
        return fail("best_replies_listed", format!("B is {b:?}, the strategies that earn as much as x are {tied:?}"));
    }
    let form = |i: usize, j: usize| &a[i][j] - &a[i][o] - &a[o][j] + &a[o][o];
    let m = r.len();
    for i in 0..m {
        for j in 0..m {
            let have = (0..m).fold(Q::zero(), |s, k| s + &l[i][k] * &dv[k] * &l[j][k]);
            let twice = -(form(r[i], r[j]) + form(r[j], r[i]));
            if &have + &have != twice {
                return fail(
                    "ldl_product",
                    format!("twice the product is {} at ({i}, {j}), not {twice}", &have + &have),
                );
            }
        }
    }
    for i in 0..m {
        for j in i..m {
            if l[i][j] != if i == j { Q::one() } else { Q::zero() } {
                return fail("l_unit_lower", format!("L has {} at ({i}, {j})", l[i][j]));
            }
        }
    }
    if let Some(p) = dv.iter().find(|p| **p <= Q::zero()) {
        return fail("pivots_positive", format!("a pivot is {p}"));
    }
    Ok(())
}

/// `checkNotESS`: `y`, a mixture other than `x`, earns more against `x`, or as much against `x` and at least as much
/// against `y`.
pub fn not_ess(d: &D) -> R<()> {
    let (a, x, y) = (mq(d, "A")?, vq(d, "x")?, vq(d, "y")?);
    if let Some(why) = not_dist(&x) {
        return fail("x_is_dist", why);
    }
    if let Some(why) = not_dist(&y) {
        return fail("y_is_dist", why);
    }
    if x == y {
        return fail("y_differs", "y is x");
    }
    let (first, own) = (earn(&a, &y, &x), earn(&a, &x, &x));
    let (second, other) = (earn(&a, &y, &y), earn(&a, &x, &y));
    let enters = first > own || (first == own && second >= other);
    if !enters {
        return fail("y_refutes", format!("against x: y {first}, x {own}; against y: y {second}, x {other}"));
    }
    Ok(())
}

/// A finite game: the number of strategies and the payoff table of each player.
struct Game {
    s: Vec<usize>,
    u: Vec<Vec<Q>>,
}

impl Game {
    fn new(d: &D) -> R<Self> {
        Ok(Game { s: nats(d, "s")?, u: mq(d, "u")? })
    }

    /// The place of the profile in a table.
    fn at(&self, p: &[usize]) -> usize {
        p.iter().zip(&self.s).fold(0, |place, (a, k)| place * k + a)
    }

    fn profiles(&self) -> Vec<Vec<usize>> {
        self.s.iter().fold(vec![vec![]], |known, &k| {
            known.iter().flat_map(|p| (0..k).map(move |a| [p.as_slice(), &[a]].concat())).collect()
        })
    }

    /// What `table` changes by when player `i` goes from `p[i]` to `a`.
    fn change(&self, table: &[Q], p: &[usize], i: usize, a: usize) -> Q {
        &table[self.at(&to(p, i, a))] - &table[self.at(p)]
    }
}

/// The profile `p` with strategy `a` for player `i`.
fn to(p: &[usize], i: usize, a: usize) -> Vec<usize> {
    let mut q = p.to_vec();
    q[i] = a;
    q
}

/// `checkPotential`: the table `pot` changes by what the deviating player gains, and it is largest at `p`. The changes to
/// strategy 0 are enough: any other change is the difference of two of them.
pub fn potential(d: &D) -> R<()> {
    let (game, pot, p) = (Game::new(d)?, vq(d, "pot")?, nats(d, "p")?);
    for q in game.profiles() {
        for i in 0..q.len() {
            let (gain, moved) = (game.change(&game.u[i], &q, i, 0), game.change(&pot, &q, i, 0));
            if gain != moved {
                return fail(
                    "potential_exact",
                    format!("from {q:?}, player {i} gains {gain} with 0, the potential {moved}"),
                );
            }
        }
    }
    let here = &pot[game.at(&p)];
    if let Some(more) = pot.iter().find(|v| *v > here) {
        return fail("p_maximizes", format!("the potential is {here} at p and {more} elsewhere"));
    }
    Ok(())
}

/// `checkNoPotential`: player `i` goes to `a`, `j` to `b`, `i` back and `j` back; the movers' gains do not add up to 0.
pub fn no_potential(d: &D) -> R<()> {
    let (game, p) = (Game::new(d)?, nats(d, "p")?);
    let (i, a, j, b) = (nat(d, "i")?, nat(d, "a")?, nat(d, "j")?, nat(d, "b")?);
    let (mut total, mut at) = (Q::zero(), p.clone());
    for (who, a) in [(i, a), (j, b), (i, p[i]), (j, p[j])] {
        total += game.change(&game.u[who], &at, who, a);
        at = to(&at, who, a);
    }
    if total.is_zero() {
        return fail(
            "loop_sum_nonzero",
            format!("from {p:?}, the gains of player {i} with {a} and player {j} with {b} add up to 0"),
        );
    }
    Ok(())
}
