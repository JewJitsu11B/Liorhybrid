//! Decoding and exact arithmetic shared by the re-checks. The data passed `spec::check_data` first, so a
//! decoding error here means a broken invariant; it is still reported (as `malformed`), never a panic.
use custodes_cert::{dec_q, dec_qi};
use custodes_core::{Q, QI};
use num_traits::{One, Zero};
use serde_json::{Map, Value};
use std::fmt::Display;

pub type R<T> = Result<T, String>;
pub type D = Map<String, Value>;

/// A refusal: `reason: detail`, the reason a stable name the tests and the sabotage harness match.
pub fn fail<T>(reason: &str, detail: impl Display) -> R<T> {
    Err(format!("{reason}: {detail}"))
}

fn malformed<T>(what: &str) -> R<T> {
    fail("malformed", what)
}

pub fn qv(v: &Value) -> R<Q> {
    dec_q(v).map_err(|e| format!("malformed: {}", e.0))
}

pub fn q(d: &D, k: &str) -> R<Q> {
    d.get(k).map_or_else(|| malformed(k), qv)
}

pub fn list<'a>(v: &'a Value, what: &str) -> R<&'a Vec<Value>> {
    v.as_array().map_or_else(|| malformed(what), Ok)
}

pub fn get<'a>(d: &'a D, k: &str) -> R<&'a Value> {
    d.get(k).map_or_else(|| malformed(k), Ok)
}

pub fn vqv(v: &Value, what: &str) -> R<Vec<Q>> {
    list(v, what)?.iter().map(qv).collect()
}

pub fn vq(d: &D, k: &str) -> R<Vec<Q>> {
    vqv(get(d, k)?, k)
}

pub fn mqv(v: &Value, what: &str) -> R<Vec<Vec<Q>>> {
    list(v, what)?.iter().map(|r| vqv(r, what)).collect()
}

pub fn mq(d: &D, k: &str) -> R<Vec<Vec<Q>>> {
    mqv(get(d, k)?, k)
}

pub fn mqi(d: &D, k: &str) -> R<Vec<Vec<QI>>> {
    list(get(d, k)?, k)?
        .iter()
        .map(|r| list(r, k)?.iter().map(|z| dec_qi(z).map_err(|e| format!("malformed: {}", e.0))).collect())
        .collect()
}

pub fn natv(v: &Value, what: &str) -> R<usize> {
    v.as_u64().map(|x| x as usize).map_or_else(|| malformed(what), Ok)
}

pub fn nat(d: &D, k: &str) -> R<usize> {
    natv(get(d, k)?, k)
}

pub fn natsv(v: &Value, what: &str) -> R<Vec<usize>> {
    list(v, what)?.iter().map(|x| natv(x, what)).collect()
}

pub fn nats(d: &D, k: &str) -> R<Vec<usize>> {
    natsv(get(d, k)?, k)
}

pub fn str_of<'a>(d: &'a D, k: &str) -> R<&'a str> {
    get(d, k)?.as_str().map_or_else(|| malformed(k), Ok)
}

// ---------------------------------------------------------------- exact linear algebra over Q

pub fn dot(a: &[Q], b: &[Q]) -> Q {
    a.iter().zip(b).fold(Q::zero(), |s, (x, y)| s + x * y)
}

pub fn sum(a: &[Q]) -> Q {
    a.iter().fold(Q::zero(), |s, x| s + x)
}

/// `A x`.
pub fn mat_vec(a: &[Vec<Q>], x: &[Q]) -> Vec<Q> {
    a.iter().map(|r| dot(r, x)).collect()
}

/// `yᵀ A` (Lean `y ᵥ* A`), of length the number of columns `n`.
pub fn vec_mat(y: &[Q], a: &[Vec<Q>], n: usize) -> Vec<Q> {
    (0..n).map(|j| y.iter().zip(a).fold(Q::zero(), |s, (yi, r)| s + yi * &r[j])).collect()
}

/// `A B` for `A` (r x k) and `B` (k x c); `c` is passed because `B` may have no rows.
pub fn mat_mul(a: &[Vec<Q>], b: &[Vec<Q>], c: usize) -> Vec<Vec<Q>> {
    a.iter().map(|r| (0..c).map(|j| r.iter().zip(b).fold(Q::zero(), |s, (x, br)| s + x * &br[j])).collect()).collect()
}

pub fn eye(n: usize) -> Vec<Vec<Q>> {
    (0..n).map(|i| (0..n).map(|j| if i == j { Q::one() } else { Q::zero() }).collect()).collect()
}

/// The first entry where `a` and `b` differ, as "[i][j] = x, expected y".
pub fn first_diff<T: PartialEq + Display>(a: &[Vec<T>], b: &[Vec<T>]) -> Option<String> {
    for (i, (ra, rb)) in a.iter().zip(b).enumerate() {
        for (j, (x, y)) in ra.iter().zip(rb).enumerate() {
            if x != y {
                return Some(format!("[{i}][{j}] = {x}, expected {y}"));
            }
        }
    }
    (a.len() != b.len()).then(|| "shape differs".to_string())
}

/// Rank of a rational matrix by exact Gaussian elimination.
pub fn rank(a: &[Vec<Q>]) -> usize {
    let mut m: Vec<Vec<Q>> = a.to_vec();
    let cols = m.first().map_or(0, Vec::len);
    let mut r = 0;
    for c in 0..cols {
        let Some(p) = (r..m.len()).find(|&i| !m[i][c].is_zero()) else { continue };
        m.swap(r, p);
        let piv = m[r][c].clone();
        for i in 0..m.len() {
            if i != r && !m[i][c].is_zero() {
                let f = &m[i][c] / &piv;
                for j in c..cols {
                    let s = &f * &m[r][j];
                    m[i][j] -= s;
                }
            }
        }
        r += 1;
    }
    r
}

/// Determinant of a square rational matrix by exact Gaussian elimination.
pub fn det(a: &[Vec<Q>]) -> Q {
    let n = a.len();
    let mut m: Vec<Vec<Q>> = a.to_vec();
    let mut d = Q::one();
    for c in 0..n {
        let Some(p) = (c..n).find(|&i| !m[i][c].is_zero()) else { return Q::zero() };
        if p != c {
            m.swap(c, p);
            d = -d;
        }
        let piv = m[c][c].clone();
        d *= &piv;
        for i in c + 1..n {
            if !m[i][c].is_zero() {
                let f = &m[i][c] / &piv;
                for j in c..n {
                    let s = &f * &m[c][j];
                    m[i][j] -= s;
                }
            }
        }
    }
    d
}

// ---------------------------------------------------------------- Q(i)

pub fn cmul(a: &QI, b: &QI) -> QI {
    a * b
}

pub fn cadd(a: &QI, b: &QI) -> QI {
    a + b
}

pub fn cmat_mul(a: &[Vec<QI>], b: &[Vec<QI>], c: usize) -> Vec<Vec<QI>> {
    a.iter()
        .map(|r| (0..c).map(|j| r.iter().zip(b).fold(QI::zero(), |s, (x, br)| cadd(&s, &cmul(x, &br[j])))).collect())
        .collect()
}

/// Conjugate transpose.
pub fn cherm(a: &[Vec<QI>]) -> Vec<Vec<QI>> {
    let c = a.first().map_or(0, Vec::len);
    (0..c).map(|j| a.iter().map(|r| r[j].conj()).collect()).collect()
}

pub fn ceye(n: usize) -> Vec<Vec<QI>> {
    (0..n).map(|i| (0..n).map(|j| if i == j { QI::one() } else { QI::zero() }).collect()).collect()
}

// ---------------------------------------------------------------- distributions

/// `v` is a probability vector: every entry >= 0, sum 1. `None` when it is, else why not.
pub fn not_dist(v: &[Q]) -> Option<String> {
    if let Some((k, x)) = v.iter().enumerate().find(|(_, x)| **x < Q::zero()) {
        return Some(format!("entry {k} is {x} < 0"));
    }
    let s = sum(v);
    (!s.is_one()).then(|| format!("entries sum to {s}, not 1"))
}
