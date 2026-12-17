//! Square matrices over ℚ(i).
use crate::qi::{Q, QI};
use num_traits::Zero;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Mat {
    n: usize,
    a: Vec<QI>, // row-major
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    Empty,
    NotSquare { rows: usize, row: usize, len: usize },
}

impl Mat {
    /// From rows; the matrix must be square and non-empty.
    pub fn from_rows(rows: Vec<Vec<QI>>) -> Result<Self, ShapeError> {
        let n = rows.len();
        if n == 0 {
            return Err(ShapeError::Empty);
        }
        let mut a = Vec::with_capacity(n * n);
        for (i, r) in rows.into_iter().enumerate() {
            if r.len() != n {
                return Err(ShapeError::NotSquare { rows: n, row: i, len: r.len() });
            }
            a.extend(r);
        }
        Ok(Mat { n, a })
    }
    pub fn eye(n: usize) -> Self {
        let mut a = vec![QI::zero(); n * n];
        for i in 0..n {
            a[i * n + i] = QI::one();
        }
        Mat { n, a }
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn get(&self, i: usize, j: usize) -> &QI {
        &self.a[i * self.n + j]
    }
    pub fn rows(&self) -> Vec<Vec<QI>> {
        self.a.chunks(self.n).map(|r| r.to_vec()).collect()
    }
    /// Product; panics on a size mismatch (a programming error, not data).
    pub fn mul(&self, o: &Mat) -> Mat {
        assert_eq!(self.n, o.n, "matrix size mismatch");
        let n = self.n;
        let mut a = vec![QI::zero(); n * n];
        for i in 0..n {
            for k in 0..n {
                let x = self.get(i, k);
                if x.is_zero() {
                    continue;
                }
                for j in 0..n {
                    let p = x * o.get(k, j);
                    a[i * n + j] = &a[i * n + j] + &p;
                }
            }
        }
        Mat { n, a }
    }
    /// Conjugate transpose (Lean: `Aᴴ`).
    pub fn herm(&self) -> Mat {
        let n = self.n;
        let mut a = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                a.push(self.get(j, i).conj());
            }
        }
        Mat { n, a }
    }
    pub fn trace(&self) -> QI {
        (0..self.n).fold(QI::zero(), |s, i| &s + self.get(i, i))
    }
    /// Determinant by exact Gaussian elimination over ℚ(i).
    pub fn det(&self) -> QI {
        let n = self.n;
        let mut m = self.a.clone();
        let mut d = QI::one();
        for c in 0..n {
            let Some(p) = (c..n).find(|&r| !m[r * n + c].is_zero()) else {
                return QI::zero();
            };
            if p != c {
                for j in 0..n {
                    m.swap(c * n + j, p * n + j);
                }
                d = -&d;
            }
            let piv = m[c * n + c].clone();
            d = &d * &piv;
            let inv = piv.inv().expect("nonzero pivot");
            for r in c + 1..n {
                let f = &m[r * n + c] * &inv;
                if f.is_zero() {
                    continue;
                }
                for j in c..n {
                    let s = &f * &m[c * n + j];
                    m[r * n + j] = &m[r * n + j] - &s;
                }
            }
        }
        d
    }
    /// `Aᴴ A = 1`.
    pub fn is_unitary(&self) -> bool {
        self.herm().mul(self) == Mat::eye(self.n)
    }
    /// Real part of the trace when the trace is real (Wilson loops of SU(n) need not be).
    pub fn real_trace(&self) -> Option<Q> {
        let t = self.trace();
        t.im.is_zero().then_some(t.re)
    }
}
