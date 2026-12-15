//! ℚ and ℚ(i), exact.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

/// An exact rational.
pub type Q = BigRational;

/// `q(n, d)` = n/d. Panics if `d == 0`.
pub fn q(n: i64, d: i64) -> Q {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

/// A Gaussian rational `re + im·i`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QI {
    pub re: Q,
    pub im: Q,
}

impl QI {
    pub fn new(re: Q, im: Q) -> Self {
        QI { re, im }
    }
    pub fn real(re: Q) -> Self {
        QI { re, im: Q::zero() }
    }
    pub fn zero() -> Self {
        QI::real(Q::zero())
    }
    pub fn one() -> Self {
        QI::real(Q::one())
    }
    pub fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
    pub fn conj(&self) -> Self {
        QI { re: self.re.clone(), im: -self.im.clone() }
    }
    /// |z|², a rational.
    pub fn norm_sq(&self) -> Q {
        &self.re * &self.re + &self.im * &self.im
    }
    /// 1/z, or `None` for z = 0.
    pub fn inv(&self) -> Option<Self> {
        let n = self.norm_sq();
        if n.is_zero() {
            return None;
        }
        Some(QI { re: &self.re / &n, im: -(&self.im / &n) })
    }
}

impl<'a> Add<&'a QI> for &'a QI {
    type Output = QI;
    fn add(self, o: &QI) -> QI {
        QI { re: &self.re + &o.re, im: &self.im + &o.im }
    }
}
impl<'a> Sub<&'a QI> for &'a QI {
    type Output = QI;
    fn sub(self, o: &QI) -> QI {
        QI { re: &self.re - &o.re, im: &self.im - &o.im }
    }
}
impl<'a> Mul<&'a QI> for &'a QI {
    type Output = QI;
    fn mul(self, o: &QI) -> QI {
        QI {
            re: &self.re * &o.re - &self.im * &o.im,
            im: &self.re * &o.im + &self.im * &o.re,
        }
    }
}
impl Neg for &QI {
    type Output = QI;
    fn neg(self) -> QI {
        QI { re: -self.re.clone(), im: -self.im.clone() }
    }
}

impl fmt::Display for QI {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im.is_zero() {
            write!(f, "{}", self.re)
        } else {
            write!(f, "{}+{}i", self.re, self.im)
        }
    }
}
