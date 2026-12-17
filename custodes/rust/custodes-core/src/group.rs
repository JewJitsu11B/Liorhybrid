//! Groups, and SU(n) over ℚ(i).
use crate::mat::Mat;

/// A group element. The identity is supplied by the context (a cochain carries its own `one`),
/// so that matrix groups of any size fit.
pub trait Group: Clone + PartialEq {
    fn mul(&self, o: &Self) -> Self;
    fn inv(&self) -> Self;
}

/// An element of SU(n) with Gaussian-rational entries: unitary with determinant 1, checked on
/// construction (Lean: `checkSU`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SU(Mat);

impl SU {
    pub fn new(m: Mat) -> Result<Self, Mat> {
        if m.is_unitary() && m.det() == crate::qi::QI::one() {
            Ok(SU(m))
        } else {
            Err(m)
        }
    }
    pub fn one(n: usize) -> Self {
        SU(Mat::eye(n))
    }
    pub fn mat(&self) -> &Mat {
        &self.0
    }
}

impl Group for SU {
    fn mul(&self, o: &Self) -> Self {
        SU(self.0.mul(&o.0))
    }
    /// For a unitary matrix the inverse is the conjugate transpose (Lean: `stepQ … false`).
    fn inv(&self) -> Self {
        SU(self.0.herm())
    }
}
