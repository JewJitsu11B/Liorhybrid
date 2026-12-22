//! The trust boundary.
//!
//! * Anything may build a [`Candidate`]: a proposed lift, obstruction or certificate. It is a guess.
//! * Only a [`Checker`] in this crate can build a [`Certified`] (its fields are private), and the
//!   only such checker is [`LeanKernel`]: the Lean kernel checks the certificate and the axiom audit
//!   of the resulting statement must be within {propext, Classical.choice, Quot.sound}.
//! * [`Recheck`] backends (e.g. [`ExactRecheck`]) are independent re-computations. They can flag a
//!   disagreement, but they can never produce a `Certified`.
//!
//! Whether a certified statement is the one you meant is not decided here or anywhere in code: a
//! person reads the statement (custodes' gate G4 pins it once reviewed).

mod lean;
pub mod leansrc;
mod recheck;

pub use lean::LeanKernel;
pub use recheck::{arrow_cnf_dimacs, ExactRecheck, Recheck, RecheckOutcome, RECHECKED};

use custodes_cert::Certificate;
use std::fmt;

/// Something that can be written as a `custodes.cert/1` certificate.
pub trait Certifiable {
    fn certificate(&self) -> Certificate;
}

/// An untrusted proposal.
#[derive(Debug, Clone)]
pub struct Candidate<T>(pub T);

/// Which backend certified a result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    LeanKernel,
}

/// Evidence attached to a certified result.
#[derive(Debug, Clone)]
pub struct Receipt {
    pub backend: Backend,
    /// The certificate's sha256.
    pub cert_sha256: String,
    /// The Lean declaration the kernel checked.
    pub lean_decl: String,
    /// Axioms of that declaration (⊆ {propext, Classical.choice, Quot.sound}).
    pub axioms: Vec<String>,
    /// The runner's full verdict record (JSON), for logs and provenance.
    pub record: serde_json::Value,
}

/// A result the kernel accepted. Constructible only inside this crate; code elsewhere cannot forge
/// one (checked by these doctests, which must fail to compile):
///
/// ```compile_fail
/// let _ = custodes_check::Certified::new(1, unimplemented!());
/// ```
/// ```compile_fail
/// let _: custodes_check::Certified<i32> = custodes_check::Certified { value: 1, receipt: unimplemented!() };
/// ```
#[derive(Debug, Clone)]
pub struct Certified<T> {
    value: T,
    receipt: Receipt,
}

impl<T> Certified<T> {
    pub(crate) fn new(value: T, receipt: Receipt) -> Self {
        Certified { value, receipt }
    }
    pub fn value(&self) -> &T {
        &self.value
    }
    pub fn receipt(&self) -> &Receipt {
        &self.receipt
    }
    pub fn into_parts(self) -> (T, Receipt) {
        (self.value, self.receipt)
    }
}

/// Why a candidate was not certified. `Reject` means the kernel refused the claim; `Error` means no
/// verdict was reached (schema, toolchain, timeout, axiom audit). Neither is ever a result.
#[derive(Debug, Clone)]
pub enum Rejection {
    Reject(String),
    Error(String),
}

impl Rejection {
    /// Exit code convention shared with the Python gates: 1 reject, 2 error.
    pub fn exit_code(&self) -> i32 {
        match self {
            Rejection::Reject(_) => 1,
            Rejection::Error(_) => 2,
        }
    }
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Rejection::Reject(m) => write!(f, "REJECT: {m}"),
            Rejection::Error(m) => write!(f, "ERROR: {m}"),
        }
    }
}

/// A backend that can certify.
pub trait Checker {
    fn check<T: Certifiable>(&self, c: Candidate<T>) -> Result<Certified<T>, Rejection>;
}

/// The lifting problem: given p: B → C and h: A → C, find f: A → B with p ∘ f = h, or show none
/// exists. Search is untrusted; both outcomes must be certified before use.
pub trait LiftingProblem {
    type Lift: Certifiable;
    type Obstruction: Certifiable;
    fn search(&self) -> Proposal<Self::Lift, Self::Obstruction>;
}

pub enum Proposal<L, O> {
    Lift(Candidate<L>),
    Obstructed(Candidate<O>),
    /// Search gave up. This proves nothing either way.
    Unknown,
}

// ---------- a first certifiable type ----------

/// A claim that a square matrix over ℚ(i) is unitary (spec `QI.unitary`).
#[derive(Debug, Clone, PartialEq)]
pub struct Unitary(pub custodes_core::Mat);

impl Certifiable for Unitary {
    fn certificate(&self) -> Certificate {
        let mut d = serde_json::Map::new();
        d.insert("A".into(), custodes_cert::enc_mat_qi(&self.0));
        Certificate::make("QI.unitary", "QI", d)
    }
}

/// A certificate read from disk is certifiable as itself.
impl Certifiable for Certificate {
    fn certificate(&self) -> Certificate {
        self.clone()
    }
}
