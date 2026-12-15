//! Independent exact re-computation. Advisory: it can find a disagreement, never certify.
use custodes_cert::{dec_mat_qi, Certificate};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecheckOutcome {
    Agrees,
    Disagrees(String),
    Unsupported(String),
}

pub trait Recheck {
    fn recheck(&self, c: &Certificate) -> RecheckOutcome;
}

/// Exact re-check in Rust of the specs it knows.
pub struct ExactRecheck;

impl Recheck for ExactRecheck {
    fn recheck(&self, c: &Certificate) -> RecheckOutcome {
        match c.spec_id.as_str() {
            "QI.unitary" => match c.data.get("A").map(dec_mat_qi) {
                Some(Ok(a)) if a.is_unitary() => RecheckOutcome::Agrees,
                Some(Ok(_)) => RecheckOutcome::Disagrees("A^H A != 1".into()),
                Some(Err(e)) => RecheckOutcome::Disagrees(e.to_string()),
                None => RecheckOutcome::Disagrees("missing A".into()),
            },
            s => RecheckOutcome::Unsupported(format!("no Rust re-check for {s} yet")),
        }
    }
}
