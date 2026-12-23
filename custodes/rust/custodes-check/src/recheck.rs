//! Independent exact re-computation. Advisory: it can find a disagreement, never certify.
//!
//! Every spec of the registry (`custodes_cert::spec::SPECS`) has a re-check here (v0.1.9 step 0, item 0b.5:
//! "Rust re-check is standard for every spec"); `RECHECKED` lists them and a test requires it to equal the
//! registry, so a spec added without a re-check fails `cargo test`. Arithmetic is exact: rationals are
//! `num-rational` over big integers, Gaussian rationals are pairs of them. Each re-check reads the
//! certificate's numbers and decides the claim the Lean checker decides (the same conditions, recomputed
//! here from the data, sharing no code with the Python producer or the Lean kernel); a refusal names the
//! condition that failed, as `reason: detail`.
//!
//! It is advisory: a disagreement is evidence that the certificate is wrong, an agreement is not a
//! certification (only the Lean kernel certifies, `custodiet cert check`).
// Index loops are kept where they read as the Lean quantifiers they mirror (`∀ i a`, `∀ x y z`).
#![allow(clippy::needless_range_loop)]

use custodes_cert::{spec, Certificate};

mod coop;
mod evolution;
mod games;
mod imaging;
mod linalg;
mod lp;
mod marginal;
mod moderation;
mod sat;
mod util;
mod voting;

pub use sat::arrow_cnf_dimacs;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecheckOutcome {
    Agrees,
    Disagrees(String),
    Unsupported(String),
}

pub trait Recheck {
    fn recheck(&self, c: &Certificate) -> RecheckOutcome;
}

/// Exact re-check in Rust of every registry spec.
pub struct ExactRecheck;

type Arm = fn(&serde_json::Map<String, serde_json::Value>) -> util::R<()>;

/// The spec ids with a Rust re-check, and the re-check of each. Keep equal to `spec::SPECS` (tested).
pub const RECHECKED: [(&str, Arm); 52] = [
    ("Q.unique_solve", linalg::unique_solve),
    ("Q.inverse", linalg::inverse),
    ("Q.det", linalg::det),
    ("Q.posdef", linalg::posdef_q),
    ("Q.nullity", linalg::nullity),
    ("Q.singular", linalg::singular),
    ("QI.unitary", linalg::unitary),
    ("QI.posdef", linalg::posdef_qi),
    ("QI.spin", linalg::spin),
    ("Fin.monoid", linalg::monoid),
    ("Q.lp_optimal", lp::optimal),
    ("Q.lp_infeasible", lp::infeasible),
    ("Q.lp_unbounded", lp::unbounded),
    ("Q.game_pure_nash", games::pure_nash),
    ("Q.game_no_pure_nash", games::no_pure_nash),
    ("Q.game_mixed_nash", games::mixed_nash),
    ("Q.game_eps_nash", games::eps_nash),
    ("Q.game_dominated", games::dominated),
    ("Q.game_undominated", games::undominated),
    ("Q.game_pareto_efficient", games::pareto_efficient),
    ("Q.game_pareto_dominated", games::pareto_dominated),
    ("Q.game_correlated", games::correlated),
    ("Q.game_not_correlated", games::not_correlated),
    ("Q.game_zero_sum_value", games::zero_sum_value),
    ("Q.game_interval_accept", games::interval_accept),
    ("Q.game_interval_reject", games::interval_reject),
    ("Q.game_interval_abstain", games::interval_abstain),
    ("Q.coop_core_member", coop::core_member),
    ("Q.coop_core_empty", coop::core_empty),
    ("Q.mod_conditional", moderation::conditional),
    ("Q.mod_contrast", moderation::contrast),
    ("Q.vote_condorcet_winner", voting::condorcet_winner),
    ("Q.vote_no_condorcet", voting::no_condorcet),
    ("Q.vote_plurality", voting::plurality),
    ("Q.vote_borda", voting::borda),
    ("Q.vote_copeland", voting::copeland),
    ("Q.vote_manipulable", voting::manipulable),
    ("Q.vote_not_manipulable", voting::not_manipulable),
    ("Q.lp_iis", lp::iis),
    ("Q.marg_upper", marginal::upper),
    ("Q.marg_lower", marginal::lower),
    ("Q.marg_verdict", marginal::verdict),
    ("Q.marg_nonidentified", marginal::nonidentified),
    ("Q.marg_no_joint", marginal::no_joint),
    ("B.sat_unsat", sat::sat_unsat),
    ("B.arrow_base", sat::arrow_base),
    ("Q.game_ess", evolution::ess),
    ("Q.game_not_ess", evolution::not_ess),
    ("Q.game_potential", evolution::potential),
    ("Q.game_no_potential", evolution::no_potential),
    ("Q.img_stack", imaging::stack),
    ("Q.img_grid", imaging::grid),
];

impl Recheck for ExactRecheck {
    fn recheck(&self, c: &Certificate) -> RecheckOutcome {
        let Some(&(_, arm)) = RECHECKED.iter().find(|(s, _)| *s == c.spec_id) else {
            return RecheckOutcome::Unsupported(format!("no Rust re-check for {}", c.spec_id));
        };
        // The form first (a certificate built in memory never went through `from_json`): the re-check reads
        // only data of the shape the spec fixes.
        if let Err(e) = spec::check_data(&c.spec_id, &c.field, &c.data) {
            return RecheckOutcome::Disagrees(format!("malformed: {}", e.0));
        }
        match arm(&c.data) {
            Ok(()) => RecheckOutcome::Agrees,
            Err(m) => RecheckOutcome::Disagrees(m),
        }
    }
}
