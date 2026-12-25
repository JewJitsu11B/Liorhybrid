//! Exact mathematics for custodes: rationals and Gaussian rationals, square matrices over ℚ(i),
//! groups, simplicial nerves, cocycles and holonomy.
//!
//! Nothing in this crate is trusted. It computes candidates (lifts, obstructions, invariants); a
//! result counts only once a checker backend in `custodes-check` certifies it. Conventions follow
//! the Lean library (`Custodes.NonAbelian`): `IsCocycle`, `hol`, `onEdges`.
//!
//! `decide` and `decide_table` are no mathematics: they hold the runner's step decisions, compared with Lean for every
//! input.

pub mod decide;
pub mod decide_table;
pub mod group;
pub mod mat;
pub mod nerve;
pub mod qi;

pub use group::{Group, SU};
pub use mat::Mat;
pub use nerve::{Cochain, Nerve, Step};
pub use qi::{q, Q, QI};
