//! Nerves, cochains, the cocycle condition and holonomy, as in `Custodes.NonAbelian`.
use crate::group::Group;
use std::collections::{HashMap, HashSet};

/// A 2-dimensional nerve on vertices `0..n` (Lean: `Nerve n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nerve {
    pub n: usize,
    pub edges: Vec<(usize, usize)>,
    pub tris: Vec<(usize, usize, usize)>,
}

impl Nerve {
    /// V − E + F.
    pub fn euler(&self) -> i64 {
        self.n as i64 - self.edges.len() as i64 + self.tris.len() as i64
    }
    /// Every triangle's three edges are edges (Lean: the nerve's well-formedness).
    pub fn closed(&self) -> bool {
        let e: HashSet<_> = self.edges.iter().copied().collect();
        self.tris.iter().all(|&(a, b, c)| e.contains(&(a, b)) && e.contains(&(b, c)) && e.contains(&(a, c)))
    }
    /// Every step of the path from `start` uses an edge (Lean: `onEdges`).
    pub fn on_edges(&self, start: usize, path: &[Step]) -> bool {
        let e: HashSet<_> = self.edges.iter().copied().collect();
        let mut a = start;
        for &(b, fwd) in path {
            if !e.contains(&if fwd { (a, b) } else { (b, a) }) {
                return false;
            }
            a = b;
        }
        true
    }
}

/// A path step `(b, forward)`: from the current vertex `a` to `b`, along edge (a,b) if forward,
/// else against edge (b,a).
pub type Step = (usize, bool);

/// A 1-cochain `g : (a, b) ↦ G`; pairs not in the table take the value `one` (Lean: `getD 1`).
#[derive(Clone, Debug)]
pub struct Cochain<G> {
    pub one: G,
    pub table: HashMap<(usize, usize), G>,
}

impl<G: Group> Cochain<G> {
    pub fn get(&self, a: usize, b: usize) -> &G {
        self.table.get(&(a, b)).unwrap_or(&self.one)
    }
    /// Triangles where `g(a,b)·g(b,c) ≠ g(a,c)` (Lean: `IsCocycle` holds iff this is empty).
    pub fn cocycle_failures(&self, nerve: &Nerve) -> Vec<(usize, usize, usize)> {
        nerve
            .tris
            .iter()
            .copied()
            .filter(|&(a, b, c)| self.get(a, b).mul(self.get(b, c)) != *self.get(a, c))
            .collect()
    }
    /// Holonomy from `start` along `path` (Lean: `hol`): the ordered product of the steps,
    /// `g(a,b)` forward and `g(b,a)⁻¹` backward.
    pub fn hol(&self, start: usize, path: &[Step]) -> G {
        let mut h = self.one.clone();
        let mut a = start;
        for &(b, fwd) in path {
            let s = if fwd { self.get(a, b).clone() } else { self.get(b, a).inv() };
            h = h.mul(&s);
            a = b;
        }
        h
    }
}
