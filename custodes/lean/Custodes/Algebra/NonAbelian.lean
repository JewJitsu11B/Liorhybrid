import Mathlib.Tactic.Group
import Mathlib.Data.Fintype.Basic

/-! # Nonabelian gluing: Čech `H¹` with coefficients in a group, certified

For a nonabelian group `G` the gluing data of a principal `G`-bundle on a cover is a family
`g i j ∈ G` on the overlaps (transition functions), and two families describe the same bundle when
they differ by a gauge change `h i ∈ G` on the open sets: `g' i j = h i * g i j * (h j)⁻¹`.
`H¹(cover; G)` is the set of classes. It is a pointed set, not a group and not a vector space:
there is no rank and no dimension count, so the certificates of `Gluing.lean` do not apply.

What survives is holonomy. Along an edge path from `a` to `b` the product of transition functions
becomes `h a * hol * (h b)⁻¹` (`hol_gauge`); around a closed loop it is gauge invariant up to
conjugacy. This gives three certificates, each a finite check:
* `cohom_of_check`: an explicit gauge change `h` shows two cochains equivalent (or one trivial);
* `not_trivial_of_hol`: a closed loop with holonomy `≠ 1` shows a cochain is not trivial;
* `not_cohom_of_check`: a list of loops at one base point whose holonomies no *single* `c ∈ G`
  conjugates all at once shows two cochains inequivalent (decided by `c` ranging over a finite `G`).

The last one is the genuinely nonabelian point: conjugacy classes of the holonomies loop by loop
(Wilson loops, traces) can all agree while the bundles differ, because the conjugations must be
simultaneous. Everything here holds for any 1-cochain; the examples also certify the cocycle
(flatness) condition on triangles, so they are honest flat bundles. -/

namespace Custodes.NonAbelian

/-- A nerve up to dimension 2: oriented edges `(i, j)` and triangles `(i, j, k)` whose edges are
`(i, j), (j, k), (i, k)`, on vertices `Fin n`. -/
structure Nerve (n : ℕ) where
  edges : List (Fin n × Fin n)
  tris : List (Fin n × Fin n × Fin n)

variable {G : Type*} [Group G] {n : ℕ}

/-- Every triangle's three edges are edges. -/
def Nerve.WellFormed (N : Nerve n) : Prop :=
  ∀ t ∈ N.tris, (t.1, t.2.1) ∈ N.edges ∧ (t.2.1, t.2.2) ∈ N.edges ∧ (t.1, t.2.2) ∈ N.edges

/-- The cocycle (flatness) condition on every triangle. -/
def IsCocycle (N : Nerve n) (g : Fin n → Fin n → G) : Prop :=
  ∀ t ∈ N.tris, g t.1 t.2.1 * g t.2.1 t.2.2 = g t.1 t.2.2

/-- Gauge equivalence on the edges of `N`. -/
def Cohom (N : Nerve n) (g g' : Fin n → Fin n → G) : Prop :=
  ∃ h : Fin n → G, ∀ e ∈ N.edges, g' e.1 e.2 = h e.1 * g e.1 e.2 * (h e.2)⁻¹

/-- Trivial class: gauge equivalent to the constant cochain `1` (a global section exists). -/
def IsTrivial (N : Nerve n) (g : Fin n → Fin n → G) : Prop := Cohom N (fun _ _ => 1) g

/-! ## Holonomy along edge paths

A path from `a` is a list of steps `(b, f)`: go to `b` along the edge `(a, b)` if `f`, against the
edge `(b, a)` otherwise. -/

def step (g : Fin n → Fin n → G) (a b : Fin n) : Bool → G
  | true => g a b
  | false => (g b a)⁻¹

def hol (g : Fin n → Fin n → G) : Fin n → List (Fin n × Bool) → G
  | _, [] => 1
  | a, (b, f) :: p => step g a b f * hol g b p

def endpt : Fin n → List (Fin n × Bool) → Fin n
  | a, [] => a
  | _, (b, _) :: p => endpt b p

/-- Every step of the path uses an edge of `N`. -/
def onEdges (N : Nerve n) : Fin n → List (Fin n × Bool) → Bool
  | _, [] => true
  | a, (b, f) :: p =>
      (if f then decide ((a, b) ∈ N.edges) else decide ((b, a) ∈ N.edges)) && onEdges N b p

/-- **Gauge covariance of holonomy.** Under `g' = h g h⁻¹` on the edges, the holonomy along a path
from `a` to `b` changes to `h a * hol * (h b)⁻¹`. -/
theorem hol_gauge {N : Nerve n} {g g' : Fin n → Fin n → G} {h : Fin n → G}
    (hh : ∀ e ∈ N.edges, g' e.1 e.2 = h e.1 * g e.1 e.2 * (h e.2)⁻¹) :
    ∀ (a : Fin n) (p : List (Fin n × Bool)), onEdges N a p = true →
      hol g' a p = h a * hol g a p * (h (endpt a p))⁻¹
  | a, [], _ => by simp [hol, endpt]
  | a, (b, f) :: p, hp => by
    simp only [onEdges, Bool.and_eq_true] at hp
    have ih := hol_gauge hh b p hp.2
    simp only [hol, endpt, ih]
    cases f with
    | true =>
      have he := hh (a, b) (by simpa using hp.1)
      simp only [step, he]; group
    | false =>
      have he := hh (b, a) (by simpa using hp.1)
      simp only [step, he]; group

theorem hol_one : ∀ (a : Fin n) (p : List (Fin n × Bool)), hol (fun _ _ => (1 : G)) a p = 1
  | _, [] => rfl
  | _, (b, f) :: p => by cases f <;> simp [hol, step, hol_one b p]

/-! ## Certificates -/

/-- Check of an explicit gauge change. -/
def checkCohom [DecidableEq G] (N : Nerve n) (g g' : Fin n → Fin n → G) (h : Fin n → G) : Bool :=
  decide (∀ e ∈ N.edges, g' e.1 e.2 = h e.1 * g e.1 e.2 * (h e.2)⁻¹)

theorem cohom_of_check [DecidableEq G] {N : Nerve n} {g g' : Fin n → Fin n → G} {h : Fin n → G}
    (c : checkCohom N g g' h = true) : Cohom N g g' :=
  ⟨h, of_decide_eq_true c⟩

/-- **Obstruction.** A closed loop with nontrivial holonomy: no global gauge trivializes `g`. -/
theorem not_trivial_of_hol {N : Nerve n} {g : Fin n → Fin n → G} {a : Fin n}
    {p : List (Fin n × Bool)} (hp : onEdges N a p = true) (hc : endpt a p = a)
    (hne : hol g a p ≠ 1) : ¬ IsTrivial N g := by
  rintro ⟨h, hh⟩
  have := hol_gauge (g := fun _ _ => (1 : G)) (g' := g) hh a p hp
  rw [hol_one, hc] at this
  exact hne (by simpa using this)

/-- Check of an inequivalence certificate: loops at `a`, closed and on the edges of `N`, whose
holonomies under `g` and `g'` no single `c ∈ G` conjugates simultaneously. -/
def checkNotCohom [Fintype G] [DecidableEq G] (N : Nerve n) (g g' : Fin n → Fin n → G) (a : Fin n)
    (ps : List (List (Fin n × Bool))) : Bool :=
  ps.all (fun p => onEdges N a p && decide (endpt a p = a)) &&
    decide (∀ c : G, ∃ p ∈ ps, c * hol g a p * c⁻¹ ≠ hol g' a p)

/-- **Inequivalence.** If no single conjugation matches the holonomies of the loops, `g` and `g'`
are not gauge equivalent. -/
theorem not_cohom_of_check [Fintype G] [DecidableEq G] {N : Nerve n} {g g' : Fin n → Fin n → G}
    {a : Fin n} {ps : List (List (Fin n × Bool))} (c : checkNotCohom N g g' a ps = true) :
    ¬ Cohom N g g' := by
  rintro ⟨h, hh⟩
  simp only [checkNotCohom, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at c
  obtain ⟨p, hp, hne⟩ := c.2 (h a)
  obtain ⟨hon, hend⟩ := c.1 p hp
  have := hol_gauge hh a p hon
  rw [hend] at this
  exact hne this.symm

/-- Decidable checks of the cocycle condition and of well-formedness. -/
def checkCocycle [DecidableEq G] (N : Nerve n) (g : Fin n → Fin n → G) : Bool :=
  decide (∀ t ∈ N.tris, g t.1 t.2.1 * g t.2.1 t.2.2 = g t.1 t.2.2)

theorem cocycle_of_check [DecidableEq G] {N : Nerve n} {g : Fin n → Fin n → G}
    (c : checkCocycle N g = true) : IsCocycle N g := by
  unfold IsCocycle; exact of_decide_eq_true c

def checkWF (N : Nerve n) : Bool :=
  decide (∀ t ∈ N.tris, (t.1, t.2.1) ∈ N.edges ∧ (t.2.1, t.2.2) ∈ N.edges ∧ (t.1, t.2.2) ∈ N.edges)

theorem wf_of_check {N : Nerve n} (c : checkWF N = true) : N.WellFormed := by
  unfold Nerve.WellFormed; exact of_decide_eq_true c

end Custodes.NonAbelian
