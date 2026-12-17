import Mathlib.Analysis.Convex.SimplicialComplex.Basic
import Mathlib.Analysis.Convex.Contractible
import Mathlib.Analysis.Convex.Combination
-- Challenge definitions from Custodes.Topology.OpenStar (bootstrapped from the library by tools/challenge_bootstrap.py;
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt).
section

/-!
# Open-star covers of simplicial complexes are good

For a geometric simplicial complex `K` in a real vector space (Mathlib's
`Geometry.SimplicialComplex`), the *open star* of a face `σ` is the union of the relative interiors
of the faces that contain `σ`. This file proves the two facts that make the open-star cover of `K`
a *good* cover whose nerve is `K` itself:

* `openStar_contractible`: the open star of a face is contractible (it is star-convex about the
  barycentre of the face);
* `mem_iInter_openStar_iff` and `nerve_openStar_iff`: a point lies in the open star of every vertex
  of `σ` iff it lies in the open star of `σ`; so the open stars of the vertices of `σ` meet iff `σ`
  is a face.

Together: every nonempty finite intersection of vertex open stars is the open star of a face, hence
contractible. This is the hypothesis of Leray's theorem for the open-star cover; Leray's theorem
itself is not formalised here.
-/

namespace Custodes.OpenStar

open Finset Geometry

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The relative interior of the simplex spanned by `τ`: the points `∑ w v • v` with every weight
`w v > 0` for `v ∈ τ` and `∑ w v = 1`. -/
def relint (τ : Finset E) : Set E :=
  {x | ∃ w : E → ℝ, (∀ v ∈ τ, 0 < w v) ∧ ∑ v ∈ τ, w v = 1 ∧ ∑ v ∈ τ, w v • v = x}

/-- The open star of `σ` in `K`: the union of the relative interiors of the faces containing `σ`. -/
def openStar (K : SimplicialComplex ℝ E) (σ : Finset E) : Set E :=
  ⋃ τ ∈ K.faces, ⋃ (_ : σ ⊆ τ), relint τ

/-- The barycentre of `σ`. -/
noncomputable def bary (σ : Finset E) : E := ∑ v ∈ σ, ((σ.card : ℝ)⁻¹) • v

lemma mem_openStar {K : SimplicialComplex ℝ E} {σ : Finset E} {x : E} :
    x ∈ openStar K σ ↔ ∃ τ ∈ K.faces, σ ⊆ τ ∧ x ∈ relint τ := sorry
lemma relint_subset_convexHull (τ : Finset E) : relint τ ⊆ convexHull ℝ (τ : Set E) := sorry
lemma bary_mem_relint {σ : Finset E} (hσ : σ.Nonempty) : bary σ ∈ relint σ := sorry
lemma bary_mem_openStar {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ ∈ K.faces) :
    bary σ ∈ openStar K σ := sorry
/-- The open star of a face is star-convex about the face's barycentre. -/
lemma openStar_starConvex {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ ∈ K.faces) :
    StarConvex ℝ (bary σ) (openStar K σ) := sorry
/-- **The open star of a face is contractible.** -/
lemma openStar_contractible [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E]
    {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ ∈ K.faces) :
    ContractibleSpace (openStar K σ) := sorry
/-- Relative interiors of distinct faces are disjoint: a point determines the face whose relative
interior contains it. -/
lemma eq_of_mem_relint {K : SimplicialComplex ℝ E} {τ₁ τ₂ : Finset E} (h₁ : τ₁ ∈ K.faces)
    (h₂ : τ₂ ∈ K.faces) {x : E} (hx₁ : x ∈ relint τ₁) (hx₂ : x ∈ relint τ₂) : τ₁ = τ₂ := sorry
/-- A point is in the open star of every vertex of `σ` iff it is in the open star of `σ`. -/
lemma mem_iInter_openStar_iff {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ.Nonempty)
    {x : E} : (∀ v ∈ σ, x ∈ openStar K {v}) ↔ x ∈ openStar K σ := sorry
/-- **The nerve of the open-star cover is `K`.** The open stars of the vertices of a nonempty
`σ` have a common point iff `σ` is a face. -/
lemma nerve_openStar_iff_challenge_stmt {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ.Nonempty) :
    (∃ x, ∀ v ∈ σ, x ∈ openStar K {v}) ↔ σ ∈ K.faces := sorry
/-- **Open-star covers are good.** Every nonempty intersection of the open stars of the vertices of
a nonempty `σ` is the open star of the face `σ`, and is contractible. -/
lemma openStar_cover_good_challenge_stmt [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E]
    {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ.Nonempty)
    (hne : ∃ x, ∀ v ∈ σ, x ∈ openStar K {v}) :
    σ ∈ K.faces ∧ {x | ∀ v ∈ σ, x ∈ openStar K {v}} = openStar K σ ∧
      ContractibleSpace (openStar K σ) := sorry
end Custodes.OpenStar
end
