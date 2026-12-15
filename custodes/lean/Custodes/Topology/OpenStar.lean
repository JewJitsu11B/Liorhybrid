import Mathlib.Analysis.Convex.SimplicialComplex.Basic
import Mathlib.Analysis.Convex.Contractible
import Mathlib.Analysis.Convex.Combination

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

theorem mem_openStar {K : SimplicialComplex ℝ E} {σ : Finset E} {x : E} :
    x ∈ openStar K σ ↔ ∃ τ ∈ K.faces, σ ⊆ τ ∧ x ∈ relint τ := by
  simp only [openStar, Set.mem_iUnion, exists_prop]

theorem relint_subset_convexHull (τ : Finset E) : relint τ ⊆ convexHull ℝ (τ : Set E) := by
  rintro x ⟨w, hw0, hw1, rfl⟩
  exact Finset.mem_convexHull'.2 ⟨w, fun v hv => (hw0 v hv).le, hw1, rfl⟩

theorem bary_mem_relint {σ : Finset E} (hσ : σ.Nonempty) : bary σ ∈ relint σ := by
  have hc : (0 : ℝ) < σ.card := by exact_mod_cast hσ.card_pos
  refine ⟨fun _ => ((σ.card : ℝ)⁻¹), fun _ _ => inv_pos.2 hc, ?_, rfl⟩
  rw [sum_const, nsmul_eq_mul]
  exact mul_inv_cancel₀ (by exact_mod_cast hσ.card_pos.ne')

theorem bary_mem_openStar {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ ∈ K.faces) :
    bary σ ∈ openStar K σ :=
  mem_openStar.2 ⟨σ, hσ, subset_rfl, bary_mem_relint (K.nonempty_of_mem_faces hσ)⟩

/-- The open star of a face is star-convex about the face's barycentre. -/
theorem openStar_starConvex {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ ∈ K.faces) :
    StarConvex ℝ (bary σ) (openStar K σ) := by
  classical
  intro y hy a b ha hb hab
  obtain ⟨τ, hτ, hστ, w, hw0, hw1, rfl⟩ := mem_openStar.1 hy
  rcases hb.eq_or_lt with rfl | hb'
  · rw [add_zero] at hab
    rw [hab, one_smul, zero_smul, add_zero]
    exact bary_mem_openStar hσ
  refine mem_openStar.2 ⟨τ, hτ, hστ, ?_⟩
  set c : ℝ := (σ.card : ℝ)⁻¹
  refine ⟨fun v => a * (if v ∈ σ then c else 0) + b * w v, fun v hv => ?_, ?_, ?_⟩
  · have : 0 ≤ a * (if v ∈ σ then c else 0) := mul_nonneg ha (by split_ifs <;> positivity)
    have := mul_pos hb' (hw0 v hv)
    linarith
  · have hne : σ.Nonempty := K.nonempty_of_mem_faces hσ
    have hint : τ ∩ σ = σ := inter_eq_right.2 hστ
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, sum_ite_mem, hint, hw1, sum_const, nsmul_eq_mul,
      mul_inv_cancel₀ (by exact_mod_cast hne.card_pos.ne'), mul_one, mul_one, hab]
  · have hint : τ ∩ σ = σ := inter_eq_right.2 hστ
    simp only [add_smul, sum_add_distrib, mul_smul, ← smul_sum]
    congr 1
    rw [bary, ← sum_filter_add_sum_filter_not τ (· ∈ σ)]
    have h1 : τ.filter (· ∈ σ) = σ := by rw [filter_mem_eq_inter, hint]
    rw [h1, smul_add]
    have h2 : ∑ x ∈ τ.filter (fun x => x ∉ σ), (if x ∈ σ then c else 0) • x = 0 :=
      sum_eq_zero fun x hx => by simp [(mem_filter.1 hx).2]
    rw [h2, smul_zero, add_zero]
    exact congrArg _ (sum_congr rfl fun x hx => by simp [hx, c])

/-- **The open star of a face is contractible.** -/
theorem openStar_contractible [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E]
    {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ ∈ K.faces) :
    ContractibleSpace (openStar K σ) :=
  (openStar_starConvex hσ).contractibleSpace ⟨_, bary_mem_openStar hσ⟩

/-- Relative interiors of distinct faces are disjoint: a point determines the face whose relative
interior contains it. -/
theorem eq_of_mem_relint {K : SimplicialComplex ℝ E} {τ₁ τ₂ : Finset E} (h₁ : τ₁ ∈ K.faces)
    (h₂ : τ₂ ∈ K.faces) {x : E} (hx₁ : x ∈ relint τ₁) (hx₂ : x ∈ relint τ₂) : τ₁ = τ₂ := by
  classical
  -- one inclusion, then symmetry
  suffices key : ∀ {s t : Finset E}, s ∈ K.faces → t ∈ K.faces → x ∈ relint s → x ∈ relint t →
      s ⊆ t from (key h₁ h₂ hx₁ hx₂).antisymm (key h₂ h₁ hx₂ hx₁)
  intro s t hs ht hxs hxt
  have hc : x ∈ convexHull ℝ ((s ∩ t : Finset E) : Set E) := by
    rw [coe_inter]
    exact K.inter_subset_convexHull hs ht
      ⟨relint_subset_convexHull s hxs, relint_subset_convexHull t hxt⟩
  obtain ⟨u, -, hu1, hux⟩ := Finset.mem_convexHull'.1 hc
  obtain ⟨w, hw0, hw1, hwx⟩ := hxs
  -- the weights `w` on `s` and `u` (extended by zero) both represent `x`
  set d : E → ℝ := fun v => w v - if v ∈ t then u v else 0
  have hd0 : ∑ v ∈ s, d v = 0 := by
    simp only [d, sum_sub_distrib, sum_ite_mem, hw1]
    rw [hu1, sub_self]
  have hd1 : ∑ v ∈ s, d v • v = 0 := by
    simp only [d, sub_smul, sum_sub_distrib, ite_smul, zero_smul, sum_ite_mem, hwx]
    rw [hux, sub_self]
  have hz := (K.indep hs).eq_zero_of_sum_eq_zero_subtype hd0 hd1
  intro v hv
  have := hz v hv
  by_contra hvt
  simp only [d, hvt, ↓reduceIte, sub_zero] at this
  exact (hw0 v hv).ne' this

/-- A point is in the open star of every vertex of `σ` iff it is in the open star of `σ`. -/
theorem mem_iInter_openStar_iff {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ.Nonempty)
    {x : E} : (∀ v ∈ σ, x ∈ openStar K {v}) ↔ x ∈ openStar K σ := by
  constructor
  · intro h
    obtain ⟨v₀, hv₀⟩ := hσ
    obtain ⟨τ, hτ, -, hxτ⟩ := mem_openStar.1 (h v₀ hv₀)
    refine mem_openStar.2 ⟨τ, hτ, fun v hv => ?_, hxτ⟩
    obtain ⟨τ', hτ', hvτ', hxτ'⟩ := mem_openStar.1 (h v hv)
    rw [eq_of_mem_relint hτ hτ' hxτ hxτ']
    exact singleton_subset_iff.1 hvτ'
  · rintro hx v hv
    obtain ⟨τ, hτ, hστ, hxτ⟩ := mem_openStar.1 hx
    exact mem_openStar.2 ⟨τ, hτ, singleton_subset_iff.2 (hστ hv), hxτ⟩

/-- **The nerve of the open-star cover is `K`.** The open stars of the vertices of a nonempty
`σ` have a common point iff `σ` is a face. -/
theorem nerve_openStar_iff {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ.Nonempty) :
    (∃ x, ∀ v ∈ σ, x ∈ openStar K {v}) ↔ σ ∈ K.faces := by
  constructor
  · rintro ⟨x, hx⟩
    obtain ⟨τ, hτ, hστ, -⟩ := mem_openStar.1 ((mem_iInter_openStar_iff hσ).1 hx)
    exact K.down_closed hτ hστ hσ
  · intro h
    exact ⟨bary σ, (mem_iInter_openStar_iff hσ).2 (bary_mem_openStar h)⟩

/-- **Open-star covers are good.** Every nonempty intersection of the open stars of the vertices of
a nonempty `σ` is the open star of the face `σ`, and is contractible. -/
theorem openStar_cover_good [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E]
    {K : SimplicialComplex ℝ E} {σ : Finset E} (hσ : σ.Nonempty)
    (hne : ∃ x, ∀ v ∈ σ, x ∈ openStar K {v}) :
    σ ∈ K.faces ∧ {x | ∀ v ∈ σ, x ∈ openStar K {v}} = openStar K σ ∧
      ContractibleSpace (openStar K σ) := by
  have hf := (nerve_openStar_iff hσ).1 hne
  exact ⟨hf, Set.ext fun x => mem_iInter_openStar_iff hσ, openStar_contractible hf⟩

end Custodes.OpenStar
