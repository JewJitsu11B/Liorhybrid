import Mathlib

/-!
# Proposition 3.3: symmetries of the trilemma cube

Vertices of the cube are `v : Fin 3 → Bool` (`true` = satisfied).  The hyperoctahedral group
`B₃ = (ℤ/2)³ ⋊ S₃` is represented by pairs `(f, π)`; it acts by
`(f, π) · v = v ∘ π⁻¹ + f (mod 2)`, i.e. `i ↦ v (π⁻¹ i) xor f i`.
`N v` is the deficit number (number of unsatisfied coordinates), the rows `ρᵢ` are the
vectors with exactly one `0`, and `top = (1,1,1)`.
-/

namespace Symmetry

abbrev V := Fin 3 → Bool
abbrev B3 := (Fin 3 → Bool) × Equiv.Perm (Fin 3)

/-- `(f, π) · v = v ∘ π⁻¹ + f`. -/
def act (g : B3) (v : V) : V := fun i => xor (v (g.2.symm i)) (g.1 i)

/-- deficit number: number of zeros. -/
def N (v : V) : ℕ := (Finset.univ.filter fun i => v i = false).card

def top : V := fun _ => true

/-- the row `ρᵢ`: everything satisfied except coordinate `i`. -/
def row (i : Fin 3) : V := fun j => decide (j ≠ i)

/-- `R = {ρ₁, ρ₂, ρ₃}`. -/
def R : Finset V := Finset.univ.image row

/-- weight `|f|` of the flip part. -/
def wt (f : Fin 3 → Bool) : ℕ := (Finset.univ.filter fun i => f i = true).card

/-- the rows are exactly the vertices with exactly one zero. -/
theorem R_eq : R = Finset.univ.filter (fun v => N v = 1) := by decide

/-- `|B₃| = 48`, and the action is faithful (so these are 48 distinct maps of the cube). -/
theorem card_B3 : Fintype.card B3 = 48 := by decide
set_option maxRecDepth 100000 in
theorem act_faithful : ∀ g h : B3, (∀ v, act g v = act h v) → g = h := by decide

/-- setwise stabiliser of a subset `A` of the cube. -/
def StabSet (A : Finset V) (g : B3) : Prop := A.image (act g) = A
instance (A : Finset V) (g : B3) : Decidable (StabSet A g) := by unfold StabSet; infer_instance

/-- invariance of `N`. -/
def StabN (g : B3) : Prop := ∀ v, N (act g v) = N v
instance (g : B3) : Decidable (StabN g) := by unfold StabN; infer_instance

/-- `{N ≥ 1}`. -/
def NGE1 : Finset V := Finset.univ.filter fun v => 1 ≤ N v

/-- **Prop 3.3 (first part).** Within `B₃`, `Stab(R) = Stab(N) = Stab({N ≥ 1}) = {f = 0}`. -/
theorem stab_R_iff : ∀ g : B3, StabSet R g ↔ g.1 = 0 := by decide
theorem stab_N_iff : ∀ g : B3, StabN g ↔ g.1 = 0 := by decide
theorem stab_NGE1_iff : ∀ g : B3, StabSet NGE1 g ↔ g.1 = 0 := by decide

/-- The common stabiliser `{f = 0}` is a copy of `S₃`: it has 6 elements and the action of
`(0, π)` is the pure coordinate permutation `v ↦ v ∘ π⁻¹`. -/
theorem card_f_zero : (Finset.univ.filter fun g : B3 => g.1 = 0).card = 6 := by decide
theorem act_f_zero (π : Equiv.Perm (Fin 3)) (v : V) : act (0, π) v = v ∘ π.symm := by
  funext i; simp only [act, Function.comp_apply]; cases v (π.symm i) <;> rfl

/-- **Prop 3.3 (second part).** Exactly 18 elements of `B₃` map some row to `(1,1,1)`. -/
theorem card_resolvers :
    (Finset.univ.filter fun g : B3 => ∃ ρ ∈ R, act g ρ = top).card = 18 := by decide

/-- ... and each of them has flip part of weight 1. -/
theorem resolver_wt_one : ∀ g : B3, (∃ ρ ∈ R, act g ρ = top) → wt g.1 = 1 := by decide

/-! ## Stabiliser of `R` in the full symmetric group of the 8 vertices -/

/-- For a permutation preserving a predicate, it is `subtypeCongr` of its two restrictions. -/
lemma mem_range_subtypeCongrHom_iff {α : Type*} (p : α → Prop) [DecidablePred p]
    (σ : Equiv.Perm α) :
    σ ∈ (Equiv.Perm.subtypeCongrHom p).range ↔ ∀ x, p (σ x) ↔ p x := by
  constructor
  · rintro ⟨⟨a, b⟩, rfl⟩ x
    by_cases hx : p x
    · simp only [Equiv.Perm.subtypeCongrHom_apply]
      rw [Equiv.Perm.subtypeCongr.left_apply _ _ hx]
      simp [hx, (a ⟨x, hx⟩).2]
    · simp only [Equiv.Perm.subtypeCongrHom_apply]
      rw [Equiv.Perm.subtypeCongr.right_apply _ _ hx]
      simp [hx, (b ⟨x, hx⟩).2]
  · intro h
    refine ⟨⟨σ.subtypePerm (fun x => h x), σ.subtypePerm (fun x => not_congr (h x))⟩, ?_⟩
    ext x
    by_cases hx : p x
    · simp only [Equiv.Perm.subtypeCongrHom_apply]
      rw [Equiv.Perm.subtypeCongr.left_apply _ _ hx]; rfl
    · simp only [Equiv.Perm.subtypeCongrHom_apply]
      rw [Equiv.Perm.subtypeCongr.right_apply _ _ hx]; rfl

/-- setwise stabiliser of `R` inside `Equiv.Perm V`, as a finset. -/
def stabRPerm : Finset (Equiv.Perm V) := Finset.univ.filter fun σ => R.image σ = R

lemma image_eq_iff (σ : Equiv.Perm V) : R.image σ = R ↔ ∀ x, σ x ∈ R ↔ x ∈ R := by
  constructor
  · intro h x
    constructor
    · intro hx
      have : σ x ∈ R.image σ := by rw [h]; exact hx
      obtain ⟨y, hy, hxy⟩ := Finset.mem_image.1 this
      rwa [← σ.injective hxy]
    · intro hx; rw [← h]; exact Finset.mem_image_of_mem σ hx
  · intro h
    apply Finset.eq_of_subset_of_card_le
    · intro y hy
      obtain ⟨x, hx, rfl⟩ := Finset.mem_image.1 hy
      exact (h x).2 hx
    · rw [Finset.card_image_of_injective _ σ.injective]

/-- **Prop 3.3 (third part).** In the full symmetric group of the 8 vertices,
`Stab(R)` has order `3! · 5! = 720`. -/
theorem card_stabRPerm : stabRPerm.card = 720 := by
  have hset : stabRPerm = Finset.univ.filter (· ∈ (Equiv.Perm.subtypeCongrHom (· ∈ R)).range) := by
    ext σ
    simp only [stabRPerm, Finset.mem_filter, Finset.mem_univ, true_and]
    rw [image_eq_iff, mem_range_subtypeCongrHom_iff]
  rw [hset, ← Fintype.card_subtype]
  have h3 : Fintype.card {v : V // v ∈ R} = 3 := by decide
  have h5 : Fintype.card {v : V // ¬ v ∈ R} = 5 := by decide
  rw [Equiv.Perm.subtypeCongrHom.card_range, Fintype.card_prod, Fintype.card_perm, Fintype.card_perm, h3, h5]
  decide

end Symmetry

#print axioms Symmetry.R_eq
#print axioms Symmetry.card_B3
#print axioms Symmetry.act_faithful
#print axioms Symmetry.stab_R_iff
#print axioms Symmetry.stab_N_iff
#print axioms Symmetry.stab_NGE1_iff
#print axioms Symmetry.card_f_zero
#print axioms Symmetry.act_f_zero
#print axioms Symmetry.card_resolvers
#print axioms Symmetry.resolver_wt_one
#print axioms Symmetry.card_stabRPerm
