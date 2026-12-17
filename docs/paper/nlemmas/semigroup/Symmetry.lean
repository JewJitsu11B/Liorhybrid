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


/-! ## The group `B₃ = (ℤ/2)³ ⋊ S₃`, its faithful action, and the isometries of the cube -/

/-- `B₃` with its semidirect-product law `(f,π)(f',π') = (f + f'∘π⁻¹, ππ')`. -/
@[ext] structure G3 where
  f : Fin 3 → Bool
  π : Equiv.Perm (Fin 3)
  deriving DecidableEq

def G3.equivB3 : G3 ≃ B3 where
  toFun g := (g.f, g.π)
  invFun p := ⟨p.1, p.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance : Fintype G3 := Fintype.ofEquiv B3 G3.equivB3.symm

theorem card_G3 : Fintype.card G3 = 48 := by
  rw [Fintype.card_congr G3.equivB3, card_B3]

instance : Group G3 where
  mul a b := ⟨fun i => xor (a.f i) (b.f (a.π.symm i)), a.π * b.π⟩
  one := ⟨fun _ => false, 1⟩
  inv a := ⟨fun i => a.f (a.π i), a.π⁻¹⟩
  mul_assoc a b c := G3.ext (funext fun i => by
      show xor (xor (a.f i) (b.f (a.π.symm i))) (c.f ((a.π * b.π).symm i)) =
        xor (a.f i) (xor (b.f (a.π.symm i)) (c.f (b.π.symm (a.π.symm i))))
      rw [Equiv.Perm.mul_def, Equiv.symm_trans_apply, Bool.xor_assoc]) (mul_assoc a.π b.π c.π)
  one_mul a := G3.ext (funext fun i => by
      show xor false (a.f ((1 : Equiv.Perm (Fin 3)).symm i)) = a.f i
      rw [Bool.false_xor]; rfl) (one_mul a.π)
  mul_one a := G3.ext (funext fun i => by
      show xor (a.f i) false = a.f i
      rw [Bool.xor_false]) (mul_one a.π)
  inv_mul_cancel a := G3.ext (funext fun i => by
      show xor (a.f (a.π i)) (a.f ((a.π⁻¹).symm i)) = false
      simp [Equiv.Perm.inv_def]) (inv_mul_cancel a.π)

lemma G3.mul_f (a b : G3) (i : Fin 3) : (a * b).f i = xor (a.f i) (b.f (a.π.symm i)) := rfl
lemma G3.mul_π (a b : G3) : (a * b).π = a.π * b.π := rfl

/-- the action `(f,π)·v = v∘π⁻¹ + f` (same formula as `act`). -/
instance : MulAction G3 V where
  smul g v := act (g.f, g.π) v
  one_smul v := by
    funext i; show xor (v ((1 : Equiv.Perm (Fin 3)).symm i)) false = v i
    rw [Bool.xor_false]; rfl
  mul_smul a b v := by
    funext i
    show xor (v ((a.π * b.π).symm i)) (xor (a.f i) (b.f (a.π.symm i))) =
      xor (xor (v (b.π.symm (a.π.symm i))) (b.f (a.π.symm i))) (a.f i)
    rw [Equiv.Perm.mul_def, Equiv.symm_trans_apply]
    cases v (b.π.symm (a.π.symm i)) <;> cases a.f i <;> cases b.f (a.π.symm i) <;> rfl

lemma G3.smul_def (g : G3) (v : V) : g • v = act (g.f, g.π) v := rfl

/-- **The action is faithful.** -/
instance : FaithfulSMul G3 V where
  eq_of_smul_eq_smul {g h} hgh := by
    have := act_faithful (g.f, g.π) (h.f, h.π) hgh
    simp only [Prod.mk.injEq] at this
    exact G3.ext this.1 this.2

/-- `B₃ ↪ Sym(cube)` as an injective group homomorphism. -/
def toSym : G3 →* Equiv.Perm V := MulAction.toPermHom G3 V

theorem toSym_injective : Function.Injective toSym := MulAction.toPerm_injective

/-- `S₃ → B₃`, `π ↦ (0, π)`. -/
def S3emb : Equiv.Perm (Fin 3) →* G3 where
  toFun π := ⟨fun _ => false, π⟩
  map_one' := rfl
  map_mul' _ _ := by ext i <;> rfl

theorem S3emb_injective : Function.Injective S3emb := fun _ _ h => congrArg G3.π h

/-- the stabiliser subgroup `{f = 0}`. -/
def stabSub : Subgroup G3 := S3emb.range

theorem mem_stabSub_iff (g : G3) : g ∈ stabSub ↔ g.f = fun _ => false := by
  constructor
  · rintro ⟨π, rfl⟩; rfl
  · intro h; exact ⟨g.π, G3.ext h.symm rfl⟩

/-- `{f = 0}` is the common stabiliser of `R`, `N` and `{N ≥ 1}` (Prop 3.3, group form). -/
theorem mem_stabSub_iff_stab (g : G3) :
    (g ∈ stabSub ↔ StabSet R (g.f, g.π)) ∧ (g ∈ stabSub ↔ StabN (g.f, g.π)) ∧
      (g ∈ stabSub ↔ StabSet NGE1 (g.f, g.π)) := by
  have h0 : (0 : Fin 3 → Bool) = fun _ => false := rfl
  rw [mem_stabSub_iff, stab_R_iff, stab_N_iff, stab_NGE1_iff, h0]
  exact ⟨Iff.rfl, Iff.rfl, Iff.rfl⟩

/-- **The stabiliser is `S₃`.** -/
noncomputable def stabSub_equiv_S3 : Equiv.Perm (Fin 3) ≃* stabSub :=
  MonoidHom.ofInjective S3emb_injective

/-! ### Def 3.2: the 48 elements are exactly the isometries of the Hamming cube -/

/-- Hamming distance. -/
def hd (v w : V) : ℕ := (Finset.univ.filter fun i => v i ≠ w i).card

def IsIso (σ : Equiv.Perm V) : Prop := ∀ v w, hd (σ v) (σ w) = hd v w

def zeroV : V := fun _ => false
def e (i : Fin 3) : V := fun j => decide (j = i)

theorem act_isometry : ∀ g : B3, ∀ v w, hd (act g v) (act g w) = hd v w := by decide

lemma determined : ∀ v w : V, hd v zeroV = hd w zeroV → (∀ i, hd v (e i) = hd w (e i)) → v = w := by
  decide

set_option synthInstance.maxSize 2048 in
set_option synthInstance.maxHeartbeats 400000 in
lemma units_perm : ∀ a b c : V, (hd a zeroV = 1 ∧ hd b zeroV = 1 ∧ hd c zeroV = 1 ∧
    a ≠ b ∧ a ≠ c ∧ b ≠ c) → ∃ π : Equiv.Perm (Fin 3), e (π 0) = a ∧ e (π 1) = b ∧ e (π 2) = c := by
  decide

lemma act_e : ∀ (π : Equiv.Perm (Fin 3)) (j : Fin 3), act (fun _ => false, π) (e j) = e (π j) := by
  decide

lemma act_zero : ∀ π : Equiv.Perm (Fin 3), act (fun _ => false, π) zeroV = zeroV := by decide

lemma act_split : ∀ (f : Fin 3 → Bool) (π : Equiv.Perm (Fin 3)) (v : V),
    act (f, π) v = act (f, 1) (act (fun _ => false, π) v) := by decide

lemma act_trans_invol : ∀ (f : Fin 3 → Bool) (v : V), act (f, 1) (act (f, 1) v) = v := by decide

lemma hd_e_zero : ∀ i, hd (e i) zeroV = 1 := by decide
lemma e_injective : Function.Injective e := by decide

/-- every isometry of the cube is some `act g`. -/
theorem iso_is_act (σ : Equiv.Perm V) (hσ : IsIso σ) : ∃ g : B3, ∀ v, σ v = act g v := by
  set f := σ zeroV
  let τ : V → V := fun v => act (f, 1) (σ v)
  have hτiso : ∀ v w, hd (τ v) (τ w) = hd v w := fun v w => by
    simp only [τ]; rw [act_isometry, hσ]
  have hτ0 : τ zeroV = zeroV := by
    simp only [τ, f]; funext i
    show xor (σ zeroV i) (σ zeroV i) = false
    simp
  have hτinj : Function.Injective τ := by
    intro v w h
    have := congrArg (act (f, 1)) h
    simp only [τ, act_trans_invol] at this
    exact σ.injective this
  have hw : ∀ i, hd (τ (e i)) zeroV = 1 := fun i => by
    rw [← hτ0, hτiso, hd_e_zero]
  have hne : ∀ i j, i ≠ j → τ (e i) ≠ τ (e j) := fun i j hij h => hij (e_injective (hτinj h))
  obtain ⟨π, h0, h1, h2⟩ := units_perm _ _ _ ⟨hw 0, hw 1, hw 2, hne 0 1 (by decide),
    hne 0 2 (by decide), hne 1 2 (by decide)⟩
  have hπ : ∀ j, τ (e j) = e (π j) := by
    intro j; fin_cases j
    · exact h0.symm
    · exact h1.symm
    · exact h2.symm
  have hτact : ∀ v, τ v = act (fun _ => false, π) v := by
    intro v
    apply determined
    · calc hd (τ v) zeroV = hd (τ v) (τ zeroV) := by rw [hτ0]
        _ = hd v zeroV := hτiso _ _
        _ = hd (act (fun _ => false, π) v) (act (fun _ => false, π) zeroV) :=
            (act_isometry _ _ _).symm
        _ = hd (act (fun _ => false, π) v) zeroV := by rw [act_zero]
    · intro i
      calc hd (τ v) (e i) = hd (τ v) (τ (e (π.symm i))) := by rw [hπ, Equiv.apply_symm_apply]
        _ = hd v (e (π.symm i)) := hτiso _ _
        _ = hd (act (fun _ => false, π) v) (act (fun _ => false, π) (e (π.symm i))) :=
            (act_isometry _ _ _).symm
        _ = hd (act (fun _ => false, π) v) (e i) := by rw [act_e, Equiv.apply_symm_apply]
  refine ⟨(f, π), fun v => ?_⟩
  rw [act_split, ← hτact]
  simp only [τ, act_trans_invol]

/-- **Def 3.2.** The distance-preserving permutations of the cube are exactly the image of
`B₃`. -/
theorem isIso_iff_mem_range (σ : Equiv.Perm V) : IsIso σ ↔ σ ∈ toSym.range := by
  constructor
  · intro hσ
    obtain ⟨g, hg⟩ := iso_is_act σ hσ
    exact ⟨⟨g.1, g.2⟩, Equiv.ext fun v => (hg v).symm⟩
  · rintro ⟨g, rfl⟩ v w
    exact act_isometry (g.f, g.π) v w

/-- ... and there are exactly 48 of them. -/
theorem card_isometries : Nat.card {σ : Equiv.Perm V // IsIso σ} = 48 := by
  rw [Nat.card_congr (Equiv.subtypeEquivRight isIso_iff_mem_range)]
  rw [← Nat.card_congr (MonoidHom.ofInjective toSym_injective).toEquiv, Nat.card_eq_fintype_card,
    card_G3]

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
#print axioms Symmetry.card_G3
#print axioms Symmetry.toSym_injective
#print axioms Symmetry.mem_stabSub_iff
#print axioms Symmetry.mem_stabSub_iff_stab
#print axioms Symmetry.stabSub_equiv_S3
#print axioms Symmetry.act_isometry
#print axioms Symmetry.iso_is_act
#print axioms Symmetry.isIso_iff_mem_range
#print axioms Symmetry.card_isometries
