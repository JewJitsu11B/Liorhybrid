import Mathlib

/-!
# Units of the monoid of column-stochastic matrices (corollary of Lemma 4.4)

`Stoch n` is the submonoid of `Matrix n n ℝ` of entrywise nonnegative matrices whose columns sum
to `1`. Its units are exactly the permutation matrices `P σ` (`P σ i j = [i = σ j]`), and
`σ ↦ P σ` is a group isomorphism `Equiv.Perm n ≃* (Stoch n)ˣ`; for `n = Fin 3` the unit group
is `S₃`.

`inv_support` and `stochastic_inv_nonneg_perm` are copied verbatim from `su3/LinAlg2.lean`
(files in this directory are compiled standalone, so importing is not possible).
-/

open Matrix

namespace StochUnits

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ## Lemma 4.4 (copied from LinAlg2.lean) -/

lemma inv_support (B C : Matrix n n ℝ) (hB : ∀ i j, 0 ≤ B i j) (hC : ∀ i j, 0 ≤ C i j)
    (hBC : B * C = 1) {i k j : n} (hji : j ≠ i) (hik : 0 < B i k) : C k j = 0 := by
  have h := congrFun (congrFun hBC i) j
  rw [Matrix.mul_apply, one_apply_ne hji.symm] at h
  have := (Finset.sum_eq_zero_iff_of_nonneg (fun l _ => mul_nonneg (hB i l) (hC l j))).mp h k
    (Finset.mem_univ k)
  rcases mul_eq_zero.mp this with h1 | h1
  · exact absurd h1 hik.ne'
  · exact h1

theorem stochastic_inv_nonneg_perm (B : Matrix n n ℝ) (hB : ∀ i j, 0 ≤ B i j)
    (hcol : ∀ j, ∑ i, B i j = 1) (hdet : IsUnit B.det) (hinv : ∀ i j, 0 ≤ B⁻¹ i j) :
    ∃ σ : Equiv.Perm n, ∀ i j, B i j = if i = σ j then 1 else 0 := by
  set C := B⁻¹
  have hBC : B * C = 1 := mul_nonsing_inv B hdet
  have hCB : C * B = 1 := nonsing_inv_mul B hdet
  have hex : ∀ k, ∃ i, 0 < B i k := by
    intro k
    by_contra hcon
    push Not at hcon
    have : ∑ i, B i k ≤ 0 := Finset.sum_nonpos fun i _ => hcon i
    linarith [hcol k]
  choose f hf using hex
  have hrow : ∀ k, ∃ i, C k i ≠ 0 := by
    intro k
    by_contra hcon
    push Not at hcon
    have h := congrFun (congrFun hCB k) k
    rw [Matrix.mul_apply, one_apply_eq] at h
    simp [hcon] at h
  have huniq : ∀ i k, 0 < B i k → i = f k := by
    intro i k hik
    by_contra hne
    obtain ⟨j, hj⟩ := hrow k
    apply hj
    by_cases hji : j = i
    · subst hji
      exact inv_support B C hB hinv hBC hne (hf k)
    · exact inv_support B C hB hinv hBC hji hik
  have hzero : ∀ i k, i ≠ f k → B i k = 0 := fun i k h =>
    le_antisymm (not_lt.mp fun hp => h (huniq i k hp)) (hB i k)
  have hone : ∀ k, B (f k) k = 1 := by
    intro k
    rw [← hcol k, Finset.sum_eq_single (f k) (fun i _ hi => hzero i k hi) (by simp)]
  have hCf : ∀ j j', C j (f j') = if j = j' then 1 else 0 := by
    intro j j'
    have h := congrFun (congrFun hCB j) j'
    rw [Matrix.mul_apply, Finset.sum_eq_single (f j') (fun i _ hi => by rw [hzero i j' hi, mul_zero])
      (by simp), hone, mul_one] at h
    rw [h, one_apply]
  have hinj : Function.Injective f := by
    intro j j' hjj
    have h1 := hCf j j
    have h2 := hCf j j'
    rw [← hjj] at h2
    rw [h2] at h1
    by_contra hne
    simp [hne] at h1
  let σ := Equiv.ofBijective f (Finite.injective_iff_bijective.mp hinj)
  refine ⟨σ, fun i j => ?_⟩
  show B i j = if i = f j then 1 else 0
  split_ifs with h
  · rw [h, hone]
  · exact hzero i j h

/-! ## The stochastic monoid and its units -/

/-- column-stochastic matrices. -/
def IsStoch (B : Matrix n n ℝ) : Prop := (∀ i j, 0 ≤ B i j) ∧ ∀ j, ∑ i, B i j = 1

def Stoch (n : Type*) [Fintype n] [DecidableEq n] : Submonoid (Matrix n n ℝ) where
  carrier := {B | IsStoch B}
  mul_mem' := by
    rintro A B ⟨hA, hAc⟩ ⟨hB, hBc⟩
    refine ⟨fun i j => Finset.sum_nonneg fun k _ => mul_nonneg (hA i k) (hB k j), fun j => ?_⟩
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    simp [← Finset.sum_mul, hAc, hBc]
  one_mem' := by
    refine ⟨fun i j => ?_, fun j => ?_⟩
    · rw [one_apply]; split_ifs <;> norm_num
    · simp [one_apply]

/-- permutation matrix `P σ i j = [i = σ j]`. -/
def P (σ : Equiv.Perm n) : Matrix n n ℝ := fun i j => if i = σ j then 1 else 0

lemma P_mem (σ : Equiv.Perm n) : P σ ∈ Stoch n := by
  refine ⟨fun i j => ?_, fun j => ?_⟩
  · unfold P; split_ifs <;> norm_num
  · simp [P]

lemma P_one : P (1 : Equiv.Perm n) = 1 := by
  ext i j; by_cases h : i = j <;> simp [P, one_apply, h]

lemma P_mul (σ τ : Equiv.Perm n) : P (σ * τ) = P σ * P τ := by
  ext i j
  simp only [P, Matrix.mul_apply, Equiv.Perm.mul_apply, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_ite_eq']
  by_cases h : i = σ (τ j) <;> simp [h]

/-- `σ ↦ P σ` as a monoid hom into the stochastic monoid. -/
def Pm : Equiv.Perm n →* Stoch n where
  toFun σ := ⟨P σ, P_mem σ⟩
  map_one' := Subtype.ext P_one
  map_mul' σ τ := Subtype.ext (P_mul σ τ)

/-- the induced hom into the unit group. -/
def φ : Equiv.Perm n →* (Stoch n)ˣ := (Pm (n := n)).toHomUnits

lemma φ_val (σ : Equiv.Perm n) : (((φ σ : (Stoch n)ˣ) : Stoch n) : Matrix n n ℝ) = P σ := rfl

/-- **Units are permutation matrices.** -/
theorem unit_is_perm (u : (Stoch n)ˣ) :
    ∃ σ : Equiv.Perm n, ((u : Stoch n) : Matrix n n ℝ) = P σ := by
  set B : Matrix n n ℝ := ((u : Stoch n) : Matrix n n ℝ)
  set C : Matrix n n ℝ := (((u⁻¹ : (Stoch n)ˣ) : Stoch n) : Matrix n n ℝ)
  have hBC : B * C = 1 := by
    exact congrArg Subtype.val u.mul_inv
  have hdet : IsUnit B.det := Matrix.isUnit_det_of_right_inverse hBC
  have hinv : B⁻¹ = C := Matrix.inv_eq_right_inv hBC
  have hB : IsStoch B := (u : Stoch n).2
  have hC : IsStoch C := ((u⁻¹ : (Stoch n)ˣ) : Stoch n).2
  obtain ⟨σ, hσ⟩ := stochastic_inv_nonneg_perm B hB.1 hB.2 hdet (by rw [hinv]; exact hC.1)
  exact ⟨σ, by ext i j; exact hσ i j⟩

/-- **Characterisation:** an element of the stochastic monoid is a unit iff it is a
permutation matrix. -/
theorem isUnit_iff_perm (B : Stoch n) : IsUnit B ↔ ∃ σ : Equiv.Perm n, (B : Matrix n n ℝ) = P σ := by
  constructor
  · rintro ⟨u, rfl⟩; exact unit_is_perm u
  · rintro ⟨σ, hσ⟩
    refine ⟨φ σ, Subtype.ext ?_⟩
    rw [φ_val, hσ]

lemma P_injective : Function.Injective (P (n := n)) := by
  intro σ τ h
  ext j
  have := congrFun (congrFun h (σ j)) j
  by_contra hne
  simp [P, hne] at this

/-- **The unit group is the symmetric group**: `Equiv.Perm n ≃* (Stoch n)ˣ`. -/
noncomputable def unitsEquiv : Equiv.Perm n ≃* (Stoch n)ˣ :=
  MulEquiv.ofBijective φ ⟨fun σ τ h => P_injective (by
      have := congrArg (fun u : (Stoch n)ˣ => ((u : Stoch n) : Matrix n n ℝ)) h
      simpa [φ_val] using this),
    fun u => by
      obtain ⟨σ, hσ⟩ := unit_is_perm u
      exact ⟨σ, Units.ext (Subtype.ext (by rw [φ_val, hσ]))⟩⟩

theorem unitsEquiv_apply (σ : Equiv.Perm n) :
    (((unitsEquiv σ : (Stoch n)ˣ) : Stoch n) : Matrix n n ℝ) = P σ := rfl

/-- `n = 3`: the unit group of the 3×3 column-stochastic monoid is `S₃`. -/
noncomputable def unitsEquivS3 : (Stoch (Fin 3))ˣ ≃* Equiv.Perm (Fin 3) := unitsEquiv.symm

theorem card_units_S3 : Nat.card (Stoch (Fin 3))ˣ = 6 := by
  rw [← Nat.card_congr (unitsEquiv (n := Fin 3)).toEquiv, Nat.card_perm, Nat.card_eq_fintype_card,
    Fintype.card_fin]; rfl

end StochUnits

#print axioms StochUnits.stochastic_inv_nonneg_perm
#print axioms StochUnits.unit_is_perm
#print axioms StochUnits.isUnit_iff_perm
#print axioms StochUnits.P_injective
#print axioms StochUnits.unitsEquiv
#print axioms StochUnits.unitsEquiv_apply
#print axioms StochUnits.unitsEquivS3
#print axioms StochUnits.card_units_S3
