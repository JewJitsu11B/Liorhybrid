/-
Category edition, module M4: monoidal structure and the CPM reading.

Claims C4.1 -- C4.6 of `category/CLAIMS.md`.

* C4.1 `cat_closure_kronecker` (re-export of `Ent.closure_kronecker`), `cat_closure_unit` :
  `c` is strict monoidal for `⊗ₖ`.
* C4.2 `cat_trace_kronecker`, `cat_det_kronecker`, `cat_det_kronecker_not_mul` :
  `tr` is multiplicative on `⊗`, `det (X ⊗ Y) = det X ^ 2 * det Y ^ 2`, so `det` is not.
* C4.3 `cat_cup_vec`, `cat_discard_vec`, `cat_closure_partial_trace` (re-export),
  `cat_discard_trace` : map-state duality `|J⟩⟩ = (J ⊗ 1)|∪⟩`, `Tr₂ |J⟩⟩⟨⟨J| = J J†`,
  discarding is trace preserving.
* C4.4 `cat_causality`, `cat_causality_qubit`, `cat_vec_right_mul`, `cat_causality_not_general` :
  `Tr₂ ((1 ⊗ U) ρ (1 ⊗ U)†) = Tr₂ ρ` for every `ρ` and every unitary `U`; fails for non-unitary.
* C4.5 `cat_schmidt_sum_prod` (re-export), `cat_schmidt_roots` : the Schmidt weights `p±` are
  exactly the roots of the characteristic polynomial of `ϱ̂`; `tr = e₁`, `det = e₂`.
* C4.6 `cat_conc_left_unitary`, `cat_conc_right_unitary` (re-exports), `cat_boost_moves_conc` :
  local unitaries fix `C`, a boost on the row factor moves it.

Reviewer additions: `cat_closure_kronecker_general` (C4.1 for carriers of any shape),
`cat_vec_right_mul_rect`, `cat_closure_gauge_via_causality` (C4.3/C4.4: `c (J U) = c J` for every
`J` derived in CPM from the causality axiom), `cat_closure_herm_pos` and `cat_schmidt_eigen`
(C4.5: the frame hypotheses hold for every `J ≠ 0`, and `p±` are genuine eigenvalues).
-/
import Mathlib
import CalChecks.Entanglement
import CalChecks.Naturality

open Matrix Complex
open scoped Kronecker

namespace CalChecks.Category

open CalChecks CalChecks.Edge CalChecks.Ent

/-! ## C4.1 -/

/-- C4.1 The closure is monoidal for the Kronecker product: `c (J ⊗ K) = c J ⊗ c K`.
Re-export of `CalChecks.Ent.closure_kronecker`. -/
theorem cat_closure_kronecker (J K : M2) :
    (J ⊗ₖ K) * (J ⊗ₖ K)ᴴ = (J * Jᴴ) ⊗ₖ (K * Kᴴ) :=
  closure_kronecker J K

/-- C4.1 (strictness, unit) The closure preserves the monoidal unit: `c (1) = 1`
(here for the unit carrier of any finite dimension). -/
theorem cat_closure_unit (n : Type*) [Fintype n] [DecidableEq n] :
    (1 : Matrix n n ℂ) * (1 : Matrix n n ℂ)ᴴ = 1 := by
  simp

/-! ## C4.2 -/

/-- C4.2 The Born weight `tr` (categorical trace) is multiplicative on `⊗`. -/
theorem cat_trace_kronecker (X Y : M2) : (X ⊗ₖ Y).trace = X.trace * Y.trace :=
  trace_kronecker X Y

/-- C4.2 For 2×2 factors, `det (X ⊗ Y) = (det X)^2 (det Y)^2`. -/
theorem cat_det_kronecker (X Y : M2) : (X ⊗ₖ Y).det = X.det ^ 2 * Y.det ^ 2 := by
  rw [det_kronecker]
  simp

/-- C4.2 Hence `det` is not multiplicative on `⊗`: `X = 2·1`, `Y = 1` gives
`det (X ⊗ Y) = 16 ≠ 4 = det X * det Y`. -/
theorem cat_det_kronecker_not_mul :
    ∃ X Y : M2, (X ⊗ₖ Y).det ≠ X.det * Y.det := by
  refine ⟨(2 : ℂ) • 1, 1, ?_⟩
  rw [cat_det_kronecker]
  simp
  norm_num

/-! ## C4.3 Map–state duality and discard -/

/-- The bent state `|J⟩⟩ ∈ ℂⁿ ⊗ ℂⁿ` of a map `J`: `|J⟩⟩ (i,j) = J i j`. -/
def vecJ {m n : Type*} (J : Matrix m n ℂ) : m × n → ℂ := fun p => J p.1 p.2

/-- The cup `|∪⟩ = Σᵢ |i⟩|i⟩`. -/
def cup (n : Type*) [DecidableEq n] : n × n → ℂ := fun p => if p.1 = p.2 then 1 else 0

/-- Discarding the second factor: the partial trace
`(Tr₂ ρ) i k = Σⱼ ρ (i,j) (k,j)`. -/
def ptr2 {m n : Type*} [Fintype n] (ρ : Matrix (m × n) (m × n) ℂ) : Matrix m m ℂ :=
  fun i k => ∑ j, ρ (i, j) (k, j)

/-- C4.3 Map–state duality: `|J⟩⟩ = (J ⊗ 1) |∪⟩`. -/
theorem cat_cup_vec {n : Type*} [Fintype n] [DecidableEq n] (J : Matrix n n ℂ) :
    (J ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ cup n = vecJ J := by
  ext ⟨i, j⟩
  simp only [mulVec, dotProduct, kroneckerMap_apply, cup, vecJ, Fintype.sum_prod_type,
    one_apply]
  simp [Finset.sum_ite_eq]

/-- C4.3 Discarding the column factor of `|J⟩⟩⟨⟨J|` gives the closure: `Tr₂ |J⟩⟩⟨⟨J| = J J†`. -/
theorem cat_discard_vec {m n : Type*} [Fintype n] (J : Matrix m n ℂ) :
    ptr2 (vecMulVec (vecJ J) (star (vecJ J))) = J * Jᴴ := by
  ext i k
  simp [ptr2, vecMulVec, vecJ, Matrix.mul_apply, conjTranspose_apply]

/-- C4.3 Entrywise form, re-export of `CalChecks.Ent.closure_partial_trace`. -/
theorem cat_closure_partial_trace (J : M2) (i k : Fin 2) :
    ∑ j, J i j * star (J k j) = (J * Jᴴ) i k :=
  closure_partial_trace J i k

/-- C4.3 Discard is trace preserving: `tr (Tr₂ ρ) = tr ρ`. -/
theorem cat_discard_trace {m n : Type*} [Fintype m] [Fintype n]
    (ρ : Matrix (m × n) (m × n) ℂ) : (ptr2 ρ).trace = ρ.trace := by
  simp [ptr2, Matrix.trace, Fintype.sum_prod_type]

/-! ## C4.4 Causality -/

/-- Helper: collapse a Kronecker-delta sum. -/
private theorem delta_sum {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (i : m) (f : m → n → ℂ) :
    (∑ x, ∑ y, if i = x then f x y else 0) = ∑ y, f i y := by
  rw [Fintype.sum_eq_single i]
  · simp
  · intro b hb
    simp [Ne.symm hb]

/-- Helper: collapse a Kronecker-delta sum (other side). -/
private theorem delta_sum' {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (k : m) (f : m → n → ℂ) :
    (∑ x, ∑ y, if x = k then f x y else 0) = ∑ y, f k y := by
  rw [Fintype.sum_eq_single k]
  · simp
  · intro b hb
    simp [hb]

/-- Helper: cyclicity of `Tr₂` in the discarded factor. -/
theorem ptr2_cyclic {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (A : Matrix n n ℂ) (X : Matrix (m × n) (m × n) ℂ) :
    ptr2 (((1 : Matrix m m ℂ) ⊗ₖ A) * X) = ptr2 (X * ((1 : Matrix m m ℂ) ⊗ₖ A)) := by
  ext i k
  simp only [ptr2, Matrix.mul_apply, kroneckerMap_apply, Fintype.sum_prod_type, one_apply,
    ite_mul, one_mul, zero_mul, mul_ite, mul_zero]
  simp only [delta_sum i (fun x y => _), delta_sum' k (fun x y => _)]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun b _ => ?_
  ring

/-- C4.4 Causality axiom (discard after a unitary is discard): for every `ρ` on `ℂᵐ ⊗ ℂⁿ` and
every unitary `U` on the discarded factor, `Tr₂ ((1 ⊗ U) ρ (1 ⊗ U)†) = Tr₂ ρ`. -/
theorem cat_causality {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (ρ : Matrix (m × n) (m × n) ℂ) (U : Matrix n n ℂ) (hU : U ∈ unitaryGroup n ℂ) :
    ptr2 (((1 : Matrix m m ℂ) ⊗ₖ U) * ρ * ((1 : Matrix m m ℂ) ⊗ₖ U)ᴴ) = ptr2 ρ := by
  have hU' : Uᴴ * U = 1 := mem_unitaryGroup_iff'.mp hU
  rw [Matrix.mul_assoc, ptr2_cyclic, Matrix.mul_assoc, conjTranspose_kronecker,
    conjTranspose_one, ← mul_kronecker_mul, Matrix.one_mul, hU',
    one_kronecker_one, Matrix.mul_one]

/-- C4.4 The printed form: `ρ` on `ℂ² ⊗ ℂ²`, `U ∈ U(2)`. -/
theorem cat_causality_qubit (ρ : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) (U : U2) :
    ptr2 (((1 : M2) ⊗ₖ (U : M2)) * ρ * ((1 : M2) ⊗ₖ (U : M2))ᴴ) = ptr2 ρ :=
  cat_causality ρ (U : M2) U.2

/-- C4.3 Map–state duality for rectangular carriers: `|J U⟩⟩ = (1 ⊗ Uᵀ)|J⟩⟩`. -/
theorem cat_vec_right_mul_rect {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (J : Matrix m n ℂ) (U : Matrix n n ℂ) :
    vecJ (J * U) = ((1 : Matrix m m ℂ) ⊗ₖ Uᵀ) *ᵥ vecJ J := by
  ext ⟨i, j⟩
  simp only [vecJ, mulVec, dotProduct, kroneckerMap_apply, Fintype.sum_prod_type, one_apply,
    Matrix.mul_apply, transpose_apply, ite_mul, one_mul, zero_mul]
  simp [Finset.sum_ite_eq, mul_comm]

/-- C4.4 The right `U(2)` action on carriers is the local unitary `1 ⊗ Uᵀ` on bent states:
`|J U⟩⟩ = (1 ⊗ Uᵀ) |J⟩⟩`. With `cat_causality` and `cat_discard_vec` this gives
`c (J U) = c J`. Square case of `cat_vec_right_mul_rect`. -/
theorem cat_vec_right_mul {n : Type*} [Fintype n] [DecidableEq n] (J U : Matrix n n ℂ) :
    vecJ (J * U) = ((1 : Matrix n n ℂ) ⊗ₖ Uᵀ) *ᵥ vecJ J := cat_vec_right_mul_rect J U

/-- C4.4 Unitarity is needed: for `U = 2·1` and `ρ = 1`, `Tr₂ ((1⊗U) ρ (1⊗U)†) ≠ Tr₂ ρ`. -/
theorem cat_causality_not_general :
    ptr2 (((1 : M2) ⊗ₖ ((2 : ℂ) • (1 : M2))) * (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ)
        * ((1 : M2) ⊗ₖ ((2 : ℂ) • (1 : M2)))ᴴ)
      ≠ ptr2 (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) := by
  intro h
  have h00 := congrFun (congrFun h 0) 0
  simp [ptr2, Matrix.mul_apply, Fintype.sum_prod_type, one_apply, conjTranspose_apply] at h00
  have h2 : (starRingEnd ℂ) (2 : ℂ) = 2 := map_ofNat _ 2
  rw [h2] at h00
  norm_num at h00

/-! ## C4.5 Schmidt weights -/

/-- C4.5 Re-export of `CalChecks.Ent.schmidt_sum_prod`: `tr ϱ̂ = p₊ + p₋` (Born, `e₁`) and
`det ϱ̂ = p₊ p₋` (Lorentz, `e₂`). -/
theorem cat_schmidt_sum_prod (t x y z r : ℝ) (ht : t ≠ 0)
    (hr : r ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) :
    ((((1 / (2 * t) : ℝ) : ℂ)) • herm t x y z).trace
        = (((1 + r / t) / 2 + (1 - r / t) / 2 : ℝ) : ℂ) ∧
    ((((1 / (2 * t) : ℝ) : ℂ)) • herm t x y z).det
        = (((1 + r / t) / 2 * ((1 - r / t) / 2) : ℝ) : ℂ) :=
  schmidt_sum_prod t x y z r ht hr

/-- C4.5 The Schmidt weights `p± = (1 ± r/t)/2` are exactly the roots of the characteristic
polynomial of the normalized closure `ϱ̂ = c(J)/tr c(J)`:
`det (ϱ̂ - λ 1) = (λ - p₊)(λ - p₋)` for every `λ`, and `tr ϱ̂ = e₁(p)`, `det ϱ̂ = e₂(p)`. -/
theorem cat_schmidt_roots (J : M2) (t x y z r : ℝ) (ht : t ≠ 0)
    (hr : r ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) (hQ : J * Jᴴ = herm t x y z) (lam : ℂ) :
    ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ) - lam • (1 : M2)).det
      = (lam - (((1 + r / t) / 2 : ℝ) : ℂ)) * (lam - (((1 - r / t) / 2 : ℝ) : ℂ)) := by
  obtain ⟨h1, h2⟩ := schmidt_sum_prod t x y z r ht hr
  rw [hQ, charpoly_fin_two, h1, h2]
  push_cast
  ring

/-! ## C4.6 Local unitaries and boosts -/

/-- C4.6 A unitary on the row factor fixes `C` (re-export of `Ent.conc_left_unitary`). -/
theorem cat_conc_left_unitary (U J : M2) (hU : Uᴴ * U = 1) : conc (U * J) = conc J :=
  conc_left_unitary U J hU

/-- C4.6 A unitary on the column factor fixes `C` (re-export of `Ent.conc_right_unitary`). -/
theorem cat_conc_right_unitary (J V : M2) (hV : V * Vᴴ = 1) : conc (J * V) = conc J :=
  conc_right_unitary J V hV

/-- C4.6 A boost on the row factor moves `C`: `B_η = diag(e^{η/2}, e^{-η/2}) ∈ SL(2,ℂ)` sends
the maximally entangled carrier `1` (`C = 1`) to `C = sech η`, which is `≠ 1` for `η ≠ 0`. -/
theorem cat_boost_moves_conc (η : ℝ) (hη : η ≠ 0) :
    (!![((Real.exp (η / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(η / 2)) : ℝ) : ℂ)] : M2).det = 1 ∧
    conc 1 = 1 ∧
    conc ((!![((Real.exp (η / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(η / 2)) : ℝ) : ℂ)] : M2) * 1)
      = 1 / Real.cosh η ∧
    conc ((!![((Real.exp (η / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(η / 2)) : ℝ) : ℂ)] : M2) * 1)
      ≠ conc 1 := by
  set B : M2 := !![((Real.exp (η / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(η / 2)) : ℝ) : ℂ)] with hB
  obtain ⟨hdet, hact⟩ := boost_adds_rapidity 1 0 η
  have h1 : herm (1 * Real.cosh 0) 0 0 (1 * Real.sinh 0) = 1 := by
    rw [herm_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp
  rw [h1, Matrix.mul_one, zero_add] at hact
  have hQ : (B * 1) * (B * 1)ᴴ = herm (1 * Real.cosh η) 0 0 (1 * Real.sinh η) := by
    rw [Matrix.mul_one]; exact hact
  have hc1 : conc 1 = 1 := by
    unfold conc
    simp
  have hcB : conc (B * 1) = 1 / Real.cosh η := by
    rw [conc_density _ _ _ _ _ hQ, Matrix.mul_one, hdet]
    simp
  refine ⟨hdet, hc1, hcB, ?_⟩
  rw [hcB, hc1]
  have hcosh : 1 < Real.cosh η := Real.one_lt_cosh.mpr hη
  intro h
  rw [div_eq_one_iff_eq (by positivity)] at h
  linarith

/-! ## Reviewer additions (M4) -/

/-- C4.1 (general carriers) The closure is strict monoidal for `⊗` on carriers of any
(rectangular) shape: `c (J ⊗ K) = c J ⊗ c K` for `J : ℂᵃ → ℂᵇ`, `K : ℂᶜ → ℂᵈ`. -/
theorem cat_closure_kronecker_general {a b c d : Type*} [Fintype b] [Fintype d]
    (J : Matrix a b ℂ) (K : Matrix c d ℂ) :
    (J ⊗ₖ K) * (J ⊗ₖ K)ᴴ = (J * Jᴴ) ⊗ₖ (K * Kᴴ) := by
  rw [conjTranspose_kronecker, ← mul_kronecker_mul]

/-- Helper: the projector of a transformed state, `|A v⟩⟨A v| = A |v⟩⟨v| A†`. -/
theorem vecMulVec_mulVec {p q : Type*} [Fintype q] (A : Matrix p q ℂ) (v : q → ℂ) :
    vecMulVec (A *ᵥ v) (star (A *ᵥ v)) = A * vecMulVec v (star v) * Aᴴ := by
  rw [vecMulVec_eq Unit, vecMulVec_eq Unit, star_mulVec, replicateCol_mulVec,
    replicateRow_vecMul]
  simp only [Matrix.mul_assoc]

/-- C4.3/C4.4 The CPM derivation of gauge invariance: for every carrier `J` (any shape, not only
invertible) and every unitary `U` on the column (gauge) factor, discarding the column factor of
`|J U⟩⟩⟨⟨J U|` gives the same as for `|J⟩⟩⟨⟨J|`, obtained from the causality axiom applied to the
local unitary `1 ⊗ Uᵀ`; both equal `c J = J J†`. -/
theorem cat_closure_gauge_via_causality {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    [DecidableEq n] (J : Matrix m n ℂ) (U : Matrix n n ℂ) (hU : U ∈ unitaryGroup n ℂ) :
    ptr2 (vecMulVec (vecJ (J * U)) (star (vecJ (J * U))))
        = ptr2 (vecMulVec (vecJ J) (star (vecJ J))) ∧
      ptr2 (vecMulVec (vecJ (J * U)) (star (vecJ (J * U)))) = J * Jᴴ := by
  have hUt : Uᵀ ∈ unitaryGroup n ℂ := transpose_mem_unitaryGroup_iff.mpr hU
  have h : ptr2 (vecMulVec (vecJ (J * U)) (star (vecJ (J * U))))
      = ptr2 (vecMulVec (vecJ J) (star (vecJ J))) := by
    rw [cat_vec_right_mul_rect, vecMulVec_mulVec]
    exact cat_causality _ _ hUt
  exact ⟨h, h.trans (cat_discard_vec J)⟩

open scoped ComplexOrder in
/-- C4.5 (hypotheses dischargeable) Every nonzero carrier has closure `c J = herm t x y z` with
`t = ½ tr c J > 0`, so `cat_schmidt_roots`/`cat_schmidt_eigen` apply to every `J ≠ 0`. -/
theorem cat_closure_herm_pos (J : M2) (hJ : J ≠ 0) :
    ∃ t x y z : ℝ, J * Jᴴ = herm t x y z ∧ 0 < t := by
  have hH : (J * Jᴴ)ᴴ = J * Jᴴ := by
    rw [conjTranspose_mul, conjTranspose_conjTranspose]
  obtain ⟨t, x, y, z, h⟩ := exists_herm (J * Jᴴ) hH
  refine ⟨t, x, y, z, h.symm, ?_⟩
  obtain ⟨_, htr⟩ := closure_data J t x y z h.symm
  have hnn : (0 : ℂ) ≤ (J * Jᴴ).trace := by
    exact (posSemidef_self_mul_conjTranspose J).trace_nonneg
  have hne : (J * Jᴴ).trace ≠ 0 := fun h0 =>
    hJ (trace_mul_conjTranspose_self_eq_zero_iff.mp h0)
  have hre : 0 ≤ (J * Jᴴ).trace.re := (Complex.nonneg_iff.mp hnn).1
  have him : (J * Jᴴ).trace.im = 0 := ((Complex.nonneg_iff.mp hnn).2).symm
  have hre' : (J * Jᴴ).trace.re ≠ 0 := by
    intro h0; exact hne (Complex.ext h0 him)
  have : 0 < (J * Jᴴ).trace.re := lt_of_le_of_ne hre (Ne.symm hre')
  linarith

/-- C4.5 The Schmidt weights `p± = (1 ± r/t)/2` are eigenvalues of `ϱ̂ = c(J)/tr c(J)`:
there are nonzero eigenvectors for each. -/
theorem cat_schmidt_eigen (J : M2) (t x y z r : ℝ) (ht : t ≠ 0)
    (hr : r ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) (hQ : J * Jᴴ = herm t x y z) :
    (∃ v : Fin 2 → ℂ, v ≠ 0 ∧
        ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ)) *ᵥ v = (((1 + r / t) / 2 : ℝ) : ℂ) • v) ∧
    (∃ v : Fin 2 → ℂ, v ≠ 0 ∧
        ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ)) *ᵥ v = (((1 - r / t) / 2 : ℝ) : ℂ) • v) := by
  have key : ∀ lam : ℂ,
      ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ) - lam • (1 : M2)).det = 0 →
      ∃ v : Fin 2 → ℂ, v ≠ 0 ∧ ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ)) *ᵥ v = lam • v := by
    intro lam hdet
    obtain ⟨v, hv, h0⟩ := exists_mulVec_eq_zero_iff.mpr hdet
    refine ⟨v, hv, ?_⟩
    rw [sub_mulVec, sub_eq_zero] at h0
    rw [h0]
    ext i
    fin_cases i <;> simp
  refine ⟨key _ ?_, key _ ?_⟩
  · rw [cat_schmidt_roots J t x y z r ht hr hQ]; ring
  · rw [cat_schmidt_roots J t x y z r ht hr hQ]; ring

end CalChecks.Category

#print axioms CalChecks.Category.cat_closure_kronecker
#print axioms CalChecks.Category.cat_closure_unit
#print axioms CalChecks.Category.cat_trace_kronecker
#print axioms CalChecks.Category.cat_det_kronecker
#print axioms CalChecks.Category.cat_det_kronecker_not_mul
#print axioms CalChecks.Category.cat_cup_vec
#print axioms CalChecks.Category.cat_discard_vec
#print axioms CalChecks.Category.cat_closure_partial_trace
#print axioms CalChecks.Category.cat_discard_trace
#print axioms CalChecks.Category.cat_causality
#print axioms CalChecks.Category.cat_causality_qubit
#print axioms CalChecks.Category.cat_vec_right_mul
#print axioms CalChecks.Category.cat_causality_not_general
#print axioms CalChecks.Category.cat_schmidt_sum_prod
#print axioms CalChecks.Category.cat_schmidt_roots
#print axioms CalChecks.Category.cat_conc_left_unitary
#print axioms CalChecks.Category.cat_conc_right_unitary
#print axioms CalChecks.Category.cat_boost_moves_conc
#print axioms CalChecks.Category.cat_closure_kronecker_general
#print axioms CalChecks.Category.cat_vec_right_mul_rect
#print axioms CalChecks.Category.cat_closure_gauge_via_causality
#print axioms CalChecks.Category.cat_closure_herm_pos
#print axioms CalChecks.Category.cat_schmidt_eigen
