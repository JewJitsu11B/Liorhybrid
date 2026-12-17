/-
Entanglement of one carrier: Schmidt weights and concurrence.

The carrier `J ∈ M₂(ℂ)` is read as a vector in `ℂ² ⊗ ℂ²` (rows one factor, columns the other).
Its closure `J J†` is the reduced state of the row factor.  This file adds, to the theorems
`conc_sq`, `conc_eq_sqrt`, `conc_sech`, `schmidt_weights`, `lorentz_invariant_density` of
`SchrodingerEdge.lean`:

* E1 `closure_partial_trace`   the closure is the partial trace over the column factor
* E2 `charpoly_fin_two`, `schmidt_sum_prod`
                               the eigenvalues of the normalized closure are `(1 ± v)/2`
* E3 `conc_schmidt`            `C = 2 sqrt(p₊ p₋)`
* E4 `purity_conc`             `tr ϱ² = 1 - C²/2`
* E5 `conc_left_unitary`, `conc_right_unitary`
                               local unitaries on either factor leave `C` fixed
* E6 `conc_density`            `C = |det J| / t`: the invariant density over the frame density
* E7 `boost_adds_rapidity`     a boost along the closure's axis adds rapidities
* E8 `closure_kronecker`       the closure of a product carrier is the product of closures
* E9 `conc_clifford`           the same number read in `Cl(3,0)`: closure `J * reverse J`
-/
import Mathlib
import CalChecks.SchrodingerEdge
import CalChecks.CliffordNative

open Matrix Complex
open scoped Kronecker

namespace CalChecks.Ent

open CalChecks CalChecks.Edge

/-- E1. Entry `(i,k)` of the partial trace over the column factor of `|J⟩⟩⟨⟨J|` is the
closure `J J†`. -/
theorem closure_partial_trace (J : M2) (i k : Fin 2) :
    ∑ j, J i j * star (J k j) = (J * Jᴴ) i k := by
  simp [Matrix.mul_apply, conjTranspose_apply]

/-- E2. Characteristic polynomial of a 2×2 matrix: `det(M - λ) = λ² - (tr M) λ + det M`. -/
theorem charpoly_fin_two (M : M2) (lam : ℂ) :
    (M - lam • (1 : M2)).det = lam ^ 2 - M.trace * lam + M.det := by
  rw [det_fin_two, det_fin_two, trace_fin_two]
  simp
  ring

/-- E2. With `r = |x|`, the numbers `p± = (1 ± r/t)/2` have the trace of the normalized closure
as their sum and its determinant as their product; by `charpoly_fin_two` they are its
eigenvalues, the Schmidt weights. -/
theorem schmidt_sum_prod (t x y z r : ℝ) (ht : t ≠ 0) (hr : r ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) :
    ((((1 / (2 * t) : ℝ) : ℂ)) • herm t x y z).trace
        = (((1 + r / t) / 2 + (1 - r / t) / 2 : ℝ) : ℂ) ∧
    ((((1 / (2 * t) : ℝ) : ℂ)) • herm t x y z).det
        = (((1 + r / t) / 2 * ((1 - r / t) / 2) : ℝ) : ℂ) := by
  have htr : (herm t x y z).trace = ((2 * t : ℝ) : ℂ) := by
    rw [herm_eq]
    simp [trace_fin_two]
    ring
  constructor
  · rw [trace_smul, htr, smul_eq_mul, ← Complex.ofReal_mul]
    congr 1
    field_simp
    ring
  · rw [det_smul, det_herm, Fintype.card_fin, ← Complex.ofReal_pow, ← Complex.ofReal_mul]
    congr 1
    have h : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = t ^ 2 - r ^ 2 := by rw [hr]; ring
    rw [h]
    field_simp
    ring

/-- E3. The concurrence is twice the geometric mean of the Schmidt weights. -/
theorem conc_schmidt (J : M2) (t x y z r : ℝ) (ht : 0 < t)
    (hr : r ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) (hQ : J * Jᴴ = herm t x y z) :
    conc J = 2 * Real.sqrt ((1 + r / t) / 2 * ((1 - r / t) / 2)) := by
  rw [conc_eq_sqrt J t x y z ht hQ]
  have h : 1 - (x ^ 2 + y ^ 2 + z ^ 2) / t ^ 2
      = 2 ^ 2 * ((1 + r / t) / 2 * ((1 - r / t) / 2)) := by
    rw [← hr]
    field_simp
    ring
  rw [h, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]

/-- E4. Purity and concurrence are one number: `tr ϱ² = 1 - C²/2`. -/
theorem purity_conc (J : M2) (t x y z : ℝ) (ht : t ≠ 0) (hQ : J * Jᴴ = herm t x y z) :
    ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ) * ((((1 / (2 * t) : ℝ) : ℂ)) • (J * Jᴴ))).trace
      = ((1 - conc J ^ 2 / 2 : ℝ) : ℂ) := by
  rw [conc_sq J t x y z ht hQ, hQ, purity_velocity t x y z ht]
  congr 1
  ring

theorem norm_det_of_unitary (U : M2) (hU : Uᴴ * U = 1) : ‖U.det‖ = 1 := by
  have h := congrArg Matrix.det hU
  rw [det_mul, det_conjTranspose, det_one, RCLike.star_def, mul_comm, Complex.mul_conj,
    Complex.normSq_eq_norm_sq] at h
  have h2 : ‖U.det‖ ^ 2 = 1 := by exact_mod_cast h
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp h2

/-- E5. A unitary on the row factor (a rotation of the closure) leaves the concurrence fixed. -/
theorem conc_left_unitary (U J : M2) (hU : Uᴴ * U = 1) : conc (U * J) = conc J := by
  have h : (U * J) * (U * J)ᴴ = U * ((J * Jᴴ) * Uᴴ) := by
    rw [conjTranspose_mul]
    simp only [Matrix.mul_assoc]
  unfold conc
  rw [det_mul, norm_mul, norm_det_of_unitary U hU, one_mul, h, Matrix.trace_mul_comm,
    Matrix.mul_assoc, hU, Matrix.mul_one]

/-- E5. A unitary on the column factor leaves the closure itself, hence the concurrence, fixed. -/
theorem conc_right_unitary (J V : M2) (hV : V * Vᴴ = 1) : conc (J * V) = conc J := by
  have hV' : Vᴴ * V = 1 := mul_eq_one_comm.mp hV
  have h : (J * V) * (J * V)ᴴ = J * Jᴴ := by
    rw [conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc V, hV, Matrix.one_mul]
  unfold conc
  rw [h, det_mul, norm_mul, norm_det_of_unitary V hV', mul_one]

/-- E6. `C = |det J| / t`: the `SL(2,ℂ)`-invariant density over the density in a frame. -/
theorem conc_density (J : M2) (t x y z : ℝ) (hQ : J * Jᴴ = herm t x y z) :
    conc J = ‖J.det‖ / t := by
  obtain ⟨_, htr⟩ := closure_data J t x y z hQ
  unfold conc
  rw [htr, mul_div_mul_left _ _ two_ne_zero]

/-- E7. The boost `G = diag(e^{ζ/2}, e^{-ζ/2})` has `det G = 1` and carries the closure of
rapidity `η` along the same axis to rapidity `η + ζ`. -/
theorem boost_adds_rapidity (ρ η ζ : ℝ) :
    (!![((Real.exp (ζ / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(ζ / 2)) : ℝ) : ℂ)] : M2).det = 1 ∧
    (!![((Real.exp (ζ / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(ζ / 2)) : ℝ) : ℂ)] : M2)
        * herm (ρ * Real.cosh η) 0 0 (ρ * Real.sinh η)
        * (!![((Real.exp (ζ / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(ζ / 2)) : ℝ) : ℂ)] : M2)ᴴ
      = herm (ρ * Real.cosh (η + ζ)) 0 0 (ρ * Real.sinh (η + ζ)) := by
  have hp : Real.exp (ζ / 2) * (ρ * Real.cosh η + ρ * Real.sinh η) * Real.exp (ζ / 2)
      = ρ * Real.cosh (η + ζ) + ρ * Real.sinh (η + ζ) := by
    have e1 : ρ * Real.cosh η + ρ * Real.sinh η = ρ * Real.exp η := by
      rw [← mul_add, Real.cosh_add_sinh]
    have e2 : ρ * Real.cosh (η + ζ) + ρ * Real.sinh (η + ζ) = ρ * Real.exp (η + ζ) := by
      rw [← mul_add, Real.cosh_add_sinh]
    have e3 : Real.exp (η + ζ) = Real.exp (ζ / 2) * Real.exp η * Real.exp (ζ / 2) := by
      rw [← Real.exp_add, ← Real.exp_add]
      congr 1
      ring
    rw [e1, e2, e3]
    ring
  have hm : Real.exp (-(ζ / 2)) * (ρ * Real.cosh η - ρ * Real.sinh η) * Real.exp (-(ζ / 2))
      = ρ * Real.cosh (η + ζ) - ρ * Real.sinh (η + ζ) := by
    have e1 : ρ * Real.cosh η - ρ * Real.sinh η = ρ * Real.exp (-η) := by
      rw [← mul_sub, Real.cosh_sub_sinh]
    have e2 : ρ * Real.cosh (η + ζ) - ρ * Real.sinh (η + ζ) = ρ * Real.exp (-(η + ζ)) := by
      rw [← mul_sub, Real.cosh_sub_sinh]
    have e3 : Real.exp (-(η + ζ)) = Real.exp (-(ζ / 2)) * Real.exp (-η) * Real.exp (-(ζ / 2)) := by
      rw [← Real.exp_add, ← Real.exp_add]
      congr 1
      ring
    rw [e1, e2, e3]
    ring
  constructor
  · rw [det_fin_two_of, mul_zero, sub_zero, ← Complex.ofReal_mul, ← Real.exp_add]
    simp
  · rw [herm_eq, herm_eq]
    ext i j
    fin_cases i <;> fin_cases j
    · have h := congrArg (fun r : ℝ => (r : ℂ)) hp
      simp [Matrix.mul_apply, conjTranspose_apply, Fin.sum_univ_two, ← Complex.exp_conj]
      have h2 : (starRingEnd ℂ) (2 : ℂ) = 2 := map_ofNat _ 2
      rw [h2]
      push_cast at h ⊢
      linear_combination h
    · simp [Matrix.mul_apply, conjTranspose_apply, Fin.sum_univ_two]
    · simp [Matrix.mul_apply, conjTranspose_apply, Fin.sum_univ_two]
    · have h := congrArg (fun r : ℝ => (r : ℂ)) hm
      simp [Matrix.mul_apply, conjTranspose_apply, Fin.sum_univ_two, ← Complex.exp_conj]
      have h2 : (starRingEnd ℂ) (2 : ℂ) = 2 := map_ofNat _ 2
      rw [h2]
      push_cast at h ⊢
      linear_combination h

/-- E8. The closure of a product carrier is the product of the closures. -/
theorem closure_kronecker (A B : M2) :
    (A ⊗ₖ B) * (A ⊗ₖ B)ᴴ = (A * Aᴴ) ⊗ₖ (B * Bᴴ) := by
  rw [conjTranspose_kronecker, ← mul_kronecker_mul]

/-- E9. The Clifford closure `J * reverse J` goes to the matrix closure. -/
theorem toM2_cl (q : Cl3) : cliffordToM2 (cl q) = cliffordToM2 q * (cliffordToM2 q)ᴴ := by
  unfold cl
  rw [map_mul, toM2_reverse]

/-- E9. Clifford form: if the closure `J * reverse J` is the paravector `t + x`, the concurrence
of `J` (norm over scalar part) satisfies `C² = 1 - |x|²/t²`. -/
theorem conc_clifford (q : Cl3) (t x y z : ℝ) (ht : t ≠ 0) (hq : cl q = pre t x y z) :
    conc (cliffordToM2 q) ^ 2 = 1 - (x ^ 2 + y ^ 2 + z ^ 2) / t ^ 2 := by
  apply conc_sq _ t x y z ht
  rw [← toM2_cl, hq, F_pre]

end CalChecks.Ent

#print axioms CalChecks.Ent.closure_partial_trace
#print axioms CalChecks.Ent.charpoly_fin_two
#print axioms CalChecks.Ent.schmidt_sum_prod
#print axioms CalChecks.Ent.conc_schmidt
#print axioms CalChecks.Ent.purity_conc
#print axioms CalChecks.Ent.conc_left_unitary
#print axioms CalChecks.Ent.conc_right_unitary
#print axioms CalChecks.Ent.conc_density
#print axioms CalChecks.Ent.boost_adds_rapidity
#print axioms CalChecks.Ent.closure_kronecker
#print axioms CalChecks.Ent.conc_clifford
