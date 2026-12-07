import Mathlib
set_option linter.unusedSimpArgs false

/-!
# Promotion of the transpose to the adjoint

Over `ℝ` the transpose is the adjoint, so standard attention's `Q Kᵀ` cannot tell them apart.
Over `ℂ` they differ, and only the adjoint `†` gives a closure with the properties the paper uses.
-/

namespace CalChecks.Category.Transpose

open Matrix Complex
open scoped ComplexOrder

/-- The spinor form `ε`. -/
def eps : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; -1, 0]

/-- Transpose with respect to the `SL(2,ℂ)`-invariant cap `ε` is the adjugate
(Clifford conjugation), the map that gives the Minkowski form: `ε Jᵀ ε⁻¹ = adj J`. -/
theorem eps_transpose_eq_adjugate (J : Matrix (Fin 2) (Fin 2) ℂ) :
    eps * Jᵀ * (-eps) = J.adjugate := by
  rw [Matrix.adjugate_fin_two]
  ext i j; fin_cases i <;> fin_cases j <;>
    (simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, Matrix.conjTranspose_apply, Matrix.neg_apply, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.smul_apply, Matrix.one_apply, eps]; simp)

/-- `tr (J Jᵀ)` is not a norm: it vanishes on a nonzero `J`. -/
theorem trace_mul_transpose_not_definite :
    ∃ J : Matrix (Fin 2) (Fin 2) ℂ, J ≠ 0 ∧ (J * Jᵀ).trace = 0 := by
  refine ⟨!![1, I; 0, 0], ?_, ?_⟩
  · intro h
    have := congrFun (congrFun h 0) 0
    simp at this
  · rw [Matrix.trace_fin_two]; simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, Matrix.conjTranspose_apply, Matrix.neg_apply, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.smul_apply, Matrix.one_apply, eps]; simp

/-- `tr (J J†)` is a norm: it vanishes only at `J = 0`. -/
theorem trace_mul_conjTranspose_eq_zero_iff (J : Matrix (Fin 2) (Fin 2) ℂ) :
    (J * Jᴴ).trace = 0 ↔ J = 0 := by
  constructor
  · intro h
    have h' : (Jᴴ * J).trace = 0 := by rw [Matrix.trace_mul_comm]; exact h
    exact Matrix.trace_conjTranspose_mul_self_eq_zero_iff.mp h'
  · rintro rfl; simp

/-- `J Jᵀ` sees the `U(1)` phase: the phase `i` flips its sign. -/
theorem transpose_closure_sees_phase :
    ((I • (1 : Matrix (Fin 2) (Fin 2) ℂ)) * (I • (1 : Matrix (Fin 2) (Fin 2) ℂ))ᵀ)
      = -1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp

/-- `J J†` does not see any phase. -/
theorem conjTranspose_closure_phase_blind (J : Matrix (Fin 2) (Fin 2) ℂ) (θ : ℝ) :
    (exp (θ * I) • J) * (exp (θ * I) • J)ᴴ = J * Jᴴ := by
  rw [Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  have : exp (θ * I) * star (exp (θ * I)) = 1 := by
    rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq,
      Complex.norm_exp_ofReal_mul_I]
    simp
  rw [this, one_smul]

/-- `J Jᵀ` need not be Hermitian, so it has no place in the Hermitian slice
(the Minkowski vectors). -/
theorem transpose_closure_not_hermitian :
    ∃ J : Matrix (Fin 2) (Fin 2) ℂ, ¬ (J * Jᵀ).IsHermitian := by
  refine ⟨!![1, 0; I, 0], ?_⟩
  intro h
  have := congrFun (congrFun h 0) 1
  simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, Matrix.conjTranspose_apply, Matrix.neg_apply, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.smul_apply, Matrix.one_apply, eps] at this
  have h2 := congrArg Complex.im this
  simp at h2
  norm_num at h2

/-- The transpose is not natural for a unitary change of basis:
`(U J U†)ᵀ ≠ U Jᵀ U†` for some unitary `U`. The dagger is. -/
theorem transpose_not_unitary_natural :
    ∃ U J : Matrix (Fin 2) (Fin 2) ℂ, U ∈ Matrix.unitaryGroup (Fin 2) ℂ ∧
      (U * J * Uᴴ)ᵀ ≠ U * Jᵀ * Uᴴ := by
  refine ⟨!![1, 0; 0, I], !![0, 1; 0, 0], ?_, ?_⟩
  · rw [Matrix.mem_unitaryGroup_iff]
    ext i j; fin_cases i <;> fin_cases j <;> (simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, Matrix.conjTranspose_apply, Matrix.neg_apply, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.smul_apply, Matrix.one_apply, eps]; simp)
  · intro h
    have := congrFun (congrFun h 1) 0
    simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, Matrix.conjTranspose_apply, Matrix.neg_apply, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.empty_val', Matrix.cons_val_fin_one, Matrix.smul_apply, Matrix.one_apply, eps] at this
    have h2 := congrArg Complex.im this
    simp at h2
    norm_num at h2

theorem conjTranspose_unitary_natural (U J : Matrix (Fin 2) (Fin 2) ℂ) :
    (U * J * Uᴴ)ᴴ = U * Jᴴ * Uᴴ := by
  simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]

end CalChecks.Category.Transpose

#print axioms CalChecks.Category.Transpose.eps_transpose_eq_adjugate
#print axioms CalChecks.Category.Transpose.transpose_closure_not_hermitian
#print axioms CalChecks.Category.Transpose.conjTranspose_closure_phase_blind
#print axioms CalChecks.Category.Transpose.trace_mul_conjTranspose_eq_zero_iff
#print axioms CalChecks.Category.Transpose.transpose_not_unitary_natural
#print axioms CalChecks.Category.Transpose.trace_mul_transpose_not_definite
