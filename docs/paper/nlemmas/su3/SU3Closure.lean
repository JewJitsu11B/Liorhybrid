import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Analysis.Complex.Basic
import Mathlib.Data.Complex.BigOperators

open Matrix Complex

namespace SU3Closure

/-- The normalized closure at the unit Bloch vector along +λ8 is diag(2/3, 2/3, −1/3):
    a unit Bloch vector that is not a state, so the qutrit Bloch body is not a ball. -/
def rhoPlus8 : Matrix (Fin 3) (Fin 3) ℚ := diagonal ![2/3, 2/3, -1/3]

theorem rhoPlus8_not_psd : ¬ rhoPlus8.PosSemidef := by
  intro h
  have := h.diag_nonneg (i := 2)
  simp [rhoPlus8] at this
  norm_num at this

/-- Rank-one carrier J = δ ∈ ℂ³: the diagonal of the closure δδ† is |δ_i|² (Born weight numerators,
    i.e. the moment map onto the trilemma simplex). -/
theorem rank_one_diag (δ : Fin 3 → ℂ) (i : Fin 3) :
    vecMulVec δ (star δ) i i = (normSq (δ i) : ℂ) := by
  simp [vecMulVec_apply, mul_conj]

/-- The trace of the rank-one closure is the total squared deficit. -/
theorem rank_one_trace (δ : Fin 3 → ℂ) :
    trace (vecMulVec δ (star δ)) = ((normSq (δ 0) + normSq (δ 1) + normSq (δ 2) : ℝ) : ℂ) := by
  simp [trace, vecMulVec_apply, mul_conj, Fin.sum_univ_three]

/-- Weyl group action: relabelling by a permutation σ ∈ S₃ permutes the diagonal (Born weights). -/
theorem weyl_permutes_diag (ρ : Matrix (Fin 3) (Fin 3) ℂ) (σ : Equiv.Perm (Fin 3)) (i : Fin 3) :
    (ρ.submatrix σ σ) i i = ρ (σ i) (σ i) := rfl

end SU3Closure

#print axioms SU3Closure.rhoPlus8_not_psd
#print axioms SU3Closure.rank_one_diag
#print axioms SU3Closure.rank_one_trace
#print axioms SU3Closure.weyl_permutes_diag
