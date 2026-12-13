import Physlib.Relativity.PauliMatrices.Basic
import Physlib.Relativity.MinkowskiMatrix
import Physlib.Particles.FlavorPhysics.CKMMatrix.Invariants
import CalChecks.StrongCP.Gluon
import CalChecks.StrongCP.Masses

/-!
# Strong CP: bridge to PhysLean

Cross-check of the physics objects of "Strong CP as a Property of the Algebraic Medium" (v17) against
PhysLean (package `Physlib`):

* Lemma 4.1 uses the Pauli matrices `σx, σy, σz` of `CalChecks.Basic`; they are PhysLean's
  `pauliMatrix (Sum.inr 0/1/2)` (`pauli_bridge`).
* Lemma 4.1 uses `η = diag(1,-1,-1,-1)` (`CalChecks.StrongCP.eta`); it is the diagonal of PhysLean's
  `minkowskiMatrix` in `3+1` dimensions, under `Fin 4 ≃ Fin 1 ⊕ Fin 3` (time first), and that matrix
  is diagonal (`eta_bridge`, `minkowski_offdiag`). Same signature convention (+,-,-,-).
* Lemma 5.3 uses `J = Im(V₁₂ V₂₃ conj V₁₃ conj V₂₂)` (text indices), proved in Lean equal to
  `jarlskog V`. PhysLean's complex Jarlskog invariant is `[V]us [V]cb conj [V]ub conj [V]cs`; its
  imaginary part is the paper's `J` for every CKM matrix (`jarlskog_bridge`). Same index convention.
-/

namespace CalChecks.StrongCP.PhysLeanBridge

open PauliMatrix Matrix ComplexConjugate

/-- The paper's Pauli matrices are PhysLean's. -/
theorem pauli_bridge :
    σx = pauliMatrix (Sum.inr 0) ∧ σy = pauliMatrix (Sum.inr 1) ∧ σz = pauliMatrix (Sum.inr 2) := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl

/-- Time-first identification `Fin 4 ≃ Fin 1 ⊕ Fin 3`. -/
def toSum (μ : Fin 4) : Fin 1 ⊕ Fin 3 := finSumFinEquiv.symm μ

/-- The paper's metric `η = diag(1,-1,-1,-1)` is the diagonal of PhysLean's Minkowski matrix. -/
theorem eta_bridge (μ : Fin 4) : eta μ = minkowskiMatrix (d := 3) (toSum μ) (toSum μ) := by
  fin_cases μ <;>
    simp [eta, toSum, minkowskiMatrix, LieAlgebra.Orthogonal.indefiniteDiagonal, finSumFinEquiv] <;>
    rfl

/-- PhysLean's Minkowski matrix is diagonal (so `η` above is the whole metric). -/
theorem minkowski_offdiag (μ ν : Fin 4) (h : μ ≠ ν) :
    minkowskiMatrix (d := 3) (toSum μ) (toSum ν) = 0 := by
  have h' : toSum μ ≠ toSum ν := fun e => h (finSumFinEquiv.symm.injective e)
  simp [minkowskiMatrix, LieAlgebra.Orthogonal.indefiniteDiagonal, Matrix.diagonal_apply_ne _ h']

/-- The paper's Jarlskog invariant is the imaginary part of PhysLean's complex Jarlskog invariant. -/
theorem jarlskog_bridge (V : CKMMatrix) :
    jarlskog V.1 = (Invariant.jarlskogℂCKM V).im := by
  rw [← jarlskog_eq_pdg (show Matrix.unitaryGroup (Fin 3) ℂ from V)]
  rfl

end CalChecks.StrongCP.PhysLeanBridge

#print axioms CalChecks.StrongCP.PhysLeanBridge.pauli_bridge
#print axioms CalChecks.StrongCP.PhysLeanBridge.eta_bridge
#print axioms CalChecks.StrongCP.PhysLeanBridge.minkowski_offdiag
#print axioms CalChecks.StrongCP.PhysLeanBridge.jarlskog_bridge
