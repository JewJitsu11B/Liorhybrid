/-
Matrix certificate checkers over any field with decidable equality (ℚ, ℚ(i), ...), and their
soundness theorems. Checkers are Booleans meant for `decide +kernel`; each soundness theorem turns
`check … = true` into a statement about Mathlib's `Matrix`.
-/
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.LinearAlgebra.Matrix.InvariantBasisNumber
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.RingTheory.FiniteType

namespace Custodes.Cert

open Matrix

variable {K : Type*} [Field K] [DecidableEq K] {n m p : ℕ}

/-- `A * B = C`. -/
def checkMul (A : Matrix (Fin n) (Fin m) K) (B : Matrix (Fin m) (Fin p) K)
    (C : Matrix (Fin n) (Fin p) K) : Bool := decide (A * B = C)

theorem checkMul_sound {A : Matrix (Fin n) (Fin m) K} {B : Matrix (Fin m) (Fin p) K}
    {C : Matrix (Fin n) (Fin p) K} (h : checkMul A B C = true) : A * B = C := of_decide_eq_true h

/-- `A x = b`. -/
def checkSol (A : Matrix (Fin n) (Fin m) K) (x : Fin m → K) (b : Fin n → K) : Bool :=
  decide (A *ᵥ x = b)

theorem checkSol_sound {A : Matrix (Fin n) (Fin m) K} {x : Fin m → K} {b : Fin n → K}
    (h : checkSol A x b = true) : A *ᵥ x = b := of_decide_eq_true h

/-- Solution with a left inverse `B` (`B * A = 1`): `x` solves `A x = b` and is the only solution. -/
def checkUniqueSol (A : Matrix (Fin n) (Fin m) K) (B : Matrix (Fin m) (Fin n) K) (x : Fin m → K)
    (b : Fin n → K) : Bool := decide (A *ᵥ x = b) && decide (B * A = 1)

theorem checkUniqueSol_sound {A : Matrix (Fin n) (Fin m) K} {B : Matrix (Fin m) (Fin n) K}
    {x : Fin m → K} {b : Fin n → K} (h : checkUniqueSol A B x b = true) :
    A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x := by
  simp only [checkUniqueSol, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hx, hBA⟩ := h
  refine ⟨hx, fun y hy => ?_⟩
  have := congrArg (B *ᵥ ·) (hy.trans hx.symm)
  simpa [mulVec_mulVec, hBA] using this

/-- Two-sided inverse: `A * B = 1`. For square matrices one side suffices. -/
def checkInv (A B : Matrix (Fin n) (Fin n) K) : Bool := decide (A * B = 1)

theorem checkInv_sound {A B : Matrix (Fin n) (Fin n) K} (h : checkInv A B = true) :
    A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det := by
  have hAB : A * B = 1 := of_decide_eq_true h
  have hBA : B * A = 1 := mul_eq_one_comm.mp hAB
  exact ⟨hAB, hBA, inv_eq_right_inv hAB, isUnit_det_of_right_inverse hAB⟩

/-- Determinant by direct evaluation (Leibniz formula; for small `n`). -/
def checkDet (A : Matrix (Fin n) (Fin n) K) (d : K) : Bool := decide (A.det = d)

theorem checkDet_sound {A : Matrix (Fin n) (Fin n) K} {d : K} (h : checkDet A d = true) :
    A.det = d := of_decide_eq_true h

/-- LU certificate: `A = L * U`, `L` unit lower triangular, `U` upper triangular, `d = ∏ Uᵢᵢ`.
Scales to large `n` where Leibniz does not. -/
def checkLU (A L U : Matrix (Fin n) (Fin n) K) (d : K) : Bool :=
  decide (A = L * U) && decide (∀ ij : Fin n × Fin n, ij.2 ≤ ij.1 ∨ L ij.1 ij.2 = 0) && decide (∀ i, L i i = 1) &&
    decide (∀ ij : Fin n × Fin n, ij.1 ≤ ij.2 ∨ U ij.1 ij.2 = 0) && decide (∏ i, U i i = d)

theorem checkLU_sound {A L U : Matrix (Fin n) (Fin n) K} {d : K} (h : checkLU A L U d = true) :
    A.det = d := by
  simp only [checkLU, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hA, hLlow⟩, hLdiag⟩, hUup⟩, hd⟩ := h
  have hL : L.det = 1 := by
    rw [det_of_isLowerTriangular (M := L) (fun i j hij => (hLlow (i, j)).resolve_left (not_le.mpr hij))]
    simp [hLdiag]
  have hU : U.det = ∏ i, U i i :=
    det_of_isUpperTriangular (M := U) (fun i j hij => (hUup (i, j)).resolve_left (not_le.mpr hij))
  rw [hA, det_mul, hL, hU, one_mul, hd]

/-- Singularity certificate: a nonzero kernel vector. -/
def checkKernel (A : Matrix (Fin n) (Fin n) K) (x : Fin n → K) : Bool :=
  decide (x ≠ 0) && decide (A *ᵥ x = 0)

theorem checkKernel_sound {A : Matrix (Fin n) (Fin n) K} {x : Fin n → K}
    (h : checkKernel A x = true) : x ≠ 0 ∧ A *ᵥ x = 0 ∧ A.det = 0 := by
  simp only [checkKernel, Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨h.1, h.2, ?_⟩
  by_contra hd
  have hu : IsUnit A := (isUnit_iff_isUnit_det A).mpr (isUnit_iff_ne_zero.mpr hd)
  have hinj := (mulVec_injective_iff_isUnit).mpr hu
  exact h.1 (hinj (h.2.trans (mulVec_zero A).symm))

/-- Trace. -/
def checkTrace (A : Matrix (Fin n) (Fin n) K) (t : K) : Bool := decide (A.trace = t)

theorem checkTrace_sound {A : Matrix (Fin n) (Fin n) K} {t : K} (h : checkTrace A t = true) :
    A.trace = t := of_decide_eq_true h

section Star
variable [StarRing K]

/-- Hermitian: `Aᴴ = A`. -/
def checkHermitian (A : Matrix (Fin n) (Fin n) K) : Bool := decide (Aᴴ = A)

theorem checkHermitian_sound {A : Matrix (Fin n) (Fin n) K} (h : checkHermitian A = true) :
    A.IsHermitian := of_decide_eq_true h

/-- Unitary: `A * Aᴴ = 1`. -/
def checkUnitary (A : Matrix (Fin n) (Fin n) K) : Bool := decide (A * Aᴴ = 1)

theorem checkUnitary_sound {A : Matrix (Fin n) (Fin n) K} (h : checkUnitary A = true) :
    A ∈ unitaryGroup (Fin n) K := by
  have h1 : A * Aᴴ = 1 := of_decide_eq_true h
  exact (mem_unitaryGroup_iff).mpr (by simpa [star_eq_conjTranspose] using h1)

end Star

end Custodes.Cert
