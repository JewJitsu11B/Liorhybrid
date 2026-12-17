import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.LinearAlgebra.Matrix.InvariantBasisNumber
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.RingTheory.FiniteType
-- Challenge definitions from Custodes.Matrix.Basic (bootstrapped from the library by tools/challenge_bootstrap.py;
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt).
section
/-
Matrix certificate checkers over any field with decidable equality (ℚ, ℚ(i), ...), and their
soundness theorems. Checkers are Booleans meant for `decide +kernel`; each soundness theorem turns
`check … = true` into a statement about Mathlib's `Matrix`.
-/

namespace Custodes.Cert

open Matrix

variable {K : Type*} [Field K] [DecidableEq K] {n m p : ℕ}

/-- `A * B = C`. -/
def checkMul (A : Matrix (Fin n) (Fin m) K) (B : Matrix (Fin m) (Fin p) K)
    (C : Matrix (Fin n) (Fin p) K) : Bool := decide (A * B = C)

lemma checkMul_sound {A : Matrix (Fin n) (Fin m) K} {B : Matrix (Fin m) (Fin p) K}
    {C : Matrix (Fin n) (Fin p) K} (h : checkMul A B C = true) : A * B = C := sorry
/-- `A x = b`. -/
def checkSol (A : Matrix (Fin n) (Fin m) K) (x : Fin m → K) (b : Fin n → K) : Bool :=
  decide (A *ᵥ x = b)

lemma checkSol_sound {A : Matrix (Fin n) (Fin m) K} {x : Fin m → K} {b : Fin n → K}
    (h : checkSol A x b = true) : A *ᵥ x = b := sorry
/-- Solution with a left inverse `B` (`B * A = 1`): `x` solves `A x = b` and is the only solution. -/
def checkUniqueSol (A : Matrix (Fin n) (Fin m) K) (B : Matrix (Fin m) (Fin n) K) (x : Fin m → K)
    (b : Fin n → K) : Bool := decide (A *ᵥ x = b) && decide (B * A = 1)

lemma checkUniqueSol_sound {A : Matrix (Fin n) (Fin m) K} {B : Matrix (Fin m) (Fin n) K}
    {x : Fin m → K} {b : Fin n → K} (h : checkUniqueSol A B x b = true) :
    A *ᵥ x = b ∧ ∀ y, A *ᵥ y = b → y = x := sorry
/-- Two-sided inverse: `A * B = 1`. For square matrices one side suffices. -/
def checkInv (A B : Matrix (Fin n) (Fin n) K) : Bool := decide (A * B = 1)

lemma checkInv_sound {A B : Matrix (Fin n) (Fin n) K} (h : checkInv A B = true) :
    A * B = 1 ∧ B * A = 1 ∧ A⁻¹ = B ∧ IsUnit A.det := sorry
/-- Determinant by direct evaluation (Leibniz formula; for small `n`). -/
def checkDet (A : Matrix (Fin n) (Fin n) K) (d : K) : Bool := decide (A.det = d)

lemma checkDet_sound {A : Matrix (Fin n) (Fin n) K} {d : K} (h : checkDet A d = true) :
    A.det = d := sorry
/-- LU certificate: `A = L * U`, `L` unit lower triangular, `U` upper triangular, `d = ∏ Uᵢᵢ`.
Scales to large `n` where Leibniz does not. -/
def checkLU (A L U : Matrix (Fin n) (Fin n) K) (d : K) : Bool :=
  decide (A = L * U) && decide (∀ ij : Fin n × Fin n, ij.2 ≤ ij.1 ∨ L ij.1 ij.2 = 0) && decide (∀ i, L i i = 1) &&
    decide (∀ ij : Fin n × Fin n, ij.1 ≤ ij.2 ∨ U ij.1 ij.2 = 0) && decide (∏ i, U i i = d)

lemma checkLU_sound {A L U : Matrix (Fin n) (Fin n) K} {d : K} (h : checkLU A L U d = true) :
    A.det = d := sorry
/-- Singularity certificate: a nonzero kernel vector. -/
def checkKernel (A : Matrix (Fin n) (Fin n) K) (x : Fin n → K) : Bool :=
  decide (x ≠ 0) && decide (A *ᵥ x = 0)

lemma checkKernel_sound {A : Matrix (Fin n) (Fin n) K} {x : Fin n → K}
    (h : checkKernel A x = true) : x ≠ 0 ∧ A *ᵥ x = 0 ∧ A.det = 0 := sorry
/-- Trace. -/
def checkTrace (A : Matrix (Fin n) (Fin n) K) (t : K) : Bool := decide (A.trace = t)

lemma checkTrace_sound {A : Matrix (Fin n) (Fin n) K} {t : K} (h : checkTrace A t = true) :
    A.trace = t := sorry
section Star
variable [StarRing K]

/-- Hermitian: `Aᴴ = A`. -/
def checkHermitian (A : Matrix (Fin n) (Fin n) K) : Bool := decide (Aᴴ = A)

lemma checkHermitian_sound {A : Matrix (Fin n) (Fin n) K} (h : checkHermitian A = true) :
    A.IsHermitian := sorry
/-- Unitary: `A * Aᴴ = 1`. -/
def checkUnitary (A : Matrix (Fin n) (Fin n) K) : Bool := decide (A * Aᴴ = 1)

lemma checkUnitary_sound {A : Matrix (Fin n) (Fin n) K} (h : checkUnitary A = true) :
    A ∈ unitaryGroup (Fin n) K := sorry
end Star

end Custodes.Cert
end
