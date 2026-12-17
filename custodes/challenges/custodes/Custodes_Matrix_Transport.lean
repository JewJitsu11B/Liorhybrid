import Mathlib.Analysis.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.PosDef
import Challenge.Custodes_Scalar_QI
import Challenge.Custodes_Matrix_Basic
-- Challenge definitions mirroring Custodes.Matrix.Transport, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.
/-
Transport of certificates checked over exact fields to the fields the mathematics lives in:
ℚ(i) → ℂ along `QI.toC`, and ℚ → ℝ along the cast. Includes positive definiteness from an
LDL† certificate.
-/

namespace Custodes.Cert

open Matrix
open scoped ComplexOrder

noncomputable section

variable {n m p : ℕ}

/-- Entrywise image of a ℚ(i) matrix in ℂ. -/
abbrev toCM {m n : Type*} (A : Matrix m n QI) : Matrix m n ℂ := A.map QI.toC

lemma toCM_mul (A : Matrix (Fin n) (Fin m) QI) (B : Matrix (Fin m) (Fin p) QI) :
    toCM (A * B) = toCM A * toCM B := sorry
lemma toCM_one : toCM (1 : Matrix (Fin n) (Fin n) QI) = 1 := sorry
lemma toCM_conjTranspose (A : Matrix (Fin n) (Fin m) QI) : toCM Aᴴ = (toCM A)ᴴ := sorry
lemma toCM_det (A : Matrix (Fin n) (Fin n) QI) : (toCM A).det = QI.toC A.det := sorry
lemma toCM_trace (A : Matrix (Fin n) (Fin n) QI) : (toCM A).trace = QI.toC A.trace := sorry
lemma toCM_mulVec (A : Matrix (Fin n) (Fin m) QI) (x : Fin m → QI) :
    toCM A *ᵥ (QI.toC ∘ x) = QI.toC ∘ (A *ᵥ x) := sorry
lemma toCM_injective : Function.Injective (toCM : Matrix (Fin n) (Fin m) QI → _) := sorry
/-! ### Certificates over ℚ(i), read in ℂ -/

lemma mul_C {A : Matrix (Fin n) (Fin m) QI} {B : Matrix (Fin m) (Fin p) QI}
    {C : Matrix (Fin n) (Fin p) QI} (h : checkMul A B C = true) : toCM A * toCM B = toCM C := sorry
lemma hermitian_C {A : Matrix (Fin n) (Fin n) QI} (h : checkHermitian A = true) :
    (toCM A).IsHermitian := sorry
lemma unitary_C {A : Matrix (Fin n) (Fin n) QI} (h : checkUnitary A = true) :
    toCM A ∈ unitaryGroup (Fin n) ℂ := sorry
lemma det_C {A : Matrix (Fin n) (Fin n) QI} {d : QI} (h : checkDet A d = true) :
    (toCM A).det = QI.toC d := sorry
lemma detLU_C {A L U : Matrix (Fin n) (Fin n) QI} {d : QI} (h : checkLU A L U d = true) :
    (toCM A).det = QI.toC d := sorry
lemma inv_C {A B : Matrix (Fin n) (Fin n) QI} (h : checkInv A B = true) :
    (toCM A)⁻¹ = toCM B := sorry
lemma uniqueSol_C {A : Matrix (Fin n) (Fin m) QI} {B : Matrix (Fin m) (Fin n) QI}
    {x : Fin m → QI} {b : Fin n → QI} (h : checkUniqueSol A B x b = true) :
    toCM A *ᵥ (QI.toC ∘ x) = QI.toC ∘ b ∧
      ∀ y : Fin m → ℂ, toCM A *ᵥ y = QI.toC ∘ b → y = QI.toC ∘ x := sorry
/-! ### Positive definiteness from LDL† -/

/-- LDL† certificate: `A = L * diagonal d * Lᴴ` with `L` unit lower triangular. -/
def checkLDL {K : Type*} [Field K] [DecidableEq K] [StarRing K]
    (A L : Matrix (Fin n) (Fin n) K) (d : Fin n → K) : Bool :=
  decide (A = L * diagonal d * Lᴴ) && decide (∀ ij : Fin n × Fin n, ij.2 ≤ ij.1 ∨ L ij.1 ij.2 = 0)
    && decide (∀ i, L i i = 1)

/-- Generic: if the image of an LDL† certificate under a star-ring hom into `𝕜` has positive
pivots, the image of `A` is positive definite. -/
lemma posDef_of_LDL {K 𝕜 : Type*} [Field K] [DecidableEq K] [StarRing K] [RCLike 𝕜]
    (f : K →+* 𝕜) (hf : ∀ a, f (star a) = star (f a))
    {A L : Matrix (Fin n) (Fin n) K} {d : Fin n → K} (h : checkLDL A L d = true)
    (hd : ∀ i, 0 < f (d i)) : (A.map f).PosDef := sorry
/-- Over ℚ(i), read in ℂ: pivots must be real and positive. -/
def checkLDL_QI (A L : Matrix (Fin n) (Fin n) QI) (d : Fin n → QI) : Bool :=
  checkLDL A L d && decide (∀ i, (d i).im = 0 ∧ 0 < (d i).re)

lemma posDef_C {A L : Matrix (Fin n) (Fin n) QI} {d : Fin n → QI}
    (h : checkLDL_QI A L d = true) : (toCM A).PosDef := sorry
/-- Over ℚ, read in ℝ. -/
def checkLDL_Q (A L : Matrix (Fin n) (Fin n) ℚ) (d : Fin n → ℚ) : Bool :=
  checkLDL A L d && decide (∀ i, 0 < d i)

lemma posDef_R {A L : Matrix (Fin n) (Fin n) ℚ} {d : Fin n → ℚ}
    (h : checkLDL_Q A L d = true) : (A.map (Rat.cast : ℚ → ℝ)).PosDef := sorry
end

end Custodes.Cert
