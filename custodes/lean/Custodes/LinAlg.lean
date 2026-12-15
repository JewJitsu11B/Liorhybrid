/-
Exact linear-algebra certificate checkers over ℚ, with soundness theorems.
Checkers are meant to be run with `decide +kernel`, so acceptance is a kernel-checked proof
and adds no axioms beyond propext, Classical.choice, Quot.sound.
-/
import Mathlib.Data.Matrix.Basic

namespace Custodes.LinAlg

/-- Checker: `A x = b`, entrywise, over ℚ. -/
def checkSol {n : ℕ} (A : Fin n → Fin n → ℚ) (x b : Fin n → ℚ) : Bool :=
  decide (∀ i, (∑ j, A i j * x j) = b i)

theorem checkSol_sound {n : ℕ} (A : Matrix (Fin n) (Fin n) ℚ) (x b : Fin n → ℚ)
    (h : checkSol A x b = true) : A.mulVec x = b := by
  funext i
  have := of_decide_eq_true h
  simpa [Matrix.mulVec, dotProduct] using this i

/-- Checker: `B * A = 1`. -/
def checkLeftInv {n : ℕ} (B A : Matrix (Fin n) (Fin n) ℚ) : Bool := decide (B * A = 1)

theorem checkLeftInv_sound {n : ℕ} (B A : Matrix (Fin n) (Fin n) ℚ)
    (h : checkLeftInv B A = true) : B * A = 1 := of_decide_eq_true h

/-- A left inverse makes solutions unique. -/
theorem leftInv_unique {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℚ) (hBA : B * A = 1)
    (x y : Fin n → ℚ) (hx : A.mulVec x = A.mulVec y) : x = y := by
  have := congrArg B.mulVec hx
  simpa [Matrix.mulVec_mulVec, hBA] using this

end Custodes.LinAlg
