import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Quotient.Basic
import Mathlib.LinearAlgebra.Isomorphisms
-- Challenge definitions from Custodes.Matrix.CohomZ (bootstrapped from the library by tools/challenge_bootstrap.py;
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt).
section

/-! # Integer cohomology of a cochain complex from splitting certificates

For integer matrices `B : ℤᵖ → ℤⁿ` (the coboundary into degree `k`) and `A : ℤⁿ → ℤᵐ` (the coboundary
out of degree `k`), the degree-`k` cohomology is `ker A ⧸ range B`, taken inside `ker A`
(`Cohom A B`).

* `ker_le_range_of_split`: an identity `R A = 1 + B L` over `ℤ` gives `ker A ≤ range B`, so with
  `A B = 0` the cohomology vanishes (`ker_eq_range_of_split`).
* `cohom_equiv_int`: an integer cocycle `x`, an integer cycle `z` (`zᵀ B = 0`) with `z · x = 1`, and an
  identity `R A = 1 + B L + r zᵀ` give `Cohom A B ≃ ℤ`, the isomorphism being `[y] ↦ z · y`; so `[x]`
  generates.

No Smith form is needed: the identities are checked by matrix multiplication. -/

namespace Custodes.Cert

open Matrix

variable {m n p : ℕ}

/-- `ker A ⧸ range B`, inside `ker A`. -/
abbrev Cohom (A : Matrix (Fin m) (Fin n) ℤ) (B : Matrix (Fin n) (Fin p) ℤ) : Type :=
  ↥(LinearMap.ker (toLin' A)) ⧸ (LinearMap.range (toLin' B)).comap (LinearMap.ker (toLin' A)).subtype

lemma ker_le_range_of_split {A : Matrix (Fin m) (Fin n) ℤ} {B : Matrix (Fin n) (Fin p) ℤ}
    (R : Matrix (Fin n) (Fin m) ℤ) (L : Matrix (Fin p) (Fin n) ℤ) (h : R * A = 1 + B * L) :
    LinearMap.ker (toLin' A) ≤ LinearMap.range (toLin' B) := sorry
lemma ker_eq_range_of_split {A : Matrix (Fin m) (Fin n) ℤ} {B : Matrix (Fin n) (Fin p) ℤ}
    (hAB : A * B = 0) (R : Matrix (Fin n) (Fin m) ℤ) (L : Matrix (Fin p) (Fin n) ℤ)
    (h : R * A = 1 + B * L) : LinearMap.ker (toLin' A) = LinearMap.range (toLin' B) := sorry
/-- Pairing with `z`, on `ker A`. -/
def pairing (A : Matrix (Fin m) (Fin n) ℤ) (z : Fin n → ℤ) :
    ↥(LinearMap.ker (toLin' A)) →ₗ[ℤ] ℤ where
  toFun y := z ⬝ᵥ (y : Fin n → ℤ)
  map_add' a b := by simp [dotProduct_add]
  map_smul' c a := by
    simp only [Submodule.coe_smul, dotProduct_smul, smul_eq_mul, RingHom.id_apply]

lemma cohom_equiv_int {A : Matrix (Fin m) (Fin n) ℤ} {B : Matrix (Fin n) (Fin p) ℤ}
    {z x : Fin n → ℤ} (hz : z ᵥ* B = 0) (hx : A *ᵥ x = 0) (hxz : z ⬝ᵥ x = 1)
    (R : Matrix (Fin n) (Fin m) ℤ) (L : Matrix (Fin p) (Fin n) ℤ) (r : Fin n → ℤ)
    (h : R * A = 1 + B * L + vecMulVec r z) :
    ∃ e : Cohom A B ≃ₗ[ℤ] ℤ, ∀ y : ↥(LinearMap.ker (toLin' A)),
      e (Submodule.Quotient.mk y) = z ⬝ᵥ (y : Fin n → ℤ) := sorry
end Custodes.Cert
end
