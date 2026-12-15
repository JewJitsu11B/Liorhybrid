import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Quotient.Basic
import Mathlib.LinearAlgebra.Isomorphisms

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

theorem ker_le_range_of_split {A : Matrix (Fin m) (Fin n) ℤ} {B : Matrix (Fin n) (Fin p) ℤ}
    (R : Matrix (Fin n) (Fin m) ℤ) (L : Matrix (Fin p) (Fin n) ℤ) (h : R * A = 1 + B * L) :
    LinearMap.ker (toLin' A) ≤ LinearMap.range (toLin' B) := by
  intro y hy
  rw [LinearMap.mem_ker, toLin'_apply] at hy
  refine ⟨-(L *ᵥ y), ?_⟩
  have e := congrArg (· *ᵥ y) h
  simp only [← mulVec_mulVec, hy, mulVec_zero, add_mulVec, one_mulVec] at e
  rw [toLin'_apply, mulVec_neg]
  exact (eq_neg_of_add_eq_zero_left e.symm).symm

theorem ker_eq_range_of_split {A : Matrix (Fin m) (Fin n) ℤ} {B : Matrix (Fin n) (Fin p) ℤ}
    (hAB : A * B = 0) (R : Matrix (Fin n) (Fin m) ℤ) (L : Matrix (Fin p) (Fin n) ℤ)
    (h : R * A = 1 + B * L) : LinearMap.ker (toLin' A) = LinearMap.range (toLin' B) := by
  refine le_antisymm (ker_le_range_of_split R L h) ?_
  rintro _ ⟨w, rfl⟩
  rw [LinearMap.mem_ker, toLin'_apply, toLin'_apply, mulVec_mulVec, hAB, zero_mulVec]

/-- Pairing with `z`, on `ker A`. -/
def pairing (A : Matrix (Fin m) (Fin n) ℤ) (z : Fin n → ℤ) :
    ↥(LinearMap.ker (toLin' A)) →ₗ[ℤ] ℤ where
  toFun y := z ⬝ᵥ (y : Fin n → ℤ)
  map_add' a b := by simp [dotProduct_add]
  map_smul' c a := by
    simp only [Submodule.coe_smul, dotProduct_smul, smul_eq_mul, RingHom.id_apply]

theorem cohom_equiv_int {A : Matrix (Fin m) (Fin n) ℤ} {B : Matrix (Fin n) (Fin p) ℤ}
    {z x : Fin n → ℤ} (hz : z ᵥ* B = 0) (hx : A *ᵥ x = 0) (hxz : z ⬝ᵥ x = 1)
    (R : Matrix (Fin n) (Fin m) ℤ) (L : Matrix (Fin p) (Fin n) ℤ) (r : Fin n → ℤ)
    (h : R * A = 1 + B * L + vecMulVec r z) :
    ∃ e : Cohom A B ≃ₗ[ℤ] ℤ, ∀ y : ↥(LinearMap.ker (toLin' A)),
      e (Submodule.Quotient.mk y) = z ⬝ᵥ (y : Fin n → ℤ) := by
  have hker : LinearMap.ker (pairing A z) =
      (LinearMap.range (toLin' B)).comap (LinearMap.ker (toLin' A)).subtype := by
    ext ⟨y, hy⟩
    rw [LinearMap.mem_ker, LinearMap.mem_ker, toLin'_apply] at *
    simp only [Submodule.mem_comap, Submodule.coe_subtype, pairing, LinearMap.coe_mk,
      AddHom.coe_mk]
    constructor
    · intro hzy
      refine ⟨-(L *ᵥ y), ?_⟩
      have e := congrArg (· *ᵥ y) h
      simp only [← mulVec_mulVec, hy, mulVec_zero, add_mulVec, one_mulVec] at e
      have hv : vecMulVec r z *ᵥ y = (z ⬝ᵥ y) • r := by
        funext i
        simp [vecMulVec, mulVec, dotProduct, Finset.mul_sum, mul_comm, mul_left_comm]
      rw [hv, hzy, zero_smul, add_zero] at e
      rw [toLin'_apply, mulVec_neg]
      exact (eq_neg_of_add_eq_zero_left e.symm).symm
    · rintro ⟨w, hw⟩
      rw [toLin'_apply] at hw
      rw [← hw, dotProduct_mulVec, hz, zero_dotProduct]
  have hsurj : Function.Surjective (pairing A z) := by
    intro k
    refine ⟨k • ⟨x, by rw [LinearMap.mem_ker, toLin'_apply, hx]⟩, ?_⟩
    simp only [pairing, LinearMap.coe_mk, AddHom.coe_mk, Submodule.coe_smul, dotProduct_smul,
      smul_eq_mul, hxz, mul_one]
  refine ⟨(Submodule.quotEquivOfEq _ _ hker.symm).trans
    ((pairing A z).quotKerEquivOfSurjective hsurj), fun y => ?_⟩
  rw [LinearEquiv.trans_apply, Submodule.quotEquivOfEq_mk,
    LinearMap.quotKerEquivOfSurjective_apply_mk]
  rfl

end Custodes.Cert
