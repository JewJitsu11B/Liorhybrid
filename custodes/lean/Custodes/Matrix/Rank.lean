import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Custodes.Matrix.Basic

/-! # Kernel-dimension (nullity / rank) certificates, and Hodge Betti numbers

`checkNullity A N P Q R` certifies `dim ker A = k` for `A : n × n` over a field:
* `A N = 0` and `P N = 1` (the `k` columns of `N` are independent vectors in `ker A`);
* `R (A Q) = 1` (the `r` columns of `A Q` are independent vectors in `range A`);
* `k + r = n`.
By rank–nullity `dim ker A = k` exactly. -/

namespace Custodes.Cert

open Matrix

variable {K : Type*} [Field K] [DecidableEq K] {n k r : ℕ}

def checkNullity (A : Matrix (Fin n) (Fin n) K) (N : Matrix (Fin n) (Fin k) K)
    (P : Matrix (Fin k) (Fin n) K) (Q : Matrix (Fin n) (Fin r) K) (R : Matrix (Fin r) (Fin n) K) :
    Bool :=
  decide (A * N = 0 ∧ P * N = 1 ∧ R * (A * Q) = 1 ∧ k + r = n)

lemma toLin'_injective_of_leftInv {m p : ℕ} {M : Matrix (Fin m) (Fin p) K}
    {L : Matrix (Fin p) (Fin m) K} (h : L * M = 1) : Function.Injective (toLin' M) := by
  intro x y hxy
  have := congrArg (toLin' L) hxy
  simpa [toLin'_apply, mulVec_mulVec, h] using this

theorem checkNullity_sound {A : Matrix (Fin n) (Fin n) K} {N : Matrix (Fin n) (Fin k) K}
    {P : Matrix (Fin k) (Fin n) K} {Q : Matrix (Fin n) (Fin r) K} {R : Matrix (Fin r) (Fin n) K}
    (h : checkNullity A N P Q R = true) :
    Module.finrank K (LinearMap.ker (toLin' A)) = k ∧
      Module.finrank K (LinearMap.range (toLin' A)) = r := by
  obtain ⟨hAN, hPN, hRAQ, hkr⟩ := of_decide_eq_true h
  -- `k ≤ dim ker A`
  have hk : k ≤ Module.finrank K (LinearMap.ker (toLin' A)) := by
    have hinj := toLin'_injective_of_leftInv hPN
    have hle : LinearMap.range (toLin' N) ≤ LinearMap.ker (toLin' A) := by
      rintro _ ⟨x, rfl⟩
      simp [LinearMap.mem_ker, toLin'_apply, mulVec_mulVec, hAN]
    calc k = Module.finrank K (Fin k → K) := (Module.finrank_fin_fun K).symm
      _ = Module.finrank K (LinearMap.range (toLin' N)) :=
          (LinearMap.finrank_range_of_inj hinj).symm
      _ ≤ _ := Submodule.finrank_mono hle
  -- `r ≤ dim range A`
  have hr : r ≤ Module.finrank K (LinearMap.range (toLin' A)) := by
    have hinj := toLin'_injective_of_leftInv hRAQ
    have hle : LinearMap.range (toLin' (A * Q)) ≤ LinearMap.range (toLin' A) := by
      rintro _ ⟨x, rfl⟩
      exact ⟨Q *ᵥ x, by simp [toLin'_apply, mulVec_mulVec]⟩
    calc r = Module.finrank K (Fin r → K) := (Module.finrank_fin_fun K).symm
      _ = Module.finrank K (LinearMap.range (toLin' (A * Q))) :=
          (LinearMap.finrank_range_of_inj hinj).symm
      _ ≤ _ := Submodule.finrank_mono hle
  have hrn := LinearMap.finrank_range_add_finrank_ker (toLin' A)
  rw [Module.finrank_fin_fun] at hrn
  omega

end Custodes.Cert
