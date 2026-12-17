import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Challenge.Custodes_Matrix_Basic
-- Challenge definitions mirroring Custodes.Matrix.Rank, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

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
    {L : Matrix (Fin p) (Fin m) K} (h : L * M = 1) : Function.Injective (toLin' M) := sorry
lemma checkNullity_sound {A : Matrix (Fin n) (Fin n) K} {N : Matrix (Fin n) (Fin k) K}
    {P : Matrix (Fin k) (Fin n) K} {Q : Matrix (Fin n) (Fin r) K} {R : Matrix (Fin r) (Fin n) K}
    (h : checkNullity A N P Q R = true) :
    Module.finrank K (LinearMap.ker (toLin' A)) = k ∧
      Module.finrank K (LinearMap.range (toLin' A)) = r := sorry
end Custodes.Cert
