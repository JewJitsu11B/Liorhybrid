import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Challenge.Custodes_Matrix_Rank
-- Challenge definitions mirroring Custodes.Algebra.Gluing, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # Local-to-global gluing, certified

A finite cover `{U_i}` with its overlaps `U_ij` and triple overlaps `U_ijk` gives the Čech cochain
complex `C⁰ →δ₀ C¹ →δ₁ C²` (constant coefficients in a field `K`; `δ₀ t` on `U_ij` is `t_j - t_i`).

The gluing problem: local solutions `s_i` on `U_i` differ on overlaps by `c_ij`. They can be
corrected by constants `t_i` so that they agree on every overlap iff `c = δ₀ t`. A discrepancy that is
consistent on every triple overlap is a cocycle, `δ₁ c = 0`.

* `glue_iff`: every cocycle can be glued away iff `dim ker δ₁ = dim range δ₀`, i.e. `Ȟ¹ = 0`.
* `glue_of_checkGlue`: the right-hand side, certified by exact witnesses checked by the kernel.
* `obstructed_of_check`: a cocycle that cannot be glued away, certified by a dual vector `y` with
  `yᵀ δ₀ = 0` and `y ⬝ c ≠ 0`.

No floating point and no tolerance enter: each `check…` is a `Bool` decided by the kernel. -/

namespace Custodes.Gluing

open Matrix Module

variable {K : Type*} [Field K] [DecidableEq K] {n0 n1 n2 m n k r : ℕ}

/-- `δ₁ δ₀ = 0`. -/
def checkChain (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K) : Bool :=
  decide (d1 * d0 = 0)

lemma checkChain_sound {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (h : checkChain d0 d1 = true) : d1 * d0 = 0 := sorry
/-- Rectangular kernel-dimension certificate for `A : m × n`: the `k` columns of `N` are independent
vectors in `ker A` (`A N = 0`, `P N = 1`), the `r` columns of `A Q` are independent vectors in
`range A` (`R (A Q) = 1`), and `k + r = n`. -/
def checkKer (A : Matrix (Fin m) (Fin n) K) (N : Matrix (Fin n) (Fin k) K)
    (P : Matrix (Fin k) (Fin n) K) (Q : Matrix (Fin n) (Fin r) K) (R : Matrix (Fin r) (Fin m) K) :
    Bool :=
  decide (A * N = 0 ∧ P * N = 1 ∧ R * (A * Q) = 1 ∧ k + r = n)

lemma checkKer_sound {A : Matrix (Fin m) (Fin n) K} {N : Matrix (Fin n) (Fin k) K}
    {P : Matrix (Fin k) (Fin n) K} {Q : Matrix (Fin n) (Fin r) K} {R : Matrix (Fin r) (Fin m) K}
    (h : checkKer A N P Q R = true) :
    finrank K (LinearMap.ker (toLin' A)) = k ∧ finrank K (LinearMap.range (toLin' A)) = r := sorry
omit [DecidableEq K] in
/-- Coboundaries are cocycles. -/
lemma range_le_ker {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) : LinearMap.range (toLin' d0) ≤ LinearMap.ker (toLin' d1) := sorry
omit [DecidableEq K] in
/-- **Gluing criterion.** For a cochain complex (`δ₁ δ₀ = 0`), every cocycle is a coboundary iff
`dim ker δ₁ = dim range δ₀`, i.e. iff `Ȟ¹ = ker δ₁ / range δ₀` vanishes. -/
lemma glue_iff {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) :
    (∀ c : Fin n1 → K, d1 *ᵥ c = 0 → ∃ t : Fin n0 → K, d0 *ᵥ t = c) ↔
      finrank K (LinearMap.ker (toLin' d1)) = finrank K (LinearMap.range (toLin' d0)) := sorry
/-- Certificate that `Ȟ¹ = 0`: the chain condition, a kernel certificate for `δ₁` with `k` kernel
vectors, a rank certificate for `δ₀` with `r` range vectors, and `k = r`. -/
def checkGlue {k1 r1 k0 r0 : ℕ} (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
    (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
    (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
    (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K) : Bool :=
  checkChain d0 d1 && checkKer d1 N1 P1 Q1 R1 && checkKer d0 N0 P0 Q0 R0 && decide (k1 = r0)

/-- **Certified gluing.** If the certificate checks, every cocycle is a coboundary. -/
lemma glue_of_checkGlue {k1 r1 k0 r0 : ℕ} {d0 : Matrix (Fin n1) (Fin n0) K}
    {d1 : Matrix (Fin n2) (Fin n1) K}
    {N1 : Matrix (Fin n1) (Fin k1) K} {P1 : Matrix (Fin k1) (Fin n1) K}
    {Q1 : Matrix (Fin n1) (Fin r1) K} {R1 : Matrix (Fin r1) (Fin n2) K}
    {N0 : Matrix (Fin n0) (Fin k0) K} {P0 : Matrix (Fin k0) (Fin n0) K}
    {Q0 : Matrix (Fin n0) (Fin r0) K} {R0 : Matrix (Fin r0) (Fin n1) K}
    (h : checkGlue d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 = true)
    (c : Fin n1 → K) (hc : d1 *ᵥ c = 0) : ∃ t : Fin n0 → K, d0 *ᵥ t = c := sorry
/-- Certificate of an obstruction: `c` is a cocycle, `y` annihilates every coboundary
(`yᵀ δ₀ = 0`), and `y ⬝ c ≠ 0`. -/
def checkObstruction (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (y c : Fin n1 → K) : Bool :=
  decide (d1 *ᵥ c = 0 ∧ y ᵥ* d0 = 0 ∧ y ⬝ᵥ c ≠ 0)

/-- **Certified obstruction.** `c` is a cocycle that no choice of local corrections removes. -/
lemma obstructed_of_check_challenge_stmt {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    {y c : Fin n1 → K} (h : checkObstruction d0 d1 y c = true) :
    d1 *ᵥ c = 0 ∧ ¬ ∃ t : Fin n0 → K, d0 *ᵥ t = c := sorry
/-! ### The first cohomology group itself -/

/-- `Ȟ¹ = ker δ₁ ⧸ range δ₀`, as a quotient of the cocycle space by the coboundaries inside it. -/
abbrev H1 (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K) :=
  LinearMap.ker (toLin' d1) ⧸
    (LinearMap.range (toLin' d0)).comap (LinearMap.ker (toLin' d1)).subtype

omit [DecidableEq K] in
lemma finrank_H1_add {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) :
    finrank K (H1 d0 d1) + finrank K (LinearMap.range (toLin' d0)) =
      finrank K (LinearMap.ker (toLin' d1)) := sorry
omit [DecidableEq K] in
/-- Every cocycle glues iff `Ȟ¹ = 0`. -/
lemma glue_iff_H1_challenge_stmt {d0 : Matrix (Fin n1) (Fin n0) K} {d1 : Matrix (Fin n2) (Fin n1) K}
    (hc : d1 * d0 = 0) :
    (∀ c : Fin n1 → K, d1 *ᵥ c = 0 → ∃ t : Fin n0 → K, d0 *ᵥ t = c) ↔ finrank K (H1 d0 d1) = 0 := sorry
/-- Certificate of `dim Ȟ¹ = k1 - r0`: the chain condition and kernel/rank certificates for `δ₁`
and `δ₀`. -/
def checkH1 {k1 r1 k0 r0 : ℕ} (d0 : Matrix (Fin n1) (Fin n0) K) (d1 : Matrix (Fin n2) (Fin n1) K)
    (N1 : Matrix (Fin n1) (Fin k1) K) (P1 : Matrix (Fin k1) (Fin n1) K)
    (Q1 : Matrix (Fin n1) (Fin r1) K) (R1 : Matrix (Fin r1) (Fin n2) K)
    (N0 : Matrix (Fin n0) (Fin k0) K) (P0 : Matrix (Fin k0) (Fin n0) K)
    (Q0 : Matrix (Fin n0) (Fin r0) K) (R0 : Matrix (Fin r0) (Fin n1) K) : Bool :=
  checkChain d0 d1 && checkKer d1 N1 P1 Q1 R1 && checkKer d0 N0 P0 Q0 R0

/-- **Certified first Betti number.** -/
lemma finrank_H1_of_check_challenge_stmt {k1 r1 k0 r0 : ℕ} {d0 : Matrix (Fin n1) (Fin n0) K}
    {d1 : Matrix (Fin n2) (Fin n1) K}
    {N1 : Matrix (Fin n1) (Fin k1) K} {P1 : Matrix (Fin k1) (Fin n1) K}
    {Q1 : Matrix (Fin n1) (Fin r1) K} {R1 : Matrix (Fin r1) (Fin n2) K}
    {N0 : Matrix (Fin n0) (Fin k0) K} {P0 : Matrix (Fin k0) (Fin n0) K}
    {Q0 : Matrix (Fin n0) (Fin r0) K} {R0 : Matrix (Fin r0) (Fin n1) K}
    (h : checkH1 d0 d1 N1 P1 Q1 R1 N0 P0 Q0 R0 = true) :
    finrank K (H1 d0 d1) = k1 - r0 := sorry
end Custodes.Gluing
