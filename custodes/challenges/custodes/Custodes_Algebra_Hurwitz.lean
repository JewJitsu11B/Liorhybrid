import Challenge.Custodes_Algebra_Octonion
-- Challenge definitions mirroring Custodes.Algebra.Hurwitz, bootstrapped from the library by tools/challenge_bootstrap.py:
-- proofs replaced by sorry, theorems written as lemma, cited theorems renamed *_challenge_stmt.

/-! # The Hurwitz tower ends at the octonions: the sedenion step

Cayley–Dickson doubling ℝ ⊂ ℂ ⊂ ℍ ⊂ 𝕆 ⊂ 𝕊, with the same formula at every step:
`(a, b)(c, d) = (a c − d̄ b, d a + b c̄)`, `(a, b)‾ = (ā, −b)`, `N(a, b) = N(a) + N(b)`.

What each step loses, as kernel-checked facts over ℚ:
* ℍ is not commutative (`quat_not_comm`);
* 𝕆 is not associative (`Custodes.Oct.not_associative`) but is alternative and its norm is
  multiplicative for all elements (`Custodes.Oct.alt_left`, `Custodes.Oct.N_mul`, over any
  commutative ring);
* 𝕊 has zero divisors (`sed_zero_divisor`: `(e₁ + e₁₀)(e₄ − e₁₅) = 0`), so its norm is not
  multiplicative (`sed_norm_not_mul`), and it is not alternative (`sed_not_alternative`).

Background, not formalised: Hurwitz's theorem (a normed division algebra over ℝ has dimension 1, 2,
4 or 8) and Adams' Hopf-invariant-one theorem, which is why the projective planes stop at 𝕆P². -/

namespace Custodes

open Quaternion

/-- A sedenion: a pair of octonions. -/
@[ext] structure Sed (R : Type*) [CommRing R] where
  a : Oct R
  b : Oct R

namespace Sed

variable {R : Type*} [CommRing R]

instance _root_.Custodes.Sed.instZero : Zero (Sed R) := ⟨⟨0, 0⟩⟩
instance _root_.Custodes.Sed.instAdd : Add (Sed R) := ⟨fun x y => ⟨x.a + y.a, x.b + y.b⟩⟩
instance _root_.Custodes.Sed.instMul : Mul (Sed R) := ⟨fun x y => ⟨x.a * y.a - star y.b * x.b, y.b * x.a + x.b * star y.a⟩⟩

/-- Norm. -/
def N (x : Sed R) : R := Oct.N x.a + Oct.N x.b

instance _root_.Custodes.Sed.instDecidableEq [DecidableEq R] : DecidableEq (Sed R) := fun x y =>
  decidable_of_iff (x.a = y.a ∧ x.b = y.b) (by
    constructor
    · rintro ⟨h1, h2⟩; exact Sed.ext h1 h2
    · rintro rfl; exact ⟨rfl, rfl⟩)

/-- Basis unit `e k`, `k = 0..15`: the octonion units of the first half, then of the second. -/
def unit (k : Fin 16) : Sed ℚ :=
  if h : k.val < 8 then ⟨Oct.unit ⟨k.val, h⟩, 0⟩ else ⟨0, Oct.unit ⟨k.val - 8, by omega⟩⟩

/-- `e₁ + e₁₀`. -/
def zdx : Sed ℚ := ⟨Oct.unit 1, Oct.unit 2⟩
/-- `e₄ − e₁₅`. -/
def zdy : Sed ℚ := ⟨Oct.unit 4, -Oct.unit 7⟩

lemma zdx_eq : zdx = ⟨(unit 1).a + (unit 10).a, (unit 1).b + (unit 10).b⟩ := sorry
lemma zdy_eq : zdy = ⟨(unit 4).a - (unit 15).a, (unit 4).b - (unit 15).b⟩ := sorry
/-- Zero divisors: `(e₁ + e₁₀)(e₄ − e₁₅) = 0`. -/
lemma sed_zero_divisor_challenge_stmt : zdx * zdy = 0 ∧ zdx ≠ 0 ∧ zdy ≠ 0 := sorry
/-- The norm is not multiplicative: `N(x y) = 0` but `N x = N y = 2`. -/
lemma sed_norm_not_mul_challenge_stmt : N (zdx * zdy) ≠ N zdx * N zdy ∧ N zdx = 2 ∧ N zdy = 2 := sorry
/-- Not alternative: `(x x) e₄ ≠ x (x e₄)` for `x = e₁ + e₁₀`. -/
lemma sed_not_alternative_challenge_stmt : (zdx * zdx) * unit 4 ≠ zdx * (zdx * unit 4) := sorry
end Sed

/-- ℍ is not commutative: `i j ≠ j i`. -/
lemma quat_not_comm_challenge_stmt : (⟨0, 1, 0, 0⟩ : ℍ[ℚ]) * ⟨0, 0, 1, 0⟩ ≠ ⟨0, 0, 1, 0⟩ * ⟨0, 1, 0, 0⟩ := sorry
end Custodes
