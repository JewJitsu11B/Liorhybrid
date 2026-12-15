import Custodes.Algebra.Octonion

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

instance : Zero (Sed R) := ⟨⟨0, 0⟩⟩
instance : Add (Sed R) := ⟨fun x y => ⟨x.a + y.a, x.b + y.b⟩⟩
instance : Mul (Sed R) := ⟨fun x y => ⟨x.a * y.a - star y.b * x.b, y.b * x.a + x.b * star y.a⟩⟩

/-- Norm. -/
def N (x : Sed R) : R := Oct.N x.a + Oct.N x.b

instance [DecidableEq R] : DecidableEq (Sed R) := fun x y =>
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

theorem zdx_eq : zdx = ⟨(unit 1).a + (unit 10).a, (unit 1).b + (unit 10).b⟩ := by decide +kernel
theorem zdy_eq : zdy = ⟨(unit 4).a - (unit 15).a, (unit 4).b - (unit 15).b⟩ := by decide +kernel

/-- Zero divisors: `(e₁ + e₁₀)(e₄ − e₁₅) = 0`. -/
theorem sed_zero_divisor : zdx * zdy = 0 ∧ zdx ≠ 0 ∧ zdy ≠ 0 := by decide +kernel

/-- The norm is not multiplicative: `N(x y) = 0` but `N x = N y = 2`. -/
theorem sed_norm_not_mul : N (zdx * zdy) ≠ N zdx * N zdy ∧ N zdx = 2 ∧ N zdy = 2 := by
  decide +kernel

/-- Not alternative: `(x x) e₄ ≠ x (x e₄)` for `x = e₁ + e₁₀`. -/
theorem sed_not_alternative : (zdx * zdx) * unit 4 ≠ zdx * (zdx * unit 4) := by decide +kernel

end Sed

/-- ℍ is not commutative: `i j ≠ j i`. -/
theorem quat_not_comm : (⟨0, 1, 0, 0⟩ : ℍ[ℚ]) * ⟨0, 0, 1, 0⟩ ≠ ⟨0, 0, 1, 0⟩ * ⟨0, 1, 0, 0⟩ := by
  intro h
  have := congrArg QuaternionAlgebra.imK h
  norm_num [QuaternionAlgebra.imK_mul] at this

end Custodes
