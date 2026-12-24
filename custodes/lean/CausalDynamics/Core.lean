import Custodes.Algebra.BoostFlow

/-! # Shared definitions for the working draft "What a Dynamics of Causal Accumulation Cannot Be"

The carrier is `ℂ ⊗ ℍ ≅ M₂(ℂ)`: the central unit `h` is `I`, and the units `e₁, e₂, e₃` are Hamilton's `i, j, k` as the matrices
`qi, qj, qk` of `Custodes.BoostFlow`, so `e_k = -h σ_k`. This file holds definitions and their first identities only. -/

open Matrix Complex Custodes.BoostFlow

namespace CausalDynamics

/-- The carrier, complex 2x2 matrices. -/
abbrev M := Matrix (Fin 2) (Fin 2) ℂ

/-- The units `1, e₁, e₂, e₃`. -/
def e : Fin 4 → M := ![1, qi, qj, qk]

/-- The source with channels `Z`. -/
def src (Z : Fin 4 → ℂ) : M := ∑ a, Z a • e a

/-- The closure `J Jᴴ`. -/
def rho (J : M) : M := J * Jᴴ

/-- The Hermitian matrix `t + x·σ` of a vector. -/
def herm (t : ℝ) (x : Fin 3 → ℝ) : M := pos t (x 0) (x 1) (x 2)

/-- The matrix `(1 + n·σ) / 2`; it is a projector for a unit vector `n`. -/
noncomputable def P (n : Fin 3 → ℝ) : M := (1 / 2 : ℂ) • herm 1 n

/-- `n` is a unit vector. -/
def IsUnitVec (n : Fin 3 → ℝ) : Prop := n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1

/-- The source form of one channel with cost `H`, where `ε = 1` or `ε = -1` (the latter at order 2):
`Z = A e^{-H/τ_E} + ε B e^{h S/ħ}` with `A + B = 1` and `A` in `[0, 1]`. -/
def Channel (τE hb ε H : ℝ) (Z : ℂ) : Prop :=
  ∃ A B S : ℝ, 0 ≤ A ∧ 0 ≤ B ∧ A + B = 1 ∧
    Z = (A * Real.exp (-H / τE) : ℝ) + (ε * B : ℝ) * Complex.exp (I * (S / hb : ℝ))

theorem src_eq (Z : Fin 4 → ℂ) :
    src Z = !![Z 0 - I * Z 3, -I * Z 1 - Z 2; -I * Z 1 + Z 2, Z 0 + I * Z 3] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [src, e, qi, qj, qk, Fin.sum_univ_four] <;> ring

theorem det_src (Z : Fin 4 → ℂ) : (src Z).det = Z 0 ^ 2 + Z 1 ^ 2 + Z 2 ^ 2 + Z 3 ^ 2 := by
  rw [src_eq, det_fin_two_of]
  linear_combination (-(Z 3) ^ 2 - (Z 1) ^ 2) * I_sq

theorem herm_eq (t : ℝ) (x : Fin 3 → ℝ) :
    herm t x = !![(t : ℂ) + x 2, x 0 - I * x 1; x 0 + I * x 1, t - x 2] := pos_eq _ _ _ _

theorem rho_mul (G J : M) : rho (G * J) = G * rho J * Gᴴ := by
  simp [rho, conjTranspose_mul, Matrix.mul_assoc]

theorem rho_isHermitian (J : M) : (rho J).IsHermitian := isHermitian_mul_conjTranspose_self J

/-- The channels of `2 P(n)` are `1` and `h n_k`. -/
theorem two_P_eq_src (n : Fin 3 → ℝ) : (2 : ℂ) • P n = src ![1, I * n 0, I * n 1, I * n 2] := by
  rw [src_eq, P, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring_nf <;> simp [I_sq, sub_eq_add_neg]

end CausalDynamics
