/-
M₂(ℂ), the Pauli matrices and the carrier, over ℚ(i), in the conventions of
`canonicalization/lean/CalChecks/Basic.lean`: σx σy σz standard, e_j = −i σ_j,
carrier(Z) = Z₀·1 + Z₁e₁ + Z₂e₂ + Z₃e₃. Biquaternions ℍ[ℚ(i)] map onto M₂ by i, j, k ↦ e₁, e₂, e₃.
Everything transports to ℂ along `QI.toC` (`Custodes.Cert.toCM`).
-/
import Mathlib.Algebra.Quaternion
import Custodes.Matrix.Transport

namespace Custodes.Pauli

open Matrix Custodes.Cert Quaternion

noncomputable section

abbrev M2 := Matrix (Fin 2) (Fin 2) QI

def σx : M2 := !![0, 1; 1, 0]
def σy : M2 := !![0, -QI.I; QI.I, 0]
def σz : M2 := !![1, 0; 0, -1]
def e1 : M2 := (-QI.I) • σx
def e2 : M2 := (-QI.I) • σy
def e3 : M2 := (-QI.I) • σz

/-- The carrier `J = Σ Z_a e_a`. -/
def carrier (Z : Fin 4 → QI) : M2 := Z 0 • 1 + Z 1 • e1 + Z 2 • e2 + Z 3 • e3

/-! Pauli and quaternion relations, decided by the kernel. -/
theorem σx_sq : σx * σx = 1 := by decide +kernel
theorem σy_sq : σy * σy = 1 := by decide +kernel
theorem σz_sq : σz * σz = 1 := by decide +kernel
theorem σx_σy : σx * σy = QI.I • σz := by decide +kernel
theorem σy_σz : σy * σz = QI.I • σx := by decide +kernel
theorem σz_σx : σz * σx = QI.I • σy := by decide +kernel
theorem e1_sq : e1 * e1 = -1 := by decide +kernel
theorem e2_sq : e2 * e2 = -1 := by decide +kernel
theorem e3_sq : e3 * e3 = -1 := by decide +kernel
theorem e1_e2 : e1 * e2 = e3 := by decide +kernel
theorem e2_e3 : e2 * e3 = e1 := by decide +kernel
theorem e3_e1 : e3 * e1 = e2 := by decide +kernel
theorem pauli_hermitian : σxᴴ = σx ∧ σyᴴ = σy ∧ σzᴴ = σz := by decide +kernel

/-- The images in ℂ are the standard Pauli matrices. -/
theorem toCM_σx : toCM σx = !![0, 1; 1, 0] := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σx, QI.toC] <;> rfl
theorem toCM_σy : toCM σy = !![0, -Complex.I; Complex.I, 0] := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σy, QI.toC, QI.I] <;> apply Complex.ext <;> simp
theorem toCM_σz : toCM σz = !![1, 0; 0, -1] := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σz, QI.toC] <;> apply Complex.ext <;> simp

/-- `det (carrier Z) = Σ Z_a²` for every `Z` (the quaternion norm, without conjugation). -/
theorem det_carrier (Z : Fin 4 → QI) :
    (carrier Z).det = Z 0 ^ 2 + Z 1 ^ 2 + Z 2 ^ 2 + Z 3 ^ 2 := by
  simp only [carrier, e1, e2, e3, σx, σy, σz, det_fin_two]
  simp
  ring_nf; simp only [QI.I_sq, QI.I_pow_four]; ring

/-! ### Biquaternions ℍ[ℚ(i)] -/

/-- The carrier map on biquaternions. -/
def biquatToM2 (q : ℍ[QI]) : M2 := carrier ![q.re, q.imI, q.imJ, q.imK]

set_option linter.unusedSimpArgs false in
theorem biquatToM2_mul (p q : ℍ[QI]) : biquatToM2 (p * q) = biquatToM2 p * biquatToM2 q := by
  refine Matrix.ext fun i j => ?_
  fin_cases i <;> fin_cases j <;>
  · simp [biquatToM2, carrier, e1, e2, e3, σx, σy, σz, Matrix.mul_apply, Fin.sum_univ_two,
      Quaternion.re_mul, Quaternion.imI_mul, Quaternion.imJ_mul, Quaternion.imK_mul]
    ring_nf; simp only [QI.I_sq, QI.I_pow_three, QI.I_pow_four]; ring

theorem biquatToM2_add (p q : ℍ[QI]) : biquatToM2 (p + q) = biquatToM2 p + biquatToM2 q := by
  refine Matrix.ext fun i j => ?_
  fin_cases i <;> fin_cases j <;> simp [biquatToM2, carrier] <;> ring

/-- Left inverse of the carrier map: read the coordinates off the entries. -/
def ofM2 (M : M2) : ℍ[QI] :=
  ⟨(M 0 0 + M 1 1) / 2, QI.I * (M 0 1 + M 1 0) / 2, (M 1 0 - M 0 1) / 2, QI.I * (M 0 0 - M 1 1) / 2⟩

set_option linter.unusedSimpArgs false in
set_option linter.unusedTactic false in
theorem ofM2_biquatToM2 (q : ℍ[QI]) : ofM2 (biquatToM2 q) = q := by
  apply QuaternionAlgebra.ext <;>
  · simp [ofM2, biquatToM2, carrier, e1, e2, e3, σx, σy, σz]
    ring_nf
    try simp only [QI.I_sq, QI.I_pow_three, QI.I_pow_four]
    try ring_nf
    try simp

theorem biquatToM2_injective : Function.Injective biquatToM2 :=
  Function.LeftInverse.injective ofM2_biquatToM2

/-- Quaternion norm is the determinant of the carrier. -/
theorem det_biquatToM2 (q : ℍ[QI]) : (biquatToM2 q).det = Quaternion.normSq q := by
  rw [biquatToM2, det_carrier, Quaternion.normSq_def']; simp

end

end Custodes.Pauli
