import Mathlib

/-!
# The component law is not gauge-, tensor- or basis-compatible (tests T7.2, T7.3, T7.4)

Basis of `M₂(ℂ)`: `e₀ = 1`, `e₁ = iσₓ`, `e₂ = iσ_y`, `e₃ = iσ_z` (`tr(eₐᴴ e_b) = 2δ`), coordinates
`Zₐ(J) = tr(eₐᴴ J)/2`. The law region is `L₂ = {J : ‖Zₐ(J)‖ ≤ 1 ∀ a}`.

* `gauge_breaks` : `J = 1 + iσₓ + iσ_y + iσ_z` has `Zₐ(J) = 1` for all `a`; `W = J/2` is unitary and the
  gauge-equivalent `J Wᴴ = J Jᴴ/2` has `Z₀ = 2`.
* `tensor_breaks` : `J = 1₂ = e₀` has `Z₀ = 1`; in `M₄(ℂ)`, `e₀' = (√2/2)·1₄` is normalized and
  `J ⊗ 1₂ = 1₄` has coefficient `√2` on it.
* `adjoint_breaks` : `J = e₁ + e₂ + e₃ ∈ L₂`; `g = G/3 = (-2 - 2iσₓ - iσ_y)/3 ∈ SU(2)` gives
  `Z₂(g J gᴴ) = 13/9` (stated for `G = 3g` with integer entries).
-/

open Matrix Complex
open scoped Kronecker

namespace ComponentLaw

def e : Fin 4 → Matrix (Fin 2) (Fin 2) ℂ :=
  ![!![1, 0; 0, 1], !![0, I; I, 0], !![0, 1; -1, 0], !![I, 0; 0, -I]]

noncomputable def Z (a : Fin 4) (J : Matrix (Fin 2) (Fin 2) ℂ) : ℂ := trace ((e a)ᴴ * J) / 2

theorem basis_orthonormal (a b : Fin 4) :
    trace ((e a)ᴴ * e b) = if a = b then (2 : ℂ) else 0 := by
  fin_cases a <;> fin_cases b <;>
    simp [e, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff] <;>
    norm_num

def Jg : Matrix (Fin 2) (Fin 2) ℂ := !![1 + I, 1 + I; -1 + I, 1 - I]

theorem Jg_eq : Jg = e 0 + e 1 + e 2 + e 3 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [Jg, e, Complex.ext_iff]

/-- With `W = Jg/2` (unitary since `Jg Jgᴴ = 4·1`), `Jg Wᴴ = Jg Jgᴴ/2` and `Z₀(Jg Jgᴴ) = 4`, so
`Z₀(Jg Wᴴ) = 2`. -/
theorem gauge_breaks :
    (∀ a, Z a Jg = 1) ∧ Jg * Jgᴴ = (4 : ℂ) • 1 ∧ Z 0 (Jg * Jgᴴ) = 4 := by
  refine ⟨?_, ?_, ?_⟩
  · intro a; fin_cases a <;>
      simp [Z, e, Jg, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply,
        Complex.ext_iff] <;> norm_num
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [Jg, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff] <;> norm_num
  · have h : Jg * Jgᴴ = (4 : ℂ) • 1 := by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [Jg, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff] <;> norm_num
    rw [h]; simp [Z, e, trace_fin_two]; norm_num

theorem tensor_breaks :
    Z 0 (1 : Matrix (Fin 2) (Fin 2) ℂ) = 1 ∧
    ((Real.sqrt 2 / 2 : ℝ) : ℂ) ^ 2 * trace (1 : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℂ) = 2 ∧
    ((Real.sqrt 2 / 2 : ℝ) : ℂ) * trace ((1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)) / 2
      = (Real.sqrt 2 : ℂ) := by
  have h2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  refine ⟨?_, ?_, ?_⟩
  · simp [Z, e, trace_fin_two]
  · rw [trace_one]; simp [Fintype.card_prod]
    have : ((Real.sqrt 2 : ℝ) : ℂ) ^ 2 = 2 := by exact_mod_cast h2
    linear_combination this
  · rw [one_kronecker_one, trace_one]; simp [Fintype.card_prod]; ring

/-- `G = 3g`, `g = (-2 - 2iσₓ - iσ_y)/3 ∈ SU(2)`: `G Gᴴ = 9·1`, `det G = 9`, `Z₂(G J Gᴴ) = 13`, so
`Z₂(g J gᴴ) = 13/9`. -/
def G : Matrix (Fin 2) (Fin 2) ℂ := !![-2, -1 - 2 * I; 1 - 2 * I, -2]

theorem G_eq : G = (-2 : ℂ) • e 0 + (-2 : ℂ) • e 1 + (-1 : ℂ) • e 2 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [G, e, Complex.ext_iff]

theorem J3_coords (a : Fin 4) : Z a (e 1 + e 2 + e 3) = if a = 0 then 0 else 1 := by
  fin_cases a <;>
    simp [Z, e, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff] <;>
    norm_num

theorem adjoint_breaks :
    (∀ a, ‖Z a (e 1 + e 2 + e 3)‖ ≤ 1) ∧ G * Gᴴ = (9 : ℂ) • 1 ∧ G.det = 9 ∧
      Z 2 (G * (e 1 + e 2 + e 3) * Gᴴ) = 13 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a; rw [J3_coords]; split_ifs <;> simp
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [G, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff] <;> norm_num
  · simp [G, det_fin_two, Complex.ext_iff]; norm_num
  · have h1 : G * (e 1 + e 2 + e 3) = !![3 - I, -4 - I; 4 - I, 3 + I] := by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [G, e, Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;> norm_num
    have h2 : !![3 - I, -4 - I; 4 - I, 3 + I] * Gᴴ = !![-5 * I, 13 + 7 * I; -13 + 7 * I, 5 * I] := by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [G, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff] <;> norm_num
    rw [h1, h2]
    simp [Z, e, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, Complex.ext_iff]

#print axioms basis_orthonormal
#print axioms gauge_breaks
#print axioms tensor_breaks
#print axioms G_eq
#print axioms Jg_eq
#print axioms J3_coords
#print axioms adjoint_breaks

end ComponentLaw
