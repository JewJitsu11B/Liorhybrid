import Mathlib

/-!
# Hodge 1-Laplacian of the hollow and the filled triangle (n = 3), over ℚ

Orientation as in `hodge_check.py`: vertices `0,1,2`, edges in the order
`(0,1), (0,2), (1,2)`, `∂₁ (a,b) = b − a`, and `∂₂ (0,1,2) = (1,2) − (0,2) + (0,1)`.
-/

namespace Hodge

open Matrix

/-- `∂₁ : C₁ → C₀` (rows: vertices, columns: edges). -/
def d1 : Matrix (Fin 3) (Fin 3) ℚ := !![-1, -1, 0; 1, 0, -1; 0, 1, 1]

/-- `∂₂ : C₂ → C₁` (one 2-face). -/
def d2 : Matrix (Fin 3) (Fin 1) ℚ := !![1; -1; 1]

/-- the circulation `0 → 1 → 2 → 0` in the oriented edge basis. -/
def circ : Fin 3 → ℚ := ![1, -1, 1]

/-- 1-Laplacian of the hollow triangle `∂Δ` (no 2-faces). -/
def L1hollow : Matrix (Fin 3) (Fin 3) ℚ := d1ᵀ * d1

/-- 1-Laplacian of the filled triangle `Δ`. -/
def L1full : Matrix (Fin 3) (Fin 3) ℚ := d1ᵀ * d1 + d2 * d2ᵀ

theorem d1_d2 : d1 * d2 = 0 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [d1, d2, Matrix.mul_apply, Fin.sum_univ_succ]

theorem L1hollow_eq : L1hollow = !![2, 1, -1; 1, 2, 1; -1, 1, 2] := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [L1hollow, d1, Matrix.mul_apply, Fin.sum_univ_succ] <;> norm_num

theorem L1full_eq : L1full = 3 • (1 : Matrix (Fin 3) (Fin 3) ℚ) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp only [L1full, Matrix.add_apply, Matrix.mul_apply, Fin.sum_univ_succ, Fin.sum_univ_zero,
      Matrix.transpose_apply, Matrix.smul_apply] <;>
    simp [d1, d2] <;> norm_num

/-- the circulation is the column of `∂₂`. -/
theorem circ_eq_d2 : circ = fun i => d2 i 0 := by
  funext i; fin_cases i <;> rfl

/-- **Hollow triangle:** `ker L₁ = ℚ · circ`. -/
theorem ker_L1hollow (x : Fin 3 → ℚ) : L1hollow *ᵥ x = 0 ↔ ∃ c : ℚ, x = c • circ := by
  rw [L1hollow_eq]
  constructor
  · intro h
    have h0 := congrFun h 0; have h1 := congrFun h 1; have h2 := congrFun h 2
    simp [Matrix.mulVec, dotProduct, Fin.sum_univ_succ] at h0 h1 h2
    refine ⟨x 0, ?_⟩
    funext i; fin_cases i <;> simp [circ] <;> linarith
  · rintro ⟨c, rfl⟩
    funext i; fin_cases i <;> simp [Matrix.mulVec, dotProduct, Fin.sum_univ_succ, circ] <;> ring

theorem ker_L1hollow_span :
    LinearMap.ker (Matrix.toLin' L1hollow) = Submodule.span ℚ {circ} := by
  ext x
  rw [LinearMap.mem_ker, Matrix.toLin'_apply, Submodule.mem_span_singleton, ker_L1hollow]
  constructor
  · rintro ⟨c, rfl⟩; exact ⟨c, rfl⟩
  · rintro ⟨c, rfl⟩; exact ⟨c, rfl⟩

/-- **Hollow triangle:** the harmonic 1-cochains form a 1-dimensional space. -/
theorem finrank_ker_L1hollow : Module.finrank ℚ (LinearMap.ker (Matrix.toLin' L1hollow)) = 1 := by
  rw [ker_L1hollow_span]
  apply finrank_span_singleton
  intro h; have := congrFun h 0; simp [circ] at this

/-- **Filled triangle:** `L₁` is injective (kernel `0`). -/
theorem L1full_injective : Function.Injective (Matrix.toLin' L1full) := by
  intro x y h
  rw [Matrix.toLin'_apply, Matrix.toLin'_apply, L1full_eq] at h
  funext i
  have := congrFun h i
  simp at this
  exact this

theorem ker_L1full : LinearMap.ker (Matrix.toLin' L1full) = ⊥ :=
  LinearMap.ker_eq_bot.2 L1full_injective

end Hodge

#print axioms Hodge.d1_d2
#print axioms Hodge.L1hollow_eq
#print axioms Hodge.L1full_eq
#print axioms Hodge.circ_eq_d2
#print axioms Hodge.ker_L1hollow
#print axioms Hodge.ker_L1hollow_span
#print axioms Hodge.finrank_ker_L1hollow
#print axioms Hodge.L1full_injective
#print axioms Hodge.ker_L1full
