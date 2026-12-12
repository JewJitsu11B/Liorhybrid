import Mathlib.LinearAlgebra.Matrix.PosDef
import PhyslibAlpha.ClassicalFieldTheory.GaugeTheory.LocalGaugeData.SU.GellMann

/-!
# Cross-check of Proposition 3.9 (Gell-Mann matrices, qutrit states) against PhysLean

The paper's Gell-Mann matrices `λ₁, …, λ₈` are those of `su3/su3_closure.py` (list `L`) and of
Figure `m_gellmann` (`src/figs.py`): the standard table (Georgi [24]), with
`λ₈ = diag(1, 1, −2)/√3`. They are restated verbatim below as `paperL`.

PhysLean (PhyslibAlpha, `GellMann.matrix` for `N = 3`) labels the generalized Gell-Mann matrices by
`GellMann.Index 3 = {j<k} ⊕ {j<k} ⊕ Fin 2` (symmetric, antisymmetric, diagonal). We prove that an
explicit bijection `idx : Fin 8 ≃ GellMann.Index 3` carries PhysLean's matrices to the paper's,
so the two lists, signs and normalisations (`tr λ_a λ_b = 2δ_ab`) agree; then we restate the
two qutrit states of Proposition 3.9 with PhysLean's `λ₈`.
-/

open Matrix
open scoped ComplexOrder

namespace PhysleanBridge

noncomputable section

/-- The paper's Gell-Mann matrices (`su3_closure.py`, `L[0..7]` = `λ₁..λ₈`). -/
def paperL : Fin 8 → Matrix (Fin 3) (Fin 3) ℂ :=
  ![!![0, 1, 0; 1, 0, 0; 0, 0, 0],
    !![0, -Complex.I, 0; Complex.I, 0, 0; 0, 0, 0],
    !![1, 0, 0; 0, -1, 0; 0, 0, 0],
    !![0, 0, 1; 0, 0, 0; 1, 0, 0],
    !![0, 0, -Complex.I; 0, 0, 0; Complex.I, 0, 0],
    !![0, 0, 0; 0, 0, 1; 0, 1, 0],
    !![0, 0, 0; 0, 0, -Complex.I; 0, Complex.I, 0],
    ((Real.sqrt 3 : ℂ))⁻¹ • !![1, 0, 0; 0, 1, 0; 0, 0, -2]]

/-- PhysLean's label of the paper's `λ_{a+1}`. -/
def idx : Fin 8 → GellMann.Index 3 :=
  ![.inl ⟨(0, 1), by decide⟩, .inr (.inl ⟨(0, 1), by decide⟩), .inr (.inr 0),
    .inl ⟨(0, 2), by decide⟩, .inr (.inl ⟨(0, 2), by decide⟩),
    .inl ⟨(1, 2), by decide⟩, .inr (.inl ⟨(1, 2), by decide⟩), .inr (.inr 1)]

theorem idx_bijective : Function.Bijective idx := by
  refine (Fintype.bijective_iff_injective_and_card idx).2 ⟨?_, ?_⟩
  · intro a b h
    fin_cases a <;> fin_cases b <;> simp [idx] at h ⊢
  · simp [Fintype.card_subtype]; decide

/-- PhysLean's normalisation of the diagonal generator of size `n = 2`: `√(2/(2·3)) = 1/√3`. -/
lemma diagNorm_one : (GellMann.diagNorm (N := 3) 1 : ℂ) = ((Real.sqrt 3 : ℂ))⁻¹ := by
  rw [GellMann.diagNorm, ← Complex.ofReal_inv, ← Real.sqrt_inv]
  norm_num

lemma diagNorm_zero : (GellMann.diagNorm (N := 3) 0 : ℂ) = 1 := by
  rw [GellMann.diagNorm]; norm_num

/-- **The paper's Gell-Mann matrices are PhysLean's**, under the bijection `idx`. -/
theorem physlean_gellMann_eq_paper (a : Fin 8) : GellMann.matrix (idx a) = paperL a := by
  fin_cases a <;> ext m n <;> fin_cases m <;> fin_cases n <;>
    simp [idx, paperL, GellMann.matrix, diagNorm_one,
      diagNorm_zero, GellMann.diagProfile]

/-- Normalisation: the paper's `λ_a` satisfy PhysLean's `tr(λ_a λ_b) = 2δ_ab`. -/
theorem paperL_trace_mul (a b : Fin 8) :
    (paperL a * paperL b).trace = if a = b then 2 else 0 := by
  rw [← physlean_gellMann_eq_paper, ← physlean_gellMann_eq_paper,
    GellMann.trace_matrix_mul_matrix]
  simp [idx_bijective.1.eq_iff]

/-- **Prop 3.9, with PhysLean's `λ₈`.** `I/3 + (1/√3)λ₈ = diag(⅔, ⅔, −⅓)` (not positive
semidefinite: the `−⅓` entry) and `I/3 − (1/√3)λ₈ = diag(0, 0, 1)` (a pure state). -/
theorem prop39_physlean_lambda8 :
    let l8 := GellMann.matrix (N := 3) (.inr (.inr 1))
    (3 : ℂ)⁻¹ • (1 : Matrix (Fin 3) (Fin 3) ℂ) + ((Real.sqrt 3 : ℂ))⁻¹ • l8 =
        diagonal ![2 / 3, 2 / 3, -1 / 3] ∧
      (3 : ℂ)⁻¹ • (1 : Matrix (Fin 3) (Fin 3) ℂ) - ((Real.sqrt 3 : ℂ))⁻¹ • l8 =
        diagonal ![0, 0, 1] := by
  intro l8
  have h3 : ((Real.sqrt 3 : ℂ))⁻¹ * ((Real.sqrt 3 : ℂ))⁻¹ = (3 : ℂ)⁻¹ := by
    rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
  have hl : l8 = paperL 7 := physlean_gellMann_eq_paper 7
  rw [hl]
  refine ⟨?_, ?_⟩ <;> ext m n <;> fin_cases m <;> fin_cases n <;>
    simp [paperL] <;>
    first | linear_combination h3 | linear_combination (-1 : ℂ) * h3 |
      linear_combination (2 : ℂ) * h3 | linear_combination (-2 : ℂ) * h3

/-- `diag(⅔, ⅔, −⅓)` is not positive semidefinite (its `(2,2)` entry is negative). -/
theorem rhoPlus8_not_psd_C :
    ¬ Matrix.PosSemidef (diagonal ![(2 / 3 : ℂ), 2 / 3, -1 / 3] : Matrix (Fin 3) (Fin 3) ℂ) := by
  intro h
  have := h.diag_nonneg (i := 2)
  simp [Complex.le_def] at this
  norm_num at this

/-- Convention record (not used by the paper, which never brackets `su(3)` elements): PhysLean's
Lie bracket on its Hermitian model of `su(N)` is `⁅a, b⁆ = i(ab − ba)`, so on Gell-Mann matrices
`⁅λ₁, λ₂⁆ = −2λ₃`, i.e. `⁅T_a, T_b⁆ = −f_abc T_c` for `T = λ/2`, whereas the physics relation is
`[T_a, T_b] = i f_abc T_c` (`[λ₁, λ₂] = 2iλ₃`). -/
theorem physlean_bracket_l1_l2 :
    ⁅GellMann.realBasis (N := 3) (idx 0), GellMann.realBasis (idx 1)⁆ =
      (-2 : ℝ) • GellMann.realBasis (idx 2) ∧
    paperL 0 * paperL 1 - paperL 1 * paperL 0 = (2 * Complex.I) • paperL 2 := by
  have e : ∀ a, (GellMann.realBasis (N := 3) (idx a)).1 = paperL a := fun a => by
    rw [GellMann.realBasis_apply_val, physlean_gellMann_eq_paper]
  have hc : paperL 0 * paperL 1 - paperL 1 * paperL 0 = (2 * Complex.I) • paperL 2 := by
    ext m n; fin_cases m <;> fin_cases n <;>
      simp [paperL] <;> ring
  refine ⟨SUAlgebraOver.ext ?_, hc⟩
  rw [SUAlgebraOver.bracket_val, e, e, hc, Submodule.coe_smul, e, smul_smul]
  ext m n
  simp [Complex.ext_iff]

end

end PhysleanBridge

#print axioms PhysleanBridge.idx_bijective
#print axioms PhysleanBridge.physlean_gellMann_eq_paper
#print axioms PhysleanBridge.paperL_trace_mul
#print axioms PhysleanBridge.prop39_physlean_lambda8
#print axioms PhysleanBridge.rhoPlus8_not_psd_C
#print axioms PhysleanBridge.physlean_bracket_l1_l2
