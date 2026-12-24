import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.MeasureTheory.Function.JacobianOneDim
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.RingTheory.RootsOfUnity.Complex
import CausalDynamics.Solutions

/-! # A clock from the history, relational time, and an area action for the closure

`prop:clock`, the clock from `J_h`, `prop:candidate`, `prop:gears`, `prop:phase` and `prop:area` of the working draft, and
statements of the text next to them (`right_factor_example`, `three_sources`, `kernel_infinite`).

The history: `X` with the measure `μ` stands for the causal past `J⁻(x)` of one event `x` (for a measure on a larger set of events, take
its restriction to the past). `P x'` is the transport from `x'` to `x`, `J x'` the source at `x'`. The integral of a function with
values in the carrier is taken entry by entry (`mint`), and `MInt` says that it converges. -/

open Matrix Complex Custodes.BoostFlow MeasureTheory
open scoped ComplexOrder

namespace CausalDynamics

section Clock

variable {X : Type*} [MeasurableSpace X]

/-- The integral of a function with values in the carrier, entry by entry. -/
noncomputable def mint (μ : Measure X) (F : X → M) : M := Matrix.of fun i j => ∫ x, F x i j ∂μ

/-- The integral `mint μ F` converges: every entry is integrable. -/
def MInt (μ : Measure X) (F : X → M) : Prop := ∀ i j, Integrable (fun x => F x i j) μ

variable {μ : Measure X}

theorem MInt.mul_left {F : X → M} (hF : MInt μ F) (A : M) : MInt μ fun x => A * F x := by
  intro i j
  simp only [Matrix.mul_apply, Fin.sum_univ_two]
  exact ((hF 0 j).const_mul _).add ((hF 1 j).const_mul _)

theorem MInt.mul_right {F : X → M} (hF : MInt μ F) (A : M) : MInt μ fun x => F x * A := by
  intro i j
  simp only [Matrix.mul_apply, Fin.sum_univ_two]
  exact ((hF i 0).mul_const _).add ((hF i 1).mul_const _)

theorem mint_mul_left {F : X → M} (hF : MInt μ F) (A : M) : mint μ (fun x => A * F x) = A * mint μ F := by
  ext i j
  simp only [mint, Matrix.of_apply, Matrix.mul_apply, Fin.sum_univ_two]
  rw [integral_add ((hF 0 j).const_mul _) ((hF 1 j).const_mul _), integral_const_mul, integral_const_mul]

theorem mint_mul_right {F : X → M} (hF : MInt μ F) (A : M) : mint μ (fun x => F x * A) = mint μ F * A := by
  ext i j
  simp only [mint, Matrix.of_apply, Matrix.mul_apply, Fin.sum_univ_two]
  rw [integral_add ((hF i 0).mul_const _) ((hF i 1).mul_const _), integral_mul_const, integral_mul_const]

/-- The integrand of `eq:M`: `w P ρ Pᴴ` with the closure `ρ = J Jᴴ`. -/
noncomputable def wclosure (w : X → ℝ) (P J : X → M) (x : X) : M := (w x : ℂ) • (P x * rho (J x) * (P x)ᴴ)

/-- `M(x)` of `eq:M`, the accumulated transported closures of the past. -/
noncomputable def accM (μ : Measure X) (w : X → ℝ) (P J : X → M) : M := mint μ (wclosure w P J)

/-- `|ηᴴ P J|²`, summed over the two columns. -/
noncomputable def overlap (η : Fin 2 → ℂ) (A : M) : ℝ := ∑ j, normSq ((star η ᵥ* A) j)

theorem overlap_nonneg (η : Fin 2 → ℂ) (A : M) : 0 ≤ overlap η A := Finset.sum_nonneg fun _ _ => normSq_nonneg _

theorem overlap_eq_zero {η : Fin 2 → ℂ} {A : M} : overlap η A = 0 ↔ star η ᵥ* A = 0 := by
  rw [overlap, Finset.sum_eq_zero_iff_of_nonneg fun _ _ => normSq_nonneg _]
  simp [funext_iff]

theorem quad_rho (η : Fin 2 → ℂ) (A : M) : star η ⬝ᵥ (rho A *ᵥ η) = (overlap η A : ℂ) := by
  rw [rho, ← mulVec_mulVec, dotProduct_mulVec, overlap]
  have : Aᴴ *ᵥ η = star (star η ᵥ* A) := by rw [star_vecMul, star_star]
  rw [this, dotProduct]
  push_cast
  exact Finset.sum_congr rfl fun j _ => mul_conj _

theorem transported (P J : M) : P * rho J * Pᴴ = rho (P * J) := (rho_mul P J).symm

omit [MeasurableSpace X] in
theorem quad_wclosure (w : X → ℝ) (P J : X → M) (η : Fin 2 → ℂ) (x : X) :
    star η ⬝ᵥ (wclosure w P J x *ᵥ η) = ((w x * overlap η (P x * J x) : ℝ) : ℂ) := by
  rw [wclosure, transported, smul_mulVec, dotProduct_smul, quad_rho, smul_eq_mul, ofReal_mul]

theorem quad_mint {F : X → M} (hF : MInt μ F) (η : Fin 2 → ℂ) :
    Integrable (fun x => star η ⬝ᵥ (F x *ᵥ η)) μ ∧ star η ⬝ᵥ (mint μ F *ᵥ η) = ∫ x, star η ⬝ᵥ (F x *ᵥ η) ∂μ := by
  simp only [dotProduct, mulVec, Fin.sum_univ_two, mint, Matrix.of_apply]
  have h : ∀ i, Integrable (fun x => star η i * (F x i 0 * η 0 + F x i 1 * η 1)) μ := fun i =>
    (((hF i 0).mul_const _).add ((hF i 1).mul_const _)).const_mul _
  refine ⟨(h 0).add (h 1), ?_⟩
  rw [integral_add (h 0) (h 1)]
  congr 1 <;>
  rw [integral_const_mul, integral_add ((hF _ 0).mul_const _) ((hF _ 1).mul_const _), integral_mul_const, integral_mul_const]

theorem quad_accM {w : X → ℝ} {P J : X → M} (hM : MInt μ (wclosure w P J)) (η : Fin 2 → ℂ) :
    Integrable (fun x => w x * overlap η (P x * J x)) μ ∧
    star η ⬝ᵥ (accM μ w P J *ᵥ η) = ((∫ x, w x * overlap η (P x * J x) ∂μ : ℝ) : ℂ) := by
  obtain ⟨h1, h2⟩ := quad_mint hM η
  simp only [quad_wclosure] at h1 h2
  refine ⟨by simpa using h1.re, ?_⟩
  rw [accM, h2]
  exact integral_ofReal

theorem accM_isHermitian (w : X → ℝ) (P J : X → M) : (accM μ w P J).IsHermitian := by
  ext i j
  simp only [conjTranspose_apply, accM, mint, Matrix.of_apply]
  rw [star_def, ← integral_conj]
  congr 1
  ext x
  have h : (wclosure w P J x)ᴴ = wclosure w P J x := by
    rw [wclosure, transported, conjTranspose_smul, (rho_isHermitian _).eq]; simp
  exact congrFun (congrFun h i) j

/-- **Proposition `prop:clock`, first part.** `M` is Hermitian and positive semidefinite (`PosSemidef` contains both). -/
theorem clock_posSemidef {w : X → ℝ} (hw : ∀ x, 0 ≤ w x) {P J : X → M} (hM : MInt μ (wclosure w P J)) :
    (accM μ w P J).PosSemidef := by
  refine PosSemidef.of_dotProduct_mulVec_nonneg (accM_isHermitian w P J) fun η => ?_
  rw [(quad_accM hM η).2]
  exact_mod_cast integral_nonneg fun x => mul_nonneg (hw x) (overlap_nonneg _ _)

/-- **Proposition `prop:clock`, covariance.** Under a change of frame, `P ↦ G_x P G_{x'}⁻¹` and `J(x') ↦ G_{x'} J(x')`, the matrix `M`
changes to `G_x M G_xᴴ`. The frames `g x'` at the events of the past are independent of each other and of `G`. -/
theorem clock_covariant {w : X → ℝ} {P J : X → M} (hM : MInt μ (wclosure w P J)) (G : M) {g : X → M} (hg : ∀ x, (g x).det = 1) :
    accM μ w (fun x => G * P x * (g x)⁻¹) (fun x => g x * J x) = G * accM μ w P J * Gᴴ := by
  have h : wclosure w (fun x => G * P x * (g x)⁻¹) (fun x => g x * J x) = fun x => G * wclosure w P J x * Gᴴ := by
    ext1 x
    have hu : IsUnit (g x).det := by simp [hg x]
    simp only [wclosure, transported]
    have : G * P x * (g x)⁻¹ * (g x * J x) = G * (P x * J x) := by
      rw [Matrix.mul_assoc (G * P x), ← Matrix.mul_assoc (g x)⁻¹, nonsing_inv_mul _ hu, Matrix.one_mul, Matrix.mul_assoc]
    rw [this, rho_mul, Matrix.mul_smul, Matrix.smul_mul]
  rw [accM, h, mint_mul_right (hM.mul_left G), mint_mul_left hM, accM]

/-- The measure `w dμ`. -/
noncomputable def wmeas (μ : Measure X) (w : X → ℝ) : Measure X := μ.withDensity fun x => ENNReal.ofReal (w x)

theorem ae_wmeas {w : X → ℝ} (hwm : AEMeasurable w μ) {p : X → Prop} :
    (∀ᵐ x ∂wmeas μ w, p x) ↔ ∀ᵐ x ∂μ, 0 < w x → p x := by
  rw [wmeas, ae_withDensity_iff' hwm.ennreal_ofReal]
  simp [ENNReal.ofReal_eq_zero]

theorem quad_eq_zero_iff {w : X → ℝ} (hw : ∀ x, 0 ≤ w x) (hwm : AEMeasurable w μ) {P J : X → M}
    (hM : MInt μ (wclosure w P J)) (η : Fin 2 → ℂ) :
    star η ⬝ᵥ (accM μ w P J *ᵥ η) = 0 ↔ ∀ᵐ x ∂wmeas μ w, star η ᵥ* (P x * J x) = 0 := by
  obtain ⟨h1, h2⟩ := quad_accM hM η
  rw [h2, ofReal_eq_zero, integral_eq_zero_iff_of_nonneg (fun x => mul_nonneg (hw x) (overlap_nonneg _ _)) h1, ae_wmeas hwm]
  refine Filter.eventually_congr (Filter.Eventually.of_forall fun x => ?_)
  simp only [Pi.zero_apply, mul_eq_zero, overlap_eq_zero]
  constructor
  · rintro (h | h) h0
    · exact absurd h h0.ne'
    · exact h
  · intro h
    rcases (hw x).eq_or_lt with h0 | h0
    · exact Or.inl h0.symm
    · exact Or.inr (h h0)

/-- **Proposition `prop:clock`, the condition.** `M` is positive definite if and only if there is no nonzero `η` with
`ηᴴ P(x, x') J(x') = 0` for almost all `x'` with respect to `w dμ`. The weight has to be measurable, which the paper does not say and which
the measure `w dμ` needs. -/
theorem clock_posDef_iff {w : X → ℝ} (hw : ∀ x, 0 ≤ w x) (hwm : AEMeasurable w μ) {P J : X → M}
    (hM : MInt μ (wclosure w P J)) :
    (accM μ w P J).PosDef ↔ ¬ ∃ η : Fin 2 → ℂ, η ≠ 0 ∧ ∀ᵐ x ∂wmeas μ w, star η ᵥ* (P x * J x) = 0 := by
  constructor
  · rintro h ⟨η, h0, hη⟩
    exact (h.dotProduct_mulVec_pos h0).ne' ((quad_eq_zero_iff hw hwm hM η).2 hη)
  · intro h
    refine PosDef.of_dotProduct_mulVec_pos (accM_isHermitian w P J) fun η h0 => ?_
    refine lt_of_le_of_ne ((clock_posSemidef hw hM).dotProduct_mulVec_nonneg η) fun h1 => ?_
    exact h ⟨η, h0, (quad_eq_zero_iff hw hwm hM η).1 h1.symm⟩

/-- A nonzero null vector: a nonzero Hermitian matrix of determinant 0. -/
def IsNullVec (N : M) : Prop := N.IsHermitian ∧ N ≠ 0 ∧ N.det = 0

/-- The null vector orthogonal to `η`. -/
def nullOf (η : Fin 2 → ℂ) : M := !![normSq (η 1), -(star (η 1) * η 0); -(star (η 0) * η 1), normSq (η 0)]

theorem nullOf_isNullVec {η : Fin 2 → ℂ} (h : η ≠ 0) : IsNullVec (nullOf η) := by
  refine ⟨?_, fun h0 => h ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [nullOf, mul_comm]
  · have h00 := congrFun (congrFun h0 0) 0
    have h11 := congrFun (congrFun h0 1) 1
    simp [nullOf] at h00 h11
    ext i; fin_cases i <;> simp [h00, h11]
  · simp only [nullOf, det_fin_two_of, ← mul_conj, star_def]
    ring

theorem rho_of_orthogonal {η : Fin 2 → ℂ} (h : η ≠ 0) {A : M} (hA : star η ᵥ* A = 0) : ∃ c : ℝ, rho A = (c : ℂ) • nullOf η := by
  have hs : (normSq (η 0) + normSq (η 1) : ℝ) ≠ 0 := by
    intro h0
    have h1 := normSq_nonneg (η 0)
    have h2 := normSq_nonneg (η 1)
    refine h ?_
    have e0 : η 0 = 0 := normSq_eq_zero.1 (by linarith)
    have e1 : η 1 = 0 := normSq_eq_zero.1 (by linarith)
    ext i; fin_cases i <;> simp [e0, e1]
  have hsc : ((normSq (η 0) + normSq (η 1) : ℝ) : ℂ) ≠ 0 := by exact_mod_cast hs
  -- each column is a multiple of `(-conj η₁, conj η₀)`
  have hc : ∀ j, ∃ t : ℂ, A 0 j = -t * star (η 1) ∧ A 1 j = t * star (η 0) := by
    intro j
    have hj := congrFun hA j
    simp only [vecMul, dotProduct, Fin.sum_univ_two, Pi.star_apply, Pi.zero_apply, star_def] at hj
    refine ⟨(A 1 j * η 0 - A 0 j * η 1) / (normSq (η 0) + normSq (η 1) : ℝ), ?_, ?_⟩
    · rw [← neg_div, div_mul_eq_mul_div, eq_div_iff hsc, ofReal_add, ← mul_conj, ← mul_conj, star_def]
      linear_combination η 0 * hj
    · rw [div_mul_eq_mul_div, eq_div_iff hsc, ofReal_add, ← mul_conj, ← mul_conj, star_def]
      linear_combination η 1 * hj
  obtain ⟨s, hs0, hs1⟩ := hc 0
  obtain ⟨t, ht0, ht1⟩ := hc 1
  refine ⟨normSq s + normSq t, ?_⟩
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp only [Fin.zero_eta, Fin.mk_one, rho, Matrix.mul_apply, Fin.sum_univ_two, conjTranspose_apply, hs0, hs1, ht0, ht1, nullOf, Matrix.smul_apply, smul_eq_mul,
      Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, ofReal_add,
      ← mul_conj, star_def, map_mul, map_neg, Complex.conj_conj] <;> ring

/-- **Proposition `prop:clock`, the condition for light-like sources.** `M` is positive definite if and only if there is no null vector
`N` to which the transported closures are parallel for almost all `x'` with respect to `w dμ`; parallel means a real multiple, so a vanishing
source counts as parallel to every `N`. The paper states this for light-like sources; the equivalence holds without that premise, since a
transported closure that is a multiple of a null vector belongs to a source with determinant 0 or to a singular transport. -/
theorem clock_posDef_iff_null {w : X → ℝ} (hw : ∀ x, 0 ≤ w x) (hwm : AEMeasurable w μ) {P J : X → M}
    (hM : MInt μ (wclosure w P J)) :
    (accM μ w P J).PosDef ↔
      ¬ ∃ N, IsNullVec N ∧ ∀ᵐ x ∂wmeas μ w, ∃ c : ℝ, P x * rho (J x) * (P x)ᴴ = (c : ℂ) • N := by
  rw [clock_posDef_iff hw hwm hM, not_iff_not]
  constructor
  · rintro ⟨η, h0, h⟩
    refine ⟨nullOf η, nullOf_isNullVec h0, h.mono fun x hx => ?_⟩
    rw [transported]
    exact rho_of_orthogonal h0 hx
  · rintro ⟨N, ⟨_, _, h0⟩, h⟩
    obtain ⟨η, hη, hN⟩ := exists_mulVec_eq_zero_iff.2 h0
    refine ⟨η, hη, h.mono ?_⟩
    rintro x ⟨c, hx⟩
    rw [transported] at hx
    have := quad_rho η (P x * J x)
    rw [hx, smul_mulVec, hN] at this
    exact overlap_eq_zero.1 (by simpa using this.symm)

/-- The clock `U = M / √(det M)` of `eq:clock`. -/
noncomputable def clock (M' : M) : M := (((√ M'.det.re)⁻¹ : ℝ) : ℂ) • M'

/-- **Proposition `prop:clock`, the clock.** If `M` is positive definite, `U` is a unit time-like vector directed to the future: Hermitian,
positive, of determinant 1 (`FourVelocity`; `fourVelocity_iff` gives the coordinates). -/
theorem clock_fourVelocity {M' : M} (h : M'.PosDef) : FourVelocity (clock M') := by
  have hd := h.det_pos
  obtain ⟨hr, hi⟩ := Complex.lt_def.1 hd
  simp only [zero_re, zero_im] at hr hi
  have hs : 0 < √ M'.det.re := Real.sqrt_pos.2 hr
  refine ⟨?_, fun v hv => ?_, ?_⟩
  · rw [Matrix.IsHermitian, clock, conjTranspose_smul, h.isHermitian.eq]; simp
  · have := (Complex.lt_def.1 (h.dotProduct_mulVec_pos hv)).1
    rw [clock, smul_mulVec, dotProduct_smul, smul_eq_mul, re_ofReal_mul]
    exact mul_pos (inv_pos.2 hs) this
  · have hdet : M'.det = ((M'.det.re : ℝ) : ℂ) := Complex.ext (by simp) (by simp [← hi])
    rw [clock, det_smul, Fintype.card_fin, hdet, ← ofReal_pow, ← ofReal_mul, ofReal_re, inv_pow, Real.sq_sqrt hr.le,
      inv_mul_cancel₀ hr.ne', ofReal_one]

/-- **Proposition `prop:clock`, covariance of the clock.** For `G` of determinant 1, `U` changes to `G U Gᴴ` (with `clock_covariant`: under
changes of frame of the history). -/
theorem clock_act (M' : M) {G : M} (hG : G.det = 1) : clock (G * M' * Gᴴ) = G * clock M' * Gᴴ := by
  simp only [clock, det_mul, det_conjTranspose, hG, star_one, one_mul, mul_one, Matrix.mul_smul, Matrix.smul_mul]

theorem accM_smul (c : ℝ) (w : X → ℝ) (P J : X → M) : accM μ (fun x => c * w x) P J = (c : ℂ) • accM μ w P J := by
  ext i j
  simp only [accM, mint, wclosure, Matrix.of_apply, Matrix.smul_apply, smul_eq_mul, ofReal_mul, mul_assoc]
  exact integral_const_mul _ _

/-- **Proposition `prop:clock`, scale.** The clock does not depend on the overall scale `c > 0` of the weight. -/
theorem clock_scale {c : ℝ} (hc : 0 < c) (w : X → ℝ) (P J : X → M) :
    clock (accM μ (fun x => c * w x) P J) = clock (accM μ w P J) := by
  rw [accM_smul]
  have h : (((c : ℂ) • accM μ w P J).det).re = c ^ 2 * (accM μ w P J).det.re := by
    rw [det_smul, Fintype.card_fin, ← ofReal_pow, re_ofReal_mul]
  rw [clock, clock, h, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le, smul_smul, ← ofReal_mul, mul_inv, mul_comm c⁻¹, mul_assoc,
    inv_mul_cancel₀ hc.ne', mul_one]

/-- **Proposition `prop:clock`, right freedom.** `M`, and with it the clock, is unchanged under `J(x') ↦ J(x') V(x')` with `V(x')` in `U(2)`. -/
theorem clock_right (w : X → ℝ) (P J : X → M) {V : X → M} (hV : ∀ x, V x * (V x)ᴴ = 1) :
    accM μ w P (fun x => J x * V x) = accM μ w P J := by
  have : wclosure w P (fun x => J x * V x) = wclosure w P J := by
    ext1 x
    have h : rho (J x * V x) = rho (J x) := by
      rw [rho, conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (V x), hV, Matrix.one_mul, rho]
    simp only [wclosure, h]
  rw [accM, this, accM]

/-- Proposition `prop:clock` for finitely many events: the sum `∑ w_i P_i ρ_i P_iᴴ` is positive definite if and only if no nonzero `η` is
orthogonal to all `P_i J_i` with `w_i > 0`. A corollary of `clock_posDef_iff` with the counting measure. -/
theorem clock_finite {ι : Type*} [Fintype ι] {w : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (P J : ι → M) :
    (∑ i, (w i : ℂ) • (P i * rho (J i) * (P i)ᴴ)).PosDef ↔
      ¬ ∃ η : Fin 2 → ℂ, η ≠ 0 ∧ ∀ i, 0 < w i → star η ᵥ* (P i * J i) = 0 := by
  let _ : MeasurableSpace ι := ⊤
  have _ : MeasurableSingletonClass ι := ⟨fun _ => trivial⟩
  have hM : MInt (Measure.count : Measure ι) (wclosure w P J) := fun i j => Integrable.of_finite
  have hm : AEMeasurable w (Measure.count : Measure ι) := (measurable_from_top).aemeasurable
  have e : accM Measure.count w P J = ∑ i, (w i : ℂ) • (P i * rho (J i) * (P i)ᴴ) := by
    ext i j
    simp only [accM, mint, Matrix.of_apply, integral_count, Matrix.sum_apply, wclosure]
  have h := clock_posDef_iff hw hm hM
  simp only [ae_wmeas hm, Measure.ae_count_iff] at h
  rw [← e, h]

end Clock

section Accumulated

variable {X : Type*} [MeasurableSpace X] {μ : Measure X}

/-- The integrand of `eq:Jh`. -/
noncomputable def wsource (k : X → ℝ) (P J : X → M) (x : X) : M := (k x : ℂ) • (P x * J x)

/-- `J_h(x)` of `eq:Jh`, the accumulated transported sources of the past. -/
noncomputable def accJ (μ : Measure X) (k : X → ℝ) (P J : X → M) : M := mint μ (wsource k P J)

/-- `J_h` changes to `G_x J_h` under a change of frame. -/
theorem accJ_covariant {k : X → ℝ} {P J : X → M} (hJ : MInt μ (wsource k P J)) (G : M) {g : X → M} (hg : ∀ x, (g x).det = 1) :
    accJ μ k (fun x => G * P x * (g x)⁻¹) (fun x => g x * J x) = G * accJ μ k P J := by
  have h : wsource k (fun x => G * P x * (g x)⁻¹) (fun x => g x * J x) = fun x => G * wsource k P J x := by
    ext1 x
    have hu : IsUnit (g x).det := by simp [hg x]
    simp only [wsource]
    rw [Matrix.mul_assoc (G * P x), ← Matrix.mul_assoc (g x)⁻¹, nonsing_inv_mul _ hu, Matrix.one_mul, Matrix.mul_assoc,
      Matrix.mul_smul]
  rw [accJ, h, mint_mul_left hJ, accJ]

theorem vecMul_accJ {k : X → ℝ} {P J : X → M} (hJ : MInt μ (wsource k P J)) (v : Fin 2 → ℂ) (j : Fin 2) :
    Integrable (fun x => (k x : ℂ) * (v ᵥ* (P x * J x)) j) μ ∧
    (v ᵥ* accJ μ k P J) j = ∫ x, (k x : ℂ) * (v ᵥ* (P x * J x)) j ∂μ := by
  have e : (fun x => (k x : ℂ) * (v ᵥ* (P x * J x)) j) = fun x => v 0 * wsource k P J x 0 j + v 1 * wsource k P J x 1 j := by
    ext x
    simp only [wsource, vecMul, dotProduct, Fin.sum_univ_two, Matrix.smul_apply, smul_eq_mul]
    ring
  have h0 := (hJ 0 j).const_mul (v 0)
  have h1 := (hJ 1 j).const_mul (v 1)
  rw [e]
  refine ⟨h0.add h1, ?_⟩
  rw [integral_add h0 h1, integral_const_mul, integral_const_mul]
  simp [vecMul, dotProduct, Fin.sum_univ_two, accJ, mint]

/-- **The clock from `J_h`** (text after `eq:Jh`): if the kernel is not negative, `M` is formed with the kernel as weight, and both integrals
converge, then the clock exists where `det J_h ≠ 0`. -/
theorem clock_of_accJ {k : X → ℝ} (hk : ∀ x, 0 ≤ k x) (hkm : AEMeasurable k μ) {P J : X → M}
    (hM : MInt μ (wclosure k P J)) (hJ : MInt μ (wsource k P J)) (hd : (accJ μ k P J).det ≠ 0) :
    (accM μ k P J).PosDef := by
  rw [clock_posDef_iff hk hkm hM]
  rintro ⟨η, h0, h⟩
  refine hd (exists_vecMul_eq_zero_iff.1 ⟨star η, by simpa using h0, ?_⟩)
  ext j
  rw [(vecMul_accJ hJ (star η) j).2, Pi.zero_apply]
  refine integral_eq_zero_of_ae (((ae_wmeas hkm).1 h).mono fun x hx => ?_)
  rcases (hk x).eq_or_lt with h1 | h1
  · simp [← h1]
  · simp [hx h1]

/-- The Cauchy-Schwarz inequality with a weight. -/
theorem weighted_cauchy_schwarz {ν : Measure X} {k : X → ℝ} (hk : ∀ x, 0 ≤ k x) {f : X → ℂ} (h0 : Integrable k ν)
    (h1 : Integrable (fun x => (k x : ℂ) * f x) ν) (h2 : Integrable (fun x => k x * normSq (f x)) ν) :
    normSq (∫ x, (k x : ℂ) * f x ∂ν) ≤ (∫ x, k x ∂ν) * ∫ x, k x * normSq (f x) ∂ν := by
  have h1' : Integrable (fun x => k x * ‖f x‖) ν := by
    refine h1.norm.congr (Filter.Eventually.of_forall fun x => ?_)
    simp [abs_of_nonneg (hk x)]
  have hn : ‖∫ x, (k x : ℂ) * f x ∂ν‖ ≤ ∫ x, k x * ‖f x‖ ∂ν := by
    refine (norm_integral_le_integral_norm _).trans_eq ?_
    congr 1
    ext x
    simp [abs_of_nonneg (hk x)]
  have key : ∀ t : ℝ, 0 ≤ (∫ x, k x * normSq (f x) ∂ν) * (t * t) + (-2 * ∫ x, k x * ‖f x‖ ∂ν) * t + ∫ x, k x ∂ν := by
    intro t
    have : (∫ x, k x * normSq (f x) ∂ν) * (t * t) + (-2 * ∫ x, k x * ‖f x‖ ∂ν) * t + ∫ x, k x ∂ν =
        ∫ x, k x * (‖f x‖ * t - 1) ^ 2 ∂ν := by
      have e : (fun x => k x * (‖f x‖ * t - 1) ^ 2) =
          fun x => (k x * normSq (f x) * (t * t) + k x * ‖f x‖ * (-2 * t)) + k x := by
        ext x
        rw [normSq_eq_norm_sq]; ring
      have a1 := integral_add ((h2.mul_const (t * t)).add (h1'.mul_const (-2 * t))) h0
      have a2 := integral_add (h2.mul_const (t * t)) (h1'.mul_const (-2 * t))
      simp only [Pi.add_apply] at a1 a2
      rw [e, a1, a2,
        integral_mul_const, integral_mul_const]
      ring
    rw [this]
    exact integral_nonneg fun x => mul_nonneg (hk x) (sq_nonneg _)
  have hd := discrim_le_zero key
  rw [discrim] at hd
  rw [normSq_eq_norm_sq]
  have := pow_le_pow_left₀ (norm_nonneg _) hn 2
  nlinarith

/-- For positive semidefinite 2x2 matrices the determinant grows with the matrix. -/
theorem det_le_of_posSemidef_sub {A B : M} (hB : B.PosSemidef) (hAB : (A - B).PosSemidef) : B.det.re ≤ A.det.re := by
  obtain ⟨t, x, y, z, hb⟩ := (isHermitian_iff B).1 hB.isHermitian
  obtain ⟨s, a, b, c, hd⟩ := (isHermitian_iff (A - B)).1 hAB.isHermitian
  have tr : ∀ t x y z : ℝ, (pos t x y z).trace.re = 2 * t := by
    intro t x y z; simp [pos_eq, trace_fin_two]; ring
  have t0 := (Complex.le_def.1 hB.trace_nonneg).1
  have s0 := (Complex.le_def.1 hAB.trace_nonneg).1
  have d0 := (Complex.le_def.1 hB.det_nonneg).1
  have e0 := (Complex.le_def.1 hAB.det_nonneg).1
  rw [hb, tr, zero_re] at t0
  rw [hd, tr, zero_re] at s0
  rw [hb, det_pos, ofReal_re, zero_re] at d0
  rw [hd, det_pos, ofReal_re, zero_re] at e0
  have hA : A = pos (t + s) (x + a) (y + b) (z + c) := by
    rw [sub_eq_iff_eq_add.1 hd, hb, pos_eq, pos_eq, pos_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  rw [hA, hb, det_pos, det_pos, ofReal_re, ofReal_re]
  have hts : 0 ≤ t * s := mul_nonneg (by linarith) (by linarith)
  have cs : (x * a + y * b + z * c) ^ 2 ≤ (t * s) ^ 2 := by
    have h1 : (x * a + y * b + z * c) ^ 2 ≤ (x ^ 2 + y ^ 2 + z ^ 2) * (a ^ 2 + b ^ 2 + c ^ 2) := by
      nlinarith [sq_nonneg (x * b - y * a), sq_nonneg (x * c - z * a), sq_nonneg (y * c - z * b)]
    have h2 : (x ^ 2 + y ^ 2 + z ^ 2) * (a ^ 2 + b ^ 2 + c ^ 2) ≤ t ^ 2 * s ^ 2 :=
      mul_le_mul (by linarith) (by linarith) (by positivity) (by positivity)
    nlinarith
  have := abs_le_of_sq_le_sq' cs hts
  nlinarith [this.2]

/-- **The bound on `J_h`** (text after `eq:Jh`). If the kernel is also integrable over a set `s` outside of which the sources vanish,
for example their support, then `J_h J_hᴴ ≤ M ∫_s k` in the order of Hermitian matrices, and `|det J_h| ≤ √(det M) ∫_s k`. -/
theorem accJ_le {k : X → ℝ} (hk : ∀ x, 0 ≤ k x) {P J : X → M}
    (hM : MInt μ (wclosure k P J)) (hJ : MInt μ (wsource k P J)) {s : Set X} (h0 : ∀ x ∉ s, J x = 0)
    (hks : IntegrableOn k s μ) :
    (((∫ x in s, k x ∂μ : ℝ) : ℂ) • accM μ k P J - rho (accJ μ k P J)).PosSemidef ∧
    ‖(accJ μ k P J).det‖ ≤ √ (accM μ k P J).det.re * ∫ x in s, k x ∂μ := by
  set K := ∫ x in s, k x ∂μ with hK
  have hK0 : 0 ≤ K := integral_nonneg fun x => hk x
  have h1 : (((K : ℝ) : ℂ) • accM μ k P J - rho (accJ μ k P J)).PosSemidef := by
    refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun η => ?_
    · have hh : (((K : ℝ) : ℂ) • accM μ k P J).IsHermitian := by
        rw [Matrix.IsHermitian, conjTranspose_smul, (accM_isHermitian k P J).eq]; simp
      exact hh.sub (rho_isHermitian _)
    obtain ⟨i1, i2⟩ := quad_accM hM η
    rw [sub_mulVec, dotProduct_sub, smul_mulVec, dotProduct_smul, i2, quad_rho, smul_eq_mul, ← ofReal_mul, ← ofReal_sub,
      zero_le_real, sub_nonneg]
    -- column by column
    have hj2 : ∀ j, IntegrableOn (fun x => k x * normSq ((star η ᵥ* (P x * J x)) j)) s μ := by
      intro j
      refine Integrable.mono' i1.integrableOn ?_ (Filter.Eventually.of_forall fun x => ?_)
      · -- `k |f|² = k⁻¹ |k f|²`, read with `0⁻¹ = 0`
        have m1 := (vecMul_accJ hJ (star η) j).1.aestronglyMeasurable.restrict (s := s)
        have : (fun x => k x * normSq ((star η ᵥ* (P x * J x)) j)) =
            fun x => (k x)⁻¹ * normSq ((k x : ℂ) * (star η ᵥ* (P x * J x)) j) := by
          ext x
          rw [normSq_mul, normSq_ofReal]
          by_cases hx : k x = 0
          · simp [hx]
          · field_simp
        rw [this]
        exact hks.aestronglyMeasurable.aemeasurable.inv.aestronglyMeasurable.mul (continuous_normSq.comp_aestronglyMeasurable m1)
      · rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hk x) (normSq_nonneg _))]
        exact mul_le_mul_of_nonneg_left
          (Finset.single_le_sum (f := fun j => normSq ((star η ᵥ* (P x * J x)) j)) (fun _ _ => normSq_nonneg _) (Finset.mem_univ j)) (hk x)
    have hz : ∀ x ∉ s, ∀ j, (star η ᵥ* (P x * J x)) j = 0 := by
      intro x hx j; simp [h0 x hx]
    have hcol : ∀ j, normSq ((star η ᵥ* accJ μ k P J) j) ≤ K * ∫ x in s, k x * normSq ((star η ᵥ* (P x * J x)) j) ∂μ := by
      intro j
      obtain ⟨j1, j2⟩ := vecMul_accJ hJ (star η) j
      rw [j2, ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := s) (fun x hx => by rw [hz x hx j, mul_zero])]
      exact weighted_cauchy_schwarz hk hks j1.integrableOn (hj2 j)
    calc overlap η (accJ μ k P J) ≤ ∑ j, K * ∫ x in s, k x * normSq ((star η ᵥ* (P x * J x)) j) ∂μ :=
          Finset.sum_le_sum fun j _ => hcol j
      _ = K * ∫ x, k x * overlap η (P x * J x) ∂μ := by
          rw [← Finset.mul_sum, ← integral_finsetSum _ fun j _ => hj2 j,
            ← setIntegral_eq_integral_of_forall_compl_eq_zero (s := s) (f := fun x => k x * overlap η (P x * J x))
              (fun x hx => by simp [h0 x hx, overlap])]
          congr 2
          ext x
          rw [overlap, Finset.mul_sum]
  refine ⟨h1, ?_⟩
  have h2 := det_le_of_posSemidef_sub (posSemidef_self_mul_conjTranspose (accJ μ k P J)) h1
  have h3 : (accJ μ k P J * (accJ μ k P J)ᴴ).det = ((‖(accJ μ k P J).det‖ ^ 2 : ℝ) : ℂ) := det_closure _
  rw [h3, ofReal_re, det_smul, Fintype.card_fin, ← ofReal_pow, re_ofReal_mul] at h2
  calc ‖(accJ μ k P J).det‖ = √ (‖(accJ μ k P J).det‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
    _ ≤ √ (K ^ 2 * (accM μ k P J).det.re) := Real.sqrt_le_sqrt h2
    _ = √ (accM μ k P J).det.re * K := by rw [Real.sqrt_mul (sq_nonneg K), Real.sqrt_sq hK0, mul_comm]

end Accumulated

section Candidate

/-- The frame `L_h = J_h / |det J_h|^{1/2}`. -/
noncomputable def frameOf (Jh : M) : M := (((√ ‖Jh.det‖)⁻¹ : ℝ) : ℂ) • Jh

/-- The candidate relation `eq:candidate`, `2J = J Jᴴ (L_hᴴ)⁻¹`. -/
def Candidate (Jh J : M) : Prop := (2 : ℂ) • J = rho J * ((frameOf Jh)ᴴ)⁻¹

variable {Jh : M}

/-- **Proposition `prop:candidate` (i).** For `det J_h ≠ 0` the matrix `L_h` is a frame: `|det L_h| = 1`. It changes to `G L_h` if `J_h`
changes to `G J_h` with `det G = 1` (see `accJ_covariant`), and to `L_h R` if `J_h` is multiplied by `R` in `U(2)` from the right. -/
theorem candidate_frame (hd : Jh.det ≠ 0) :
    ‖(frameOf Jh).det‖ = 1 ∧ (∀ G : M, G.det = 1 → frameOf (G * Jh) = G * frameOf Jh) ∧
    (∀ R : M, R * Rᴴ = 1 → frameOf (Jh * R) = frameOf Jh * R) := by
  have h0 : 0 < ‖Jh.det‖ := norm_pos_iff.2 hd
  refine ⟨?_, fun G hG => ?_, fun R hR => ?_⟩
  · rw [frameOf, det_smul, Fintype.card_fin, norm_mul, norm_pow, norm_real, Real.norm_eq_abs, sq_abs, inv_pow, Real.sq_sqrt h0.le,
      inv_mul_cancel₀ h0.ne']
  · rw [frameOf, det_mul, hG, one_mul, frameOf, Matrix.mul_smul]
  · have h : ‖R.det‖ = 1 := by
      have := congrArg det hR
      rw [det_mul, det_conjTranspose, det_one, star_def, mul_conj, normSq_eq_norm_sq] at this
      have h2 : ‖R.det‖ ^ 2 = 1 := by exact_mod_cast this
      exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).1 h2
    rw [frameOf, det_mul, norm_mul, h, mul_one, frameOf, Matrix.smul_mul]

theorem isUnit_frameOf (hd : Jh.det ≠ 0) : IsUnit (frameOf Jh).det := by
  rw [isUnit_iff_ne_zero, ← norm_ne_zero_iff, (candidate_frame hd).1]
  exact one_ne_zero

theorem candidate_iff_closed (hd : Jh.det ≠ 0) (J₀ : M) : Candidate Jh (frameOf Jh * J₀) ↔ (2 : ℂ) • J₀ = rho J₀ := by
  have hu := isUnit_frameOf hd
  have hu' : IsUnit ((frameOf Jh)ᴴ).det := by rw [det_conjTranspose]; exact hu.star
  rw [Candidate, rho_mul, Matrix.mul_assoc, mul_nonsing_inv _ hu', Matrix.mul_one, ← Matrix.mul_smul]
  constructor
  · intro h
    have := congrArg ((frameOf Jh)⁻¹ * ·) h
    simpa only [← Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.one_mul] using this
  · intro h; rw [h]

/-- **Proposition `prop:candidate` (ii), covariance.** The relation holds in one frame if and only if it holds in every frame. -/
theorem candidate_covariant (hd : Jh.det ≠ 0) {G : M} (hG : G.det = 1) (J : M) : Candidate (G * Jh) (G * J) ↔ Candidate Jh J := by
  have hu := isUnit_frameOf hd
  have hd' : (G * Jh).det ≠ 0 := by rwa [det_mul, hG, one_mul]
  have e : J = frameOf Jh * ((frameOf Jh)⁻¹ * J) := by rw [← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
  have e' : G * J = frameOf (G * Jh) * ((frameOf Jh)⁻¹ * J) := by
    rw [(candidate_frame hd).2.1 G hG, Matrix.mul_assoc, ← e]
  rw [e', candidate_iff_closed hd', ← candidate_iff_closed hd, ← e]

/-- **Proposition `prop:candidate` (ii), all solutions:** `J = 0`, `J = 2 L_h` and `J = 2 L_h P(n)` with a unit vector `n`. -/
theorem candidate_solutions (hd : Jh.det ≠ 0) (J : M) :
    Candidate Jh J ↔ J = 0 ∨ J = (2 : ℂ) • frameOf Jh ∨ ∃ n, IsUnitVec n ∧ J = (2 : ℂ) • (frameOf Jh * P n) := by
  have hu := isUnit_frameOf hd
  have e : J = frameOf Jh * ((frameOf Jh)⁻¹ * J) := by rw [← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
  have cancel : ∀ K : M, (frameOf Jh)⁻¹ * J = K ↔ J = frameOf Jh * K := by
    intro K
    constructor
    · intro h; rw [← h, ← e]
    · intro h; rw [h, ← Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.one_mul]
  have h := candidate_iff_closed hd ((frameOf Jh)⁻¹ * J)
  rw [← e] at h
  rw [h, solutions, cancel, cancel]
  simp only [cancel, Matrix.mul_zero, Matrix.mul_smul, Matrix.mul_one]

theorem det_P {n : Fin 3 → ℝ} (hn : IsUnitVec n) : (P n).det = 0 := by
  rw [P, det_smul, herm, det_pos]
  unfold IsUnitVec at hn
  have : (1 : ℝ) ^ 2 - n 0 ^ 2 - n 1 ^ 2 - n 2 ^ 2 = 0 := by linarith
  rw [this]; simp

theorem trace_P (n : Fin 3 → ℝ) : (P n).trace = 1 := by
  rw [P, herm_eq, trace_smul, trace_fin_two_of, smul_eq_mul]
  push_cast; ring

theorem P_injective : Function.Injective P := by
  intro n m h
  have h1 := congrArg ((2 : ℂ) • ·) h
  simp only [two_P_eq_src] at h1
  have h2 := src_injective h1
  ext k
  have hk := congrFun h2 k.succ
  fin_cases k <;> simpa using hk

/-- **Proposition `prop:candidate` (ii), the light-like solutions.** The nonzero solutions with `det J = 0` are exactly the
`J = 2 L_h P(n)` with a unit vector `n`, and `n` is determined by `J`. So the past determines such a source up to a direction. -/
theorem candidate_lightlike (hd : Jh.det ≠ 0) (J : M) :
    (Candidate Jh J ∧ J ≠ 0 ∧ J.det = 0) ↔ ∃! n, IsUnitVec n ∧ J = (2 : ℂ) • (frameOf Jh * P n) := by
  have hu := isUnit_frameOf hd
  have cancel : ∀ K K' : M, frameOf Jh * K = frameOf Jh * K' → K = K' := by
    intro K K' h
    have := congrArg ((frameOf Jh)⁻¹ * ·) h
    simpa only [← Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.one_mul] using this
  constructor
  · rintro ⟨h, h0, hdet⟩
    rcases (candidate_solutions hd J).1 h with h1 | h1 | ⟨n, hn, h1⟩
    · exact absurd h1 h0
    · rw [h1, det_smul] at hdet
      exact absurd hdet (mul_ne_zero (by simp) hu.ne_zero)
    · refine ⟨n, ⟨hn, h1⟩, fun m ⟨_, hm⟩ => ?_⟩
      rw [h1] at hm
      exact P_injective (cancel _ _ (smul_right_injective _ (two_ne_zero (α := ℂ)) hm)).symm
  · rintro ⟨n, ⟨hn, h1⟩, _⟩
    refine ⟨(candidate_solutions hd J).2 (Or.inr (Or.inr ⟨n, hn, h1⟩)), fun h0 => ?_, ?_⟩
    · rw [h1] at h0
      have h2 := cancel (P n) 0 (by simpa using h0)
      have := trace_P n
      rw [h2] at this; simp at this
    · rw [h1, det_smul, det_mul, det_P hn]; simp

/-- **Proposition `prop:candidate` (ii), the solution `J = 2 L_h`** is excluded if the source form with costs that are not negative holds
in the units `L_h e_I`. Only channel 0 is used. -/
theorem candidate_two_excluded (hd : Jh.det ≠ 0) {τE hb ε H : ℝ} (hτ : 0 < τE) (hε : ε = 1 ∨ ε = -1) (hH : 0 ≤ H) {Z : Fin 4 → ℂ}
    (hZ : Channel τE hb ε H (Z 0)) : ∑ a, Z a • (frameOf Jh * e a) ≠ (2 : ℂ) • frameOf Jh := by
  have hu := isUnit_frameOf hd
  intro h
  refine two_not_source hτ hε hH hZ ?_
  have h1 : frameOf Jh * src Z = frameOf Jh * ((2 : ℂ) • (1 : M)) := by
    rw [src, Finset.mul_sum, Matrix.mul_smul, Matrix.mul_one, ← h]
    simp only [Matrix.mul_smul]
  have := congrArg ((frameOf Jh)⁻¹ * ·) h1
  simpa only [← Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.one_mul] using this

/-- **Proposition `prop:candidate` (ii), the last form:** the relation is equivalent to `2 J J_hᴴ = |det J_h|^{1/2} J Jᴴ`. -/
theorem candidate_iff (hd : Jh.det ≠ 0) (J : M) : Candidate Jh J ↔ (2 : ℂ) • (J * Jhᴴ) = ((√ ‖Jh.det‖ : ℝ) : ℂ) • rho J := by
  have hu := isUnit_frameOf hd
  have hu' : IsUnit ((frameOf Jh)ᴴ).det := by rw [det_conjTranspose]; exact hu.star
  have hs : ((√ ‖Jh.det‖ : ℝ) : ℂ) ≠ 0 := by
    exact_mod_cast (Real.sqrt_pos.2 (norm_pos_iff.2 hd)).ne'
  have e : Jhᴴ = ((√ ‖Jh.det‖ : ℝ) : ℂ) • (frameOf Jh)ᴴ := by
    rw [frameOf, conjTranspose_smul, smul_smul]
    simp [hs]
  have h1 : Candidate Jh J ↔ (2 : ℂ) • (J * (frameOf Jh)ᴴ) = rho J := by
    rw [Candidate]
    constructor
    · intro h; rw [← Matrix.smul_mul, h, Matrix.mul_assoc, nonsing_inv_mul _ hu', Matrix.mul_one]
    · intro h; rw [← h, Matrix.smul_mul, Matrix.mul_assoc, mul_nonsing_inv _ hu', Matrix.mul_one]
  rw [h1, e, Matrix.mul_smul, smul_comm]
  exact (smul_right_injective M hs).eq_iff.symm

/-- **Proposition `prop:candidate` (iii).** If almost all sources of the past have the form `A(x') P(n)` with one and the same unit vector `n`,
then `det J_h = 0`. -/
theorem candidate_same_direction {X : Type*} [MeasurableSpace X] {μ : Measure X} {k : X → ℝ} {P' J : X → M}
    (hJ : MInt μ (wsource k P' J)) {n : Fin 3 → ℝ} (hn : IsUnitVec n) (h : ∀ᵐ x ∂μ, ∃ A : M, J x = A * P n) :
    (accJ μ k P' J).det = 0 := by
  have e : accJ μ k P' J = accJ μ k P' J * P n := by
    rw [accJ, ← mint_mul_right hJ]
    ext i j
    simp only [mint, Matrix.of_apply]
    refine integral_congr_ae (h.mono ?_)
    rintro x ⟨A, hx⟩
    have : wsource k P' J x = wsource k P' J x * P n := by
      rw [wsource, hx, Matrix.smul_mul, Matrix.mul_assoc, Matrix.mul_assoc, P_mul_self hn]
    exact congrFun (congrFun this i) j
  rw [e, det_mul, det_P hn, mul_zero]

end Candidate

section Examples

/-- Text after `eq:Jh`: with `k = P = 1`, for two orthogonal projectors as past sources the determinant of `J_h` is 1, and it is 0 if one of
them is multiplied from the right by `e₂`, although no closure changes. -/
theorem right_factor_example : ∃ p q : M, p * p = p ∧ q * q = q ∧ pᴴ = p ∧ qᴴ = q ∧ p * q = 0 ∧ (p + q).det = 1 ∧ (p + q * e 2).det = 0 ∧
    rho (q * e 2) = rho q := by
  refine ⟨!![1, 0; 0, 0], !![0, 0; 0, 1], ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp
  · ext i j; fin_cases i <;> fin_cases j <;> simp
  · ext i j; fin_cases i <;> fin_cases j <;> simp
  · ext i j; fin_cases i <;> fin_cases j <;> simp
  · ext i j; fin_cases i <;> fin_cases j <;> simp
  · simp [det_fin_two]
  · simp [det_fin_two, e, qj]
  · ext i j; fin_cases i <;> fin_cases j <;> simp [rho, e, qj, Matrix.mul_apply, Fin.sum_univ_two]

theorem det_three (c : Fin 3 → ℂ) (n : Fin 3 → Fin 3 → ℝ) :
    (∑ i, c i • ((2 : ℂ) • P (n i))).det = (∑ i, c i) ^ 2 - ∑ k, (∑ i, c i * n i k) ^ 2 := by
  have h : ∑ i, c i • ((2 : ℂ) • P (n i)) = !![(∑ i, c i) + ∑ i, c i * n i 2, (∑ i, c i * n i 0) - I * ∑ i, c i * n i 1;
      (∑ i, c i * n i 0) + I * ∑ i, c i * n i 1, (∑ i, c i) - ∑ i, c i * n i 2] := by
    simp only [two_smul_P, herm_eq, Fin.sum_univ_three]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  rw [h, det_fin_two_of]
  simp only [Fin.sum_univ_three]
  linear_combination (c 0 * n 0 1 + c 1 * n 1 1 + c 2 * n 2 1) ^ 2 * I_sq

/-- Text after `prop:candidate`: three past sources `2 P(n_i)` of equal weight, with unit vectors `n_i` at 120° to each other, add up to
`det J_h = 9`. If they arrive with the phases `1`, `e^{2πh/3}`, `e^{4πh/3}`, then `det J_h = 0`, and the sum of the closures is the same. -/
theorem three_sources {n : Fin 3 → Fin 3 → ℝ} (hu : ∀ i, IsUnitVec (n i)) (h : ∀ i j, i ≠ j → n i ⬝ᵥ n j = -1 / 2) :
    (∑ i, (2 : ℂ) • P (n i)).det = 9 ∧
    (∑ i : Fin 3, Complex.exp (2 * Real.pi * I / 3) ^ (i : ℕ) • ((2 : ℂ) • P (n i))).det = 0 ∧
    ∑ i : Fin 3, rho (Complex.exp (2 * Real.pi * I / 3) ^ (i : ℕ) • ((2 : ℂ) • P (n i))) = ∑ i, rho ((2 : ℂ) • P (n i)) := by
  set w := Complex.exp (2 * Real.pi * I / 3) with hw
  have hp : IsPrimitiveRoot w 3 := by simpa using Complex.isPrimitiveRoot_exp 3 (by norm_num)
  have w3 : w ^ 3 = 1 := hp.pow_eq_one
  have ws : 1 + w + w ^ 2 = 0 := by
    have := hp.geom_sum_eq_zero (by norm_num)
    simpa [Finset.sum_range_succ] using this
  have u : ∀ i, (n i 0 : ℂ) ^ 2 + (n i 1 : ℂ) ^ 2 + (n i 2 : ℂ) ^ 2 = 1 := fun i => by exact_mod_cast hu i
  have d : ∀ i j, i ≠ j → (n i 0 : ℂ) * n j 0 + (n i 1 : ℂ) * n j 1 + (n i 2 : ℂ) * n j 2 = -1 / 2 := fun i j hij => by
    have := h i j hij
    simp only [dotProduct, Fin.sum_univ_three] at this
    exact_mod_cast congrArg (fun x : ℝ => (x : ℂ)) this
  have d01 := d 0 1 (by decide)
  have d02 := d 0 2 (by decide)
  have d12 := d 1 2 (by decide)
  refine ⟨?_, ?_, Finset.sum_congr rfl fun i _ => ?_⟩
  · have := det_three (fun _ => 1) n
    simp only [one_smul] at this
    rw [this]
    simp only [Fin.sum_univ_three]
    linear_combination -(u 0) - u 1 - u 2 - 2 * d01 - 2 * d02 - 2 * d12
  · rw [det_three]
    simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero, pow_one]
    linear_combination -(u 0) - w ^ 2 * u 1 - w ^ 4 * u 2 - 2 * w * d01 - 2 * w ^ 2 * d02 - 2 * w ^ 3 * d12 +
      3 * w * ws
  · have hn : ‖w ^ (i : ℕ)‖ = 1 := by rw [norm_pow, hp.norm'_eq_one (by norm_num), one_pow]
    have : w ^ (i : ℕ) * star (w ^ (i : ℕ)) = 1 := by rw [star_def, mul_conj, normSq_eq_norm_sq, hn]; simp
    rw [rho, conjTranspose_smul, smul_mul_smul_comm, this, one_smul, rho]

end Examples

section FlatPast

open Set

/-- The past of an event in flat spacetime, in terms of the lag `t = p.1` and the displacement `x = p.2`: `t ≥ 0` and `|x| ≤ t`. -/
def flatPast : Set (ℝ × (Fin 3 → ℝ)) := {p | 0 ≤ p.1 ∧ p.2 ⬝ᵥ p.2 ≤ p.1 ^ 2}

/-- The proper time `√(t² - |x|²)`. -/
noncomputable def properTime (p : ℝ × (Fin 3 → ℝ)) : ℝ := √ (p.1 ^ 2 - p.2 ⬝ᵥ p.2)

theorem dot_self_nonneg (x : Fin 3 → ℝ) : 0 ≤ x ⬝ᵥ x := by
  simp only [dotProduct, Fin.sum_univ_three]
  nlinarith [mul_self_nonneg (x 0), mul_self_nonneg (x 1), mul_self_nonneg (x 2)]

/-- Along the time axis: the substitution `t = √(τ² + a)`. -/
theorem slice {a : ℝ} (ha : 0 ≤ a) (K : ℝ → ENNReal) :
    ∫⁻ t in Ioi (√ a), K (√ (t ^ 2 - a)) = ∫⁻ τ in Ioi 0, ENNReal.ofReal (τ / √ (τ ^ 2 + a)) * K τ := by
  have hpos : ∀ τ ∈ Ioi (0 : ℝ), 0 < τ ^ 2 + a := fun τ hτ => by have : 0 < τ := hτ; positivity
  have himg : (fun τ => √ (τ ^ 2 + a)) '' Ioi 0 = Ioi (√ a) := by
    ext t
    constructor
    · rintro ⟨τ, hτ, rfl⟩
      have h0 : 0 < τ := hτ
      exact Real.sqrt_lt_sqrt ha (by nlinarith)
    · intro ht
      have ht' : √ a < t := ht
      have h0 : 0 < t := (Real.sqrt_nonneg a).trans_lt ht'
      have h1 : a < t ^ 2 := (Real.sqrt_lt' h0).1 ht'
      refine ⟨√ (t ^ 2 - a), Real.sqrt_pos.2 (by linarith), ?_⟩
      simp only
      rw [Real.sq_sqrt (by linarith), sub_add_cancel, Real.sqrt_sq h0.le]
  have hinj : InjOn (fun τ => √ (τ ^ 2 + a)) (Ioi 0) := by
    intro x hx y hy hxy
    have hx' : 0 < x := hx
    have hy' : 0 < y := hy
    have h2 := (Real.sqrt_inj (hpos x hx).le (hpos y hy).le).1 hxy
    exact (pow_left_inj₀ hx'.le hy'.le two_ne_zero).1 (by linarith)
  have hder : ∀ τ ∈ Ioi (0 : ℝ), HasDerivWithinAt (fun τ => √ (τ ^ 2 + a)) (τ / √ (τ ^ 2 + a)) (Ioi 0) τ := by
    intro τ hτ
    have h1 : HasDerivAt (fun τ : ℝ => τ ^ 2 + a) (2 * τ) τ := by simpa using (hasDerivAt_pow 2 τ).add_const a
    convert (h1.sqrt (hpos τ hτ).ne').hasDerivWithinAt using 1
    field_simp
  rw [← himg, lintegral_image_eq_lintegral_abs_deriv_mul measurableSet_Ioi hder hinj]
  refine setLIntegral_congr_fun measurableSet_Ioi fun τ hτ => ?_
  have h0 : 0 < τ := hτ
  rw [abs_of_nonneg (by positivity), Real.sq_sqrt (hpos τ hτ).le, add_sub_cancel_right, Real.sqrt_sq h0.le]

/-- The surface of constant proper time has infinite volume, in the form that is needed. -/
theorem hyperboloid_infinite {τ : ℝ} (hτ : 0 < τ) : ∫⁻ x : Fin 3 → ℝ, ENNReal.ofReal (τ / √ (τ ^ 2 + x ⬝ᵥ x)) = ⊤ := by
  refine ENNReal.eq_top_of_forall_nnreal_le fun c => ?_
  set R : ℝ := max (max τ 1) (c / (4 * τ)) with hR
  have R1 : τ ≤ R := (le_max_left _ _).trans (le_max_left _ _)
  have R2 : 1 ≤ R := (le_max_right _ _).trans (le_max_left _ _)
  have R3 : (c : ℝ) ≤ 4 * τ * R := by
    have : (c : ℝ) / (4 * τ) ≤ R := le_max_right _ _
    rwa [div_le_iff₀ (by positivity), mul_comm] at this
  have hvol : volume (Icc (fun _ => -R) (fun _ => R) : Set (Fin 3 → ℝ)) = ENNReal.ofReal ((2 * R) ^ 3) := by
    rw [Real.volume_Icc_pi]
    simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    rw [← ENNReal.ofReal_pow (by linarith)]
    congr 2; ring
  calc (c : ENNReal) ≤ ENNReal.ofReal (τ / (2 * R)) * ENNReal.ofReal ((2 * R) ^ 3) := by
        rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_coe_nnreal]
        refine ENNReal.ofReal_le_ofReal ?_
        have e : τ / (2 * R) * (2 * R) ^ 3 = 4 * τ * R * R := by field_simp; ring
        rw [e]
        nlinarith [mul_pos hτ (by linarith : 0 < R)]
    _ = ∫⁻ _ in (Icc (fun _ => -R) (fun _ => R) : Set (Fin 3 → ℝ)), ENNReal.ofReal (τ / (2 * R)) := by
        rw [setLIntegral_const, hvol]
    _ ≤ ∫⁻ x in (Icc (fun _ => -R) (fun _ => R) : Set (Fin 3 → ℝ)), ENNReal.ofReal (τ / √ (τ ^ 2 + x ⬝ᵥ x)) := by
        refine setLIntegral_mono' measurableSet_Icc fun x hx => ENNReal.ofReal_le_ofReal ?_
        have hx2 : ∀ i, x i * x i ≤ R * R := fun i => by
          have h1 := hx.1 i
          have h2 := hx.2 i
          simp only at h1 h2
          nlinarith
        have hle : τ ^ 2 + x ⬝ᵥ x ≤ (2 * R) ^ 2 := by
          simp only [dotProduct, Fin.sum_univ_three]
          nlinarith [hx2 0, hx2 1, hx2 2]
        have hp : 0 < τ ^ 2 + x ⬝ᵥ x := by have := dot_self_nonneg x; positivity
        exact div_le_div_of_nonneg_left hτ.le (Real.sqrt_pos.2 hp) (Real.sqrt_le_iff.2 ⟨by linarith, hle⟩)
    _ ≤ _ := setLIntegral_le_lintegral _ _

/-- Text after `eq:Jh`: over the whole past of an event in flat spacetime the integral of every nonzero kernel `k ≥ 0` that depends on the
proper time alone is infinite. The kernel is a measurable function, and nonzero means not almost everywhere zero on `(0, ∞)`. -/
theorem kernel_infinite {k : ℝ → ENNReal} (hk : Measurable k) (h0 : ¬ ∀ᵐ τ ∂volume.restrict (Ioi (0 : ℝ)), k τ = 0) :
    ∫⁻ p in flatPast, k (properTime p) = ⊤ := by
  have hdot : Continuous fun x : Fin 3 → ℝ => x ⬝ᵥ x := by unfold dotProduct; fun_prop
  have hτ : Measurable properTime := by
    unfold properTime
    exact ((continuous_fst.pow 2).sub (hdot.comp continuous_snd)).sqrt.measurable
  set C : Set (ℝ × (Fin 3 → ℝ)) := {p | √ (p.2 ⬝ᵥ p.2) < p.1} with hC
  have hCm : MeasurableSet C := measurableSet_lt (hdot.comp continuous_snd).sqrt.measurable measurable_fst
  have hsub : C ⊆ flatPast := by
    intro p hp
    have hp' : √ (p.2 ⬝ᵥ p.2) < p.1 := hp
    have h1 : 0 < p.1 := (Real.sqrt_nonneg _).trans_lt hp'
    exact ⟨h1.le, ((Real.sqrt_lt' h1).1 hp').le⟩
  refine top_le_iff.1 ?_
  refine le_trans ?_ (lintegral_mono_set hsub)
  have hmm : Measurable (C.indicator fun p => k (properTime p)) := (hk.comp hτ).indicator hCm
  rw [← lintegral_indicator hCm, Measure.volume_eq_prod, lintegral_prod_symm _ hmm.aemeasurable]
  have e : ∀ x : Fin 3 → ℝ, ∫⁻ t : ℝ, C.indicator (fun p => k (properTime p)) (t, x) =
      ∫⁻ τ in Ioi 0, ENNReal.ofReal (τ / √ (τ ^ 2 + x ⬝ᵥ x)) * k τ := by
    intro x
    rw [← slice (dot_self_nonneg x) k, ← lintegral_indicator measurableSet_Ioi]
    rfl
  simp only [e]
  have hm : Measurable fun q : (Fin 3 → ℝ) × ℝ => ENNReal.ofReal (q.2 / √ (q.2 ^ 2 + q.1 ⬝ᵥ q.1)) * k q.2 := by
    refine Measurable.mul ?_ (hk.comp measurable_snd)
    exact (measurable_snd.div ((continuous_snd.pow 2).add (hdot.comp continuous_fst)).sqrt.measurable).ennreal_ofReal
  rw [lintegral_lintegral_swap hm.aemeasurable]
  have e2 : ∫⁻ τ in Ioi 0, ∫⁻ x : Fin 3 → ℝ, ENNReal.ofReal (τ / √ (τ ^ 2 + x ⬝ᵥ x)) * k τ = ∫⁻ τ in Ioi 0, ⊤ * k τ := by
    refine setLIntegral_congr_fun measurableSet_Ioi fun τ hτ' => ?_
    rw [lintegral_mul_const, hyperboloid_infinite hτ']
    exact (measurable_const.div ((continuous_const.add hdot).sqrt.measurable)).ennreal_ofReal
  rw [e2, lintegral_const_mul _ hk, ENNReal.top_mul]
  intro h
  exact h0 ((lintegral_eq_zero_iff hk).1 h)

end FlatPast

section GearSystem

/-- The equation `eq:gears` for `N` directions read in one frame: `s_i dn_i/dλ = (∑_{j ≠ i} g_ij n_j) × n_i`. The couplings `g t i j`
may depend on the parameter `t`. -/
def GearSystem {N : ℕ} (s : Fin N → ℝ) (g : ℝ → Fin N → Fin N → ℝ) (n : Fin N → ℝ → Fin 3 → ℝ) : Prop :=
  ∀ i t, DifferentiableAt ℝ (n i) t ∧
    s i • deriv (n i) t = (∑ j ∈ Finset.univ.erase i, g t i j • n j t) ⨯₃ n i t

/-- The volume `V = n₁ · (n₂ × n₃)`. -/
def vol (a b c : Fin 3 → ℝ) : ℝ := a ⬝ᵥ (b ⨯₃ c)

theorem hasDerivAt_dot {a b : ℝ → Fin 3 → ℝ} {a' b' : Fin 3 → ℝ} {t : ℝ} (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) :
    HasDerivAt (fun t => a t ⬝ᵥ b t) (a' ⬝ᵥ b t + a t ⬝ᵥ b') t := by
  rw [hasDerivAt_pi] at ha hb
  simp only [dotProduct, Fin.sum_univ_three]
  convert (((ha 0).mul (hb 0)).add ((ha 1).mul (hb 1))).add ((ha 2).mul (hb 2)) using 1
  ring

/-- The rotation equation `dn/dλ = ω × n`: `n` turns about the axis `ω` with the rate `|ω|`. -/
def TurnsAbout (ω : ℝ → Fin 3 → ℝ) (n : ℝ → Fin 3 → ℝ) : Prop := ∀ t, HasDerivAt n (ω t ⨯₃ n t) t

/-- Two directions with a coupling `f`, which may depend on the parameter: the common core of both cases of `prop:gears` (i). -/
theorem two_directions {s₁ s₂ : ℝ} (h₁ : 0 < s₁) (h₂ : 0 < s₂) {f : ℝ → ℝ} {n₁ n₂ : ℝ → Fin 3 → ℝ}
    (hn₁ : ∀ t, HasDerivAt n₁ (s₁⁻¹ • ((f t • n₂ t) ⨯₃ n₁ t)) t) (hn₂ : ∀ t, HasDerivAt n₂ (s₂⁻¹ • ((f t • n₁ t) ⨯₃ n₂ t)) t) :
    (∀ t t', n₁ t ⬝ᵥ n₂ t = n₁ t' ⬝ᵥ n₂ t') ∧
    (∀ t t', s₁ • n₁ t + s₂ • n₂ t = s₁ • n₁ t' + s₂ • n₂ t') ∧
    TurnsAbout (fun t => (f t / (s₁ * s₂)) • (s₁ • n₁ t + s₂ • n₂ t)) n₁ ∧
    TurnsAbout (fun t => (f t / (s₁ * s₂)) • (s₁ • n₁ t + s₂ • n₂ t)) n₂ := by
  refine ⟨fun t t' => ?_, fun t t' => ?_, fun t => ?_, fun t => ?_⟩
  · have h : ∀ t, HasDerivAt (fun t => n₁ t ⬝ᵥ n₂ t) 0 t := by
      intro t
      convert hasDerivAt_dot (hn₁ t) (hn₂ t) using 1
      simp [dotProduct, Fin.sum_univ_three, cross_apply]
      ring
    exact is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t t'
  · have h : ∀ t, HasDerivAt (fun t => s₁ • n₁ t + s₂ • n₂ t) 0 t := by
      intro t
      convert ((hn₁ t).const_smul s₁).add ((hn₂ t).const_smul s₂) using 1
      rw [smul_smul, smul_smul, mul_inv_cancel₀ h₁.ne', mul_inv_cancel₀ h₂.ne', one_smul, one_smul]
      ext i
      fin_cases i <;> simp [cross_apply] <;> ring
    exact is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t t'
  · convert hn₁ t using 1
    ext i
    fin_cases i <;> simp [cross_apply] <;> field_simp
  · convert hn₂ t using 1
    ext i
    fin_cases i <;> simp [cross_apply] <;> field_simp

/-- Directions that are parallel or antiparallel at one value of the parameter are at rest. -/
theorem two_directions_parallel {s₁ s₂ : ℝ} (h₁ : 0 < s₁) (h₂ : 0 < s₂) {f : ℝ → ℝ} {n₁ n₂ : ℝ → Fin 3 → ℝ}
    (hn₁ : ∀ t, HasDerivAt n₁ (s₁⁻¹ • ((f t • n₂ t) ⨯₃ n₁ t)) t) (hn₂ : ∀ t, HasDerivAt n₂ (s₂⁻¹ • ((f t • n₁ t) ⨯₃ n₂ t)) t)
    (u₁ : ∀ t, IsUnitVec (n₁ t)) (u₂ : ∀ t, IsUnitVec (n₂ t)) {t₀ : ℝ} (hp : n₁ t₀ = n₂ t₀ ∨ n₁ t₀ = -n₂ t₀) (t : ℝ) :
    n₁ t = n₁ t₀ ∧ n₂ t = n₂ t₀ := by
  have hx := (two_directions h₁ h₂ hn₁ hn₂).1
  have key : ∀ t, n₂ t ⨯₃ n₁ t = 0 := by
    intro t
    have e : (n₁ t ⬝ᵥ n₂ t) ^ 2 = 1 := by
      rw [hx t t₀]
      have := u₂ t₀
      simp only [IsUnitVec] at this
      rcases hp with hp | hp <;> rw [hp] <;> simp only [dotProduct, Fin.sum_univ_three, Pi.neg_apply]
      · have h : n₂ t₀ 0 * n₂ t₀ 0 + n₂ t₀ 1 * n₂ t₀ 1 + n₂ t₀ 2 * n₂ t₀ 2 = 1 := by linarith
        rw [h]; norm_num
      · have h : -n₂ t₀ 0 * n₂ t₀ 0 + -n₂ t₀ 1 * n₂ t₀ 1 + -n₂ t₀ 2 * n₂ t₀ 2 = -1 := by linarith
        rw [h]; norm_num
    have a := u₁ t
    have b := u₂ t
    simp only [IsUnitVec] at a b
    simp only [dotProduct, Fin.sum_univ_three] at e
    have hsum : (n₂ t 1 * n₁ t 2 - n₂ t 2 * n₁ t 1) ^ 2 + (n₂ t 2 * n₁ t 0 - n₂ t 0 * n₁ t 2) ^ 2 +
        (n₂ t 0 * n₁ t 1 - n₂ t 1 * n₁ t 0) ^ 2 = 0 := by
      linear_combination (n₂ t 0 ^ 2 + n₂ t 1 ^ 2 + n₂ t 2 ^ 2) * a + b - e
    have c0 : n₂ t 1 * n₁ t 2 - n₂ t 2 * n₁ t 1 = 0 := by nlinarith [sq_nonneg (n₂ t 1 * n₁ t 2 - n₂ t 2 * n₁ t 1), sq_nonneg (n₂ t 2 * n₁ t 0 - n₂ t 0 * n₁ t 2), sq_nonneg (n₂ t 0 * n₁ t 1 - n₂ t 1 * n₁ t 0)]
    have c1 : n₂ t 2 * n₁ t 0 - n₂ t 0 * n₁ t 2 = 0 := by nlinarith [sq_nonneg (n₂ t 1 * n₁ t 2 - n₂ t 2 * n₁ t 1), sq_nonneg (n₂ t 2 * n₁ t 0 - n₂ t 0 * n₁ t 2), sq_nonneg (n₂ t 0 * n₁ t 1 - n₂ t 1 * n₁ t 0)]
    have c2 : n₂ t 0 * n₁ t 1 - n₂ t 1 * n₁ t 0 = 0 := by nlinarith [sq_nonneg (n₂ t 1 * n₁ t 2 - n₂ t 2 * n₁ t 1), sq_nonneg (n₂ t 2 * n₁ t 0 - n₂ t 0 * n₁ t 2), sq_nonneg (n₂ t 0 * n₁ t 1 - n₂ t 1 * n₁ t 0)]
    ext i
    fin_cases i <;> simp [cross_apply, c0, c1, c2]
  have key' : ∀ t, n₁ t ⨯₃ n₂ t = 0 := fun t => by rw [← cross_anticomm, key, neg_zero]
  have r₁ : ∀ t, HasDerivAt n₁ 0 t := by
    intro t; have := hn₁ t; rw [LinearMap.map_smul₂, key] at this; simpa using this
  have r₂ : ∀ t, HasDerivAt n₂ 0 t := by
    intro t; have := hn₂ t; rw [LinearMap.map_smul₂, key'] at this; simpa using this
  exact ⟨is_const_of_deriv_eq_zero (fun t => (r₁ t).differentiableAt) (fun t => (r₁ t).deriv) t t₀,
    is_const_of_deriv_eq_zero (fun t => (r₂ t).differentiableAt) (fun t => (r₂ t).deriv) t t₀⟩

/-- The length of a vector of `ℝ³`. -/
noncomputable def len (v : Fin 3 → ℝ) : ℝ := √ (v ⬝ᵥ v)

theorem len_smul (c : ℝ) (v : Fin 3 → ℝ) : len (c • v) = |c| * len v := by
  rw [len, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, Real.sqrt_mul (mul_self_nonneg c),
    Real.sqrt_mul_self_eq_abs, len]

/-- **Proposition `prop:gears` (i).** For two directions under `eq:gears`, with `s_i > 0` and `g₁₂ = g₂₁` (which may depend on the parameter),
`x₁₂ = n₁ · n₂` is constant, the axis `K = s₁ n₁ + s₂ n₂` is constant, and both directions turn about `K`: `dn_i/dλ = ω × n_i` with the
same `ω = g₁₂ K / (s₁ s₂)`, whose length is the rate `|g₁₂| |K| / (s₁ s₂)` (the sign of `g₁₂` is the sense of the turn). If the
directions are parallel or antiparallel at one value of the parameter, both are at rest. -/
theorem gears_two {s : Fin 2 → ℝ} (hs : ∀ i, 0 < s i) {g : ℝ → Fin 2 → Fin 2 → ℝ} (hg : ∀ t i j, g t i j = g t j i)
    {n : Fin 2 → ℝ → Fin 3 → ℝ} (hu : ∀ i t, IsUnitVec (n i t)) (h : GearSystem s g n) :
    (∀ t t', n 0 t ⬝ᵥ n 1 t = n 0 t' ⬝ᵥ n 1 t') ∧
    (∀ t t', s 0 • n 0 t + s 1 • n 1 t = s 0 • n 0 t' + s 1 • n 1 t') ∧
    (∀ i, TurnsAbout (fun t => (g t 0 1 / (s 0 * s 1)) • (s 0 • n 0 t + s 1 • n 1 t)) (n i)) ∧
    (∀ t, len ((g t 0 1 / (s 0 * s 1)) • (s 0 • n 0 t + s 1 • n 1 t)) =
      |g t 0 1| * len (s 0 • n 0 t + s 1 • n 1 t) / (s 0 * s 1)) ∧
    (∀ t₀, n 0 t₀ = n 1 t₀ ∨ n 0 t₀ = -n 1 t₀ → ∀ i t, n i t = n i t₀) := by
  have hd : ∀ i t, HasDerivAt (n i) ((s i)⁻¹ • ((∑ j ∈ Finset.univ.erase i, g t i j • n j t) ⨯₃ n i t)) t := by
    intro i t
    obtain ⟨h1, h2⟩ := h i t
    rw [← h2, smul_smul, inv_mul_cancel₀ (hs i).ne', one_smul]
    exact h1.hasDerivAt
  have e0 : Finset.univ.erase (0 : Fin 2) = {1} := by decide
  have e1 : Finset.univ.erase (1 : Fin 2) = {0} := by decide
  have h0 := hd 0
  have h1 := hd 1
  simp only [e0, e1, Finset.sum_singleton] at h0 h1
  simp only [fun t => hg t 1 0] at h1
  obtain ⟨a, b, c, d⟩ := two_directions (hs 0) (hs 1) h0 h1
  refine ⟨a, b, fun i => ?_, fun t => ?_, fun t₀ hp i t => ?_⟩
  · fin_cases i
    · exact c
    · exact d
  · rw [len_smul, abs_div, abs_of_pos (mul_pos (hs 0) (hs 1))]; ring
  · have := two_directions_parallel (hs 0) (hs 1) h0 h1 (hu 0) (hu 1) hp t
    fin_cases i
    · exact this.1
    · exact this.2

/-- The gradient of a function on `ℝ³`. -/
noncomputable def grad (F : (Fin 3 → ℝ) → ℝ) (v : Fin 3 → ℝ) : Fin 3 → ℝ := fun i => fderiv ℝ F v (Pi.single i 1)

theorem grad_energy {E : ℝ → ℝ} {v w : Fin 3 → ℝ} (hE : DifferentiableAt ℝ E (v ⬝ᵥ w)) :
    grad (fun v => E (v ⬝ᵥ w)) v = deriv E (v ⬝ᵥ w) • w := by
  let L : (Fin 3 → ℝ) →L[ℝ] ℝ := ∑ i, w i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 3 => ℝ) i
  have hL : ∀ v : Fin 3 → ℝ, L v = v ⬝ᵥ w := by
    intro v; simp [L, dotProduct, Fin.sum_univ_three, mul_comm]
  have h : HasFDerivAt (fun v => E (v ⬝ᵥ w)) (deriv E (v ⬝ᵥ w) • L) v := by
    have h1 : HasDerivAt E (deriv E (v ⬝ᵥ w)) (L v) := by rw [hL]; exact hE.hasDerivAt
    have := h1.comp_hasFDerivAt v L.hasFDerivAt
    simpa only [Function.comp_def, hL] using this
  ext i
  rw [grad, h.fderiv]
  simp [hL]

/-- **Proposition `prop:gears` (i), any energy.** The same holds if the energy is any differentiable function `E` of `x₁₂`, that is, for
`s_i dn_i/dλ = ∇_i E(n₁ · n₂) × n_i`: `x₁₂` and the axis `K` are constant, both directions turn about `K` with the same `ω`, whose
length is the constant rate `|E'(x₁₂)| |K| / (s₁ s₂)`, and parallel or antiparallel directions are at rest. -/
theorem gears_two_energy {s₁ s₂ : ℝ} (h₁ : 0 < s₁) (h₂ : 0 < s₂) {E : ℝ → ℝ} (hE : Differentiable ℝ E) {n₁ n₂ : ℝ → Fin 3 → ℝ}
    (u₁ : ∀ t, IsUnitVec (n₁ t)) (u₂ : ∀ t, IsUnitVec (n₂ t))
    (hn₁ : ∀ t, HasDerivAt n₁ (s₁⁻¹ • (grad (fun v => E (v ⬝ᵥ n₂ t)) (n₁ t) ⨯₃ n₁ t)) t)
    (hn₂ : ∀ t, HasDerivAt n₂ (s₂⁻¹ • (grad (fun v => E (n₁ t ⬝ᵥ v)) (n₂ t) ⨯₃ n₂ t)) t) :
    (∀ t t', n₁ t ⬝ᵥ n₂ t = n₁ t' ⬝ᵥ n₂ t') ∧
    (∀ t t', s₁ • n₁ t + s₂ • n₂ t = s₁ • n₁ t' + s₂ • n₂ t') ∧
    (∀ t₀, TurnsAbout (fun _ => (deriv E (n₁ t₀ ⬝ᵥ n₂ t₀) / (s₁ * s₂)) • (s₁ • n₁ t₀ + s₂ • n₂ t₀)) n₁ ∧
      TurnsAbout (fun _ => (deriv E (n₁ t₀ ⬝ᵥ n₂ t₀) / (s₁ * s₂)) • (s₁ • n₁ t₀ + s₂ • n₂ t₀)) n₂ ∧
      len ((deriv E (n₁ t₀ ⬝ᵥ n₂ t₀) / (s₁ * s₂)) • (s₁ • n₁ t₀ + s₂ • n₂ t₀)) =
        |deriv E (n₁ t₀ ⬝ᵥ n₂ t₀)| * len (s₁ • n₁ t₀ + s₂ • n₂ t₀) / (s₁ * s₂)) ∧
    (∀ t₀, n₁ t₀ = n₂ t₀ ∨ n₁ t₀ = -n₂ t₀ → ∀ t, n₁ t = n₁ t₀ ∧ n₂ t = n₂ t₀) := by
  have k₁ : ∀ t, HasDerivAt n₁ (s₁⁻¹ • ((deriv E (n₁ t ⬝ᵥ n₂ t) • n₂ t) ⨯₃ n₁ t)) t := by
    intro t; rw [← grad_energy hE.differentiableAt]; exact hn₁ t
  have k₂ : ∀ t, HasDerivAt n₂ (s₂⁻¹ • ((deriv E (n₁ t ⬝ᵥ n₂ t) • n₁ t) ⨯₃ n₂ t)) t := by
    intro t
    have := hn₂ t
    simp only [dotProduct_comm (n₁ t)] at this ⊢
    rwa [grad_energy hE.differentiableAt] at this
  obtain ⟨a, b, c, d⟩ := two_directions h₁ h₂ (f := fun t => deriv E (n₁ t ⬝ᵥ n₂ t)) k₁ k₂
  refine ⟨a, b, fun t₀ => ⟨fun t => ?_, fun t => ?_, ?_⟩, fun t₀ hp t => two_directions_parallel h₁ h₂ k₁ k₂ u₁ u₂ hp t⟩
  · have := c t; simp only [a t t₀, b t t₀] at this; exact this
  · have := d t; simp only [a t t₀, b t t₀] at this; exact this
  · rw [len_smul, abs_div, abs_of_pos (mul_pos h₁ h₂)]; ring

/-- **Proposition `prop:gears` (ii), the rates.** For three directions, `dx₁₂/dλ = V (g₁₃/s₁ - g₂₃/s₂)`, `dx₂₃/dλ = V (g₁₂/s₂ - g₁₃/s₃)` and
`dx₃₁/dλ = V (g₂₃/s₃ - g₁₂/s₁)`, with the volume `V`. (The indices 1, 2, 3 are 0, 1, 2 here.) No unit length is used. -/
theorem gears_three {s : Fin 3 → ℝ} (hs : ∀ i, 0 < s i) {g : ℝ → Fin 3 → Fin 3 → ℝ} (hg : ∀ t i j, g t i j = g t j i)
    {n : Fin 3 → ℝ → Fin 3 → ℝ} (h : GearSystem s g n) (t : ℝ) :
    HasDerivAt (fun t => n 0 t ⬝ᵥ n 1 t) (vol (n 0 t) (n 1 t) (n 2 t) * (g t 0 2 / s 0 - g t 1 2 / s 1)) t ∧
    HasDerivAt (fun t => n 1 t ⬝ᵥ n 2 t) (vol (n 0 t) (n 1 t) (n 2 t) * (g t 0 1 / s 1 - g t 0 2 / s 2)) t ∧
    HasDerivAt (fun t => n 2 t ⬝ᵥ n 0 t) (vol (n 0 t) (n 1 t) (n 2 t) * (g t 1 2 / s 2 - g t 0 1 / s 0)) t := by
  have hd : ∀ i t, HasDerivAt (n i) ((s i)⁻¹ • ((∑ j ∈ Finset.univ.erase i, g t i j • n j t) ⨯₃ n i t)) t := by
    intro i t
    obtain ⟨h1, h2⟩ := h i t
    rw [← h2, smul_smul, inv_mul_cancel₀ (hs i).ne', one_smul]
    exact h1.hasDerivAt
  have e0 : Finset.univ.erase (0 : Fin 3) = {1, 2} := by decide
  have e1 : Finset.univ.erase (1 : Fin 3) = {0, 2} := by decide
  have e2 : Finset.univ.erase (2 : Fin 3) = {0, 1} := by decide
  have h0 := hd 0 t
  have h1 := hd 1 t
  have h2 := hd 2 t
  rw [e0, Finset.sum_pair (by decide)] at h0
  rw [e1, Finset.sum_pair (by decide), hg t 1 0] at h1
  rw [e2, Finset.sum_pair (by decide), hg t 2 0, hg t 2 1] at h2
  refine ⟨?_, ?_, ?_⟩
  · convert hasDerivAt_dot h0 h1 using 1
    simp [vol, dotProduct, Fin.sum_univ_three, cross_apply]
    ring
  · convert hasDerivAt_dot h1 h2 using 1
    simp [vol, dotProduct, Fin.sum_univ_three, cross_apply]
    ring
  · convert hasDerivAt_dot h2 h0 using 1
    simp [vol, dotProduct, Fin.sum_univ_three, cross_apply]
    ring

/-- The ratio in Proposition `prop:gears` (ii) as a function of the couplings and the constants `s_i`. -/
noncomputable def gearRatio (γ : Fin 3 → Fin 3 → ℝ) (s : Fin 3 → ℝ) : ℝ :=
  (γ 0 2 / s 0 - γ 1 2 / s 1) / (γ 0 1 / s 1 - γ 0 2 / s 2)

/-- **Proposition `prop:gears` (ii), the ratio.** If the couplings are constant up to a common factor `c(λ)`, `g_ij = c γ_ij`, then
`dx₁₂/dx₂₃` has the same value `gearRatio γ s` wherever `dx₂₃ ≠ 0`. It depends only on the ratios of the couplings: a common factor of the `γ_ij`
drops out. -/
theorem gears_ratio {s : Fin 3 → ℝ} (hs : ∀ i, 0 < s i) {c : ℝ → ℝ} {γ : Fin 3 → Fin 3 → ℝ} (hγ : ∀ i j, γ i j = γ j i)
    {n : Fin 3 → ℝ → Fin 3 → ℝ} (h : GearSystem s (fun t i j => c t * γ i j) n) :
    (∀ t, deriv (fun t => n 1 t ⬝ᵥ n 2 t) t ≠ 0 →
      deriv (fun t => n 0 t ⬝ᵥ n 1 t) t / deriv (fun t => n 1 t ⬝ᵥ n 2 t) t = gearRatio γ s) ∧
    (∀ a : ℝ, a ≠ 0 → gearRatio (fun i j => a * γ i j) s = gearRatio γ s) := by
  constructor
  · intro t ht
    obtain ⟨h1, h2, _⟩ := gears_three hs (fun t i j => by rw [hγ]) h t
    rw [h2.deriv] at ht ⊢
    rw [h1.deriv, gearRatio]
    have e1 : c t * γ 0 2 / s 0 - c t * γ 1 2 / s 1 = c t * (γ 0 2 / s 0 - γ 1 2 / s 1) := by ring
    have e2 : c t * γ 0 1 / s 1 - c t * γ 0 2 / s 2 = c t * (γ 0 1 / s 1 - γ 0 2 / s 2) := by ring
    rw [e2, ← mul_assoc] at ht
    rw [e1, e2, ← mul_assoc, ← mul_assoc, mul_div_mul_left _ _ (left_ne_zero_of_mul ht)]
  · intro a ha
    have e1 : a * γ 0 2 / s 0 - a * γ 1 2 / s 1 = a * (γ 0 2 / s 0 - γ 1 2 / s 1) := by ring
    have e2 : a * γ 0 1 / s 1 - a * γ 0 2 / s 2 = a * (γ 0 1 / s 1 - γ 0 2 / s 2) := by ring
    simp only [gearRatio]
    rw [e1, e2, mul_div_mul_left _ _ ha]

end GearSystem

section Phase

variable {T : Type*} [TopologicalSpace T] [PreconnectedSpace T]

/-- A channel in the source form with the phase `φ = S/ħ`: `Z = A e^{-H/τ_E} + ε B e^{hφ}`, `B = 1 - A`. -/
noncomputable def sourceChannel (τE ε A H φ : ℝ) : ℂ := (A * Real.exp (-H / τE) : ℝ) + (ε * (1 - A) : ℝ) * Complex.exp (I * φ)

/-- `sourceChannel` is the source form `Channel` of `Core.lean` with the action `S = ħ φ`. -/
theorem chan_channel {τE hb ε A H φ : ℝ} (hhb : hb ≠ 0) (h0 : 0 ≤ A) (h1 : A ≤ 1) : Channel τE hb ε H (sourceChannel τE ε A H φ) :=
  ⟨A, 1 - A, hb * φ, h0, by linarith, by ring, by rw [mul_div_cancel_left₀ _ hhb, sourceChannel]⟩

theorem chan_re (τE ε A H φ : ℝ) : (sourceChannel τE ε A H φ).re = A * Real.exp (-H / τE) + (1 - A) * (ε * Real.cos φ) := by
  have : I * (φ : ℂ) = φ * I := mul_comm _ _
  rw [sourceChannel, add_re, ofReal_re, re_ofReal_mul, this, exp_ofReal_mul_I_re]; ring

theorem chan_im (τE ε A H φ : ℝ) : (sourceChannel τE ε A H φ).im = (1 - A) * (ε * Real.sin φ) := by
  have : I * (φ : ℂ) = φ * I := mul_comm _ _
  rw [sourceChannel, add_im, ofReal_im, im_ofReal_mul, this, exp_ofReal_mul_I_im]; ring

/-- A continuous phase whose cosine is never negative stays in one interval of length `π`. -/
theorem phase_interval {ψ : T → ℝ} (hψ : Continuous ψ) (h : ∀ t, 0 ≤ Real.cos (ψ t)) :
    ∃ c, ∀ t, ψ t ∈ Set.Icc c (c + Real.pi) := by
  have hπ := Real.pi_pos
  rcases isEmpty_or_nonempty T with hT | ⟨⟨t₀⟩⟩
  · exact ⟨0, fun t => hT.elim t⟩
  -- `2π m` is the multiple of `2π` nearest to `ψ t₀`
  obtain ⟨m, hm⟩ : ∃ m : ℤ, ψ t₀ - m * (2 * Real.pi) ∈ Set.Ico (-Real.pi) (-Real.pi + 2 * Real.pi) := by
    obtain ⟨m, hm, _⟩ := existsUnique_sub_zsmul_mem_Ico (by linarith : 0 < 2 * Real.pi) (ψ t₀) (-Real.pi)
    exact ⟨m, by simpa using hm⟩
  set χ : T → ℝ := fun t => ψ t - m * (2 * Real.pi) with hχ
  have hc : ∀ t, 0 ≤ Real.cos (χ t) := fun t => by simp only [hχ, Real.cos_sub_int_mul_two_pi]; exact h t
  have hχc : Continuous χ := hψ.sub continuous_const
  have hneg : ∀ x, Real.pi / 2 < x → x ≤ Real.pi → Real.cos x < 0 := fun x h1 h2 =>
    Real.cos_neg_of_pi_div_two_lt_of_lt h1 (by linarith)
  have hr : (Set.range χ).OrdConnected := (isPreconnected_range hχc).ordConnected
  have no : ∀ x, Real.pi / 2 < |x| → |x| ≤ Real.pi → x ∉ Set.range χ := by
    rintro x h1 h2 ⟨t, rfl⟩
    have := hneg _ h1 h2
    rw [Real.cos_abs] at this
    linarith [hc t]
  have h0 : |χ t₀| ≤ Real.pi / 2 := by
    by_contra hcon
    exact no _ (not_le.1 hcon) (abs_le.2 ⟨hm.1, by linarith [hm.2]⟩) ⟨t₀, rfl⟩
  obtain ⟨h0a, h0b⟩ := abs_le.1 h0
  refine ⟨m * (2 * Real.pi) - Real.pi / 2, fun t => ?_⟩
  have hu : χ t ≤ Real.pi / 2 := by
    by_contra hcon
    push Not at hcon
    have hx : min (χ t) Real.pi ∈ Set.range χ := hr.out ⟨t₀, rfl⟩ ⟨t, rfl⟩ ⟨le_min (by linarith) (by linarith), min_le_left _ _⟩
    have h1 : Real.pi / 2 < min (χ t) Real.pi := lt_min hcon (by linarith)
    exact no _ (h1.trans_le (le_abs_self _)) (by rw [abs_of_pos (by linarith)]; exact min_le_right _ _) hx
  have hl : -(Real.pi / 2) ≤ χ t := by
    by_contra hcon
    push Not at hcon
    have hx : max (χ t) (-Real.pi) ∈ Set.range χ :=
      hr.out ⟨t, rfl⟩ ⟨t₀, rfl⟩ ⟨le_max_left _ _, max_le (by linarith) (by linarith)⟩
    have h1 : max (χ t) (-Real.pi) < -(Real.pi / 2) := max_lt hcon (by linarith)
    refine no _ ?_ ?_ hx
    · rw [abs_of_neg (by linarith)]; linarith
    · rw [abs_of_neg (by linarith)]; linarith [le_max_right (χ t) (-Real.pi)]
  simp only [hχ] at hu hl
  constructor <;> linarith

/-- A continuous phase whose sine vanishes is constant. -/
theorem phase_const {ψ : T → ℝ} (hψ : Continuous ψ) (h : ∀ t, Real.sin (ψ t) = 0) (t t' : T) : ψ t = ψ t' := by
  have hπ := Real.pi_pos
  have hr : (Set.range ψ).OrdConnected := (isPreconnected_range hψ).ordConnected
  have key : ∀ t t', ¬ ψ t < ψ t' := by
    intro t t' hlt
    set d := min ((ψ t' - ψ t) / 2) (Real.pi / 2) with hd
    have d0 : 0 < d := lt_min (by linarith) (by linarith)
    have d1 : d ≤ (ψ t' - ψ t) / 2 := min_le_left _ _
    have d2 : d ≤ Real.pi / 2 := min_le_right _ _
    obtain ⟨u, hu⟩ : ψ t + d ∈ Set.range ψ := hr.out ⟨t, rfl⟩ ⟨t', rfl⟩ ⟨by linarith, by linarith⟩
    have h1 := h u
    rw [hu, Real.sin_add, h t, zero_mul, zero_add] at h1
    have h2 : Real.sin d ≠ 0 := (Real.sin_pos_of_pos_of_lt_pi d0 (by linarith)).ne'
    have h3 := (mul_eq_zero.1 h1).resolve_right h2
    have h4 := Real.sin_sq_add_cos_sq (ψ t)
    rw [h t, h3] at h4
    norm_num at h4
  exact le_antisymm (not_lt.1 (key t' t)) (not_lt.1 (key t t'))

/-- **Proposition `prop:phase`.** Let `J` be a path of closed sources, `J t = 2 P(n t)` with a unit vector or `J t = 2` at every `t`, with
channels in the source form and continuous `A_I`, `H_I`, `φ_I`. For `k = 1, 2, 3` one has `B_k ≠ 0` and `Re (ε e^{h φ_k}) ≤ 0`, and
`φ_k` stays in one interval of length `π`. In channel 0, `φ₀` is constant on every connected set of parameters on which `B₀ ≠ 0`, and where
`B₀ = 0` the value `Z₀` is the same for every phase. No sign of the costs is assumed. The parameter `t` runs over any connected space,
for example an interval; `B_I = 1 - A_I`. The continuity of `J` follows from the other premises, and that of `A_I` and `H_I` is not used. -/
theorem closed_phase {τE ε : ℝ} (hε : ε = 1 ∨ ε = -1) {J : T → M} {A H φ : Fin 4 → T → ℝ}
    (hA : ∀ a t, 0 ≤ A a t ∧ A a t ≤ 1) (hφ : ∀ a, Continuous (φ a))
    (hJ : ∀ t, J t = src fun a => sourceChannel τE ε (A a t) (H a t) (φ a t))
    (hc : ∀ t, (∃ n, IsUnitVec n ∧ J t = (2 : ℂ) • P n) ∨ J t = (2 : ℂ) • (1 : M)) :
    (∀ k, k ≠ 0 → (∀ t, 1 - A k t ≠ 0 ∧ ((ε : ℂ) * Complex.exp (I * φ k t)).re ≤ 0) ∧
      ∃ c, ∀ t, φ k t ∈ Set.Icc c (c + Real.pi)) ∧
    (∀ s : Set T, IsPreconnected s → (∀ t ∈ s, 1 - A 0 t ≠ 0) → ∀ t ∈ s, ∀ t' ∈ s, φ 0 t = φ 0 t') ∧
    (∀ t, 1 - A 0 t = 0 → ∀ φ', sourceChannel τE ε (A 0 t) (H 0 t) φ' = sourceChannel τE ε (A 0 t) (H 0 t) (φ 0 t)) := by
  have hZ : ∀ t, (∀ k, k ≠ 0 → (sourceChannel τE ε (A k t) (H k t) (φ k t)).re = 0) ∧ (sourceChannel τE ε (A 0 t) (H 0 t) (φ 0 t)).im = 0 := by
    intro t
    rcases hc t with ⟨n, _, h⟩ | h
    · rw [hJ, two_P_eq_src] at h
      have h' := fun a => congrFun (src_injective h) a
      refine ⟨fun k hk => ?_, ?_⟩
      · rw [h' k]; fin_cases k <;> simp at hk ⊢
      · rw [h' 0]; simp
    · rw [hJ, two_eq_src] at h
      have h' := fun a => congrFun (src_injective h) a
      refine ⟨fun k hk => ?_, ?_⟩
      · rw [h' k]; fin_cases k <;> simp at hk ⊢
      · rw [h' 0]; simp
  have hre : ∀ x : ℝ, ((ε : ℂ) * Complex.exp (I * x)).re = ε * Real.cos x := by
    intro x; rw [re_ofReal_mul, mul_comm I, exp_ofReal_mul_I_re]
  have hε0 : ε ≠ 0 := by rcases hε with rfl | rfl <;> norm_num
  refine ⟨fun k hk => ?_, fun s hs hB t ht t' ht' => ?_, fun t hB φ' => ?_⟩
  · have h1 : ∀ t, 1 - A k t ≠ 0 ∧ ε * Real.cos (φ k t) ≤ 0 := by
      intro t
      have h := (hZ t).1 k hk
      rw [chan_re] at h
      have he := Real.exp_pos (-H k t / τE)
      have hB : 1 - A k t ≠ 0 := by
        intro h0
        rw [h0, zero_mul, add_zero, show A k t = 1 by linarith, one_mul] at h
        exact he.ne' h
      refine ⟨hB, ?_⟩
      have hB' : 0 < 1 - A k t := lt_of_le_of_ne (by linarith [(hA k t).2]) hB.symm
      by_contra hcon
      push Not at hcon
      have := mul_pos hB' hcon
      have := mul_nonneg (hA k t).1 he.le
      linarith
    refine ⟨fun t => ⟨(h1 t).1, by rw [hre]; exact (h1 t).2⟩, ?_⟩
    rcases hε with rfl | rfl
    · obtain ⟨c, hc⟩ := phase_interval (ψ := fun t => φ k t - Real.pi) ((hφ k).sub continuous_const)
        (fun t => by rw [Real.cos_sub_pi]; linarith [(h1 t).2])
      refine ⟨c + Real.pi, fun t => ?_⟩
      obtain ⟨h3, h4⟩ := hc t
      constructor <;> linarith
    · exact phase_interval (hφ k) (fun t => by linarith [(h1 t).2])
  · have : PreconnectedSpace s := Subtype.preconnectedSpace hs
    refine phase_const (T := s) (ψ := fun t => φ 0 t) ((hφ 0).comp continuous_subtype_val) (fun t => ?_) ⟨t, ht⟩ ⟨t', ht'⟩
    have h := (hZ t).2
    rw [chan_im] at h
    exact (mul_eq_zero.1 ((mul_eq_zero.1 h).resolve_left (hB t t.2))).resolve_left hε0
  · simp [sourceChannel, hB]

end Phase

section Area

open Set Filter Topology

/-- The parameters `(s¹, s²)` of a sheet. -/
abbrev S2 := Fin 2 → ℝ

/-- The sheet `ρ(s) = r (1 + m·σ)` of closures. -/
noncomputable def sheet (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) (s : S2) : M := (r s : ℂ) • herm 1 (m s)

/-- The derivative of the sheet in the direction `v`, entry by entry. -/
noncomputable def tangent (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) (s v : S2) : M :=
  Matrix.of fun i j => fderiv ℝ (fun s => sheet r m s i j) s v

/-- The scalar product of `ℝ^{1,3}` on Hermitian matrices, the polarization of the determinant (`mink_self`, `mink_herm`). -/
noncomputable def mink (X Y : M) : ℝ := ((X.trace * Y.trace - (X * Y).trace) / 2).re

theorem mink_self (X : M) : mink X X = X.det.re := by
  rw [mink, det_fin_two, trace_fin_two, trace_fin_two]
  congr 1
  simp only [Matrix.mul_apply, Fin.sum_univ_two]
  ring

theorem mink_herm (t t' : ℝ) (x x' : Fin 3 → ℝ) : mink (herm t x) (herm t' x') = t * t' - x ⬝ᵥ x' := by
  have : ((herm t x).trace * (herm t' x').trace - (herm t x * herm t' x').trace) / 2 = ((t * t' - x ⬝ᵥ x' : ℝ) : ℂ) := by
    rw [herm_eq, herm_eq]
    simp [trace_fin_two, dotProduct, Fin.sum_univ_three]
    linear_combination (x 1 * x' 1 : ℂ) * I_sq
  rw [mink, this, ofReal_re]

/-- The Gram matrix `h_ab` of the tangent vectors `∂₁ρ, ∂₂ρ`, the induced metric. -/
noncomputable def gram (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) (s : S2) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of fun a b => mink (tangent r m s (Pi.single a 1)) (tangent r m s (Pi.single b 1))

/-- The partial derivative `∂_a m`. -/
noncomputable def dm (m : S2 → Fin 3 → ℝ) (a : Fin 2) (s : S2) : Fin 3 → ℝ := fderiv ℝ m s (Pi.single a 1)

/-- `ω = m · (∂₁m × ∂₂m)`. -/
noncomputable def omega (m : S2 → Fin 3 → ℝ) (s : S2) : ℝ := m s ⬝ᵥ (dm m 0 s ⨯₃ dm m 1 s)

/-- One entry of `t + x·σ` as a linear function of `(t, x)`. -/
noncomputable def entry (i j : Fin 2) : (ℝ × (Fin 3 → ℝ)) →L[ℝ] ℂ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun p => herm p.1 p.2 i j
      map_add' := by
        intro p q
        rw [herm_eq, herm_eq, herm_eq]
        fin_cases i <;> fin_cases j <;> simp <;> ring
      map_smul' := by
        intro c p
        rw [herm_eq, herm_eq]
        fin_cases i <;> fin_cases j <;> simp <;> ring }

theorem entry_apply (i j : Fin 2) (p : ℝ × (Fin 3 → ℝ)) : entry i j p = herm p.1 p.2 i j := rfl

theorem smul_herm (c t : ℝ) (x : Fin 3 → ℝ) : (c : ℂ) • herm t x = herm (c * t) (c • x) := by
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

theorem tangent_eq {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} {s : S2} (hr : DifferentiableAt ℝ r s) (hm : DifferentiableAt ℝ m s) (v : S2) :
    tangent r m s v = herm (fderiv ℝ r s v) (r s • fderiv ℝ m s v + fderiv ℝ r s v • m s) := by
  ext i j
  have h : HasFDerivAt (entry i j ∘ fun s => (r s, r s • m s)) _ s :=
    (entry i j).hasFDerivAt.comp s (hr.hasFDerivAt.prodMk (hr.hasFDerivAt.smul hm.hasFDerivAt))
  have e : (fun s => sheet r m s i j) = entry i j ∘ fun s => (r s, r s • m s) := by
    ext s
    simp only [sheet, smul_herm, Function.comp, entry_apply, mul_one]
  rw [tangent, Matrix.of_apply, e, h.fderiv]
  simp [entry_apply]

/-- The derivative of a unit vector is orthogonal to it. -/
theorem unit_orthogonal {m : S2 → Fin 3 → ℝ} {s : S2} (hm : DifferentiableAt ℝ m s) (hu : ∀ᶠ t in 𝓝 s, IsUnitVec (m t)) (v : S2) :
    m s ⬝ᵥ fderiv ℝ m s v = 0 := by
  have h := hasFDerivAt_pi'.1 hm.hasFDerivAt
  have h2 := (((h 0).mul (h 0)).add ((h 1).mul (h 1))).add ((h 2).mul (h 2))
  have h3 : HasFDerivAt (fun t => m t 0 * m t 0 + m t 1 * m t 1 + m t 2 * m t 2) (0 : S2 →L[ℝ] ℝ) s := by
    refine (hasFDerivAt_const (1 : ℝ) s).congr_of_eventuallyEq (hu.mono fun t ht => ?_)
    simp only [IsUnitVec] at ht
    linarith
  have h4 := DFunLike.congr_fun (h2.unique h3) v
  simp at h4
  simp only [dotProduct, Fin.sum_univ_three]
  linarith

theorem mink_tangent {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} {s : S2} (hr : DifferentiableAt ℝ r s) (hm : DifferentiableAt ℝ m s)
    (hu : ∀ᶠ t in 𝓝 s, IsUnitVec (m t)) (v w : S2) :
    mink (tangent r m s v) (tangent r m s w) = -(r s) ^ 2 * (fderiv ℝ m s v ⬝ᵥ fderiv ℝ m s w) := by
  rw [tangent_eq hr hm, tangent_eq hr hm, mink_herm]
  have h1 := unit_orthogonal hm hu v
  have h2 := unit_orthogonal hm hu w
  have h3 : m s ⬝ᵥ m s = 1 := by
    have := hu.self_of_nhds
    simp only [IsUnitVec] at this
    simp only [dotProduct, Fin.sum_univ_three]; linarith
  simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, h1, h2, h3, dotProduct_comm _ (m s)]
  ring

/-- For `a, b` orthogonal to a unit vector `m`, the determinant of their Gram matrix is `(m · (a × b))²`. -/
theorem gram_of_orthogonal {m a b : Fin 3 → ℝ} (hm : IsUnitVec m) (ha : m ⬝ᵥ a = 0) (hb : m ⬝ᵥ b = 0) :
    (a ⬝ᵥ a) * (b ⬝ᵥ b) - (a ⬝ᵥ b) ^ 2 = (m ⬝ᵥ (a ⨯₃ b)) ^ 2 := by
  simp only [IsUnitVec] at hm
  simp only [dotProduct, Fin.sum_univ_three, cross_apply, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at *
  set c0 := a 1 * b 2 - a 2 * b 1 with h0
  set c1 := a 2 * b 0 - a 0 * b 2 with h1
  set c2 := a 0 * b 1 - a 1 * b 0 with h2
  have x0 : m 1 * c2 - m 2 * c1 = 0 := by rw [h1, h2]; linear_combination a 0 * hb - b 0 * ha
  have x1 : m 2 * c0 - m 0 * c2 = 0 := by rw [h0, h2]; linear_combination a 1 * hb - b 1 * ha
  have x2 : m 0 * c1 - m 1 * c0 = 0 := by rw [h0, h1]; linear_combination a 2 * hb - b 2 * ha
  have e : (a 0 * a 0 + a 1 * a 1 + a 2 * a 2) * (b 0 * b 0 + b 1 * b 1 + b 2 * b 2) - (a 0 * b 0 + a 1 * b 1 + a 2 * b 2) ^ 2 =
      c0 ^ 2 + c1 ^ 2 + c2 ^ 2 := by rw [h0, h1, h2]; ring
  rw [e]
  linear_combination -(c0 ^ 2 + c1 ^ 2 + c2 ^ 2) * hm + (m 1 * c2 - m 2 * c1) * x0 + (m 2 * c0 - m 0 * c2) * x1 +
    (m 0 * c1 - m 1 * c0) * x2

theorem det_gram {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} {s : S2} (hr : DifferentiableAt ℝ r s) (hm : DifferentiableAt ℝ m s)
    (hu : ∀ᶠ t in 𝓝 s, IsUnitVec (m t)) : (gram r m s).det = (r s) ^ 4 * omega m s ^ 2 := by
  have h := gram_of_orthogonal hu.self_of_nhds (unit_orthogonal hm hu (Pi.single 0 1)) (unit_orthogonal hm hu (Pi.single 1 1))
  rw [det_fin_two]
  simp only [gram, Matrix.of_apply, mink_tangent hr hm hu]
  rw [omega, dm, dm, ← h, dotProduct_comm (fderiv ℝ m s (Pi.single 1 1)) (fderiv ℝ m s (Pi.single 0 1))]
  ring

/-- **Proposition `prop:area` (i).** Let the sheet be differentiable at `s` and `|m| = 1` near `s`. Then `h_ab = -r² ∂_a m · ∂_b m` and
`det h = r⁴ ω² ≥ 0`; no tangent vector is time-like, that is, `det (∂_v ρ) ≤ 0` for every direction `v`; and every square root of `-det h` is
zero or imaginary. The premise `r > 0` of the paper is not needed for this part. -/
theorem area_metric {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} {s : S2} (hr : DifferentiableAt ℝ r s) (hm : DifferentiableAt ℝ m s)
    (hu : ∀ᶠ t in 𝓝 s, IsUnitVec (m t)) :
    (∀ a b, gram r m s a b = -(r s) ^ 2 * (dm m a s ⬝ᵥ dm m b s)) ∧
    (gram r m s).det = (r s) ^ 4 * omega m s ^ 2 ∧ 0 ≤ (gram r m s).det ∧
    (∀ v, (tangent r m s v).IsHermitian ∧ (tangent r m s v).det.re ≤ 0) ∧
    (∀ z : ℂ, z ^ 2 = ((-(gram r m s).det : ℝ) : ℂ) → z.re = 0) := by
  have hd := det_gram hr hm hu
  have h0 : 0 ≤ (gram r m s).det := by rw [hd]; positivity
  refine ⟨fun a b => mink_tangent hr hm hu _ _, hd, h0, fun v => ⟨?_, ?_⟩, fun z hz => ?_⟩
  · rw [tangent_eq hr hm]; exact pos_isHermitian _ _ _ _
  · rw [← mink_self, mink_tangent hr hm hu]
    have : 0 ≤ fderiv ℝ m s v ⬝ᵥ fderiv ℝ m s v := by
      simp only [dotProduct, Fin.sum_univ_three]; nlinarith [mul_self_nonneg (fderiv ℝ m s v 0), mul_self_nonneg (fderiv ℝ m s v 1), mul_self_nonneg (fderiv ℝ m s v 2)]
    nlinarith [mul_nonneg (sq_nonneg (r s)) this]
  · have h1 := congrArg re hz
    have h2 := congrArg im hz
    simp only [pow_two, mul_re, mul_im, ofReal_re, ofReal_im] at h1 h2
    have h3 : z.re * z.im = 0 := by linarith
    rcases mul_eq_zero.1 h3 with h | h
    · exact h
    · rw [h] at h1
      have : z.re * z.re = 0 := le_antisymm (by linarith) (mul_self_nonneg _)
      exact mul_self_eq_zero.1 this

/-- A sheet of light-like closures over the open set `D`: `r > 0`, `|m| = 1`, both twice continuously differentiable. -/
structure IsSheet (D : Set S2) (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) : Prop where
  r_smooth : ContDiffOn ℝ 2 r D
  m_smooth : ContDiffOn ℝ 2 m D
  r_pos : ∀ s ∈ D, 0 < r s
  m_unit : ∀ s ∈ D, IsUnitVec (m s)

/-- A free variation of `r` and `m` with compact support `K` in `D`: a family of sheets over `D`, twice continuously differentiable in
the parameter `x ∈ (-δ, δ)` and `s` jointly, equal to the given sheet for `x = 0` and, for every `x`, outside `K`. -/
structure IsVariation (D : Set S2) (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) (R : ℝ × S2 → ℝ) (N : ℝ × S2 → Fin 3 → ℝ) (K : Set S2)
    (δ : ℝ) : Prop where
  δ_pos : 0 < δ
  compact : IsCompact K
  subset : K ⊆ D
  R_smooth : ContDiffOn ℝ 2 R (Ioo (-δ) δ ×ˢ D)
  N_smooth : ContDiffOn ℝ 2 N (Ioo (-δ) δ ×ˢ D)
  start : ∀ s ∈ D, R (0, s) = r s ∧ N (0, s) = m s
  outside : ∀ x ∈ Ioo (-δ) δ, ∀ s ∈ D \ K, R (x, s) = r s ∧ N (x, s) = m s
  R_pos : ∀ x ∈ Ioo (-δ) δ, ∀ s ∈ D, 0 < R (x, s)
  N_unit : ∀ x ∈ Ioo (-δ) δ, ∀ s ∈ D, IsUnitVec (N (x, s))

/-- The sheet is stationary for the action with density `L`: for every variation with compact support the action over the support
has derivative 0. (Outside the support the density does not change, so the action over the support carries the whole variation.) -/
def Stationary (L : (S2 → ℝ) → (S2 → Fin 3 → ℝ) → S2 → ℝ) (D : Set S2) (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) : Prop :=
  ∀ R N K δ, IsVariation D r m R N K δ →
    HasDerivAt (fun x : ℝ => ∫ s in K, L (fun s => R (x, s)) (fun s => N (x, s)) s) 0 0

/-- Schild's density `det h`. -/
noncomputable def schild (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) (s : S2) : ℝ := (gram r m s).det

/-- The density `√|det h|` of the area. -/
noncomputable def areaDensity (r : S2 → ℝ) (m : S2 → Fin 3 → ℝ) (s : S2) : ℝ := √ |(gram r m s).det|

theorem omega_continuousOn {D : Set S2} (hD : IsOpen D) {m : S2 → Fin 3 → ℝ} (hm : ContDiffOn ℝ 2 m D) : ContinuousOn (omega m) D := by
  have h0 : ∀ i, ContinuousOn (fun s => m s i) D := fun i => (continuous_apply i).comp_continuousOn hm.continuousOn
  have h1 : ∀ a i, ContinuousOn (fun s => dm m a s i) D := fun a i =>
    (continuous_apply i).comp_continuousOn ((hm.continuousOn_fderiv_of_isOpen hD (by norm_num)).clm_apply continuousOn_const)
  change ContinuousOn (fun s => omega m s) D
  simp only [omega, dotProduct, Fin.sum_univ_three, cross_apply, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  exact (((h0 0).mul (((h1 0 1).mul (h1 1 2)).sub ((h1 0 2).mul (h1 1 1)))).add
    ((h0 1).mul (((h1 0 2).mul (h1 1 0)).sub ((h1 0 0).mul (h1 1 2))))).add
    ((h0 2).mul (((h1 0 0).mul (h1 1 1)).sub ((h1 0 1).mul (h1 1 0))))

/-- If scaling `r` by `exp (x f)` multiplies a nonnegative continuous density `g` by `exp (p x f)`, `p > 0`, then a stationary sheet has
`g = 0`. -/
theorem density_zero_of_stationary {D : Set S2} (hD : IsOpen D) {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} (hs : IsSheet D r m)
    {L : (S2 → ℝ) → (S2 → Fin 3 → ℝ) → S2 → ℝ} {g : S2 → ℝ} {p : ℝ} (hp : 0 < p) (hg0 : ∀ s, 0 ≤ g s) (hg : ContinuousOn g D)
    (hL : ∀ f : S2 → ℝ, ContDiff ℝ 2 f → ∀ s ∈ D, L (fun s => r s * Real.exp (f s)) m s = Real.exp (p * f s) * g s)
    (h : Stationary L D r m) : ∀ s ∈ D, g s = 0 := by
  intro s₀ hs₀
  obtain ⟨f, f1, f2, f3, f4, f5⟩ := exists_contDiff_tsupport_subset (n := 2) (hD.mem_nhds hs₀)
  have fc : Continuous f := f3.continuous
  have f0 : ∀ s, 0 ≤ f s := fun s => (f4 ⟨s, rfl⟩).1
  set K := tsupport f with hK
  have hKc : IsCompact K := f2
  have hv : IsVariation D r m (fun q => r q.2 * Real.exp (q.1 * f q.2)) (fun q => m q.2) K 1 := by
    refine ⟨one_pos, hKc, f1, ?_, ?_, fun s _ => by simp, fun x _ s hs' => ?_, fun x _ s hs' => ?_, fun x _ s hs' => hs.m_unit s hs'⟩
    · refine (hs.r_smooth.comp contDiffOn_snd fun q hq => hq.2).mul ?_
      exact (Real.contDiff_exp.comp (contDiff_fst.mul (f3.comp contDiff_snd))).contDiffOn
    · exact hs.m_smooth.comp contDiffOn_snd fun q hq => hq.2
    · have : f s = 0 := image_eq_zero_of_notMem_tsupport hs'.2
      simp [this]
    · exact mul_pos (hs.r_pos s hs') (Real.exp_pos _)
  have h1 : HasDerivAt (fun x : ℝ => ∫ s in K, L (fun s => r s * Real.exp (x * f s)) m s) 0 0 := h _ _ _ _ hv
  have e : (fun x : ℝ => ∫ s in K, L (fun s => r s * Real.exp (x * f s)) m s) =
      fun x => ∫ s in K, Real.exp (p * (x * f s)) * g s := by
    ext x
    exact setIntegral_congr_fun hKc.measurableSet fun s hsK => hL (fun s => x * f s) (contDiff_const.mul f3) s (f1 hsK)
  rw [e] at h1
  have gK : ContinuousOn g K := hg.mono f1
  have i1 : ∀ x : ℝ, IntegrableOn (fun s => Real.exp (p * (x * f s)) * g s) K := fun x =>
    ((by fun_prop : Continuous fun s => Real.exp (p * (x * f s))).continuousOn.mul gK).integrableOn_compact hKc
  have i2 : IntegrableOn (fun s => f s * g s) K := (fc.continuousOn.mul gK).integrableOn_compact hKc
  have i3 : IntegrableOn g K := gK.integrableOn_compact hKc
  -- the action lies above its tangent line with slope `p ∫ f g`
  have low : ∀ x : ℝ, (∫ s in K, Real.exp (p * (0 * f s)) * g s) + x * (p * ∫ s in K, f s * g s) ≤
      ∫ s in K, Real.exp (p * (x * f s)) * g s := by
    intro x
    have a1 : (∫ s in K, Real.exp (p * (0 * f s)) * g s) + x * (p * ∫ s in K, f s * g s) =
        ∫ s in K, (g s + x * p * (f s * g s)) := by
      rw [integral_add i3 (i2.const_mul _), integral_const_mul]
      simp; ring
    rw [a1]
    refine integral_mono (i3.add (i2.const_mul _)) (i1 x) fun s => ?_
    have := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (p * (x * f s))) (hg0 s)
    simp only
    nlinarith
  have hC0 : 0 ≤ ∫ s in K, f s * g s := integral_nonneg fun s => mul_nonneg (f0 s) (hg0 s)
  have hC : ∫ s in K, f s * g s = 0 := by
    by_contra hne
    have hpos : 0 < p * ∫ s in K, f s * g s := mul_pos hp (lt_of_le_of_ne hC0 (Ne.symm hne))
    have h2 := (hasDerivAt_iff_tendsto_slope_zero.1 h1).mono_left
      (nhdsWithin_mono (0 : ℝ) (fun x (hx : x ∈ Ioi (0 : ℝ)) => ne_of_gt hx))
    have h3 : ∀ᶠ x in 𝓝[>] (0 : ℝ), p * ∫ s in K, f s * g s ≤
        x⁻¹ • ((∫ s in K, Real.exp (p * ((0 + x) * f s)) * g s) - ∫ s in K, Real.exp (p * (0 * f s)) * g s) := by
      filter_upwards [self_mem_nhdsWithin] with x hx
      have hx' : (0 : ℝ) < x := hx
      rw [zero_add, smul_eq_mul, inv_mul_eq_div, le_div_iff₀ hx']
      linarith [low x]
    exact absurd (ge_of_tendsto h2 h3) (not_le.2 hpos)
  -- `f g = 0` almost everywhere on `K`, and `f > 0` near `s₀`
  have h4 := (setIntegral_eq_zero_iff_of_nonneg_ae (Eventually.of_forall fun s => mul_nonneg (f0 s) (hg0 s)) i2).1 hC
  set U := f ⁻¹' Ioi 0 with hU
  have hUo : IsOpen U := isOpen_Ioi.preimage fc
  have hUK : U ⊆ K := fun s hs' => subset_tsupport f (ne_of_gt hs')
  have h5 : (fun s => f s * g s) =ᵐ[volume.restrict U] fun _ => 0 := ae_restrict_of_ae_restrict_of_subset hUK h4
  have h6 := Measure.eqOn_open_of_ae_eq h5 hUo ((fc.continuousOn.mul gK).mono hUK) continuousOn_const
  have h7 := h6 (show s₀ ∈ U by simp [hU, f5])
  simpa [f5] using h7

theorem sheet_facts {D : Set S2} (hD : IsOpen D) {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} (hr : ContDiffOn ℝ 2 r D) (hm : ContDiffOn ℝ 2 m D)
    (hu : ∀ s ∈ D, IsUnitVec (m s)) {s : S2} (hs : s ∈ D) : (gram r m s).det = (r s) ^ 4 * omega m s ^ 2 :=
  det_gram ((hr.contDiffAt (hD.mem_nhds hs)).differentiableAt (by norm_num))
    ((hm.contDiffAt (hD.mem_nhds hs)).differentiableAt (by norm_num)) (eventually_of_mem (hD.mem_nhds hs) hu)

/-- `ω` of a family of sheets grows at most linearly in the parameter where it starts from 0. -/
theorem omega_linear_bound {D : Set S2} (hD : IsOpen D) {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} {R : ℝ × S2 → ℝ} {N : ℝ × S2 → Fin 3 → ℝ}
    {K : Set S2} {δ : ℝ} (hv : IsVariation D r m R N K δ) (h0 : ∀ s ∈ D, omega m s = 0) :
    ∃ C, ∀ x ∈ Icc (-(δ / 2)) (δ / 2), ∀ s ∈ K, |omega (fun s => N (x, s)) s| ≤ C * |x| := by
  have hδ := hv.δ_pos
  set W : Set (ℝ × S2) := Ioo (-δ) δ ×ˢ D with hW
  have hWo : IsOpen W := isOpen_Ioo.prod hD
  -- `ω` as a function of the parameter and the point
  let d : Fin 2 → ℝ × S2 → Fin 3 → ℝ := fun a q => fderiv ℝ N q (0, Pi.single a 1)
  let Om : ℝ × S2 → ℝ := fun q => N q ⬝ᵥ (d 0 q ⨯₃ d 1 q)
  have hOm : ∀ x s, (x, s) ∈ W → omega (fun s => N (x, s)) s = Om (x, s) := by
    intro x s hq
    have hN : DifferentiableAt ℝ N (x, s) := (hv.N_smooth.contDiffAt (hWo.mem_nhds hq)).differentiableAt (by norm_num)
    have h1 : HasFDerivAt (fun s => N (x, s)) ((fderiv ℝ N (x, s)).comp (ContinuousLinearMap.inr ℝ ℝ S2)) s :=
      hN.hasFDerivAt.comp s (hasFDerivAt_prodMk_right x s)
    have h2 : ∀ a, dm (fun s => N (x, s)) a s = d a (x, s) := by
      intro a; simp [dm, h1.fderiv, d]
    simp only [omega, h2, Om]
  have cN : ∀ i, ContDiffOn ℝ 1 (fun q => N q i) W := fun i => (contDiffOn_pi.1 hv.N_smooth i).of_le (by norm_num)
  have cd : ∀ a i, ContDiffOn ℝ 1 (fun q => d a q i) W := fun a i =>
    contDiffOn_pi.1 ((hv.N_smooth.fderiv_of_isOpen hWo (by norm_num)).clm_apply contDiffOn_const) i
  have cOm : ContDiffOn ℝ 1 Om W := by
    simp only [Om, dotProduct, Fin.sum_univ_three, cross_apply, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    exact (((cN 0).mul (((cd 0 1).mul (cd 1 2)).sub ((cd 0 2).mul (cd 1 1)))).add
      ((cN 1).mul (((cd 0 2).mul (cd 1 0)).sub ((cd 0 0).mul (cd 1 2))))).add
      ((cN 2).mul (((cd 0 0).mul (cd 1 1)).sub ((cd 0 1).mul (cd 1 0))))
  have hQ : IsCompact (Icc (-(δ / 2)) (δ / 2) ×ˢ K) := isCompact_Icc.prod hv.compact
  have hQW : Icc (-(δ / 2)) (δ / 2) ×ˢ K ⊆ W :=
    prod_mono (fun x hx => ⟨by linarith [hx.1], by linarith [hx.2]⟩) hv.subset
  obtain ⟨C, hC⟩ := hQ.exists_bound_of_continuousOn ((cOm.continuousOn_fderiv_of_isOpen hWo le_rfl).mono hQW)
  refine ⟨C * ‖((1 : ℝ), (0 : S2))‖, fun x hx s hs => ?_⟩
  have h0I : (0 : ℝ) ∈ Icc (-(δ / 2)) (δ / 2) := ⟨by linarith, by linarith⟩
  have hd : ∀ y ∈ Icc (-(δ / 2)) (δ / 2),
      HasDerivWithinAt (fun y => Om (y, s)) (fderiv ℝ Om (y, s) (1, 0)) (Icc (-(δ / 2)) (δ / 2)) y := by
    intro y hy
    have h1 : DifferentiableAt ℝ Om (y, s) := (cOm.contDiffAt (hWo.mem_nhds (hQW ⟨hy, hs⟩))).differentiableAt (by norm_num)
    have h2 : HasDerivAt (fun y : ℝ => (y, s)) ((1 : ℝ), (0 : S2)) y := (hasDerivAt_id y).prodMk (hasDerivAt_const y s)
    exact (h1.hasFDerivAt.comp_hasDerivAt y h2).hasDerivWithinAt
  have hb : ∀ y ∈ Icc (-(δ / 2)) (δ / 2), ‖fderiv ℝ Om (y, s) (1, 0)‖ ≤ C * ‖((1 : ℝ), (0 : S2))‖ := fun y hy =>
    (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right (hC (y, s) ⟨hy, hs⟩) (norm_nonneg _))
  have h := (convex_Icc (-(δ / 2)) (δ / 2)).norm_image_sub_le_of_norm_hasDerivWithin_le hd hb h0I hx
  have hz : Om (0, s) = 0 := by
    rw [← hOm 0 s (hQW ⟨h0I, hs⟩)]
    have e : (fun s => N (0, s)) =ᶠ[𝓝 s] m := eventually_of_mem (hD.mem_nhds (hv.subset hs)) fun t ht => (hv.start t ht).2
    rw [omega, dm, dm, e.fderiv_eq, (hv.start s (hv.subset hs)).2]
    exact h0 s (hv.subset hs)
  rw [hOm x s (hQW ⟨hx, hs⟩)]
  simpa [hz] using h

/-- **Proposition `prop:area` (ii), Schild's action.** Let `D` be open and the sheet twice continuously differentiable with `r > 0` and
`|m| = 1` on `D`. If `r` and `m` are varied freely, the sheet is stationary for `∫ det h d²s` if and only if `ω = 0` on `D`. -/
theorem area_schild {D : Set S2} (hD : IsOpen D) {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} (hs : IsSheet D r m) :
    Stationary schild D r m ↔ ∀ s ∈ D, omega m s = 0 := by
  constructor
  · intro h s hsD
    have key := density_zero_of_stationary (L := schild) (g := fun s => |r s| ^ 4 * omega m s ^ 2) (p := 4) hD hs (by norm_num)
      (fun s => by positivity) ((hs.r_smooth.continuousOn.abs.pow 4).mul ((omega_continuousOn hD hs.m_smooth).pow 2)) ?_ h s hsD
    · have hr := hs.r_pos s hsD
      rcases mul_eq_zero.1 key with h1 | h1
      · exact absurd h1 (by positivity)
      · exact pow_eq_zero_iff (two_ne_zero) |>.1 h1
    · intro f hf s hsD
      have hrf : ContDiffOn ℝ 2 (fun s => r s * Real.exp (f s)) D := hs.r_smooth.mul (Real.contDiff_exp.comp hf).contDiffOn
      rw [schild, sheet_facts hD hrf hs.m_smooth hs.m_unit hsD, mul_pow,
        ← Real.exp_nat_mul, abs_of_pos (hs.r_pos s hsD)]
      push_cast; ring
  · intro h0 R N K δ hv
    have hδ := hv.δ_pos
    obtain ⟨C, hC⟩ := omega_linear_bound hD hv h0
    have hQ : IsCompact (Icc (-(δ / 2)) (δ / 2) ×ˢ K) := isCompact_Icc.prod hv.compact
    have hIo : Icc (-(δ / 2)) (δ / 2) ⊆ Ioo (-δ) δ := fun x hx => ⟨by linarith [hx.1], by linarith [hx.2]⟩
    obtain ⟨B, hB⟩ := hQ.exists_bound_of_continuousOn (hv.R_smooth.continuousOn.mono (prod_mono hIo hv.subset))
    have key : ∀ x ∈ Icc (-(δ / 2)) (δ / 2), ‖∫ s in K, schild (fun s => R (x, s)) (fun s => N (x, s)) s‖ ≤
        (B ^ 4 * C ^ 2 * volume.real K) * ‖‖x - 0‖ ^ 2‖ := by
      intro x hx
      have hb : ∀ s ∈ K, ‖schild (fun s => R (x, s)) (fun s => N (x, s)) s‖ ≤ B ^ 4 * (C * |x|) ^ 2 := by
        intro s hsK
        have hmap : MapsTo (fun s : S2 => (x, s)) D (Ioo (-δ) δ ×ˢ D) := fun s hs' => ⟨hIo hx, hs'⟩
        have hc : ContDiffOn ℝ 2 (fun s : S2 => (x, s)) D := (contDiff_const.prodMk contDiff_id).contDiffOn
        have hR : ContDiffOn ℝ 2 (fun s => R (x, s)) D := hv.R_smooth.comp hc hmap
        have hN : ContDiffOn ℝ 2 (fun s => N (x, s)) D := hv.N_smooth.comp hc hmap
        rw [schild, sheet_facts hD hR hN (hv.N_unit x (hIo hx)) (hv.subset hsK),
          norm_mul, norm_pow, norm_pow, Real.norm_eq_abs (omega _ _)]
        have b1 := hB (x, s) ⟨hx, hsK⟩
        have b2 := hC x hx s hsK
        gcongr
      refine (norm_setIntegral_le_of_norm_le_const hv.compact.measure_lt_top hb).trans_eq ?_
      simp only [sub_zero, norm_pow, Real.norm_eq_abs, abs_abs]; ring
    have hO : (fun x : ℝ => ∫ s in K, schild (fun s => R (x, s)) (fun s => N (x, s)) s) =O[𝓝 0] fun x => ‖x - 0‖ ^ 2 :=
      Asymptotics.IsBigO.of_bound _ (eventually_of_mem (Icc_mem_nhds (by linarith) (by linarith)) key)
    simpa [HasDerivAt, HasDerivAtFilter] using (hO.hasFDerivAt one_lt_two).hasDerivAt

/-- **Proposition `prop:area` (ii), the area.** The action `∫ √|det h| d²s` has no stationary sheet with `ω ≠ 0` on an open set: a sheet
that is stationary over an open set `D` has `ω = 0` everywhere on `D`. For a sheet over a larger set, take for `D` an open set on
which `ω ≠ 0`; variations supported there are enough. -/
theorem area_nambu {D : Set S2} (hD : IsOpen D) {r : S2 → ℝ} {m : S2 → Fin 3 → ℝ} (hs : IsSheet D r m)
    (h : Stationary areaDensity D r m) : ∀ s ∈ D, omega m s = 0 := by
  intro s hsD
  have key := density_zero_of_stationary (L := areaDensity) (g := fun s => |r s| ^ 2 * |omega m s|) (p := 2) hD hs (by norm_num)
    (fun s => by positivity) ((hs.r_smooth.continuousOn.abs.pow 2).mul (omega_continuousOn hD hs.m_smooth).abs) ?_ h s hsD
  · have hr := hs.r_pos s hsD
    rcases mul_eq_zero.1 key with h1 | h1
    · exact absurd h1 (by positivity)
    · exact abs_eq_zero.1 h1
  · intro f hf s hsD
    have e : (r s * Real.exp (f s)) ^ 4 * omega m s ^ 2 = ((r s * Real.exp (f s)) ^ 2 * |omega m s|) ^ 2 := by
      rw [mul_pow _ _ 2, sq_abs]; ring
    have hrf : ContDiffOn ℝ 2 (fun s => r s * Real.exp (f s)) D := hs.r_smooth.mul (Real.contDiff_exp.comp hf).contDiffOn
    rw [areaDensity, sheet_facts hD hrf hs.m_smooth hs.m_unit hsD, e, abs_sq,
      Real.sqrt_sq (by positivity), mul_pow, ← Real.exp_nat_mul, abs_of_pos (hs.r_pos s hsD)]
    push_cast; ring

end Area

end CausalDynamics
