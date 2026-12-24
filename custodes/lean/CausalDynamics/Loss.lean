import CausalDynamics.Core
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Monotone
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
import Mathlib.MeasureTheory.Integral.IntervalIntegral.DerivIntegrable
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.VectorMeasure.BoundedVariation
import Mathlib.Topology.EMetricSpace.BoundedVariation
import Mathlib.Topology.EMetricSpace.VariationOnFromTo

/-! # Loss, commitment, and records of change

Results `prop:loss`, `prop:commit`, `prop:variation` and `prop:register` of the working draft. A direction is a unit vector `n`,
`P(n) = (1 + n·σ) / 2`, and `spec p q n = p P(n) + q P(-n)`. -/

open Matrix Complex Custodes.BoostFlow Filter Topology
open scoped ComplexOrder

namespace CausalDynamics

/-! ## Projectors -/

theorem P_eq (n : Fin 3 → ℝ) :
    P n = !![((1 + n 2) / 2 : ℂ), (n 0 - I * n 1) / 2; (n 0 + I * n 1) / 2, (1 - n 2) / 2] := by
  rw [P, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

theorem P_isHermitian (n : Fin 3 → ℝ) : (P n)ᴴ = P n := by
  rw [P_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Complex.ext_iff]

theorem P_trace (n : Fin 3 → ℝ) : (P n).trace = 1 := by
  rw [P_eq, trace_fin_two_of]; ring

theorem unit_cast {n : Fin 3 → ℝ} (hn : IsUnitVec n) : (n 0 : ℂ) ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 := by
  exact_mod_cast hn

theorem P_add_neg (n : Fin 3 → ℝ) : P n + P (-n) = 1 := by
  rw [P_eq, P_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

theorem isUnitVec_neg {n : Fin 3 → ℝ} (hn : IsUnitVec n) : IsUnitVec (-n) := by
  simpa [IsUnitVec] using hn

/-- `P(a) P(b) P(a) = (1 + a·b) / 2 P(a)` for a unit vector `a`. -/
theorem P_sandwich {a : Fin 3 → ℝ} (ha : IsUnitVec a) (b : Fin 3 → ℝ) :
    P a * P b * P a = (((1 + a ⬝ᵥ b) / 2 : ℝ) : ℂ) • P a := by
  have h := unit_cast ha
  have h2 := I_sq
  rw [P_eq, P_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two, dotProduct, Fin.sum_univ_three]
  · linear_combination ((1 - b 2)/8) * h + (-(a 1 : ℂ)^2 * (1 - b 2)/8 - (a 1 * b 1) * (1 + a 2) / 4)* h2
  · linear_combination -((b 0 - I * b 1)/8) * h - (((a 0:ℂ) * a 1 * b 1)/4  - (a 1 : ℂ)^2 * b 0 / 8 - I * (a 1 : ℂ)^2 * b 1 /8) * h2
  · linear_combination -((b 0 + I * b 1)/8) * h - (((a 0:ℂ) * a 1 * b 1)/4  - (a 1 : ℂ)^2 * b 0 / 8 + I * (a 1 : ℂ)^2 * b 1 /8) * h2
  · linear_combination ((1 + b 2)/8) * h + (-(a 1 : ℂ)^2 * (1 + b 2)/8 - (a 1 * b 1) * (1 - a 2) / 4)* h2

theorem P_mul_self {n : Fin 3 → ℝ} (hn : IsUnitVec n) : P n * P n = P n := by
  have h := unit_cast hn
  rw [P_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  · linear_combination (1 / 4 : ℂ) * h - (n 1 : ℂ)^2/4 * I_sq
  · ring
  · ring
  · linear_combination (1 / 4 : ℂ) * h - (n 1 : ℂ)^2/4 * I_sq

theorem P_mul_neg {n : Fin 3 → ℝ} (hn : IsUnitVec n) : P n * P (-n) = 0 := by
  have h : P (-n) = 1 - P n := by rw [← P_add_neg n]; abel
  rw [h, mul_sub, mul_one, P_mul_self hn, sub_self]

theorem P_neg_mul {n : Fin 3 → ℝ} (hn : IsUnitVec n) : P (-n) * P n = 0 := by
  have h : P (-n) = 1 - P n := by rw [← P_add_neg n]; abel
  rw [h, sub_mul, one_mul, P_mul_self hn, sub_self]

theorem P_posSemidef {n : Fin 3 → ℝ} (hn : IsUnitVec n) : (P n).PosSemidef := by
  have := posSemidef_self_mul_conjTranspose (P n)
  rwa [P_isHermitian, P_mul_self hn] at this

/-- The matrix with the eigenvalue `p` along `n` and `q` against it. -/
noncomputable def spec (p q : ℝ) (n : Fin 3 → ℝ) : M := (p : ℂ) • P n + (q : ℂ) • P (-n)

theorem spec_posSemidef {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) {n : Fin 3 → ℝ} (hn : IsUnitVec n) :
    (spec p q n).PosSemidef :=
  ((P_posSemidef hn).smul (by exact_mod_cast hp)).add ((P_posSemidef (isUnitVec_neg hn)).smul (by exact_mod_cast hq))

theorem spec_trace (p q : ℝ) (n : Fin 3 → ℝ) : (spec p q n).trace = (p + q : ℝ) := by
  simp [spec, P_trace]

theorem spec_det (p q : ℝ) {n : Fin 3 → ℝ} (hn : IsUnitVec n) : (spec p q n).det = (p * q : ℝ) := by
  have h := unit_cast hn
  rw [spec, P_eq, P_eq, det_fin_two]
  simp
  linear_combination (-(p - q : ℂ) ^ 2 / 4) * h + ((p - q : ℂ) ^ 2 / 4 * (n 1 : ℂ) ^ 2) * I_sq

theorem rho_spec (p q : ℝ) {n : Fin 3 → ℝ} (hn : IsUnitVec n) : rho (spec p q n) = spec (p ^ 2) (q ^ 2) n := by
  have h : (spec p q n)ᴴ = spec p q n := by simp [spec, P_isHermitian]
  rw [rho, h]
  simp only [spec, add_mul, mul_add, smul_mul_smul_comm, P_mul_self hn, P_mul_self (isUnitVec_neg hn), P_mul_neg hn, P_neg_mul hn]
  simp [pow_two]

/-- Every Hermitian matrix with the eigenvalues `p`, `q` has this form. -/
theorem exists_spec {X : M} (hX : X.IsHermitian) {p q : ℝ} (ht : X.trace = (p + q : ℝ)) (hd : X.det = (p * q : ℝ)) :
    ∃ n, IsUnitVec n ∧ X = spec p q n := by
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff X).1 hX
  rw [det_pos] at hd
  rw [pos_eq, trace_fin_two_of] at ht
  have ht' : 2 * t = p + q := by
    have := congrArg re ht; simp at this; linarith
  have hd' : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = p * q := by exact_mod_cast hd
  have hs : 4 * (x ^ 2 + y ^ 2 + z ^ 2) = (p - q) ^ 2 := by
    linear_combination (2 * t + p + q) * ht' - 4 * hd'
  by_cases h : p = q
  · subst h
    have h0 : x ^ 2 + y ^ 2 + z ^ 2 = 0 := by linarith [sub_self p ▸ hs, (by ring : (p - p) ^ 2 = 0)]
    have hx : x = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hy : y = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hz : z = 0 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]
    refine ⟨![0, 0, 1], by simp [IsUnitVec], ?_⟩
    have : t = p := by linarith
    rw [spec, ← smul_add, P_add_neg, hx, hy, hz, this]
    simp [pos]
  · have h' : p - q ≠ 0 := sub_ne_zero.2 h
    refine ⟨![2 * x / (p - q), 2 * y / (p - q), 2 * z / (p - q)], ?_, ?_⟩
    · simp only [IsUnitVec, cons_val]
      field_simp; linarith
    · have hc : (p : ℂ) - q ≠ 0 := by exact_mod_cast h'
      have htc : 2 * (t : ℂ) = p + q := by exact_mod_cast ht'
      rw [spec, P_eq, P_eq, pos_eq]
      ext i j
      fin_cases i <;> fin_cases j <;> simp <;> field_simp <;> first | ring1 | linear_combination (p - q : ℂ) * htc

/-- The direction of the larger eigenvalue is determined. -/
theorem spec_direction {p q p' q' : ℝ} (h : q < p) (h' : q' < p') {n n' : Fin 3 → ℝ} (hn : IsUnitVec n)
    (hn' : IsUnitVec n') (e : spec p q n = spec p' q' n') : n = n' := by
  have key : ∀ (p q : ℝ) (n : Fin 3 → ℝ), spec p q n =
      pos ((p + q) / 2) ((p - q) / 2 * n 0) ((p - q) / 2 * n 1) ((p - q) / 2 * n 2) := by
    intro p q n
    rw [spec, P_eq, P_eq, pos_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  rw [key, key] at e
  obtain ⟨-, e0, e1, e2⟩ := pos_injective e
  have hs : ((p - q) / 2) ^ 2 = ((p' - q') / 2) ^ 2 := by
    have a : ((p - q) / 2) ^ 2 * (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2) = ((p' - q') / 2) ^ 2 * (n' 0 ^ 2 + n' 1 ^ 2 + n' 2 ^ 2) := by
      linear_combination ((p - q) / 2 * n 0 + (p' - q') / 2 * n' 0) * e0 + ((p - q) / 2 * n 1 + (p' - q') / 2 * n' 1) * e1 +
        ((p - q) / 2 * n 2 + (p' - q') / 2 * n' 2) * e2
    rwa [hn, hn', mul_one, mul_one] at a
  have hs' : (p - q) / 2 = (p' - q') / 2 := (pow_left_inj₀ (by linarith) (by linarith) two_ne_zero).1 hs
  have h0 : (p' - q') / 2 ≠ 0 := by have : 0 < (p' - q') / 2 := by linarith
                                    exact this.ne'
  rw [hs'] at e0 e1 e2
  funext i
  fin_cases i
  · exact mul_left_cancel₀ h0 e0
  · exact mul_left_cancel₀ h0 e1
  · exact mul_left_cancel₀ h0 e2


/-! ## Reading only the closure -/

/-- What a source leaves if an interaction reads only its closure: `f(J) = J Jᴴ / 2`. -/
noncomputable def f (J : M) : M := (1 / 2 : ℂ) • rho J

theorem f_eq_iff (J J' : M) : f J = f J' ↔ rho J = rho J' :=
  (smul_right_injective M (by norm_num : (1 / 2 : ℂ) ≠ 0)).eq_iff

/-- For a singular source `J + (adj J)ᴴ` is a multiple of a unitary matrix, and it follows a right factor. -/
private theorem aux_mul {J : M} (h : J.det = 0) :
    (J + J.adjugateᴴ) * (J + J.adjugateᴴ)ᴴ = (rho J).trace • 1 ∧ rho J * J = (rho J).trace • J := by
  have h' : star J.det = 0 := by rw [h, star_zero]
  rw [det_fin_two] at h h'
  simp only [star_sub, star_mul'] at h'
  refine ⟨?_, ?_⟩ <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [rho, adjugate_fin_two, Matrix.mul_apply, Fin.sum_univ_two, trace_fin_two, conjTranspose_apply] <;>
    simp at h' <;> first
      | ring1
      | linear_combination h + h'
      | linear_combination -(starRingEnd ℂ (J 1 1)) * h
      | linear_combination (starRingEnd ℂ (J 1 0)) * h
      | linear_combination (starRingEnd ℂ (J 0 1)) * h
      | linear_combination -(starRingEnd ℂ (J 0 0)) * h

theorem rho_trace_eq_zero {J : M} : (rho J).trace = 0 ↔ J = 0 := trace_mul_conjTranspose_self_eq_zero_iff

/-- Two sources have the same closure if and only if they differ by a unitary factor on the right. -/
theorem rho_eq_iff (J J' : M) : rho J = rho J' ↔ ∃ V ∈ unitaryGroup (Fin 2) ℂ, J' = J * V := by
  constructor
  · intro h
    by_cases hJ : J.det = 0
    · have hd : J'.det = 0 := by
        have := congrArg det h
        simp only [rho, det_mul, hJ, zero_mul, det_conjTranspose] at this
        simpa using this.symm
      by_cases h0 : (rho J).trace = 0
      · have h1 := rho_trace_eq_zero.1 h0
        rw [h] at h0
        exact ⟨1, one_mem _, by rw [rho_trace_eq_zero.1 h0, h1, zero_mul]⟩
      · obtain ⟨a1, a2⟩ := aux_mul hJ
        obtain ⟨b1, b2⟩ := aux_mul hd
        rw [← h] at b1 b2
        have hs : star (rho J).trace = (rho J).trace := by
          rw [← trace_conjTranspose, (rho_isHermitian J).eq]
        set t := (rho J).trace with ht
        have a1' : (J + J.adjugateᴴ)ᴴ * (J + J.adjugateᴴ) = t • 1 := by
          have : (t⁻¹ • (J + J.adjugateᴴ)ᴴ) * (J + J.adjugateᴴ) = 1 := by
            refine mul_eq_one_comm.1 ?_
            rw [mul_smul_comm, a1, smul_smul, inv_mul_cancel₀ h0, one_smul]
          rw [smul_mul_assoc] at this
          rw [← this, smul_smul, mul_inv_cancel₀ h0, one_smul]
        refine ⟨t⁻¹ • ((J + J.adjugateᴴ)ᴴ * (J' + J'.adjugateᴴ)), ?_, ?_⟩
        · rw [mem_unitaryGroup_iff, star_eq_conjTranspose, conjTranspose_smul, smul_mul_smul_comm, star_inv₀, hs,
            conjTranspose_mul, conjTranspose_conjTranspose,
            show (J + J.adjugateᴴ)ᴴ * (J' + J'.adjugateᴴ) * ((J' + J'.adjugateᴴ)ᴴ * (J + J.adjugateᴴ)) =
              (J + J.adjugateᴴ)ᴴ * ((J' + J'.adjugateᴴ) * (J' + J'.adjugateᴴ)ᴴ) * (J + J.adjugateᴴ) by simp only [mul_assoc],
            b1, mul_smul_comm, mul_one, smul_mul_assoc, a1', smul_smul, smul_smul]
          field_simp
          simp
        · have e1 : J * (J + J.adjugateᴴ)ᴴ = rho J := by
            rw [conjTranspose_add, conjTranspose_conjTranspose, mul_add, mul_adjugate, hJ, zero_smul, add_zero, rho]
          have e2 : rho J * J'.adjugateᴴ = 0 := by
            rw [h, rho, mul_assoc, ← conjTranspose_mul, adjugate_mul, hd]; simp
          rw [mul_smul_comm, ← mul_assoc, e1, mul_add, e2, b2, add_zero, smul_smul, inv_mul_cancel₀ h0, one_smul]
    · have hu : IsUnit J.det := isUnit_iff_ne_zero.2 hJ
      obtain ⟨V, hV, e⟩ := (closure_eq_iff (L := 1) (by simp) hJ J').1 (by simpa [act, Custodes.BoostFlow.closure, rho] using h.symm)
      exact ⟨V, mem_unitaryGroup_iff.2 hV, by simpa using e⟩
  · rintro ⟨V, hV, rfl⟩
    have := mem_unitaryGroup_iff.1 hV
    rw [star_eq_conjTranspose] at this
    rw [rho, rho, conjTranspose_mul, mul_assoc, ← mul_assoc V, this, one_mul]

/-- Proposition `prop:loss` (i): `f(J) = f(J')` if and only if `J' = J V` with `V` unitary. -/
theorem loss_right_factor (J J' : M) : f J = f J' ↔ ∃ V ∈ unitaryGroup (Fin 2) ℂ, J' = J * V :=
  (f_eq_iff J J').trans (rho_eq_iff J J')

/-- The same with a frame `L`: `f_L(J) = J Jᴴ (Lᴴ)⁻¹ / 2` reads `L⁻¹ J`. -/
noncomputable def fFrame (L J : M) : M := (1 / 2 : ℂ) • (rho J * (Lᴴ)⁻¹)

/-- `L⁻¹ f_L(J) = f(L⁻¹ J)`, so what is proved for `f` holds in every frame for `L⁻¹ J`. -/
theorem fFrame_eq (L J : M) : L⁻¹ * fFrame L J = f (L⁻¹ * J) := by
  rw [fFrame, f, rho_mul, mul_smul_comm, conjTranspose_nonsing_inv, mul_assoc]

/-- A closed source is a solution of `2 J = J Jᴴ` other than 0. -/
def IsClosedSource (J : M) : Prop := J ≠ 0 ∧ (2 : ℂ) • J = rho J

/-- The closed sources are `2` and `2 P(n)`. -/
theorem isClosedSource_iff (J : M) : IsClosedSource J ↔ J = 2 ∨ ∃ n, IsUnitVec n ∧ J = (2 : ℂ) • P n := by
  have h2 : (2 : M) = (2 : ℂ) • 1 := by rw [two_smul, one_add_one_eq_two]
  constructor
  · rintro ⟨h0, h⟩
    have hH : J.IsHermitian := by
      have : J = (1 / 2 : ℂ) • rho J := by rw [← h, smul_smul]; norm_num
      rw [this, IsHermitian, conjTranspose_smul, (rho_isHermitian J).eq]; simp
    have hs : (2 : ℂ) • J = J * J := by rw [h, rho, hH.eq]
    obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff J).1 hH
    rw [pos_eq] at hs
    have a := congrArg re (congrFun₂ hs 0 0)
    have b := congrArg re (congrFun₂ hs 1 1)
    have c := congrArg re (congrFun₂ hs 1 0)
    have d := congrArg im (congrFun₂ hs 1 0)
    simp [Matrix.mul_apply, Fin.sum_univ_two] at a b c d
    have hx : x * (t - 1) = 0 := by linarith
    have hy : y * (t - 1) = 0 := by linarith
    have hz : z * (t - 1) = 0 := by linarith
    have hq : t ^ 2 + x ^ 2 + y ^ 2 + z ^ 2 = 2 * t := by linarith
    by_cases ht : t = 1
    · subst ht
      refine Or.inr ⟨![x, y, z], by simp [IsUnitVec]; linarith, ?_⟩
      rw [P_eq, pos_eq]
      ext i j
      fin_cases i <;> fin_cases j <;> simp <;> ring
    · have ht' := sub_ne_zero.2 ht
      obtain rfl := (mul_eq_zero.1 hx).resolve_right ht'
      obtain rfl := (mul_eq_zero.1 hy).resolve_right ht'
      obtain rfl := (mul_eq_zero.1 hz).resolve_right ht'
      have : t * (t - 2) = 0 := by linarith
      rcases mul_eq_zero.1 this with rfl | h3
      · exact absurd (by simp [pos]) h0
      · left; rw [show t = 2 by linarith, h2]; simp [pos]
  · rintro (rfl | ⟨n, hn, rfl⟩)
    · refine ⟨fun h => by rw [h2] at h; simpa using congrFun₂ h 0 0, ?_⟩
      rw [rho, h2]; simp [smul_smul]
    · refine ⟨fun h => ?_, ?_⟩
      · have := congrArg trace h
        rw [trace_smul, P_trace] at this; simp at this
      · rw [rho, conjTranspose_smul, P_isHermitian, smul_mul_smul_comm, P_mul_self hn, smul_smul]; simp

/-- Proposition `prop:loss` (ii): `f(J) = J` if and only if `J = 0` or `J` is a closed source. `isClosedSource_iff` lists the
closed sources. -/
theorem loss_fixed_iff (J : M) : f J = J ↔ J = 0 ∨ IsClosedSource J := by
  have e : f J = J ↔ (2 : ℂ) • J = rho J := by
    rw [f]
    constructor
    · intro h; nth_rw 1 [← h]; rw [smul_smul]; norm_num
    · intro h; rw [← h, smul_smul]; norm_num
  rw [e]
  by_cases h : J = 0
  · simp [h, rho]
  · simp [h, IsClosedSource]

/-! ## Chains of closed directions -/

/-- `P(n_m) ⋯ P(n_0)`, the chain of the directions `n 0, …, n m`. -/
noncomputable def chain (n : ℕ → Fin 3 → ℝ) : ℕ → M
  | 0 => P (n 0)
  | m + 1 => P (n (m + 1)) * chain n m

/-- `‖X‖² = tr X Xᴴ`. -/
noncomputable def normSq (X : M) : ℝ := (X * Xᴴ).trace.re

private theorem chain_closure {n : ℕ → Fin 3 → ℝ} (hn : ∀ k, IsUnitVec (n k)) (m : ℕ) :
    chain n m * (chain n m)ᴴ = ((∏ k ∈ Finset.range m, (1 + n k ⬝ᵥ n (k + 1)) / 2 : ℝ) : ℂ) • P (n m) := by
  induction m with
  | zero => simp [chain, P_isHermitian, P_mul_self (hn 0)]
  | succ m ih =>
    rw [chain, conjTranspose_mul, P_isHermitian,
      show P (n (m + 1)) * chain n m * ((chain n m)ᴴ * P (n (m + 1))) =
        P (n (m + 1)) * (chain n m * (chain n m)ᴴ) * P (n (m + 1)) by simp only [mul_assoc],
      ih, mul_smul_comm, smul_mul_assoc, P_sandwich (hn _), smul_smul, ← ofReal_mul, Finset.prod_range_succ, dotProduct_comm]

/-- Proposition `prop:loss` (iii), the weight of a chain of closed directions. -/
theorem loss_chain {n : ℕ → Fin 3 → ℝ} (hn : ∀ k, IsUnitVec (n k)) (m : ℕ) :
    normSq (chain n m) = ∏ k ∈ Finset.range m, (1 + n k ⬝ᵥ n (k + 1)) / 2 := by
  rw [normSq, chain_closure hn, trace_smul, P_trace, smul_eq_mul, mul_one, ofReal_re]

theorem dot_eq {a b : Fin 3 → ℝ} (ha : IsUnitVec a) (hb : IsUnitVec b) :
    a ⬝ᵥ b = 1 - ((a 0 - b 0) ^ 2 + (a 1 - b 1) ^ 2 + (a 2 - b 2) ^ 2) / 2 := by
  simp only [IsUnitVec, dotProduct, Fin.sum_univ_three] at *; linarith

theorem dot_le {a b : Fin 3 → ℝ} (ha : IsUnitVec a) (hb : IsUnitVec b) : a ⬝ᵥ b ≤ 1 := by
  rw [dot_eq ha hb]; nlinarith [sq_nonneg (a 0 - b 0), sq_nonneg (a 1 - b 1), sq_nonneg (a 2 - b 2)]

theorem dot_ge {a b : Fin 3 → ℝ} (ha : IsUnitVec a) (hb : IsUnitVec b) : -1 ≤ a ⬝ᵥ b := by
  have := dot_le (isUnitVec_neg ha) hb
  rw [neg_dotProduct] at this; linarith

theorem dot_eq_one {a b : Fin 3 → ℝ} (ha : IsUnitVec a) (hb : IsUnitVec b) (h : a ⬝ᵥ b = 1) : a = b := by
  rw [dot_eq ha hb] at h
  funext i
  fin_cases i <;> simp <;> nlinarith [sq_nonneg (a 0 - b 0), sq_nonneg (a 1 - b 1), sq_nonneg (a 2 - b 2)]

/-- Proposition `prop:loss` (iii): the weight does not increase as the chain grows. -/
theorem loss_chain_antitone {n : ℕ → Fin 3 → ℝ} (hn : ∀ k, IsUnitVec (n k)) :
    Antitone fun m => normSq (chain n m) := by
  refine antitone_nat_of_succ_le fun m => ?_
  rw [loss_chain hn, loss_chain hn, Finset.prod_range_succ]
  refine mul_le_of_le_one_right (Finset.prod_nonneg fun k _ => ?_) ?_
  · linarith [dot_ge (hn k) (hn (k + 1))]
  · linarith [dot_le (hn m) (hn (m + 1))]

/-- Proposition `prop:loss` (iii): as long as the weight is not zero, a step leaves it equal if and only if the direction does not
change. -/
theorem loss_chain_eq_iff {n : ℕ → Fin 3 → ℝ} (hn : ∀ k, IsUnitVec (n k)) {m : ℕ} (h0 : normSq (chain n m) ≠ 0) :
    normSq (chain n (m + 1)) = normSq (chain n m) ↔ n (m + 1) = n m := by
  rw [loss_chain hn] at h0
  rw [loss_chain hn, loss_chain hn, Finset.prod_range_succ, mul_eq_left₀ h0]
  constructor
  · intro h; exact (dot_eq_one (hn m) (hn (m + 1)) (by linarith)).symm
  · intro h
    have := hn m
    rw [h]; simp only [IsUnitVec, dotProduct, Fin.sum_univ_three] at *; linarith

/-- Proposition `prop:loss` (iii): the reversed chain has the same weight. -/
theorem loss_chain_reverse {n : ℕ → Fin 3 → ℝ} (hn : ∀ k, IsUnitVec (n k)) (m : ℕ) :
    normSq (chain (fun k => n (m - k)) m) = normSq (chain n m) := by
  rw [loss_chain (fun k => hn _), loss_chain hn, ← Finset.prod_range_reflect]
  refine Finset.prod_congr rfl fun k hk => ?_
  have hk := Finset.mem_range.1 hk
  rw [show m - (m - 1 - k) = k + 1 by omega, show m - (m - 1 - k + 1) = k by omega, dotProduct_comm]


/-! ## Repeated projection -/

/-- `x₁ ≥ x₂ ≥ 0` are the singular values of `J`: their squares are the eigenvalues of `J Jᴴ`, with multiplicity. -/
def SingVals (J : M) (x₁ x₂ : ℝ) : Prop :=
  0 ≤ x₂ ∧ x₂ ≤ x₁ ∧
    (rho J).charpoly = (Polynomial.X - Polynomial.C ((x₁ ^ 2 : ℝ) : ℂ)) * (Polynomial.X - Polynomial.C ((x₂ ^ 2 : ℝ) : ℂ))

private theorem charpoly_iff (X : M) (a b : ℂ) :
    X.charpoly = (Polynomial.X - Polynomial.C a) * (Polynomial.X - Polynomial.C b) ↔ X.trace = a + b ∧ X.det = a * b := by
  rw [charpoly_fin_two]
  constructor
  · intro h
    have h0 := congrArg (Polynomial.eval 0) h
    have h1 := congrArg (Polynomial.eval 1) h
    simp at h0 h1
    exact ⟨by linear_combination h0 - h1, h0⟩
  · rintro ⟨h1, h2⟩
    rw [h1, h2]; simp only [Polynomial.C_add, Polynomial.C_mul]; ring

theorem singVals_iff_spec {J : M} {x₁ x₂ : ℝ} :
    SingVals J x₁ x₂ ↔ 0 ≤ x₂ ∧ x₂ ≤ x₁ ∧ ∃ n, IsUnitVec n ∧ rho J = spec (x₁ ^ 2) (x₂ ^ 2) n := by
  rw [SingVals, charpoly_iff]
  refine and_congr_right fun _ => and_congr_right fun _ => ⟨fun h => ?_, ?_⟩
  · exact exists_spec (rho_isHermitian J) (by rw [h.1, ofReal_add]) (by rw [h.2, ofReal_mul])
  · rintro ⟨n, hn, h⟩
    rw [h, spec_trace, spec_det _ _ hn]; simp

/-- Every matrix has singular values. -/
theorem exists_singVals (J : M) : ∃ x₁ x₂, SingVals J x₁ x₂ := by
  obtain ⟨t, x, y, z, h⟩ := (isHermitian_iff _).1 (rho_isHermitian J)
  have hd : (rho J).det = ((‖J.det‖ ^ 2 : ℝ) : ℂ) := det_closure J
  have h1 : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = ‖J.det‖ ^ 2 := by rw [h, det_pos] at hd; exact_mod_cast hd
  have hT : (rho J).trace = (2 * t : ℝ) := by rw [h, pos_eq, trace_fin_two_of]; push_cast; ring
  have ht : 0 ≤ t := by
    have h0 : 0 ≤ (rho J).trace := (posSemidef_self_mul_conjTranspose J).trace_nonneg
    rw [hT] at h0
    have : 0 ≤ 2 * t := by exact_mod_cast h0
    linarith
  set s := √(x ^ 2 + y ^ 2 + z ^ 2) with hs
  have hs2 : s ^ 2 = x ^ 2 + y ^ 2 + z ^ 2 := Real.sq_sqrt (by positivity)
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hts : s ≤ t := abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg ‖J.det‖]) ht |>.2
  refine ⟨√(t + s), √(t - s), Real.sqrt_nonneg _, Real.sqrt_le_sqrt (by linarith), (charpoly_iff _ _ _).2 ⟨?_, ?_⟩⟩
  · rw [Real.sq_sqrt (by linarith), Real.sq_sqrt (by linarith), hT, ← ofReal_add]; congr 1; ring
  · rw [Real.sq_sqrt (by linarith), Real.sq_sqrt (by linarith), h, det_pos, ← ofReal_mul]; congr 1; linear_combination hs2

/-- They are determined by `J`. -/
theorem singVals_unique {J : M} {x₁ x₂ y₁ y₂ : ℝ} (h : SingVals J x₁ x₂) (h' : SingVals J y₁ y₂) : x₁ = y₁ ∧ x₂ = y₂ := by
  obtain ⟨a, b, c⟩ := h
  obtain ⟨a', b', c'⟩ := h'
  obtain ⟨c1, c2⟩ := (charpoly_iff _ _ _).1 c
  obtain ⟨d1, d2⟩ := (charpoly_iff _ _ _).1 c'
  rw [c1] at d1; rw [c2] at d2
  have e1 : x₁ ^ 2 + x₂ ^ 2 = y₁ ^ 2 + y₂ ^ 2 := by exact_mod_cast d1
  have e2 : x₁ ^ 2 * x₂ ^ 2 = y₁ ^ 2 * y₂ ^ 2 := by exact_mod_cast d2
  have e3 : (x₁ ^ 2 - x₂ ^ 2) ^ 2 = (y₁ ^ 2 - y₂ ^ 2) ^ 2 := by
    linear_combination (x₁ ^ 2 + x₂ ^ 2 + y₁ ^ 2 + y₂ ^ 2) * e1 - 4 * e2
  have e4 := (pow_left_inj₀ (by nlinarith) (by nlinarith) two_ne_zero).1 e3
  exact ⟨(pow_left_inj₀ (a.trans b) (a'.trans b') two_ne_zero).1 (by linarith),
    (pow_left_inj₀ a a' two_ne_zero).1 (by linarith)⟩

/-- Proposition `prop:loss` (iv): `f` takes the singular values `x` of `J` to `x² / 2`. -/
theorem loss_singVals {J : M} {x₁ x₂ : ℝ} (h : SingVals J x₁ x₂) : SingVals (f J) (x₁ ^ 2 / 2) (x₂ ^ 2 / 2) := by
  obtain ⟨h0, h1, n, hn, e⟩ := singVals_iff_spec.1 h
  refine singVals_iff_spec.2 ⟨by positivity, by gcongr, n, hn, ?_⟩
  have : f J = spec (x₁ ^ 2 / 2) (x₂ ^ 2 / 2) n := by
    rw [f, e, spec, spec, smul_add, smul_smul, smul_smul]; push_cast; congr 2 <;> ring
  rw [this, rho_spec _ _ hn]

/-- Proposition `prop:loss` (iv), for `k` applications. -/
theorem loss_singVals_iterate {J : M} {x₁ x₂ : ℝ} (h : SingVals J x₁ x₂) (k : ℕ) :
    SingVals (f^[k] J) ((fun x : ℝ => x ^ 2 / 2)^[k] x₁) ((fun x : ℝ => x ^ 2 / 2)^[k] x₂) := by
  induction k with
  | zero => exact h
  | succ k ih => simp only [Function.iterate_succ_apply']; exact loss_singVals ih

/-- The value of the `k`-th step. -/
theorem halfSq_iterate (x : ℝ) (k : ℕ) : (fun x : ℝ => x ^ 2 / 2)^[k] x = 2 * (x / 2) ^ 2 ^ k := by
  induction k with
  | zero => simp; ring
  | succ k ih => rw [Function.iterate_succ_apply', ih, pow_succ 2 k, pow_mul]; ring

private theorem two_pow_tendsto : Tendsto (fun k : ℕ => 2 ^ k) atTop atTop :=
  tendsto_pow_atTop_atTop_of_one_lt one_lt_two

/-- Proposition `prop:loss` (iv): a singular value `x ≥ 0` tends to 0 for `x < 2`, stays at `x = 2` and grows without bound for
`x > 2`. -/
theorem loss_singVal_limits {x : ℝ} (hx : 0 ≤ x) :
    (x < 2 → Tendsto (fun k => (fun x : ℝ => x ^ 2 / 2)^[k] x) atTop (𝓝 0)) ∧
      (x = 2 → ∀ k, (fun x : ℝ => x ^ 2 / 2)^[k] x = 2) ∧
      (2 < x → Tendsto (fun k => (fun x : ℝ => x ^ 2 / 2)^[k] x) atTop atTop) := by
  simp only [halfSq_iterate]
  refine ⟨fun h => ?_, fun h k => by simp [h], fun h => ?_⟩
  · simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity : 0 ≤ x / 2) (by linarith)).comp two_pow_tendsto).const_mul 2
  · exact ((tendsto_pow_atTop_atTop_of_one_lt (by linarith : 1 < x / 2)).comp two_pow_tendsto).const_mul_atTop two_pos

theorem posSemidef_spec {K : M} (hK : K.PosSemidef) : ∃ p q n, 0 ≤ q ∧ q ≤ p ∧ IsUnitVec n ∧ K = spec p q n := by
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff K).1 hK.isHermitian
  have h0 := hK.trace_nonneg
  have h1 := hK.det_nonneg
  rw [det_pos] at h1
  rw [pos_eq, trace_fin_two_of, show (t : ℂ) + z + (t - z) = ((2 * t : ℝ) : ℂ) by push_cast; ring] at h0
  have h0' : 0 ≤ 2 * t := by exact_mod_cast h0
  have h1' : 0 ≤ t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 := by exact_mod_cast h1
  set s := √(x ^ 2 + y ^ 2 + z ^ 2) with hs
  have hs2 : s ^ 2 = x ^ 2 + y ^ 2 + z ^ 2 := Real.sq_sqrt (by positivity)
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hts : s ≤ t := abs_le_of_sq_le_sq' (by nlinarith) (by linarith) |>.2
  obtain ⟨n, hn, e⟩ := exists_spec (p := t + s) (q := t - s) (pos_isHermitian t x y z)
    (by rw [pos_eq, trace_fin_two_of]; push_cast; ring) (by rw [det_pos]; congr 1; linear_combination hs2)
  exact ⟨_, _, n, by linarith, by linarith, hn, e⟩

/-- Proposition `prop:loss` (iv): `f` is injective on the positive semidefinite matrices. -/
theorem loss_injOn : Set.InjOn f {K : M | K.PosSemidef} := by
  intro K hK K' hK' h
  rw [f_eq_iff] at h
  obtain ⟨p, q, n, hq, hpq, hn, rfl⟩ := posSemidef_spec hK
  obtain ⟨p', q', n', hq', hpq', hn', rfl⟩ := posSemidef_spec hK'
  rw [rho_spec _ _ hn, rho_spec _ _ hn'] at h
  have ht := congrArg trace h
  have hd := congrArg det h
  rw [spec_trace, spec_trace] at ht
  rw [spec_det _ _ hn, spec_det _ _ hn'] at hd
  have a : p ^ 2 + q ^ 2 = p' ^ 2 + q' ^ 2 := by exact_mod_cast ht
  have b : p ^ 2 * q ^ 2 = p' ^ 2 * q' ^ 2 := by exact_mod_cast hd
  have b' : p * q = p' * q' := (pow_left_inj₀ (by nlinarith) (by nlinarith) two_ne_zero).1 (by linear_combination b)
  have c : p + q = p' + q' := (pow_left_inj₀ (by linarith) (by linarith) two_ne_zero).1 (by linear_combination a + 2 * b')
  have d : p - q = p' - q' := (pow_left_inj₀ (by linarith) (by linarith) two_ne_zero).1 (by linear_combination a - 2 * b')
  obtain rfl : p = p' := by linarith
  obtain rfl : q = q' := by linarith
  rcases hpq.eq_or_lt with rfl | hlt
  · rw [spec, spec, ← smul_add, ← smul_add, P_add_neg, P_add_neg]
  · rw [spec_direction (by nlinarith) (by nlinarith) hn hn' h]

/-- `f(J)` is positive semidefinite. -/
theorem f_posSemidef (J : M) : (f J).PosSemidef := by
  have : (0 : ℂ) ≤ 1 / 2 := by
    rw [show (1 / 2 : ℂ) = ((1 / 2 : ℝ) : ℂ) by push_cast; rfl]; exact_mod_cast (by norm_num : (0 : ℝ) ≤ 1 / 2)
  exact (posSemidef_self_mul_conjTranspose J).smul this

/-- Proposition `prop:loss` (iv): after the first application nothing more is lost. -/
theorem loss_only_once (J J' : M) (k : ℕ) : f^[k + 1] J = f^[k + 1] J' ↔ f J = f J' := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [← ih, Function.iterate_succ_apply' f (k + 1), Function.iterate_succ_apply' f (k + 1)]
    refine ⟨fun h => loss_injOn ?_ ?_ h, congrArg f⟩ <;>
      (rw [Set.mem_ofPred_eq, Function.iterate_succ_apply']; exact f_posSemidef _)

/-! ## Commitment -/

/-- The normalized step `g(J) = 2 J Jᴴ / tr (J Jᴴ)`. -/
noncomputable def g (J : M) : M := (2 / (rho J).trace) • rho J

theorem spec_smul (c p q : ℝ) (n : Fin 3 → ℝ) : (c : ℂ) • spec p q n = spec (c * p) (c * q) n := by
  simp only [spec, smul_add, smul_smul, ofReal_mul]

private theorem g_of_rho {J : M} {p q : ℝ} {n : Fin 3 → ℝ} (h : rho J = spec p q n) :
    g J = spec (2 / (p + q) * p) (2 / (p + q) * q) n := by
  rw [g, h, spec_trace, ← spec_smul]; push_cast; rfl

/-- The closed form of the steps, with `r = x₂ / x₁`. -/
theorem commit_eq {J : M} {x₁ x₂ : ℝ} (h1 : 0 < x₁) {n : Fin 3 → ℝ} (hn : IsUnitVec n)
    (h : rho J = spec (x₁ ^ 2) (x₂ ^ 2) n) (k : ℕ) :
    g^[k + 1] J = spec (2 / (1 + (x₂ / x₁) ^ 2 ^ (k + 1))) (2 / (1 + (x₂ / x₁) ^ 2 ^ (k + 1)) * (x₂ / x₁) ^ 2 ^ (k + 1)) n := by
  induction k with
  | zero =>
    rw [zero_add, Function.iterate_one, g_of_rho h]
    congr 1 <;> · simp only [pow_one]; field_simp
  | succ k ih =>
    have he : (x₂ / x₁) ^ 2 ^ (k + 2) = ((x₂ / x₁) ^ 2 ^ (k + 1)) ^ 2 := by rw [pow_succ 2 (k + 1), pow_mul]
    have hq : 0 ≤ (x₂ / x₁) ^ 2 ^ (k + 1) := by rw [pow_succ 2 k, mul_comm, pow_mul]; positivity
    rw [Function.iterate_succ_apply', he]
    generalize (x₂ / x₁) ^ 2 ^ (k + 1) = q at ih hq ⊢
    have h2 := congrArg rho ih
    rw [rho_spec _ _ hn] at h2
    rw [g_of_rho h2]
    have : (0 : ℝ) < 1 + q := by linarith
    congr 1 <;> field_simp

theorem spec_mulVec_iff {p q : ℝ} {n : Fin 3 → ℝ} (hn : IsUnitVec n) (h : p ≠ q) (v : Fin 2 → ℂ) :
    (∃ a : ℂ, spec p q n *ᵥ v = a • v) ↔ P n *ᵥ v = v ∨ P n *ᵥ v = 0 := by
  have e : spec p q n = ((p - q : ℝ) : ℂ) • P n + (q : ℂ) • 1 := by
    rw [spec, ← P_add_neg n]; push_cast; module
  have h' : ((p - q : ℝ) : ℂ) ≠ 0 := by exact_mod_cast sub_ne_zero.2 h
  constructor
  · rintro ⟨a, ha⟩
    rw [e, add_mulVec, smul_mulVec, smul_mulVec, one_mulVec] at ha
    have h1 : P n *ᵥ v = ((a - q) / ((p - q : ℝ) : ℂ)) • v := by
      have : ((p - q : ℝ) : ℂ) • P n *ᵥ v = (a - q) • v := by rw [sub_smul, ← ha]; abel
      rw [div_eq_inv_mul, ← smul_smul, ← this, smul_smul, inv_mul_cancel₀ h', one_smul]
    generalize (a - q) / ((p - q : ℝ) : ℂ) = c at h1
    have h2 : c • c • v = c • v := by
      rw [← h1, ← mulVec_smul, ← h1, mulVec_mulVec, P_mul_self hn]
    have h3 : (c * (c - 1)) • v = 0 := by rw [mul_sub, mul_one, sub_smul, ← smul_smul, h2, sub_self]
    rcases smul_eq_zero.1 h3 with h4 | h4
    · rcases mul_eq_zero.1 h4 with h5 | h5
      · right; rw [h1, h5, zero_smul]
      · left; rw [h1, sub_eq_zero.1 h5, one_smul]
    · left; rw [h4, mulVec_zero]
  · rintro (h1 | h1)
    · exact ⟨((p - q : ℝ) : ℂ) + q, by rw [e, add_mulVec, smul_mulVec, smul_mulVec, one_mulVec, h1, add_smul]⟩
    · exact ⟨q, by rw [e, add_mulVec, smul_mulVec, smul_mulVec, one_mulVec, h1, smul_zero, zero_add]⟩

theorem spec_self (p : ℝ) (n : Fin 3 → ℝ) : spec p p n = (p : ℂ) • 1 := by rw [spec, ← smul_add, P_add_neg]

/-- Proposition `prop:commit`. Let `J ≠ 0` have the singular values `x₁ ≥ x₂`, and `r = x₂ / x₁`. There is a direction `n` with
`J Jᴴ = x₁² P(n) + x₂² P(-n)`, and for every such `n` and every `k ≥ 1`: `g^k(J)` is positive semidefinite with trace 2, it has
the same eigenvectors as `J Jᴴ`, and it is `l P(n) + r^(2^k) l P(-n)` with `l > 0`, so its eigenvalues have the ratio
`r^(2^k)` and the direction `n` of the larger one is that of `J Jᴴ` at each step. For `r < 1` the steps tend to `2 P(n)`; for
`r = 1` they are 1. That `n` is unique for `r < 1` is `commit_direction`. -/
theorem commit {J : M} (hJ : J ≠ 0) {x₁ x₂ : ℝ} (h : SingVals J x₁ x₂) :
    0 < x₁ ∧ (∃ n, IsUnitVec n ∧ rho J = spec (x₁ ^ 2) (x₂ ^ 2) n) ∧
      ∀ n, IsUnitVec n → rho J = spec (x₁ ^ 2) (x₂ ^ 2) n →
        (∀ k, 1 ≤ k → (g^[k] J).PosSemidef ∧ (g^[k] J).trace = 2 ∧
          (∀ v : Fin 2 → ℂ, (∃ a : ℂ, g^[k] J *ᵥ v = a • v) ↔ ∃ a : ℂ, rho J *ᵥ v = a • v) ∧
          ∃ l : ℝ, 0 < l ∧ g^[k] J = spec l ((x₂ / x₁) ^ 2 ^ k * l) n) ∧
        (x₂ / x₁ < 1 → Tendsto (fun k => g^[k] J) atTop (𝓝 ((2 : ℂ) • P n))) ∧
        (x₂ / x₁ = 1 → ∀ k, 1 ≤ k → g^[k] J = 1) := by
  obtain ⟨h0, h21, hex⟩ := singVals_iff_spec.1 h
  have h1 : 0 < x₁ := by
    refine (h0.trans h21).lt_of_ne fun h1 => hJ (rho_trace_eq_zero.1 ?_)
    obtain ⟨n, -, e⟩ := hex
    have : x₂ = 0 := le_antisymm (h1 ▸ h21) h0
    rw [e, spec_trace, ← h1, this]; simp
  refine ⟨h1, hex, fun n hn e => ⟨fun k hk => ?_, fun hr => ?_, fun hr k hk => ?_⟩⟩
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hk
    have hr0 : 0 ≤ x₂ / x₁ := by positivity
    have hr1 : x₂ / x₁ ≤ 1 := (div_le_one h1).2 h21
    have hq : 0 ≤ (x₂ / x₁) ^ 2 ^ (k + 1) := by positivity
    rw [commit_eq h1 hn e]
    refine ⟨spec_posSemidef (by positivity) (by positivity) hn, ?_, fun v => ?_, 2 / (1 + (x₂ / x₁) ^ 2 ^ (k + 1)), by positivity,
      by rw [mul_comm]⟩
    · rw [spec_trace, show (2 : ℂ) = ((2 : ℝ) : ℂ) by simp]; congr 1; field_simp
    · rw [e]
      by_cases hx : x₂ = x₁
      · subst hx
        rw [div_self h1.ne', one_pow, mul_one, spec_self, spec_self]
        simp only [smul_mulVec, one_mulVec]
        exact ⟨fun _ => ⟨_, rfl⟩, fun _ => ⟨_, rfl⟩⟩
      · have hlt : x₂ < x₁ := lt_of_le_of_ne h21 hx
        have hr : (x₂ / x₁) ^ 2 ^ (k + 1) < 1 := pow_lt_one₀ hr0 ((div_lt_one h1).2 hlt) (by positivity)
        rw [spec_mulVec_iff hn, spec_mulVec_iff hn]
        · nlinarith
        · have : 0 < 2 / (1 + (x₂ / x₁) ^ 2 ^ (k + 1)) := by positivity
          nlinarith
  · rw [← tendsto_add_atTop_iff_nat 1]
    simp only [commit_eq h1 hn e]
    have hq : Tendsto (fun k : ℕ => (x₂ / x₁) ^ 2 ^ (k + 1)) atTop (𝓝 0) :=
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity) hr).comp (two_pow_tendsto.comp (tendsto_add_atTop_nat 1))
    have hl : Tendsto (fun k : ℕ => 2 / (1 + (x₂ / x₁) ^ 2 ^ (k + 1))) atTop (𝓝 2) := by
      have := (tendsto_const_nhds (x := (2 : ℝ))).div (hq.const_add 1) (by norm_num)
      rw [add_zero, div_one] at this; exact this
    have hm := hl.mul hq
    have := (((continuous_ofReal.tendsto _).comp hl).smul_const (P n)).add (((continuous_ofReal.tendsto _).comp hm).smul_const (P (-n)))
    simpa [spec] using this
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hk
    rw [commit_eq h1 hn e, hr]; simp only [one_pow, mul_one, spec_self]; norm_num

/-- Proposition `prop:commit`: for `r < 1` the direction is determined by `J Jᴴ`, and each later step has the same one: if
`g^k(J) = p P(m) + q P(-m)` with `p > q` and `k ≥ 1`, then `m = n`. -/
theorem commit_direction {J : M} {x₁ x₂ : ℝ} (h : SingVals J x₁ x₂) (hr : x₂ < x₁) {n : Fin 3 → ℝ}
    (hn : IsUnitVec n) (e : rho J = spec (x₁ ^ 2) (x₂ ^ 2) n) :
    (∀ m, IsUnitVec m → rho J = spec (x₁ ^ 2) (x₂ ^ 2) m → m = n) ∧
      ∀ k, 1 ≤ k → ∀ m, IsUnitVec m → ∀ p q : ℝ, q < p → g^[k] J = spec p q m → m = n := by
  have h1 : 0 < x₁ := h.1.trans_lt hr
  have h0 := h.1
  constructor
  · intro m hm e'
    exact spec_direction (by nlinarith) (by nlinarith) hm hn (e'.symm.trans e)
  · intro k hk m hm p q hpq e'
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hk
    rw [commit_eq h1 hn e] at e'
    have hr' : (x₂ / x₁) ^ 2 ^ (k + 1) < 1 := pow_lt_one₀ (by positivity) ((div_lt_one h1).2 hr) (by positivity)
    have : 0 < 2 / (1 + (x₂ / x₁) ^ 2 ^ (k + 1)) := by positivity
    exact spec_direction hpq (by nlinarith) hm hn e'.symm


theorem trace_mul_nonneg {A C : M} (hA : A.PosSemidef) (hC : C.PosSemidef) : 0 ≤ (A * C).trace := by
  obtain ⟨p, q, n, hq, hpq, hn, rfl⟩ := posSemidef_spec hC
  have e : spec p q n = rho (spec (√p) (√q) n) := by
    rw [rho_spec _ _ hn, Real.sq_sqrt (hq.trans hpq), Real.sq_sqrt hq]
  have := (hA.conjTranspose_mul_mul_same (spec (√p) (√q) n)).trace_nonneg
  rwa [trace_mul_comm, ← mul_assoc, trace_mul_comm, ← rho, ← e] at this

theorem adjugate_posSemidef {C : M} (hC : C.PosSemidef) : C.adjugate.PosSemidef := by
  obtain ⟨p, q, n, hq, hpq, hn, rfl⟩ := posSemidef_spec hC
  have : (spec p q n).adjugate = spec q p n := by
    rw [spec, spec, P_eq, P_eq, adjugate_fin_two]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  rw [this]
  exact spec_posSemidef hq (hq.trans hpq) hn

theorem det_add_two (A C : M) : (A + C).det = A.det + (A * C.adjugate).trace + C.det := by
  simp [det_fin_two, adjugate_fin_two, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two]; ring

/-- For positive semidefinite matrices the determinant does not fall if something is added. -/
theorem det_le_det_add {A C : M} (hA : A.PosSemidef) (hC : C.PosSemidef) : A.det ≤ (A + C).det := by
  rw [det_add_two, add_assoc]
  exact le_add_of_nonneg_right (add_nonneg (trace_mul_nonneg hA (adjugate_posSemidef hC)) hC.det_nonneg)

/-! ## Counting what swings

The counter `L` of a path on an interval is Mathlib's `eVariationOn`, the supremum of `∑ |y_{k+1} - y_k|` over all subdivisions,
with values in `[0, ∞]`. -/

/-- Directions as vectors with the Euclidean length. -/
abbrev E3 := EuclideanSpace ℝ (Fin 3)

/-- Proposition `prop:variation` (i), for a path in any metric space: the counter does not decrease along the path, adds up over
consecutive pieces, does not depend on the parameter, and is the same for the path run backward. -/
theorem variation_counter {E : Type*} [PseudoMetricSpace E] (y : ℝ → E) :
    (∀ a b c : ℝ, b ≤ c → eVariationOn y (Set.Icc a b) ≤ eVariationOn y (Set.Icc a c)) ∧
    (∀ a b c : ℝ, a ≤ b → b ≤ c →
      eVariationOn y (Set.Icc a b) + eVariationOn y (Set.Icc b c) = eVariationOn y (Set.Icc a c)) ∧
    (∀ (a b a' b' : ℝ) (φ : ℝ → ℝ), MonotoneOn φ (Set.Icc a' b') → φ '' Set.Icc a' b' = Set.Icc a b →
      eVariationOn (y ∘ φ) (Set.Icc a' b') = eVariationOn y (Set.Icc a b)) ∧
    (∀ a b : ℝ, eVariationOn (fun t => y (a + b - t)) (Set.Icc a b) = eVariationOn y (Set.Icc a b)) := by
  refine ⟨fun a b c h => eVariationOn.mono _ (Set.Icc_subset_Icc_right h), fun a b c h h' => ?_, fun a b a' b' φ h e => ?_,
    fun a b => ?_⟩
  · simpa using eVariationOn.Icc_add_Icc y (s := Set.univ) h h' (Set.mem_univ b)
  · rw [eVariationOn.comp_eq_of_monotoneOn y φ h, e]
  · have h : AntitoneOn (fun t : ℝ => a + b - t) (Set.Icc a b) := fun s _ t _ hst => sub_le_sub_left hst _
    have := eVariationOn.comp_eq_of_antitoneOn y _ h
    rw [Set.image_const_sub_Icc] at this
    simpa [Function.comp_def] using this

/-- `t 0 ≤ … ≤ t m` is a subdivision of the interval from `a` to `b`. -/
structure IsSubdivision (a b : ℝ) (m : ℕ) (t : ℕ → ℝ) : Prop where
  mono : MonotoneOn t (Set.Iic m)
  left : t 0 = a
  right : t m = b

/-- The weight of Proposition `prop:loss` (iii) for the directions at the times `t 0, …, t m`. -/
noncomputable def weight (n : ℝ → E3) (m : ℕ) (t : ℕ → ℝ) : ℝ := normSq (chain (fun k => (n (t k)).ofLp) m)

theorem IsSubdivision.mem {a b : ℝ} {m : ℕ} {t : ℕ → ℝ} (h : IsSubdivision a b m t) {k : ℕ} (hk : k ≤ m) : t k ∈ Set.Icc a b :=
  ⟨h.left ▸ h.mono (by simp) hk (by simp), h.right ▸ h.mono hk (by simp) hk⟩

private theorem chain_congr {n n' : ℕ → Fin 3 → ℝ} {m : ℕ} (h : ∀ k ≤ m, n k = n' k) : chain n m = chain n' m := by
  induction m with
  | zero => simp [chain, h 0 le_rfl]
  | succ m ih => rw [chain, chain, h _ le_rfl, ih fun k hk => h k (by omega)]

private theorem weight_eq {n : ℝ → E3} {a b : ℝ} (hn : ∀ s ∈ Set.Icc a b, IsUnitVec (n s).ofLp) {m : ℕ} {t : ℕ → ℝ}
    (h : IsSubdivision a b m t) :
    weight n m t = ∏ k ∈ Finset.range m, (1 - ‖n (t (k + 1)) - n (t k)‖ ^ 2 / 4) := by
  rw [weight, chain_congr (n' := fun k => (n (t (min k m))).ofLp) fun k hk => by simp [hk],
    loss_chain fun k => hn _ (h.mem (min_le_right _ _))]
  refine Finset.prod_congr rfl fun k hk => ?_
  have hk := Finset.mem_range.1 hk
  rw [min_eq_left hk.le, min_eq_left (Nat.succ_le_of_lt hk), dot_eq (hn _ (h.mem hk.le)) (hn _ (h.mem hk)),
    EuclideanSpace.norm_sq_eq]
  simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs, PiLp.sub_apply]
  ring

private theorem one_sub_sum_le {m : ℕ} {x : ℕ → ℝ} (h0 : ∀ k < m, 0 ≤ x k) (h1 : ∀ k < m, x k ≤ 1) :
    1 - ∑ k ∈ Finset.range m, x k ≤ ∏ k ∈ Finset.range m, (1 - x k) ∧ ∏ k ∈ Finset.range m, (1 - x k) ≤ 1 ∧
      0 ≤ ∏ k ∈ Finset.range m, (1 - x k) := by
  induction m with
  | zero => simp
  | succ m ih =>
    obtain ⟨a, b, c⟩ := ih (fun k hk => h0 k (by omega)) fun k hk => h1 k (by omega)
    have h0' := h0 m (by omega)
    have h1' := h1 m (by omega)
    rw [Finset.sum_range_succ, Finset.prod_range_succ]
    refine ⟨by nlinarith, by nlinarith, mul_nonneg c (by linarith)⟩

private theorem sum_dist_le {n : ℝ → E3} {a b : ℝ} {m : ℕ} {t : ℕ → ℝ} (h : IsSubdivision a b m t)
    (hL : eVariationOn n (Set.Icc a b) ≠ ⊤) :
    ∑ k ∈ Finset.range m, ‖n (t (k + 1)) - n (t k)‖ ≤ (eVariationOn n (Set.Icc a b)).toReal := by
  have := eVariationOn.sum_le_of_monotoneOn_Iic (f := n) h.mono fun i hi => h.mem hi
  have h2 := ENNReal.toReal_mono hL this
  rw [ENNReal.toReal_sum fun _ _ => edist_ne_top _ _] at h2
  simpa [edist_dist, dist_eq_norm] using h2

private theorem sum_sq_le {n : ℝ → E3} {a b : ℝ} {m : ℕ} {t : ℕ → ℝ} (h : IsSubdivision a b m t)
    (hL : eVariationOn n (Set.Icc a b) ≠ ⊤) {η : ℝ} (hη : ∀ k < m, ‖n (t (k + 1)) - n (t k)‖ ≤ η) (h0 : 0 ≤ η) :
    ∑ k ∈ Finset.range m, ‖n (t (k + 1)) - n (t k)‖ ^ 2 ≤ η * (eVariationOn n (Set.Icc a b)).toReal := by
  calc _ ≤ ∑ k ∈ Finset.range m, η * ‖n (t (k + 1)) - n (t k)‖ := Finset.sum_le_sum fun k hk => by
        rw [pow_two]; exact mul_le_mul_of_nonneg_right (hη k (Finset.mem_range.1 hk)) (norm_nonneg _)
    _ ≤ _ := by rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (sum_dist_le h hL) h0

private theorem steps_small {n : ℝ → E3} {a b : ℝ} (hc : ContinuousOn n (Set.Icc a b)) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ m t, IsSubdivision a b m t → (∀ k < m, t (k + 1) - t k < δ) → ∀ k < m, ‖n (t (k + 1)) - n (t k)‖ ≤ η := by
  obtain ⟨δ, hδ, h⟩ := Metric.uniformContinuousOn_iff.1 (isCompact_Icc.uniformContinuousOn_of_continuous hc) η hη
  refine ⟨δ, hδ, fun m t ht hm k hk => ?_⟩
  rw [← dist_eq_norm]
  refine (h _ (ht.mem hk) _ (ht.mem hk.le) ?_).le
  rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.2 (ht.mono (Set.mem_Iic.2 hk.le) (Set.mem_Iic.2 hk) (Nat.le_succ k)))]
  exact hm k hk

/-- Proposition `prop:variation` (ii), first part: if the counter of a continuous path of closed directions is finite, the weight
tends to 1 as the mesh of the subdivision tends to zero. -/
theorem weight_tendsto_one {n : ℝ → E3} {a b : ℝ} (hc : ContinuousOn n (Set.Icc a b))
    (hn : ∀ s ∈ Set.Icc a b, IsUnitVec (n s).ofLp) (hL : eVariationOn n (Set.Icc a b) ≠ ⊤) :
    ∀ ε > 0, ∃ δ > 0, ∀ m t, IsSubdivision a b m t → (∀ k < m, t (k + 1) - t k < δ) → |weight n m t - 1| < ε := by
  intro ε hε
  set L := (eVariationOn n (Set.Icc a b)).toReal with hLd
  have hL0 : 0 ≤ L := ENNReal.toReal_nonneg
  obtain ⟨δ, hδ, h⟩ := steps_small hc (η := min 1 (ε / (L + 1))) (by positivity)
  refine ⟨δ, hδ, fun m t ht hm => ?_⟩
  have hs := h m t ht hm
  have hsq := sum_sq_le ht hL hs (by positivity)
  obtain ⟨h1, h2, -⟩ := one_sub_sum_le (m := m) (x := fun k => ‖n (t (k + 1)) - n (t k)‖ ^ 2 / 4) (fun k _ => by positivity)
    fun k hk => by
      have := (hs k hk).trans (min_le_left _ _)
      nlinarith [norm_nonneg (n (t (k + 1)) - n (t k))]
  rw [← weight_eq hn ht] at h1 h2
  rw [← Finset.sum_div] at h1
  have h3 : min 1 (ε / (L + 1)) * L ≤ ε := by
    calc _ ≤ ε / (L + 1) * L := mul_le_mul_of_nonneg_right (min_le_right _ _) hL0
      _ ≤ ε := by rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
  rw [abs_sub_comm, abs_of_nonneg (by linarith)]
  linarith

/-- Proposition `prop:variation` (ii), second part: if along a sequence of subdivisions whose mesh tends to zero the sums of the
squared steps tend to `Q`, then `-ln w` tends to `Q / 4`, with `w > 0` from some subdivision on; and if `Q > 0` the counter of the
path is infinite. -/
theorem weight_quadratic {n : ℝ → E3} {a b : ℝ} (hc : ContinuousOn n (Set.Icc a b))
    (hn : ∀ s ∈ Set.Icc a b, IsUnitVec (n s).ofLp) {m : ℕ → ℕ} {t : ℕ → ℕ → ℝ} (ht : ∀ j, IsSubdivision a b (m j) (t j))
    (hmesh : ∀ δ > 0, ∀ᶠ j in atTop, ∀ k < m j, t j (k + 1) - t j k < δ) {Q : ℝ}
    (hQ : Tendsto (fun j => ∑ k ∈ Finset.range (m j), ‖n (t j (k + 1)) - n (t j k)‖ ^ 2) atTop (𝓝 Q)) :
    (∀ᶠ j in atTop, 0 < weight n (m j) (t j)) ∧
      Tendsto (fun j => -Real.log (weight n (m j) (t j))) atTop (𝓝 (Q / 4)) ∧
      (0 < Q → eVariationOn n (Set.Icc a b) = ⊤) := by
  have hsm : ∀ η > 0, ∀ᶠ j in atTop, ∀ k < m j, ‖n (t j (k + 1)) - n (t j k)‖ ≤ η := fun η hη => by
    obtain ⟨δ, hδ, h⟩ := steps_small hc hη
    filter_upwards [hmesh δ hδ] with j hj using h _ _ (ht j) hj
  -- the bounds for steps of size at most `η`
  have key : ∀ η : ℝ, 0 < η → η < 1 → ∀ᶠ j in atTop, 0 < weight n (m j) (t j) ∧
      (∑ k ∈ Finset.range (m j), ‖n (t j (k + 1)) - n (t j k)‖ ^ 2) / 4 ≤ -Real.log (weight n (m j) (t j)) ∧
      -Real.log (weight n (m j) (t j)) ≤ (∑ k ∈ Finset.range (m j), ‖n (t j (k + 1)) - n (t j k)‖ ^ 2) / 4 / (1 - η) := by
    intro η h0 h1
    filter_upwards [hsm η h0] with j hj
    have hx : ∀ k ∈ Finset.range (m j), ‖n (t j (k + 1)) - n (t j k)‖ ^ 2 / 4 ≤ η := fun k hk => by
      have := hj k (Finset.mem_range.1 hk)
      nlinarith [norm_nonneg (n (t j (k + 1)) - n (t j k))]
    have hp : ∀ k ∈ Finset.range (m j), 0 < 1 - ‖n (t j (k + 1)) - n (t j k)‖ ^ 2 / 4 := fun k hk => by linarith [hx k hk]
    rw [weight_eq hn (ht j)]
    refine ⟨Finset.prod_pos hp, ?_, ?_⟩
    · rw [Real.log_prod fun k hk => (hp k hk).ne', ← Finset.sum_neg_distrib, Finset.sum_div]
      refine Finset.sum_le_sum fun k hk => ?_
      linarith [Real.log_le_sub_one_of_pos (hp k hk)]
    · rw [Real.log_prod fun k hk => (hp k hk).ne', ← Finset.sum_neg_distrib, Finset.sum_div, Finset.sum_div]
      refine Finset.sum_le_sum fun k hk => ?_
      have h2 := hp k hk
      have h3 := hx k hk
      have h4 := Real.one_sub_inv_le_log_of_pos h2
      have h5 : 0 ≤ ‖n (t j (k + 1)) - n (t j k)‖ ^ 2 / 4 := by positivity
      generalize ‖n (t j (k + 1)) - n (t j k)‖ ^ 2 / 4 = x at *
      calc -Real.log (1 - x) ≤ (1 - x)⁻¹ - 1 := by linarith
        _ = x / (1 - x) := by field_simp; ring
        _ ≤ x / (1 - η) := by gcongr
  refine ⟨(key (1 / 2) (by norm_num) (by norm_num)).mono fun j h => h.1, ?_, fun hQ0 => ?_⟩
  · rw [tendsto_order]
    constructor
    · intro c hc'
      filter_upwards [key (1 / 2) (by norm_num) (by norm_num), (hQ.div_const 4).eventually (lt_mem_nhds hc')] with j h1 h2
      exact h2.trans_le h1.2.1
    · intro c hc'
      have hlim : Tendsto (fun η : ℝ => Q / 4 / (1 - η)) (𝓝[>] 0) (𝓝 (Q / 4)) := by
        have : ContinuousAt (fun η : ℝ => Q / 4 / (1 - η)) 0 :=
          continuousAt_const.div (continuousAt_const.sub continuousAt_id) (by norm_num)
        have := this.tendsto
        rw [sub_zero, div_one] at this
        exact this.mono_left nhdsWithin_le_nhds
      have h01 : ∀ᶠ η : ℝ in 𝓝[>] 0, η < 1 := (eventually_lt_nhds one_pos).filter_mono nhdsWithin_le_nhds
      obtain ⟨η, h1, h2, h3⟩ := ((hlim.eventually (gt_mem_nhds hc')).and (h01.and self_mem_nhdsWithin)).exists
      filter_upwards [key η h3 h2, ((hQ.div_const 4).div_const (1 - η)).eventually (gt_mem_nhds h1)] with j h4 h5
      exact h4.2.2.trans_lt h5
  · by_contra hL
    set L := (eVariationOn n (Set.Icc a b)).toReal with hLd
    have hL0 : 0 ≤ L := ENNReal.toReal_nonneg
    have h1 : Q ≤ Q / 2 := by
      refine le_of_tendsto hQ ?_
      filter_upwards [hsm (Q / (2 * (L + 1))) (by positivity)] with j hj
      refine (sum_sq_le (ht j) hL hj (by positivity)).trans ?_
      rw [← hLd, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) two_pos]; nlinarith
    linarith

/-! ### Gears -/

/-- Directions that precess about each other, equation `eq:gears`, on the interval from `a` to `b`: `s_i n_i' = (∑_{j ≠ i} g_ij n_j) × n_i`
with couplings `φ(λ) g_ij` that are constant up to the common factor `φ`. -/
def Gears (s : Fin 3 → ℝ) (G : Fin 3 → Fin 3 → ℝ) (φ : ℝ → ℝ) (n : Fin 3 → ℝ → Fin 3 → ℝ) (a b : ℝ) : Prop :=
  ∀ i, ∀ l ∈ Set.Icc a b, ∃ v : Fin 3 → ℝ, HasDerivWithinAt (n i) v (Set.Icc a b) l ∧
    s i • v = (∑ j ∈ Finset.univ.erase i, (φ l * G i j) • n j l) ⨯₃ n i l

private theorem hasDeriv_dot {u v : ℝ → Fin 3 → ℝ} {u' v' : Fin 3 → ℝ} {S : Set ℝ} {l : ℝ} (hu : HasDerivWithinAt u u' S l)
    (hv : HasDerivWithinAt v v' S l) : HasDerivWithinAt (fun l => u l ⬝ᵥ v l) (u' ⬝ᵥ v l + u l ⬝ᵥ v') S l := by
  rw [hasDerivWithinAt_pi] at hu hv
  have := HasDerivWithinAt.fun_sum (u := Finset.univ) fun i _ => (hu i).mul (hv i)
  simpa [dotProduct, Finset.sum_add_distrib] using this

/-- Along the gears `x₁₂' = φ V (g₁₃/s₁ - g₂₃/s₂)` and `x₂₃' = φ V (g₁₂/s₂ - g₁₃/s₃)`, with the volume `V`. -/
theorem gears_deriv {s : Fin 3 → ℝ} (hs : ∀ i, 0 < s i) {G : Fin 3 → Fin 3 → ℝ} (hG : ∀ i j, G i j = G j i) {φ : ℝ → ℝ}
    {n : Fin 3 → ℝ → Fin 3 → ℝ} {a b : ℝ} (h : Gears s G φ n a b) {l : ℝ} (hl : l ∈ Set.Icc a b) :
    HasDerivWithinAt (fun l => n 0 l ⬝ᵥ n 1 l)
      (φ l * (n 0 l ⬝ᵥ (n 1 l ⨯₃ n 2 l)) * (G 0 2 / s 0 - G 1 2 / s 1)) (Set.Icc a b) l ∧
    HasDerivWithinAt (fun l => n 1 l ⬝ᵥ n 2 l)
      (φ l * (n 0 l ⬝ᵥ (n 1 l ⨯₃ n 2 l)) * (G 0 1 / s 1 - G 0 2 / s 2)) (Set.Icc a b) l := by
  obtain ⟨v0, d0, e0⟩ := h 0 l hl
  obtain ⟨v1, d1, e1⟩ := h 1 l hl
  obtain ⟨v2, d2, e2⟩ := h 2 l hl
  have r0 : v0 = (s 0)⁻¹ • ((φ l * G 0 1) • n 1 l + (φ l * G 0 2) • n 2 l) ⨯₃ n 0 l := by
    rw [← smul_right_injective _ (hs 0).ne' |>.eq_iff]
    simp only [smul_smul, mul_inv_cancel₀ (hs 0).ne', one_smul, e0]
    congr 2; rw [show Finset.univ.erase (0 : Fin 3) = {1, 2} by decide, Finset.sum_pair (by decide)]
  have r1 : v1 = (s 1)⁻¹ • ((φ l * G 0 1) • n 0 l + (φ l * G 1 2) • n 2 l) ⨯₃ n 1 l := by
    rw [← smul_right_injective _ (hs 1).ne' |>.eq_iff]
    simp only [smul_smul, mul_inv_cancel₀ (hs 1).ne', one_smul, e1]
    rw [hG 0 1]; congr 2; rw [show Finset.univ.erase (1 : Fin 3) = {0, 2} by decide, Finset.sum_pair (by decide)]
  have r2 : v2 = (s 2)⁻¹ • ((φ l * G 0 2) • n 0 l + (φ l * G 1 2) • n 1 l) ⨯₃ n 2 l := by
    rw [← smul_right_injective _ (hs 2).ne' |>.eq_iff]
    simp only [smul_smul, mul_inv_cancel₀ (hs 2).ne', one_smul, e2]
    rw [hG 0 2, hG 1 2]; congr 2; rw [show Finset.univ.erase (2 : Fin 3) = {0, 1} by decide, Finset.sum_pair (by decide)]
  constructor
  · convert hasDeriv_dot d0 d1 using 1
    rw [r0, r1]
    simp [cross_apply, dotProduct, Fin.sum_univ_three]; ring
  · convert hasDeriv_dot d1 d2 using 1
    rw [r1, r2]
    simp [cross_apply, dotProduct, Fin.sum_univ_three]; ring

private theorem variation_scale {f h : ℝ → ℝ} {S : Set ℝ} {c : ℝ} (e : ∀ x ∈ S, ∀ y ∈ S, f x - f y = c * (h x - h y)) :
    eVariationOn f S = ENNReal.ofReal |c| * eVariationOn h S := by
  rw [eVariationOn, eVariationOn, ENNReal.mul_iSup]
  refine iSup_congr fun p => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [edist_dist, edist_dist, Real.dist_eq, Real.dist_eq, e _ (p.2.2.2 _) _ (p.2.2.2 _), abs_mul,
    ENNReal.ofReal_mul (abs_nonneg _)]

/-- Proposition `prop:variation` (iii), before the division. It holds also where a counter is infinite. -/
theorem gears_variation_mul {s : Fin 3 → ℝ} (hs : ∀ i, 0 < s i) {G : Fin 3 → Fin 3 → ℝ} (hG : ∀ i j, G i j = G j i)
    {φ : ℝ → ℝ} {n : Fin 3 → ℝ → Fin 3 → ℝ} {a b : ℝ} (h : Gears s G φ n a b) (hne : G 0 1 / s 1 ≠ G 0 2 / s 2) :
    eVariationOn (fun l => n 0 l ⬝ᵥ n 1 l) (Set.Icc a b) =
      ENNReal.ofReal |(G 0 2 / s 0 - G 1 2 / s 1) / (G 0 1 / s 1 - G 0 2 / s 2)| *
        eVariationOn (fun l => n 1 l ⬝ᵥ n 2 l) (Set.Icc a b) := by
  set c := (G 0 2 / s 0 - G 1 2 / s 1) / (G 0 1 / s 1 - G 0 2 / s 2) with hc
  have h0 : G 0 1 / s 1 - G 0 2 / s 2 ≠ 0 := sub_ne_zero.2 hne
  have hd : ∀ l ∈ Set.Icc a b, HasDerivWithinAt (fun l => n 0 l ⬝ᵥ n 1 l - c * (n 1 l ⬝ᵥ n 2 l)) 0 (Set.Icc a b) l := fun l hl => by
    convert (gears_deriv hs hG h hl).1.sub ((gears_deriv hs hG h hl).2.const_mul c) using 1
    rw [hc]; field_simp; ring
  have hconst := constant_of_has_deriv_right_zero (fun l hl => (hd l hl).continuousWithinAt) fun l hl =>
    ((hd l ⟨hl.1, hl.2.le⟩).mono_of_mem_nhdsWithin (Icc_mem_nhdsGE_of_mem hl))
  refine variation_scale fun x hx y hy => ?_
  linear_combination hconst x hx - hconst y hy

/-- Proposition `prop:variation` (iii): `L(x₁₂) / L(x₂₃) = |(g₁₃/s₁ - g₂₃/s₂) / (g₁₂/s₂ - g₁₃/s₃)|` on a piece on which `x₂₃` changes.
The premise that `L(x₂₃)` is finite is added: without it the ratio is not defined. It holds if the common factor `φ` is
continuous, see `gears_variation_finite`. -/
theorem gears_variation_ratio {s : Fin 3 → ℝ} (hs : ∀ i, 0 < s i) {G : Fin 3 → Fin 3 → ℝ} (hG : ∀ i j, G i j = G j i)
    {φ : ℝ → ℝ} {n : Fin 3 → ℝ → Fin 3 → ℝ} {a b : ℝ} (h : Gears s G φ n a b) (hne : G 0 1 / s 1 ≠ G 0 2 / s 2)
    (hch : ∃ x ∈ Set.Icc a b, ∃ y ∈ Set.Icc a b, n 1 x ⬝ᵥ n 2 x ≠ n 1 y ⬝ᵥ n 2 y)
    (hfin : eVariationOn (fun l => n 1 l ⬝ᵥ n 2 l) (Set.Icc a b) ≠ ⊤) :
    (eVariationOn (fun l => n 0 l ⬝ᵥ n 1 l) (Set.Icc a b)).toReal /
        (eVariationOn (fun l => n 1 l ⬝ᵥ n 2 l) (Set.Icc a b)).toReal =
      |(G 0 2 / s 0 - G 1 2 / s 1) / (G 0 1 / s 1 - G 0 2 / s 2)| := by
  have h0 : eVariationOn (fun l => n 1 l ⬝ᵥ n 2 l) (Set.Icc a b) ≠ 0 := fun h0 => by
    obtain ⟨x, hx, y, hy, hxy⟩ := hch
    exact hxy (edist_eq_zero.1 ((eVariationOn.eq_zero_iff _).1 h0 x hx y hy))
  rw [gears_variation_mul hs hG h hne, ENNReal.toReal_mul, ENNReal.toReal_ofReal (abs_nonneg _),
    mul_div_cancel_right₀ _ (ENNReal.toReal_ne_zero.2 ⟨h0, hfin⟩)]

/-- If the common factor is continuous, the counter is finite. -/
theorem gears_variation_finite {s : Fin 3 → ℝ} (hs : ∀ i, 0 < s i) {G : Fin 3 → Fin 3 → ℝ} (hG : ∀ i j, G i j = G j i)
    {φ : ℝ → ℝ} {n : Fin 3 → ℝ → Fin 3 → ℝ} {a b : ℝ} (h : Gears s G φ n a b) (hφ : ContinuousOn φ (Set.Icc a b)) :
    eVariationOn (fun l => n 1 l ⬝ᵥ n 2 l) (Set.Icc a b) ≠ ⊤ := by
  have hc : ∀ i, ContinuousOn (n i) (Set.Icc a b) := fun i l hl => (h i l hl).choose_spec.1.continuousWithinAt
  have hc' : ContinuousOn (fun l => φ l * (n 0 l ⬝ᵥ (n 1 l ⨯₃ n 2 l)) * (G 0 1 / s 1 - G 0 2 / s 2)) (Set.Icc a b) := by
    have hi : ∀ i j, ContinuousOn (fun l => n i l j) (Set.Icc a b) := fun i j => (continuousOn_pi.1 (hc i)) j
    simp only [cross_apply, dotProduct, Fin.sum_univ_three, cons_val]
    fun_prop
  obtain ⟨C, hC⟩ := isCompact_Icc.exists_bound_of_continuousOn hc'
  rcases lt_or_ge b a with hab | hab
  · rw [Set.Icc_eq_empty (not_le.2 hab), eVariationOn.subsingleton _ Set.subsingleton_empty]; exact ENNReal.zero_ne_top
  have hl := (convex_Icc a b).lipschitzOnWith_of_nnnorm_hasDerivWithin_le (C := C.toNNReal)
    (fun l hl => (gears_deriv hs hG h hl).2) fun l hl => by
      rw [← NNReal.coe_le_coe, coe_nnnorm]; exact (hC l hl).trans (Real.le_coe_toNNReal C)
  have := hl.locallyBoundedVariationOn a b (Set.left_mem_Icc.2 hab) (Set.right_mem_Icc.2 hab)
  rwa [Set.inter_self] at this


/-! ## What the history can hold -/

open MeasureTheory

/-- For a continuously differentiable path the integral of the speed is at most the counter. -/
theorem integral_speed_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {y y' : ℝ → E} {a b : ℝ} (hab : a ≤ b)
    (hd : ∀ u ∈ Set.Icc a b, HasDerivWithinAt y (y' u) (Set.Icc a b) u) (hc : ContinuousOn y' (Set.Icc a b)) :
    ∫ u in a..b, ‖y' u‖ ≤ (eVariationOn y (Set.Icc a b)).toReal ∧ eVariationOn y (Set.Icc a b) ≠ ⊤ := by
  obtain ⟨C, hC⟩ := isCompact_Icc.exists_bound_of_continuousOn hc
  have hl := (convex_Icc a b).lipschitzOnWith_of_nnnorm_hasDerivWithin_le (C := C.toNNReal) hd fun l hl => by
      rw [← NNReal.coe_le_coe, coe_nnnorm]; exact (hC l hl).trans (Real.le_coe_toNNReal C)
  have hBV := hl.locallyBoundedVariationOn
  have hfin : eVariationOn y (Set.Icc a b) ≠ ⊤ := by
    have := hBV a b (Set.left_mem_Icc.2 hab) (Set.right_mem_Icc.2 hab)
    rwa [Set.inter_self] at this
  refine ⟨?_, hfin⟩
  set V := variationOnFromTo y (Set.Icc a b) a with hV
  have hm : MonotoneOn V (Set.Icc a b) := variationOnFromTo.monotoneOn hBV (Set.left_mem_Icc.2 hab)
  have hstep : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → ‖y t - y s‖ ≤ V t - V s := by
    intro s hs t ht hst
    have h1 := variationOnFromTo.add hBV (Set.left_mem_Icc.2 hab) hs ht
    have h2 : V t - V s = variationOnFromTo y (Set.Icc a b) s t := by rw [hV]; linarith
    rw [h2, variationOnFromTo.eq_of_le _ _ hst, ← dist_eq_norm, dist_edist]
    exact ENNReal.toReal_mono (hBV s t hs ht) (eVariationOn.edist_le _ ⟨ht, hst, le_rfl⟩ ⟨hs, le_rfl, hst⟩)
  have hm' : MonotoneOn V (Set.uIcc a b) := by rwa [Set.uIcc_of_le hab]
  have h1 := hm'.intervalIntegral_deriv_mem_uIcc
  have hV0 : V a = 0 := variationOnFromTo.self _ _ _
  have hVb : V b = (eVariationOn y (Set.Icc a b)).toReal := by rw [hV, variationOnFromTo.eq_of_le _ _ hab, Set.inter_self]
  rw [hV0, sub_zero, hVb, Set.uIcc_of_le ENNReal.toReal_nonneg] at h1
  refine le_trans ?_ h1.2
  refine intervalIntegral.integral_mono_ae_restrict hab ?_ hm'.intervalIntegrable_deriv ?_
  · exact (hc.norm.mono (by rw [Set.uIcc_of_le hab])).intervalIntegrable
  · have hae : ∀ᵐ u, u ∈ Set.Icc a b → DifferentiableWithinAt ℝ V (Set.Icc a b) u := hm.ae_differentiableWithinAt_of_mem
    have hne : ∀ᵐ u : ℝ, u ≠ a ∧ u ≠ b := by
      have h1 : ∀ᵐ u : ℝ, u ≠ a := by simp [ae_iff]
      have h2 : ∀ᵐ u : ℝ, u ≠ b := by simp [ae_iff]
      filter_upwards [h1, h2] with u h1 h2 using ⟨h1, h2⟩
    rw [EventuallyLE, ae_restrict_iff' measurableSet_Icc]
    filter_upwards [hae, hne] with u hu hne hmem
    have hlt : a < u ∧ u < b := ⟨lt_of_le_of_ne hmem.1 hne.1.symm, lt_of_le_of_ne hmem.2 hne.2⟩
    have hnh := Icc_mem_nhds hlt.1 hlt.2
    have hD := ((hu hmem).differentiableAt hnh).hasDerivAt
    have hy := (hd u hmem).hasDerivAt hnh
    have hIoi : 𝓝[>] u ≤ 𝓝[≠] u := nhdsWithin_mono u fun v (hv : u < v) => hv.ne'
    have s1 := (hasDerivAt_iff_tendsto_slope.1 hD).mono_left hIoi
    have s2 := ((hasDerivAt_iff_tendsto_slope.1 hy).mono_left hIoi).norm
    refine le_of_tendsto_of_tendsto s2 s1 ?_
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds hnh] with v hv hv'
    have hv : u < v := hv
    rw [slope_def_module, slope_def_field, norm_smul, norm_inv, Real.norm_eq_abs, abs_of_pos (sub_pos.2 hv), inv_mul_eq_div]
    exact div_le_div_of_nonneg_right (hstep u hmem v hv' hv.le) (sub_pos.2 hv).le

/-! ### The history term is linear -/

/-- The history term at one event, entry by entry: the sources `J(x')` are carried by linear maps `K x'`, which hold all the other
factors (the weight, the coupling, the transports and `Φ`) and do not depend on the sources. -/
noncomputable def hist {X : Type*} [MeasurableSpace X] (μ : Measure X) (K : X → M →ₗ[ℂ] M) (J : X → M) : M :=
  Matrix.of fun i j => ∫ x, K x (J x) i j ∂μ

/-- Proposition `prop:register` (i): if no factor other than `J(x')` depends on the sources, the history term is linear in them.
Added premise: the entries of the integrand are integrable for both sources, so that the two history terms exist. -/
theorem hist_linear {X : Type*} [MeasurableSpace X] (μ : Measure X) (K : X → M →ₗ[ℂ] M) (J J' : X → M) (c c' : ℂ)
    (h : ∀ i j, Integrable (fun x => K x (J x) i j) μ) (h' : ∀ i j, Integrable (fun x => K x (J' x) i j) μ) :
    hist μ K (fun x => c • J x + c' • J' x) = c • hist μ K J + c' • hist μ K J' := by
  ext i j
  simp only [hist, of_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, map_add, map_smul]
  rw [integral_add ((h i j).const_mul c) ((h' i j).const_mul c'), integral_const_mul, integral_const_mul]

/-- The path `n_m(u) = (cos 2πmu, sin 2πmu, 0)`. -/
noncomputable def turns (m : ℕ) (u : ℝ) : E3 := !₂[Real.cos (2 * Real.pi * m * u), Real.sin (2 * Real.pi * m * u), 0]

/-- The history term along a path with trivial transports and the accumulated weight `u`: `∫ 2 P(n) du` from 0 to `U`. -/
noncomputable def histPath (n : ℝ → E3) (U : ℝ) : M := Matrix.of fun i j => ∫ u in (0 : ℝ)..U, ((2 : ℂ) • P (n u).ofLp) i j

/-- `histPath` is the history term `hist` for the sources `2 P(n(u))`, with every other factor equal to 1 and the measure `du` on
the interval from 0 to `U`. -/
theorem histPath_eq_hist (n : ℝ → E3) {U : ℝ} (hU : 0 ≤ U) :
    histPath n U = hist (volume.restrict (Set.Ioc 0 U)) (fun _ => LinearMap.id) (fun u => (2 : ℂ) • P (n u).ofLp) := by
  ext i j
  simp only [histPath, hist, of_apply, LinearMap.id_apply]
  exact intervalIntegral.integral_of_le hU

theorem turns_unit (m : ℕ) (u : ℝ) : IsUnitVec (turns m u).ofLp := by simp [IsUnitVec, turns]

private theorem turns_deriv (m : ℕ) (u : ℝ) :
    HasDerivAt (turns m) (!₂[-Real.sin (2 * Real.pi * m * u) * (2 * Real.pi * m), Real.cos (2 * Real.pi * m * u) * (2 * Real.pi * m), 0] : E3) u := by
  have h : HasDerivAt (fun u : ℝ => 2 * Real.pi * m * u) (2 * Real.pi * m) u := by simpa using (hasDerivAt_id u).const_mul (2 * Real.pi * m)
  have hpi : HasDerivAt (fun u : ℝ => (![Real.cos (2 * Real.pi * m * u), Real.sin (2 * Real.pi * m * u), 0] : Fin 3 → ℝ))
      ![-Real.sin (2 * Real.pi * m * u) * (2 * Real.pi * m), Real.cos (2 * Real.pi * m * u) * (2 * Real.pi * m), 0] u := by
    refine hasDerivAt_pi.2 fun i => ?_
    fin_cases i
    · simpa using h.cos
    · simpa using h.sin
    · simpa using hasDerivAt_const u (0 : ℝ)
  have := (PiLp.hasFDerivAt_toLp (𝕜 := ℝ) (E := fun _ : Fin 3 => ℝ) 2
    ![Real.cos (2 * Real.pi * m * u), Real.sin (2 * Real.pi * m * u), 0]).comp_hasDerivAt u hpi
  exact this

private theorem turns_speed (m : ℕ) (u : ℝ) :
    ‖(!₂[-Real.sin (2 * Real.pi * m * u) * (2 * Real.pi * m), Real.cos (2 * Real.pi * m * u) * (2 * Real.pi * m), 0] : E3)‖ =
      2 * Real.pi * m := by
  rw [EuclideanSpace.norm_eq, Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
  simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs, cons_val]
  linear_combination (2 * Real.pi * m) ^ 2 * Real.sin_sq_add_cos_sq (2 * Real.pi * m * u)

/-- The counter of the path `turns m` on any piece. -/
theorem turns_variation (m : ℕ) {a b : ℝ} (hab : a ≤ b) :
    eVariationOn (turns m) (Set.Icc a b) = ENNReal.ofReal (2 * Real.pi * m * (b - a)) := by
  have hc : Continuous fun u => (!₂[-Real.sin (2 * Real.pi * m * u) * (2 * Real.pi * m), Real.cos (2 * Real.pi * m * u) * (2 * Real.pi * m), 0] : E3) := by
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun i => ?_)
    fin_cases i <;> simp <;> fun_prop
  obtain ⟨h1, h2⟩ := integral_speed_le hab (fun u _ => (turns_deriv m u).hasDerivWithinAt) hc.continuousOn
  simp only [turns_speed, intervalIntegral.integral_const, smul_eq_mul] at h1
  refine le_antisymm ?_ ?_
  · have hl : LipschitzWith (2 * Real.pi * m).toNNReal (turns m) := lipschitzWith_of_nnnorm_deriv_le
      (fun u => (turns_deriv m u).differentiableAt) fun u => by
        rw [(turns_deriv m u).deriv, ← NNReal.coe_le_coe, coe_nnnorm, turns_speed]; exact Real.le_coe_toNNReal _
    have := hl.lipschitzOnWith (s := Set.univ) |>.comp_eVariationOn_le (g := id) (s := Set.Icc a b) (Set.mapsTo_univ _ _)
    rw [Function.comp_id, eVariationOn_id_Icc] at this
    refine this.trans (le_of_eq ?_)
    change ENNReal.ofReal _ * _ = _
    rw [← ENNReal.ofReal_mul (by positivity)]
  · rw [← ENNReal.ofReal_toReal h2]; exact ENNReal.ofReal_le_ofReal (by linarith)

private theorem two_P_continuous {n : ℝ → E3} {S : Set ℝ} (h : ContinuousOn n S) (i j : Fin 2) :
    ContinuousOn (fun u => ((2 : ℂ) • P (n u).ofLp) i j) S := by
  have hk : ∀ k, ContinuousOn (fun u => ((n u).ofLp k : ℂ)) S := fun k =>
    continuous_ofReal.comp_continuousOn ((EuclideanSpace.proj (𝕜 := ℝ) k).continuous.comp_continuousOn h)
  have h0 := hk 0; have h1 := hk 1; have h2 := hk 2
  simp only [P_eq]
  fin_cases i <;> fin_cases j <;> simp <;> fun_prop

/-- Proposition `prop:register` (i): the paths `turns m`, `m = 1, 2, …`, have the same history term 1 and the counters `2πm`. So the
value at one event does not in general determine the counter. -/
theorem register_turns (m : ℕ) (hm : 1 ≤ m) :
    histPath (turns m) 1 = 1 ∧ eVariationOn (turns m) (Set.Icc 0 1) = ENNReal.ofReal (2 * Real.pi * m) := by
  have hw : 2 * Real.pi * m ≠ 0 := by positivity
  have hs : ∫ u in (0 : ℝ)..1, Real.sin (2 * Real.pi * m * u) = 0 := by
    rw [intervalIntegral.integral_comp_mul_left (fun x => Real.sin x) hw, integral_sin,
      show 2 * Real.pi * m * 1 = m * (2 * Real.pi) by ring, Real.cos_nat_mul_two_pi]; simp
  have hcs : ∫ u in (0 : ℝ)..1, Real.cos (2 * Real.pi * m * u) = 0 := by
    rw [intervalIntegral.integral_comp_mul_left (fun x => Real.cos x) hw, integral_cos,
      show 2 * Real.pi * m * 1 = (2 * m : ℕ) * Real.pi by push_cast; ring, Real.sin_nat_mul_pi]; simp
  have hs' : ∫ u in (0 : ℝ)..1, ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ) = 0 := by
    rw [intervalIntegral.integral_ofReal, hs, ofReal_zero]
  have hcs' : ∫ u in (0 : ℝ)..1, ((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ) = 0 := by
    rw [intervalIntegral.integral_ofReal, hcs, ofReal_zero]
  have i1 : IntervalIntegrable (fun u => ((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ)) volume 0 1 :=
    (by fun_prop : Continuous fun u => ((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun u => I * ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ)) volume 0 1 :=
    (by fun_prop : Continuous fun u => I * ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ)).intervalIntegrable _ _
  refine ⟨?_, by rw [turns_variation m zero_le_one]; simp⟩
  have e : ∀ u, (2 : ℂ) • P (turns m u).ofLp = !![1, ((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ) - I * ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ);
      ((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ) + I * ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ), 1] := by
    intro u
    rw [P_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp [turns] <;> ring
  ext i j
  simp only [histPath, of_apply, e]
  fin_cases i <;> fin_cases j
  · simp
  · change ∫ u in (0 : ℝ)..1, (((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ) - I * ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ)) = _
    rw [intervalIntegral.integral_sub i1 i2, intervalIntegral.integral_const_mul, hs', hcs']; simp
  · change ∫ u in (0 : ℝ)..1, (((Real.cos (2 * Real.pi * m * u) : ℝ) : ℂ) + I * ((Real.sin (2 * Real.pi * m * u) : ℝ) : ℂ)) = _
    rw [intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul, hs', hcs']; simp
  · simp

/-- Proposition `prop:register` (i): as a function along a continuous path the history term has the derivative `2 P(n)`. -/
theorem histPath_deriv {n : ℝ → E3} (h : Continuous n) (U : ℝ) :
    HasDerivAt (histPath n) ((2 : ℂ) • P (n U).ofLp) U := by
  refine hasDerivAt_pi.2 fun i => hasDerivAt_pi.2 fun j => ?_
  have hc : Continuous fun u => ((2 : ℂ) • P (n u).ofLp) i j := continuousOn_univ.1 (two_P_continuous h.continuousOn i j)
  exact intervalIntegral.integral_hasDerivAt_right (hc.intervalIntegrable _ _) (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt

/-- Proposition `prop:register` (i): so the history term as a function along the path determines the path and its counter. -/
theorem histPath_determines {n n' : ℝ → E3} (h : Continuous n) (h' : Continuous n')
    (e : ∀ U ∈ Set.Icc (0 : ℝ) 1, histPath n U = histPath n' U) :
    (∀ U ∈ Set.Icc (0 : ℝ) 1, n U = n' U) ∧ eVariationOn n (Set.Icc 0 1) = eVariationOn n' (Set.Icc 0 1) := by
  have hP : ∀ U ∈ Set.Icc (0 : ℝ) 1, n U = n' U := by
    intro U hU
    have hu := uniqueDiffOn_Icc (zero_lt_one' ℝ) U hU
    have h1 : ∀ i j, HasDerivWithinAt (fun U => histPath n U i j) (((2 : ℂ) • P (n U).ofLp) i j) (Set.Icc 0 1) U := fun i j =>
      (hasDerivAt_pi.1 (hasDerivAt_pi.1 (histPath_deriv h U) i) j).hasDerivWithinAt
    have h2 : ∀ i j, HasDerivWithinAt (fun U => histPath n U i j) (((2 : ℂ) • P (n' U).ofLp) i j) (Set.Icc 0 1) U := fun i j =>
      (hasDerivAt_pi.1 (hasDerivAt_pi.1 (histPath_deriv h' U) i) j).hasDerivWithinAt.congr (fun V hV => by rw [e V hV]) (by rw [e U hU])
    have h3 : (2 : ℂ) • P (n U).ofLp = (2 : ℂ) • P (n' U).ofLp := by
      funext i j
      exact hu.eq_deriv _ (h1 i j) (h2 i j)
    have key : ∀ m : Fin 3 → ℝ, (2 : ℂ) • P m = pos 1 (m 0) (m 1) (m 2) := fun m => by
      rw [P, smul_smul, herm]; norm_num
    rw [key, key] at h3
    obtain ⟨-, e0, e1, e2⟩ := pos_injective h3
    ext i; fin_cases i <;> assumption
  exact ⟨hP, eVariationOn.congr hP⟩


/-! ### Transports that are driven by the change of the source -/

section Transport

open scoped Matrix.Norms.Operator

/-- `∑ a_i(n(s)) (n_i(t) - n_i(s))`, the generator `A = a_i(n) dn_i` over a short piece, read at `s`. -/
noncomputable def step (a : Fin 3 → E3 → M) (n : ℝ → E3) (s t : ℝ) : M := ∑ i, (n t i - n s i) • a i (n s)

/-- `X` solves `dX = A X`, `A = a_i(n) dn_i`, `X = 1` at the start, along a path `n` of finite length: over short pieces `X` changes by
`A X` up to an error that is small against the length of the piece. For a continuously differentiable path every solution of the
differential equation `X' = a_i(n) n_i' X` is one, see `isTransport_of_deriv`; this form needs no derivative of the path. -/
def IsTransport (a : Fin 3 → E3 → M) (n : ℝ → E3) (p q : ℝ) (X : ℝ → M) : Prop :=
  ContinuousOn X (Set.Icc p q) ∧ X p = 1 ∧ ∀ ε > 0, ∃ δ > 0, ∀ s ∈ Set.Icc p q, ∀ t ∈ Set.Icc p q, s ≤ t → t - s < δ →
    ‖X t - X s - step a n s t * X s‖ ≤ ε * (eVariationOn n (Set.Icc s t)).toReal

private theorem coord_le {n : ℝ → E3} {s t : ℝ} (hst : s ≤ t) (hf : eVariationOn n (Set.Icc s t) ≠ ⊤) (i : Fin 3) :
    |n t i - n s i| ≤ (eVariationOn n (Set.Icc s t)).toReal := by
  calc |n t i - n s i| = ‖(n t - n s) i‖ := rfl
    _ ≤ ‖n t - n s‖ := PiLp.norm_apply_le _ i
    _ ≤ _ := by
      rw [← dist_eq_norm, dist_edist]
      exact ENNReal.toReal_mono hf (eVariationOn.edist_le _ ⟨hst, le_rfl⟩ ⟨le_rfl, hst⟩)

/-- For a continuously differentiable path the solutions of `X' = a_i(n) n_i' X` with `X = 1` at the start are transports in this
sense. -/
theorem isTransport_of_deriv {a : Fin 3 → E3 → M} {n n' : ℝ → E3} {p q : ℝ} {X : ℝ → M}
    (hn : ∀ u ∈ Set.Icc p q, HasDerivWithinAt n (n' u) (Set.Icc p q) u) (hn' : ContinuousOn n' (Set.Icc p q))
    (ha : ∀ i, ContinuousOn (a i) (n '' Set.Icc p q)) (h1 : X p = 1)
    (hX : ∀ u ∈ Set.Icc p q, HasDerivWithinAt X ((∑ i, n' u i • a i (n u)) * X u) (Set.Icc p q) u) :
    IsTransport a n p q X := by
  have hXc : ContinuousOn X (Set.Icc p q) := fun u hu => (hX u hu).continuousWithinAt
  have hnc : ContinuousOn n (Set.Icc p q) := fun u hu => (hn u hu).continuousWithinAt
  refine ⟨hXc, h1, fun ε hε => ?_⟩
  have hF : ∀ i, ContinuousOn (fun u => a i (n u) * X u) (Set.Icc p q) := fun i =>
    ((ha i).comp hnc (Set.mapsTo_image _ _)).mul hXc
  have hU : ∀ i, ∃ δ > 0, ∀ s ∈ Set.Icc p q, ∀ t ∈ Set.Icc p q, dist s t < δ →
      dist (a i (n s) * X s) (a i (n t) * X t) < ε / 3 := fun i =>
    Metric.uniformContinuousOn_iff.1 (isCompact_Icc.uniformContinuousOn_of_continuous (hF i)) _ (by positivity)
  choose δ hδ hD using hU
  refine ⟨min (δ 0) (min (δ 1) (δ 2)), by simp [hδ], fun s hs t ht hst hlt => ?_⟩
  have hsub : Set.Icc s t ⊆ Set.Icc p q := Set.Icc_subset_Icc hs.1 ht.2
  have hcoord : ∀ i, ∀ u ∈ Set.Icc s t, HasDerivWithinAt (fun u => n u i) (n' u i) (Set.Icc s t) u := fun i u hu =>
    ((EuclideanSpace.proj (𝕜 := ℝ) i).hasFDerivAt.comp_hasDerivWithinAt u ((hn u (hsub hu)).mono hsub))
  have hn'c : ∀ i, ContinuousOn (fun u => n' u i) (Set.Icc s t) := fun i =>
    (EuclideanSpace.proj (𝕜 := ℝ) i).continuous.comp_continuousOn (hn'.mono hsub)
  -- the error and its derivative
  have hG : ∀ u ∈ Set.Icc s t, HasDerivWithinAt (fun u => X u - X s - step a n s u * X s)
      (∑ i, n' u i • (a i (n u) * X u - a i (n s) * X s)) (Set.Icc s t) u := fun u hu => by
    have h2 : HasDerivWithinAt (fun u => step a n s u * X s) ((∑ i, n' u i • a i (n s)) * X s) (Set.Icc s t) u := by
      refine HasDerivWithinAt.mul_const ?_ _
      exact HasDerivWithinAt.fun_sum fun i _ => ((hcoord i u hu).sub_const _).smul_const _
    refine ((((hX u (hsub hu)).mono hsub).sub_const (X s)).sub h2).congr_deriv ?_
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [smul_sub, smul_mul_assoc, smul_mul_assoc]
  have hGc : ContinuousOn (fun u => ∑ i, n' u i • (a i (n u) * X u - a i (n s) * X s)) (Set.Icc s t) :=
    continuousOn_finsetSum _ fun i _ => (hn'c i).smul (((hF i).mono hsub).sub continuousOn_const)
  have hbound : ∀ u ∈ Set.Icc s t, ‖∑ i, n' u i • (a i (n u) * X u - a i (n s) * X s)‖ ≤ ε * ‖n' u‖ := fun u hu => by
    calc _ ≤ ∑ i : Fin 3, ‖n' u‖ * (ε / 3) := by
          refine norm_sum_le_of_le _ fun i _ => ?_
          rw [norm_smul]
          refine mul_le_mul (PiLp.norm_apply_le _ i) ?_ (norm_nonneg _) (norm_nonneg _)
          rw [← dist_eq_norm]
          refine (hD i u (hsub hu) s hs ?_).le
          rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.2 hu.1)]
          have h3 : min (δ 0) (min (δ 1) (δ 2)) ≤ δ i := by fin_cases i <;> simp
          linarith [hu.2]
      _ = ε * ‖n' u‖ := by simp; ring
  have hspeed := (integral_speed_le hst (fun u hu => (hn u (hsub hu)).mono hsub) (hn'.mono hsub)).1
  have hB : ∀ u ∈ Set.Ico s t, HasDerivWithinAt (fun u => ∫ v in s..u, ε * ‖n' v‖) (ε * ‖n' u‖) (Set.Ici u) u := fun u hu => by
    have hc : ContinuousOn (fun v => ε * ‖n' v‖) (Set.Icc s t) := continuousOn_const.mul (hn'.mono hsub).norm
    refine intervalIntegral.integral_hasDerivWithinAt_right
      ((hc.mono (by rw [Set.uIcc_of_le hu.1]; exact Set.Icc_subset_Icc_right hu.2.le)).intervalIntegrable) (t := Set.Ioi u) ?_ ?_
    · exact ⟨Set.Icc s t, Filter.mem_of_superset (Ioc_mem_nhdsGT hu.2) fun v hv => ⟨hu.1.trans hv.1.le, hv.2⟩,
        hc.aestronglyMeasurable measurableSet_Icc⟩
    · exact ((hc u ⟨hu.1, hu.2.le⟩).mono_of_mem_nhdsWithin
        (Filter.mem_of_superset (Ioc_mem_nhdsGT hu.2) fun v hv => ⟨hu.1.trans hv.1.le, hv.2⟩))
  have hBc : ContinuousOn (fun u => ∫ v in s..u, ε * ‖n' v‖) (Set.Icc s t) := by
    have hc : ContinuousOn (fun v => ε * ‖n' v‖) (Set.Icc s t) := continuousOn_const.mul (hn'.mono hsub).norm
    have := intervalIntegral.continuousOn_primitive_interval (μ := volume) (a := s) (b := t) (f := fun v => ε * ‖n' v‖)
      (by rw [Set.uIcc_of_le hst]; exact hc.integrableOn_Icc)
    rwa [Set.uIcc_of_le hst] at this
  have hfin := image_norm_le_of_norm_deriv_right_le_deriv_boundary' (f := fun u => X u - X s - step a n s u * X s)
    (fun u hu => (hG u hu).continuousWithinAt)
    (fun u hu => (hG u ⟨hu.1, hu.2.le⟩).mono_of_mem_nhdsWithin (Icc_mem_nhdsGE_of_mem hu))
    (B := fun u => ∫ v in s..u, ε * ‖n' v‖) (by simp [step]) hBc hB (fun u hu => hbound u ⟨hu.1, hu.2.le⟩)
    (Set.right_mem_Icc.2 hst)
  refine hfin.trans ?_
  rw [intervalIntegral.integral_const_mul]
  exact mul_le_mul_of_nonneg_left hspeed hε.le

/-- Proposition `prop:register` (ii): let the transport `X` solve `dX = A X`, `X = 1` at the start, with `A = a_i(n) dn_i` and `a_i(n)`
continuous along the path. If the path, continuous and of finite length on `[0, T]`, is followed by its own reverse on `[T, 2T]`, then
at the end `X = 1`. On the way back the transport takes the values it had on the way out. -/
theorem transport_retrace {a : Fin 3 → E3 → M} {n : ℝ → E3} {T : ℝ} (hT : 0 ≤ T) (hc : ContinuousOn n (Set.Icc 0 T))
    (hL : eVariationOn n (Set.Icc 0 T) ≠ ⊤) (hrev : ∀ s ∈ Set.Icc 0 T, n (2 * T - s) = n s)
    (ha : ∀ i, ContinuousOn (a i) (n '' Set.Icc 0 T)) {X : ℝ → M} (hX : IsTransport a n 0 (2 * T) X) :
    X (2 * T) = 1 ∧ ∀ s ∈ Set.Icc 0 T, X (2 * T - s) = X s := by
  obtain ⟨hXc, hX1, hXs⟩ := hX
  suffices h : ∀ s ∈ Set.Icc 0 T, X (2 * T - s) = X s by
    refine ⟨?_, h⟩
    have := h 0 (Set.left_mem_Icc.2 hT)
    rwa [sub_zero, hX1] at this
  have hsub : Set.Icc 0 T ⊆ Set.Icc 0 (2 * T) := Set.Icc_subset_Icc_right (by linarith)
  set l : ℝ → ℝ → ℝ := fun s t => (eVariationOn n (Set.Icc s t)).toReal with hl
  have hfin : ∀ s ∈ Set.Icc 0 T, ∀ t ∈ Set.Icc 0 T, eVariationOn n (Set.Icc s t) ≠ ⊤ := fun s hs t ht =>
    ne_top_of_le_ne_top hL (eVariationOn.mono _ (Set.Icc_subset_Icc hs.1 ht.2))
  have hl0 : ∀ s t, 0 ≤ l s t := fun s t => ENNReal.toReal_nonneg
  have hladd : ∀ s ∈ Set.Icc 0 T, ∀ t ∈ Set.Icc 0 T, s ≤ t → l s T = l s t + l t T := fun s hs t ht hst => by
    simp only [hl]
    rw [← ENNReal.toReal_add (hfin s hs t ht) (hfin t ht T (Set.right_mem_Icc.2 hT)), (variation_counter n).2.1 s t T hst ht.2]
  have hlrev : ∀ s ∈ Set.Icc 0 T, ∀ t ∈ Set.Icc 0 T, eVariationOn n (Set.Icc (2 * T - t) (2 * T - s)) = eVariationOn n (Set.Icc s t) :=
    fun s hs t ht => by
      have h : AntitoneOn (fun u : ℝ => 2 * T - u) (Set.Icc s t) := fun u _ v _ huv => sub_le_sub_left huv _
      have := eVariationOn.comp_eq_of_antitoneOn n _ h
      rw [Set.image_const_sub_Icc] at this
      rw [← this]
      exact eVariationOn.congr fun u hu => hrev u ⟨hs.1.trans hu.1, hu.2.trans ht.2⟩
  have hXc' := hXc.mono hsub
  have hac : ∀ i, ContinuousOn (fun u => a i (n u)) (Set.Icc 0 T) := fun i => (ha i).comp hc (Set.mapsTo_image _ _)
  have hF : ∀ i, ContinuousOn (fun u => a i (n u) * X u) (Set.Icc 0 T) := fun i => (hac i).mul hXc'
  -- a bound for the generators
  have hK : ∃ K, 0 ≤ K ∧ ∀ i, ∀ u ∈ Set.Icc 0 T, ‖a i (n u)‖ ≤ K := by
    choose C hC using fun i => isCompact_Icc.exists_bound_of_continuousOn (hac i)
    refine ⟨∑ i, |C i|, Finset.sum_nonneg fun i _ => abs_nonneg _, fun i u hu => (hC i u hu).trans ((le_abs_self _).trans ?_)⟩
    exact Finset.single_le_sum (f := fun i => |C i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
  obtain ⟨K, hK0, hK⟩ := hK
  set D : ℝ → M := fun s => X s - X (2 * T - s) with hDdef
  -- one step backward, read at its later end
  have key : ∀ ε > 0, ∃ δ > 0, ∀ s ∈ Set.Icc 0 T, ∀ t ∈ Set.Icc 0 T, s ≤ t → t - s < δ →
      ‖D s‖ ≤ (1 + 3 * K * l s t) * ‖D t‖ + ε * l s t := by
    intro ε hε
    obtain ⟨δ₀, hδ₀, h0⟩ := hXs (ε / 5) (by positivity)
    have hU : ∀ i, ∃ δ > 0, ∀ s ∈ Set.Icc 0 T, ∀ t ∈ Set.Icc 0 T, dist s t < δ →
        dist (a i (n s) * X s) (a i (n t) * X t) < ε / 5 := fun i =>
      Metric.uniformContinuousOn_iff.1 (isCompact_Icc.uniformContinuousOn_of_continuous (hF i)) _ (by positivity)
    choose δ hδ hd using hU
    refine ⟨min δ₀ (min (δ 0) (min (δ 1) (δ 2))), by simp [hδ, hδ₀], fun s hs t ht hst hlt => ?_⟩
    have hc3 : ∀ i, |n t i - n s i| ≤ l s t := coord_le hst (hfin s hs t ht)
    have e1 := h0 s (hsub hs) t (hsub ht) hst (hlt.trans_le (min_le_left _ _))
    have e2 := h0 (2 * T - t) ⟨by linarith [ht.2], by linarith [ht.1]⟩ (2 * T - s) ⟨by linarith [hs.2], by linarith [hs.1]⟩
      (by linarith) (by linarith [min_le_left δ₀ (min (δ 0) (min (δ 1) (δ 2)))])
    rw [hlrev s hs t ht] at e2
    have hstep : step a n (2 * T - t) (2 * T - s) = -∑ i, (n t i - n s i) • a i (n t) := by
      rw [step, hrev s hs, hrev t ht, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by rw [← neg_smul, neg_sub]
    have e3 : ‖∑ i, (n t i - n s i) • (a i (n t) * X t - a i (n s) * X s)‖ ≤ 3 * (l s t * (ε / 5)) := by
      calc _ ≤ ∑ i : Fin 3, l s t * (ε / 5) := by
            refine norm_sum_le_of_le _ fun i _ => ?_
            rw [norm_smul, Real.norm_eq_abs]
            refine mul_le_mul (hc3 i) ?_ (norm_nonneg _) (hl0 _ _)
            rw [← dist_eq_norm]
            refine (hd i t ht s hs ?_).le
            rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.2 hst)]
            have h3 : min δ₀ (min (δ 0) (min (δ 1) (δ 2))) ≤ δ i := by fin_cases i <;> simp
            linarith
        _ = _ := by simp
    have e4 : ‖∑ i, (n t i - n s i) • a i (n t)‖ ≤ 3 * (l s t * K) := by
      calc _ ≤ ∑ i : Fin 3, l s t * K := by
            refine norm_sum_le_of_le _ fun i _ => ?_
            rw [norm_smul, Real.norm_eq_abs]
            exact mul_le_mul (hc3 i) (hK i t ht) (norm_nonneg _) (hl0 _ _)
        _ = _ := by simp
    have hid : D s = D t - (∑ i, (n t i - n s i) • a i (n t)) * D t - (X t - X s - step a n s t * X s)
        + (∑ i, (n t i - n s i) • (a i (n t) * X t - a i (n s) * X s))
        - (X (2 * T - s) - X (2 * T - t) - step a n (2 * T - t) (2 * T - s) * X (2 * T - t)) := by
      rw [hstep, step]
      simp only [hDdef, smul_sub, Finset.sum_sub_distrib, mul_sub, Finset.sum_mul, smul_mul_assoc, neg_mul]
      abel
    rw [hid]
    refine (norm_sub_le _ _).trans ?_
    refine (add_le_add_left ((norm_add_le _ _).trans (add_le_add_left ((norm_sub_le _ _).trans
      (add_le_add_left ((norm_sub_le _ _).trans (add_le_add_right (norm_mul_le _ _) _)) _)) _)) _).trans ?_
    have := mul_le_mul_of_nonneg_right e4 (norm_nonneg (D t))
    change _ ≤ ε / 5 * l s t at e1
    change _ ≤ ε / 5 * l s t at e2
    linarith
  have hDT : D T = 0 := by simp only [hDdef]; rw [show 2 * T - T = T by ring, sub_self]
  -- the steps are put together
  have main : ∀ ε > 0, ∀ s ∈ Set.Icc 0 T, ‖D s‖ ≤ Real.exp (3 * K * l s T) * (ε * l s T) := by
    intro ε hε
    obtain ⟨δ, hδ, hk⟩ := key ε hε
    have ind : ∀ N : ℕ, ∀ s ∈ Set.Icc 0 T, T - s ≤ N * (δ / 2) → ‖D s‖ ≤ Real.exp (3 * K * l s T) * (ε * l s T) := by
      intro N
      induction N with
      | zero =>
        intro s hs h
        have : s = T := le_antisymm hs.2 (by simpa using h)
        rw [this, hDT, norm_zero]
        have := hl0 T T; positivity
      | succ N ih =>
        intro s hs h
        have ht : min T (s + δ / 2) ∈ Set.Icc 0 T := ⟨le_min hT (by linarith [hs.1]), min_le_left _ _⟩
        have hst : s ≤ min T (s + δ / 2) := le_min hs.2 (by linarith)
        have h1 := hk s hs _ ht hst (by linarith [min_le_right T (s + δ / 2)])
        have h2 := ih _ ht (by
          push_cast at h
          rcases min_choice T (s + δ / 2) with h3 | h3 <;> rw [h3]
          · rw [sub_self]; positivity
          · linarith)
        rw [hladd s hs _ ht hst]
        generalize min T (s + δ / 2) = t at *
        have hx := hl0 s t
        have hy := hl0 t T
        have h4 : 1 + 3 * K * l s t ≤ Real.exp (3 * K * l s t) := by linarith [Real.add_one_le_exp (3 * K * l s t)]
        have h5 : 1 ≤ Real.exp (3 * K * (l s t + l t T)) := Real.one_le_exp (by positivity)
        calc ‖D s‖ ≤ (1 + 3 * K * l s t) * ‖D t‖ + ε * l s t := h1
          _ ≤ Real.exp (3 * K * l s t) * (Real.exp (3 * K * l t T) * (ε * l t T)) + ε * l s t := by gcongr
          _ = Real.exp (3 * K * (l s t + l t T)) * (ε * l t T) + 1 * (ε * l s t) := by
              rw [← mul_assoc, ← Real.exp_add]; ring_nf
          _ ≤ Real.exp (3 * K * (l s t + l t T)) * (ε * l t T) + Real.exp (3 * K * (l s t + l t T)) * (ε * l s t) := by gcongr
          _ = _ := by ring
    intro s hs
    obtain ⟨N, hN⟩ := exists_nat_ge ((T - s) / (δ / 2))
    exact ind N s hs ((div_le_iff₀ (by positivity)).1 hN)
  intro s hs
  have h0 : ‖D s‖ ≤ 0 := by
    have hlim : Tendsto (fun ε : ℝ => Real.exp (3 * K * l s T) * (ε * l s T)) (𝓝[>] 0) (𝓝 0) := by
      have : Continuous fun ε : ℝ => Real.exp (3 * K * l s T) * (ε * l s T) := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    exact ge_of_tendsto hlim (by filter_upwards [self_mem_nhdsWithin] with ε hε using main ε hε s hs)
  have : D s = 0 := norm_le_zero_iff.1 h0
  exact (sub_eq_zero.1 this).symm

/-- Proposition `prop:register` (ii): such a transport can depend on the path. For one choice of the `a_i` two paths of closed directions
with the same ends have transports with different ends. -/
theorem transport_path_dependent : ∃ (a : Fin 3 → E3 → M) (n₁ n₂ : ℝ → E3) (X₁ X₂ : ℝ → M),
    (∀ i, Continuous (a i)) ∧ (∀ u, IsUnitVec (n₁ u).ofLp ∧ IsUnitVec (n₂ u).ofLp) ∧ n₁ 0 = n₂ 0 ∧ n₁ 1 = n₂ 1 ∧
      IsTransport a n₁ 0 1 X₁ ∧ IsTransport a n₂ 0 1 X₂ ∧ X₁ 1 ≠ X₂ 1 := by
  have hac : ∀ i : Fin 3, Continuous ((![fun _ => 0, fun v => v 0 • 1, fun _ => 0] : Fin 3 → E3 → M) i) := fun i => by
    fin_cases i
    · exact continuous_const
    · exact ((EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 3)).continuous).smul continuous_const
    · exact continuous_const
  have hc : Continuous fun u => (!₂[-Real.sin (2 * Real.pi * (1 : ℕ) * u) * (2 * Real.pi * (1 : ℕ)), Real.cos (2 * Real.pi * (1 : ℕ) * u) * (2 * Real.pi * (1 : ℕ)), 0] : E3) := by
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun i => ?_)
    fin_cases i <;> simp <;> fun_prop
  have hθ : ∀ u : ℝ, HasDerivAt (fun u : ℝ => Real.pi * u + Real.sin (2 * Real.pi * u) * Real.cos (2 * Real.pi * u) / 2)
      (Real.cos (2 * Real.pi * u) * (Real.cos (2 * Real.pi * u) * (2 * Real.pi))) u := fun u => by
    have h : HasDerivAt (fun u : ℝ => 2 * Real.pi * u) (2 * Real.pi) u := by simpa using (hasDerivAt_id u).const_mul (2 * Real.pi)
    refine (((hasDerivAt_id u).const_mul Real.pi).add ((h.sin.mul h.cos).div_const 2)).congr_deriv ?_
    linear_combination -Real.pi * Real.sin_sq_add_cos_sq (2 * Real.pi * u)
  refine ⟨_, turns 1, fun _ => turns 1 0, fun u => Real.exp (Real.pi * u + Real.sin (2 * Real.pi * u) * Real.cos (2 * Real.pi * u) / 2) • 1,
    fun _ => 1, hac, fun u => ⟨turns_unit 1 u, turns_unit 1 0⟩, rfl, ?_, ?_, ?_, ?_⟩
  · simp [turns]
  · refine isTransport_of_deriv (fun u _ => (turns_deriv 1 u).hasDerivWithinAt) hc.continuousOn (fun i => (hac i).continuousOn)
      (by simp) fun u _ => ?_
    refine HasDerivAt.hasDerivWithinAt ?_
    convert ((hθ u).exp.smul_const (1 : M)) using 1
    simp [Fin.sum_univ_three, turns, smul_smul]
    ring_nf
  · refine isTransport_of_deriv (n' := fun _ => 0) (fun u _ => hasDerivWithinAt_const _ _ _) continuousOn_const
      (fun i => (hac i).continuousOn) rfl fun u _ => ?_
    exact (hasDerivWithinAt_const u (Set.Icc 0 1) (1 : M)).congr_deriv (by simp)
  · intro h
    have h2 := congrFun₂ h 0 0
    simp only [mul_one, Real.sin_two_pi, zero_mul, zero_div, add_zero, Matrix.smul_apply, one_apply_eq] at h2
    have h3 : Real.exp Real.pi = 1 := by
      have := congrArg re h2
      simp at this; rwa [Complex.exp_ofReal_re] at this
    exact absurd h3 (Real.one_lt_exp_iff.2 Real.pi_pos).ne'

end Transport

/-- Proposition `prop:register` (ii): a transport of the form `q(x) q(x')⁻¹` depends on the end points alone; so it is the same for two
paths with the same ends, and 1 for a path that returns, where `q` is invertible. The points `x` are of any type `X`: events of
spacetime, as in the paper, or directions. -/
theorem transport_endpoints {X : Type*} (q : X → M) (n n' : ℝ → X) {s t : ℝ} (hs : n s = n' s) (ht : n t = n' t) :
    q (n t) * (q (n s))⁻¹ = q (n' t) * (q (n' s))⁻¹ ∧
      (n t = n s → IsUnit (q (n s)).det → q (n t) * (q (n s))⁻¹ = 1) :=
  ⟨by rw [hs, ht], fun h hu => by rw [h, mul_nonsing_inv _ hu]⟩


/-! ### Accumulation per change of the source -/

/-- `μ` is the measure `|dn|` of the path `n` on the interval from `a` to `b`: a piece has the length of the path on it. -/
def IsChangeMeasure (n : ℝ → E3) (a b : ℝ) (μ : Measure ℝ) : Prop :=
  ∀ s t, a ≤ s → s ≤ t → t ≤ b → μ (Set.Ioc s t) = eVariationOn n (Set.Icc s t)

/-- Every continuous path of finite length has such a measure. -/
theorem exists_changeMeasure {n : ℝ → E3} {a b : ℝ} (hab : a ≤ b) (hc : ContinuousOn n (Set.Icc a b))
    (hL : eVariationOn n (Set.Icc a b) ≠ ⊤) : ∃ μ, IsChangeMeasure n a b μ := by
  set n' : ℝ → E3 := Set.IccExtend hab ((Set.Icc a b).domRestrict n) with hn'
  have heq : ∀ s ∈ Set.Icc a b, n' s = n s := fun s hs => by rw [hn', Set.IccExtend_of_mem _ _ hs]; rfl
  have hc' : Continuous n' := (continuousOn_iff_continuous_domRestrict.1 hc).Icc_extend'
  have hBV : BoundedVariationOn n' Set.univ := by
    refine ne_top_of_le_ne_top hL ?_
    exact eVariationOn.comp_le_of_monotoneOn n (fun s : ℝ => (Set.projIcc a b hab s : ℝ))
      (fun s _ t _ h => Set.monotone_projIcc hab h) (fun s _ => (Set.projIcc a b hab s).2)
  refine ⟨hBV.vectorMeasure.variation, fun s t hs hst ht => ?_⟩
  have hr : n'.rightLim = n' := funext fun x => hc'.continuousAt.continuousWithinAt.rightLim_eq
  rw [BoundedVariationOn.variation_vectorMeasure_Ioc, hr]
  have h2 : eVariationOn n' (Set.Ioc s t) = eVariationOn n' (Set.Icc s t) :=
    eVariationOn.eVariationOn_Ioc_eq_Icc_of_continuousWithinAt hc'.continuousWithinAt
  rw [h2]
  exact eVariationOn.congr fun u hu => heq u ⟨hs.trans hu.1, hu.2.trans ht⟩

/-- The closures accumulated per change, `M_L(t) = ∫ W(t, s) 2 P(m(s)) W(t, s)ᴴ |dn|(s)` over the path up to `t`, entry by entry. -/
noncomputable def accumChange (W : ℝ → ℝ → M) (m : ℝ → E3) (μ : Measure ℝ) (a t : ℝ) : M :=
  Matrix.of fun i j => ∫ s in Set.Ioc a t, act (W t s) ((2 : ℂ) • P (m s).ofLp) i j ∂μ

private theorem herm_posSemidef {t : ℝ} {x : Fin 3 → ℝ} (ht : 0 ≤ t) (h : x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2 ≤ t ^ 2) :
    (herm t x).PosSemidef := by
  set s := √(x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2) with hs
  have hs2 : s ^ 2 = x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2 := Real.sq_sqrt (by positivity)
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hts : s ≤ t := abs_le_of_sq_le_sq' (by linarith) ht |>.2
  obtain ⟨n, hn, e⟩ := exists_spec (p := t + s) (q := t - s) (pos_isHermitian t (x 0) (x 1) (x 2))
    (by rw [pos_eq, trace_fin_two_of]; push_cast; ring) (by rw [det_pos]; congr 1; linear_combination hs2)
  rw [herm, e]
  exact spec_posSemidef (by linarith) (by linarith) hn

private theorem integral_four {ν : Measure ℝ} {f₁ f₂ f₃ f₄ : ℝ → ℂ} (h₁ : Integrable f₁ ν) (h₂ : Integrable f₂ ν)
    (h₃ : Integrable f₃ ν) (h₄ : Integrable f₄ ν) :
    ∫ s, (f₁ s + f₂ s + (f₃ s + f₄ s)) ∂ν = ∫ s, f₁ s ∂ν + ∫ s, f₂ s ∂ν + (∫ s, f₃ s ∂ν + ∫ s, f₄ s ∂ν) := by
  have e1 := integral_add h₁ h₂
  have e2 := integral_add h₃ h₄
  have e3 := integral_add (h₁.add h₂) (h₃.add h₄)
  rw [← e1, ← e2]; exact e3

private theorem integrableOn_bounded {E : Type*} [NormedAddCommGroup E] {f : ℝ → E} {μ : Measure ℝ} {S : Set ℝ} (hS : μ S ≠ ⊤)
    (hm : AEStronglyMeasurable f (μ.restrict S)) {B : ℝ} (hB : ∀ᵐ s ∂μ.restrict S, ‖f s‖ ≤ B) : IntegrableOn f S μ := by
  have : IsFiniteMeasure (μ.restrict S) := ⟨by rw [Measure.restrict_apply_univ]; exact hS.lt_top⟩
  exact Integrable.of_bound hm B hB

/-- The integral of `2 P(n)` over a set of finite measure is `μ(S) + (∫ n)·σ`. -/
private theorem integral_two_P {n : ℝ → E3} {μ : Measure ℝ} {S : Set ℝ} (hS : μ S ≠ ⊤) (hi : IntegrableOn n S μ) (i j : Fin 2) :
    ∫ s in S, ((2 : ℂ) • P (n s).ofLp) i j ∂μ = herm (μ.real S) (∫ s in S, n s ∂μ).ofLp i j := by
  have : IsFiniteMeasure (μ.restrict S) := ⟨by rw [Measure.restrict_apply_univ]; exact hS.lt_top⟩
  have hk : ∀ k, Integrable (fun s => (n s).ofLp k) (μ.restrict S) := fun k => (EuclideanSpace.proj (𝕜 := ℝ) k).integrable_comp hi
  have hkc : ∀ k, Integrable (fun s => (((n s).ofLp k : ℝ) : ℂ)) (μ.restrict S) := fun k => (hk k).ofReal
  have hv : ∀ k, ∫ s in S, (((n s).ofLp k : ℝ) : ℂ) ∂μ = (((∫ s in S, n s ∂μ).ofLp k : ℝ) : ℂ) := fun k => by
    refine (integral_ofReal (𝕜 := ℂ) (f := fun s => (n s).ofLp k)).trans (congrArg Complex.ofReal ?_)
    exact (EuclideanSpace.proj (𝕜 := ℝ) k).integral_comp_comm hi
  have h1 : ∫ _ in S, (1 : ℂ) ∂μ = (μ.real S : ℂ) := by simp
  have e : ∀ s, (2 : ℂ) • P (n s).ofLp = !![1 + (((n s).ofLp 2 : ℝ) : ℂ), (((n s).ofLp 0 : ℝ) : ℂ) - I * (((n s).ofLp 1 : ℝ) : ℂ);
      (((n s).ofLp 0 : ℝ) : ℂ) + I * (((n s).ofLp 1 : ℝ) : ℂ), 1 - (((n s).ofLp 2 : ℝ) : ℂ)] := fun s => by
    rw [P_eq]; ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  simp only [e, herm_eq]
  fin_cases i <;> fin_cases j
  · change ∫ s in S, (1 + (((n s).ofLp 2 : ℝ) : ℂ)) ∂μ = _
    rw [integral_add (integrable_const _) (hkc 2), h1, hv]; simp
  · change ∫ s in S, ((((n s).ofLp 0 : ℝ) : ℂ) - I * (((n s).ofLp 1 : ℝ) : ℂ)) ∂μ = _
    rw [integral_sub (hkc 0) ((hkc 1).const_mul I), integral_const_mul, hv, hv]; simp
  · change ∫ s in S, ((((n s).ofLp 0 : ℝ) : ℂ) + I * (((n s).ofLp 1 : ℝ) : ℂ)) ∂μ = _
    rw [integral_add (hkc 0) ((hkc 1).const_mul I), integral_const_mul, hv, hv]; simp
  · change ∫ s in S, (1 - (((n s).ofLp 2 : ℝ) : ℂ)) ∂μ = _
    rw [integral_sub (integrable_const _) (hkc 2), h1, hv]; simp

/-- Proposition `prop:register` (iii). Along a path of closed directions `m(s)` let the transports `W(t, s)` be unitary and compose. The
directions carried to the start are `n(s)`, `P(m(s)) = W(s, a) P(n(s)) W(s, a)ᴴ`; the change `|dn|` and the counter `L` are formed from
them, so with the same transports, and `L` is finite. Then for the closures accumulated per change `tr M_L / 2 = L`,
`√(det M_L) ≤ L`, where `det M_L` is real and not negative, and both do not decrease along the path. The path is continuous.
The measure `|dn|` exists by `exists_changeMeasure`. -/
theorem register_change {a b : ℝ} {W : ℝ → ℝ → M} {m n : ℝ → E3} {μ : Measure ℝ}
    (hU : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → W t s ∈ unitaryGroup (Fin 2) ℂ)
    (hcomp : ∀ r ∈ Set.Icc a b, ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, r ≤ s → s ≤ t → W t s * W s r = W t r)
    (hn : ∀ s ∈ Set.Icc a b, IsUnitVec (n s).ofLp)
    (hcar : ∀ s ∈ Set.Icc a b, P (m s).ofLp = act (W s a) (P (n s).ofLp))
    (hc : ContinuousOn n (Set.Icc a b)) (hL : eVariationOn n (Set.Icc a b) ≠ ⊤) (hμ : IsChangeMeasure n a b μ) :
    (∀ t ∈ Set.Icc a b, (accumChange W m μ a t).trace / 2 = ((eVariationOn n (Set.Icc a t)).toReal : ℂ) ∧
      0 ≤ (accumChange W m μ a t).det ∧ √(accumChange W m μ a t).det.re ≤ (eVariationOn n (Set.Icc a t)).toReal) ∧
    ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t →
      (eVariationOn n (Set.Icc a s)).toReal ≤ (eVariationOn n (Set.Icc a t)).toReal ∧
      √(accumChange W m μ a s).det.re ≤ √(accumChange W m μ a t).det.re := by
  have hfin : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, eVariationOn n (Set.Icc s t) ≠ ⊤ := fun s hs t ht =>
    ne_top_of_le_ne_top hL (eVariationOn.mono _ (Set.Icc_subset_Icc hs.1 ht.2))
  have hnorm : ∀ s ∈ Set.Icc a b, ‖n s‖ = 1 := fun s hs => by
    rw [EuclideanSpace.norm_eq, Real.sqrt_eq_one]
    simpa [Fin.sum_univ_three, IsUnitVec] using hn s hs
  have hμf : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → μ (Set.Ioc s t) ≠ ⊤ := fun s hs t ht hst => by
    rw [hμ s t hs.1 hst ht.2]; exact hfin s hs t ht
  have hint : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → IntegrableOn n (Set.Ioc s t) μ := fun s hs t ht hst => by
    have hsub : Set.Ioc s t ⊆ Set.Icc a b := fun u hu => ⟨hs.1.trans hu.1.le, hu.2.trans ht.2⟩
    refine integrableOn_bounded (B := 1) (hμf s hs t ht hst) ((hc.mono hsub).aestronglyMeasurable measurableSet_Ioc) ?_
    exact (ae_restrict_iff' measurableSet_Ioc).2 (ae_of_all _ fun u hu => (hnorm u (hsub hu)).le)
  -- the part of the path between `s` and `t`
  set C : ℝ → ℝ → M := fun s t => herm (μ.real (Set.Ioc s t)) (∫ u in Set.Ioc s t, n u ∂μ).ofLp with hC
  have hv : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → ‖∫ u in Set.Ioc s t, n u ∂μ‖ ≤ μ.real (Set.Ioc s t) := fun s hs t ht hst => by
    have := norm_setIntegral_le_of_norm_le_const (μ := μ) (f := n) (C := 1) (hμf s hs t ht hst).lt_top fun u hu =>
      (hnorm u ⟨hs.1.trans hu.1.le, hu.2.trans ht.2⟩).le
    rwa [one_mul] at this
  have hvs : ∀ v : E3, ‖v‖ ^ 2 = v.ofLp 0 ^ 2 + v.ofLp 1 ^ 2 + v.ofLp 2 ^ 2 := fun v => by
    rw [EuclideanSpace.norm_sq_eq]; simp [Fin.sum_univ_three]
  have hCP : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → (C s t).PosSemidef := fun s hs t ht hst => by
    refine herm_posSemidef measureReal_nonneg ?_
    rw [← hvs]
    exact pow_le_pow_left₀ (norm_nonneg _) (hv s hs t ht hst) 2
  have hreal : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, s ≤ t → μ.real (Set.Ioc s t) = (eVariationOn n (Set.Icc s t)).toReal :=
    fun s hs t ht hst => by rw [Measure.real, hμ s t hs.1 hst ht.2]
  have hadd : ∀ s ∈ Set.Icc a b, ∀ t ∈ Set.Icc a b, a ≤ b → s ≤ t → C a t = C a s + C s t := fun s hs t ht hab hst => by
    have ha : a ∈ Set.Icc a b := Set.left_mem_Icc.2 hab
    have hu : Set.Ioc a t = Set.Ioc a s ∪ Set.Ioc s t := (Set.Ioc_union_Ioc_eq_Ioc hs.1 hst).symm
    have hd : Disjoint (Set.Ioc a s) (Set.Ioc s t) := Set.Ioc_disjoint_Ioc_of_le le_rfl
    simp only [hC]
    rw [hu, setIntegral_union hd measurableSet_Ioc (hint a ha s hs hs.1) (hint s hs t ht hst),
      measureReal_union hd measurableSet_Ioc (hμf a ha s hs hs.1) (hμf s hs t ht hst), herm_eq, herm_eq, herm_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  have hM : ∀ t ∈ Set.Icc a b, accumChange W m μ a t = act (W t a) (C a t) := fun t ht => by
    have ha : a ∈ Set.Icc a b := Set.left_mem_Icc.2 (ht.1.trans ht.2)
    have h1 : ∀ s ∈ Set.Ioc a t, act (W t s) ((2 : ℂ) • P (m s).ofLp) = act (W t a) ((2 : ℂ) • P (n s).ofLp) := fun s hs => by
      have hs' : s ∈ Set.Icc a b := ⟨hs.1.le, hs.2.trans ht.2⟩
      rw [hcar s hs', ← hcomp a ha s hs' t ht hs.1.le hs.2]
      simp only [act, conjTranspose_mul, mul_smul_comm, smul_mul_assoc, mul_assoc]
    have hi : ∀ i j, IntegrableOn (fun s => ((2 : ℂ) • P (n s).ofLp) i j) (Set.Ioc a t) μ := fun i j => by
      have hsub : Set.Ioc a t ⊆ Set.Icc a b := fun u hu => ⟨hu.1.le, hu.2.trans ht.2⟩
      obtain ⟨B, hB⟩ := isCompact_Icc.exists_bound_of_continuousOn (two_P_continuous hc i j)
      refine integrableOn_bounded (B := B) (hμf a ha t ht ht.1)
        (((two_P_continuous hc i j).mono hsub).aestronglyMeasurable measurableSet_Ioc) ?_
      exact (ae_restrict_iff' measurableSet_Ioc).2 (ae_of_all _ fun u hu => hB u (hsub hu))
    ext i j
    rw [accumChange, of_apply, setIntegral_congr_fun measurableSet_Ioc fun s hs => congrFun₂ (h1 s hs) i j]
    simp only [act, Matrix.mul_apply, Fin.sum_univ_two]
    have hI := fun k l => integral_two_P (hμf a ha t ht ht.1) (hint a ha t ht ht.1) k l
    have h2 : ∀ (c d : ℂ) (k l : Fin 2), IntegrableOn (fun s => c * ((2 : ℂ) • P (n s).ofLp) k l * d) (Set.Ioc a t) μ :=
      fun c d k l => ((hi k l).const_mul c).mul_const d
    simp only [add_mul]
    refine (integral_four (h2 _ _ _ _) (h2 _ _ _ _) (h2 _ _ _ _) (h2 _ _ _ _)).trans ?_
    simp only [integral_mul_const, integral_const_mul, hI, hC]
  have hdet : ∀ t ∈ Set.Icc a b, (accumChange W m μ a t).det = (C a t).det := fun t ht => by
    have hu := mem_unitaryGroup_iff.1 (hU a (Set.left_mem_Icc.2 (ht.1.trans ht.2)) t ht ht.1)
    have h1 : (W t a).det * star (W t a).det = 1 := by
      rw [← det_conjTranspose, ← det_mul, ← star_eq_conjTranspose, hu, det_one]
    rw [hM t ht, act, det_mul, det_mul, det_conjTranspose]; linear_combination (C a t).det * h1
  have htr : ∀ t ∈ Set.Icc a b, (accumChange W m μ a t).trace = (C a t).trace := fun t ht => by
    have hu := mem_unitaryGroup_iff'.1 (hU a (Set.left_mem_Icc.2 (ht.1.trans ht.2)) t ht ht.1)
    rw [hM t ht, act, trace_mul_comm, ← mul_assoc, ← star_eq_conjTranspose, hu, one_mul]
  refine ⟨fun t ht => ?_, fun s hs t ht hst => ?_⟩
  · have ha : a ∈ Set.Icc a b := Set.left_mem_Icc.2 (ht.1.trans ht.2)
    rw [htr t ht, hdet t ht, ← hreal a ha t ht ht.1]
    refine ⟨?_, (hCP a ha t ht ht.1).det_nonneg, ?_⟩
    · simp only [hC]; rw [herm_eq, trace_fin_two_of]; ring
    · simp only [hC]
      rw [herm, det_pos, ofReal_re]
      refine Real.sqrt_le_iff.2 ⟨measureReal_nonneg, ?_⟩
      nlinarith [sq_nonneg ((∫ u in Set.Ioc a t, n u ∂μ).ofLp 0), sq_nonneg ((∫ u in Set.Ioc a t, n u ∂μ).ofLp 1),
        sq_nonneg ((∫ u in Set.Ioc a t, n u ∂μ).ofLp 2)]
  · have hab := hs.1.trans hs.2
    have ha : a ∈ Set.Icc a b := Set.left_mem_Icc.2 hab
    refine ⟨ENNReal.toReal_mono (hfin a ha t ht) (eVariationOn.mono _ (Set.Icc_subset_Icc_right hst)), Real.sqrt_le_sqrt ?_⟩
    rw [hdet s hs, hdet t ht, hadd s hs t ht hab hst]
    exact (Complex.le_def.1 (det_le_det_add (hCP a ha s hs hs.1) (hCP s hs t ht hst))).1

end CausalDynamics
