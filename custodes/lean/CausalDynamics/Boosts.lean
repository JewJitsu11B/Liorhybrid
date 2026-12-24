import CausalDynamics.Loss
import Mathlib.Analysis.SpecialFunctions.Arcosh
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.MeasureTheory.Integral.IntegralEqImproper

/-! # Boosts between clocks

A clock is a unit future-directed time-like vector, `FourVelocity` of `Custodes.BoostFlow`: Hermitian, positive, of determinant 1.
A change of the observer is `X ↦ G X Gᴴ` with `det G = 1`. All clocks and closures stand at one event; that the transports have
brought them there is the setting of the paper and no premise here. -/

open Matrix Complex Custodes.BoostFlow Filter Topology
open scoped ComplexOrder

namespace CausalDynamics

/-- The hyperbolic cosine of the rapidity between two clocks, `tr (U₂ U₁⁻¹) / 2`. -/
noncomputable def coshRap (U₂ U₁ : M) : ℝ := (U₂ * U₁⁻¹).trace.re / 2

/-- The rapidity `η ≥ 0` with `cosh η = tr (U₂ U₁⁻¹) / 2`. -/
noncomputable def rapidity (U₂ U₁ : M) : ℝ := Real.arcosh (coshRap U₂ U₁)

/-- The boost from `U₁` to `U₂`, equation `eq:boost`. -/
noncomputable def boost (U₂ U₁ : M) : M := (((√(2 + 2 * Real.cosh (rapidity U₂ U₁)))⁻¹ : ℝ) : ℂ) • (1 + U₂ * U₁⁻¹)

theorem act_inv (G X : M) : (act G X)⁻¹ = Gᴴ⁻¹ * X⁻¹ * G⁻¹ := by
  rw [act, Matrix.mul_inv_rev, Matrix.mul_inv_rev, mul_assoc]

theorem unit_of_det {G : M} (hG : G.det = 1) : IsUnit G.det := by rw [hG]; exact isUnit_one

theorem unit_of_det' {G : M} (hG : G.det = 1) : IsUnit (Gᴴ).det := by rw [det_conjTranspose, hG, star_one]; exact isUnit_one

theorem act_mul_inv {G : M} (hG : G.det = 1) (X Y : M) : act G X * (act G Y)⁻¹ = G * (X * Y⁻¹) * G⁻¹ := by
  rw [act_inv, act, show G * X * Gᴴ * (Gᴴ⁻¹ * Y⁻¹ * G⁻¹) = G * X * (Gᴴ * Gᴴ⁻¹) * Y⁻¹ * G⁻¹ by simp only [mul_assoc],
    mul_nonsing_inv _ (unit_of_det' hG)]
  simp only [mul_one, mul_assoc]

theorem inv_act_mul {G : M} (hG : G.det = 1) (X Y : M) : (act G X)⁻¹ * act G Y = Gᴴ⁻¹ * (X⁻¹ * Y) * Gᴴ := by
  rw [act_inv, act, show Gᴴ⁻¹ * X⁻¹ * G⁻¹ * (G * Y * Gᴴ) = Gᴴ⁻¹ * X⁻¹ * (G⁻¹ * G) * Y * Gᴴ by simp only [mul_assoc],
    nonsing_inv_mul _ (unit_of_det hG)]
  simp only [mul_one, mul_assoc]

theorem trace_conj {G : M} (hG : G.det = 1) (X : M) : (G * X * G⁻¹).trace = X.trace := by
  rw [trace_mul_comm, ← mul_assoc, nonsing_inv_mul _ (unit_of_det hG), one_mul]

theorem trace_conj' {G : M} (hG : G.det = 1) (X : M) : (Gᴴ⁻¹ * X * Gᴴ).trace = X.trace := by
  rw [trace_mul_comm, ← mul_assoc, mul_nonsing_inv _ (unit_of_det' hG), one_mul]

theorem coshRap_act {G : M} (hG : G.det = 1) (U₂ U₁ : M) : coshRap (act G U₂) (act G U₁) = coshRap U₂ U₁ := by
  rw [coshRap, act_mul_inv hG, trace_conj hG, coshRap]

theorem rapidity_act {G : M} (hG : G.det = 1) (U₂ U₁ : M) : rapidity (act G U₂) (act G U₁) = rapidity U₂ U₁ := by
  rw [rapidity, coshRap_act hG, rapidity]

/-- Proposition `prop:boost` (i): if both clocks are changed by `G`, the boost becomes `G B G⁻¹`. -/
theorem boost_act {G : M} (hG : G.det = 1) (U₂ U₁ : M) : boost (act G U₂) (act G U₁) = G * boost U₂ U₁ * G⁻¹ := by
  rw [boost, rapidity_act hG, act_mul_inv hG, boost, mul_smul_comm, smul_mul_assoc, mul_add, add_mul, mul_one,
    mul_nonsing_inv _ (unit_of_det hG)]

theorem act_clock {G : M} (hG : G.det = 1) {U : M} (hU : FourVelocity U) : FourVelocity (act G U) :=
  act_fourVelocity (by rw [hG, norm_one]) hU

theorem act_act (G H X : M) : act G (act H X) = act (G * H) X := by
  simp only [act, conjTranspose_mul, mul_assoc]

theorem act_one_left (X : M) : act 1 X = X := by simp [act]

theorem act_inv_act {G : M} (hG : G.det = 1) (X : M) : act G⁻¹ (act G X) = X := by
  rw [act_act, nonsing_inv_mul _ (unit_of_det hG), act_one_left]

theorem act_act_inv {G : M} (hG : G.det = 1) (X : M) : act G (act G⁻¹ X) = X := by
  rw [act_act, mul_nonsing_inv _ (unit_of_det hG), act_one_left]

theorem det_inv_one {G : M} (hG : G.det = 1) : (G⁻¹).det = 1 := by rw [det_nonsing_inv, hG, Ring.inverse_one]

private theorem trace_clock {U : M} (hU : FourVelocity U) : ∃ t : ℝ, 1 ≤ t ∧ U.trace = ((2 * t : ℝ) : ℂ) := by
  obtain ⟨x, y, z, rfl⟩ := (fourVelocity_iff U).1 hU
  refine ⟨√(1 + x ^ 2 + y ^ 2 + z ^ 2), Real.one_le_sqrt.2 (by nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]), ?_⟩
  rw [pos_eq, trace_fin_two_of]; push_cast; ring

/-- Cayley-Hamilton for determinant 1. -/
theorem one_add_sq {X : M} (hX : X.det = 1) : (1 + X) * (1 + X) = (2 + X.trace) • X := by
  rw [det_fin_two] at hX
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two, trace_fin_two]
  · linear_combination -hX
  · ring
  · ring
  · linear_combination -hX

theorem det_one_add {X : M} (hX : X.det = 1) : (1 + X).det = 2 + X.trace := by
  rw [det_fin_two] at *; simp [trace_fin_two]; linear_combination hX

/-- A clock is `L Lᴴ` for a frame `L`, here the positive root. -/
theorem exists_frame {U : M} (hU : FourVelocity U) : ∃ L : M, L.det = 1 ∧ L.PosSemidef ∧ L * L = U ∧ act L 1 = U := by
  obtain ⟨t, ht, e⟩ := trace_clock hU
  have hs : 0 < √(2 + 2 * t) := Real.sqrt_pos.2 (by linarith)
  have hs2 : ((√(2 + 2 * t))⁻¹ : ℝ) * (√(2 + 2 * t))⁻¹ * (2 + 2 * t) = 1 := by
    have h0 : 0 < 2 + 2 * t := by linarith
    rw [← mul_inv, Real.mul_self_sqrt h0.le, inv_mul_cancel₀ h0.ne']
  have hs2' : (((√(2 + 2 * t))⁻¹ : ℝ) : ℂ) * ((√(2 + 2 * t))⁻¹ : ℝ) * (2 + U.trace) = 1 := by
    rw [e]; exact_mod_cast hs2
  have hU' : U.PosSemidef := by
    obtain ⟨x, y, z, h⟩ := (fourVelocity_iff U).1 hU
    have hT := e; have hD := hU.2.2
    obtain ⟨n, hn, h'⟩ := exists_spec (p := t + √(t ^ 2 - 1)) (q := t - √(t ^ 2 - 1)) hU.1
      (by rw [e]; congr 1; ring)
      (by rw [hD]; have := Real.sq_sqrt (show 0 ≤ t ^ 2 - 1 by nlinarith)
          rw [show (t + √(t ^ 2 - 1)) * (t - √(t ^ 2 - 1)) = 1 by linear_combination -this]; simp)
    have h1 : √(t ^ 2 - 1) ≤ t := Real.sqrt_le_iff.2 ⟨by linarith, by linarith⟩
    rw [h']
    exact spec_posSemidef (by positivity) (by linarith) hn
  have hL : ((((√(2 + 2 * t))⁻¹ : ℝ) : ℂ) • (1 + U)).PosSemidef :=
    (PosSemidef.one.add hU').smul (by exact_mod_cast (inv_pos.2 hs).le)
  have hsq : ((((√(2 + 2 * t))⁻¹ : ℝ) : ℂ) • (1 + U)) * ((((√(2 + 2 * t))⁻¹ : ℝ) : ℂ) • (1 + U)) = U := by
    rw [smul_mul_smul_comm, one_add_sq hU.2.2, smul_smul, hs2', one_smul]
  refine ⟨_, ?_, hL, hsq, ?_⟩
  · rw [det_smul, det_one_add hU.2.2, Fintype.card_fin, pow_two, hs2']
  · rw [act, hL.isHermitian.eq, mul_one, hsq]

theorem clock_trace {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) :
    1 ≤ coshRap U₂ U₁ ∧ (U₂ * U₁⁻¹).trace = ((2 * coshRap U₂ U₁ : ℝ) : ℂ) := by
  obtain ⟨L, hL, -, -, e⟩ := exists_frame h₁
  obtain ⟨t, ht, h⟩ := trace_clock (act_clock (det_inv_one hL) h₂)
  have h' : (U₂ * U₁⁻¹).trace = ((2 * t : ℝ) : ℂ) := by
    rw [← h, ← trace_conj (det_inv_one hL), ← act_mul_inv (det_inv_one hL), ← e, act_inv_act hL, inv_one, mul_one]
  have : coshRap U₂ U₁ = t := by rw [coshRap, h', ofReal_re]; ring
  rw [this]; exact ⟨ht, h'⟩

/-- `cosh` of the rapidity of two clocks is `tr (U₂ U₁⁻¹) / 2`, as `eq:boost` says, and the rapidity is not negative. -/
theorem cosh_rapidity {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) :
    (Real.cosh (rapidity U₂ U₁) : ℂ) = (U₂ * U₁⁻¹).trace / 2 ∧ 0 ≤ rapidity U₂ U₁ := by
  obtain ⟨h, e⟩ := clock_trace h₁ h₂
  refine ⟨?_, Real.arcosh_nonneg h⟩
  rw [rapidity, Real.cosh_arcosh h, e]; push_cast; ring

private theorem factor {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) :
    (((√(2 + 2 * Real.cosh (rapidity U₂ U₁)))⁻¹ : ℝ) : ℂ) * ((√(2 + 2 * Real.cosh (rapidity U₂ U₁)))⁻¹ : ℝ) *
      (2 + (U₂ * U₁⁻¹).trace) = 1 := by
  obtain ⟨h, e⟩ := clock_trace h₁ h₂
  rw [e, rapidity, Real.cosh_arcosh h]
  generalize coshRap U₂ U₁ = t at h
  have : ((√(2 + 2 * t))⁻¹ : ℝ) * (√(2 + 2 * t))⁻¹ * (2 + 2 * t) = 1 := by
    have hs : 0 < √(2 + 2 * t) := Real.sqrt_pos.2 (by linarith)
    have h0 : 0 < 2 + 2 * t := by linarith
    rw [← mul_inv, Real.mul_self_sqrt h0.le, inv_mul_cancel₀ h0.ne']
  exact_mod_cast this

private theorem det_quot {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) : (U₂ * U₁⁻¹).det = 1 := by
  rw [det_mul, h₂.2.2, det_inv_one h₁.2.2, one_mul]

/-- The square of the boost is `U₂ U₁⁻¹`. -/
theorem boost_sq {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) :
    boost U₂ U₁ * boost U₂ U₁ = U₂ * U₁⁻¹ := by
  rw [boost, smul_mul_smul_comm, one_add_sq (det_quot h₁ h₂), smul_smul, factor h₁ h₂, one_smul]

/-- Proposition `prop:boost` (i): the boost has determinant 1. -/
theorem boost_det {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) : (boost U₂ U₁).det = 1 := by
  rw [boost, det_smul, det_one_add (det_quot h₁ h₂), Fintype.card_fin, pow_two, factor h₁ h₂]

theorem boost_mul_clock {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) :
    U₁ * (boost U₂ U₁)ᴴ = boost U₂ U₁ * U₁ := by
  have hi : (U₁⁻¹)ᴴ = U₁⁻¹ := by rw [conjTranspose_nonsing_inv, h₁.1.eq]
  have hu := unit_of_det h₁.2.2
  rw [boost, conjTranspose_smul, conjTranspose_add, conjTranspose_mul, hi, h₂.1.eq, conjTranspose_one, mul_smul_comm,
    smul_mul_assoc, mul_add, add_mul, ← mul_assoc, mul_nonsing_inv _ hu, mul_assoc U₂, nonsing_inv_mul _ hu]
  simp

/-- Proposition `prop:boost` (i): the boost takes `U₁` to `U₂`, `B U₁ Bᴴ = U₂`. -/
theorem boost_clock {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) : act (boost U₂ U₁) U₁ = U₂ := by
  rw [act, mul_assoc, boost_mul_clock h₁ h₂, ← mul_assoc, boost_sq h₁ h₂, mul_assoc, nonsing_inv_mul _ (unit_of_det h₁.2.2), mul_one]

theorem fourVelocity_posSemidef {U : M} (hU : FourVelocity U) : U.PosSemidef := by
  obtain ⟨L, -, -, -, e⟩ := exists_frame hU
  have := posSemidef_self_mul_conjTranspose L
  rwa [← e, act, mul_one]

theorem sqrt_unique {A B : M} (hA : A.PosSemidef) (hB : B.PosSemidef) (h : A * A = B * B) : A = B :=
  loss_injOn hA hB (by rw [f_eq_iff, rho, rho, hA.isHermitian.eq, hB.isHermitian.eq, h])

/-- Proposition `prop:boost` (i), the rest frame of `U₁`: for `U₁ = 1` the boost is the positive root of `U₂`, and there is only
one. So it has no factor that is a rotation. -/
theorem boost_rest {U : M} (hU : FourVelocity U) :
    (boost U 1).PosSemidef ∧ boost U 1 * boost U 1 = U ∧ ∀ S : M, S.PosSemidef → S * S = U → S = boost U 1 := by
  have h2 : boost U 1 * boost U 1 = U := by rw [boost_sq one_fourVelocity hU, inv_one, mul_one]
  have h1 : (boost U 1).PosSemidef := by
    rw [boost, inv_one, mul_one]
    exact (PosSemidef.one.add (fourVelocity_posSemidef hU)).smul (by exact_mod_cast (inv_nonneg.2 (Real.sqrt_nonneg _)))
  exact ⟨h1, h2, fun S hS h => sqrt_unique hS h1 (h.trans h2.symm)⟩

/-- Proposition `prop:boost` (i), the rest frame of any `U₁`: read in a frame `L` with `L Lᴴ = U₁` the boost is the positive root
of `U₂` read in that frame. -/
theorem boost_rest_frame {L U₂ : M} (hL : L.det = 1) :
    L⁻¹ * boost U₂ (L * Lᴴ) * L = boost (act L⁻¹ U₂) 1 := by
  have h := boost_act (det_inv_one hL) U₂ (L * Lᴴ)
  rw [nonsing_inv_nonsing_inv _ (unit_of_det hL)] at h
  rw [← h]; congr 1
  have : L * Lᴴ = act L 1 := by simp [act]
  rw [this, act_inv_act hL]

/-- Proposition `prop:boost` (ii): the summed rapidity is the same for all observers. -/
theorem rapidity_sum_act {G : M} (hG : G.det = 1) (U : ℕ → M) (m : ℕ) :
    ∑ k ∈ Finset.range m, rapidity (act G (U (k + 1))) (act G (U k)) = ∑ k ∈ Finset.range m, rapidity (U (k + 1)) (U k) := by
  simp only [rapidity_act hG]

/-- Proposition `prop:boost` (ii): the summed rapidity does not decrease along the sequence. -/
theorem rapidity_sum_mono {U : ℕ → M} (hU : ∀ k, FourVelocity (U k)) :
    Monotone fun m => ∑ k ∈ Finset.range m, rapidity (U (k + 1)) (U k) := by
  refine monotone_nat_of_le_succ fun m => ?_
  rw [Finset.sum_range_succ]
  exact le_add_of_nonneg_right (cosh_rapidity (hU m) (hU (m + 1))).2

/-! ## Accumulation per change -/

/-- A light-like closure, normalized relative to the clock `U`. -/
structure LightClosure (U ρ : M) : Prop where
  posSemidef : ρ.PosSemidef
  det : ρ.det = 0
  trace : (U⁻¹ * ρ).trace = 2

/-- The change from `ρ₁` at the clock `U₁` to `ρ₂` at the clock `U₂`: `ρ₁` is carried by the boost and then compared. -/
noncomputable def change (U₂ U₁ ρ₂ ρ₁ : M) : ℝ := √(ρ₂ * (act (boost U₂ U₁) ρ₁).adjugate).trace.re

/-- `M_{k+1} = B M_k Bᴴ + |Δ_k| ρ_{k+1}` from `M_0 = 0`. The count starts at 0 and not, as in the paper, at 1. -/
noncomputable def accum (U ρ : ℕ → M) : ℕ → M
  | 0 => 0
  | k + 1 => act (boost (U (k + 1)) (U k)) (accum U ρ k) + (change (U (k + 1)) (U k) (ρ (k + 1)) (ρ k) : ℂ) • ρ (k + 1)

theorem act_posSemidef (G : M) {X : M} (hX : X.PosSemidef) : (act G X).PosSemidef := hX.mul_mul_conjTranspose_same G

/-- The number under the root of `change` is real and not negative, so the root is that of the paper. -/
theorem change_sq (U₂ U₁ : M) {ρ₂ ρ₁ : M} (h₂ : ρ₂.PosSemidef) (h₁ : ρ₁.PosSemidef) :
    ((change U₂ U₁ ρ₂ ρ₁ : ℝ) : ℂ) ^ 2 = (ρ₂ * (act (boost U₂ U₁) ρ₁).adjugate).trace := by
  have h := trace_mul_nonneg h₂ (adjugate_posSemidef (act_posSemidef (boost U₂ U₁) h₁))
  obtain ⟨h1, h2⟩ := Complex.le_def.1 h
  rw [change, ← ofReal_pow, Real.sq_sqrt h1]
  exact Complex.ext rfl h2

theorem accum_posSemidef {U ρ : ℕ → M} (hρ : ∀ k, (ρ k).PosSemidef) (m : ℕ) : (accum U ρ m).PosSemidef := by
  induction m with
  | zero => exact PosSemidef.zero
  | succ m ih => exact (act_posSemidef _ ih).add ((hρ _).smul (by exact_mod_cast Real.sqrt_nonneg _))

/-- Proposition `prop:boost` (iv): `tr (U_k⁻¹ M_k) / 2` is the sum of the changes. -/
theorem accum_count {U ρ : ℕ → M} (hU : ∀ k, FourVelocity (U k)) (hρ : ∀ k, LightClosure (U k) (ρ k)) (m : ℕ) :
    ((U m)⁻¹ * accum U ρ m).trace / 2 =
      ((∑ k ∈ Finset.range m, change (U (k + 1)) (U k) (ρ (k + 1)) (ρ k) : ℝ) : ℂ) := by
  induction m with
  | zero => simp [accum]
  | succ m ih =>
    have h : (U (m + 1))⁻¹ * act (boost (U (m + 1)) (U m)) (accum U ρ m) =
        (boost (U (m + 1)) (U m))ᴴ⁻¹ * ((U m)⁻¹ * accum U ρ m) * (boost (U (m + 1)) (U m))ᴴ := by
      rw [← inv_act_mul (boost_det (hU m) (hU (m + 1))), boost_clock (hU m) (hU (m + 1))]
    rw [accum, mul_add, trace_add, h, trace_conj' (boost_det (hU m) (hU (m + 1))), add_div, ih, mul_smul_comm, trace_smul,
      (hρ (m + 1)).trace, Finset.sum_range_succ]
    simp

theorem adjugate_act {G : M} (hG : G.det = 1) (X : M) : (act G X).adjugate = Gᴴ⁻¹ * X.adjugate * G⁻¹ := by
  have h1 : G⁻¹ = G.adjugate := by rw [Matrix.inv_def, hG, Ring.inverse_one, one_smul]
  have h2 : Gᴴ⁻¹ = (Gᴴ).adjugate := by rw [Matrix.inv_def, det_conjTranspose, hG, star_one, Ring.inverse_one, one_smul]
  rw [act, adjugate_mul_distrib, adjugate_mul_distrib, h1, h2, mul_assoc]

theorem act_boost_act {G : M} (hG : G.det = 1) (U₂ U₁ X : M) :
    act (boost (act G U₂) (act G U₁)) (act G X) = act G (act (boost U₂ U₁) X) := by
  rw [boost_act hG, act_act, act_act, mul_assoc, nonsing_inv_mul _ (unit_of_det hG), mul_one]

theorem change_act {G : M} (hG : G.det = 1) (U₂ U₁ ρ₂ ρ₁ : M) :
    change (act G U₂) (act G U₁) (act G ρ₂) (act G ρ₁) = change U₂ U₁ ρ₂ ρ₁ := by
  rw [change, act_boost_act hG, adjugate_act hG, act,
    show G * ρ₂ * Gᴴ * (Gᴴ⁻¹ * (act (boost U₂ U₁) ρ₁).adjugate * G⁻¹) =
      G * (ρ₂ * (Gᴴ * Gᴴ⁻¹) * (act (boost U₂ U₁) ρ₁).adjugate) * G⁻¹ by simp only [mul_assoc],
    mul_nonsing_inv _ (unit_of_det' hG), mul_one, trace_conj hG, change]

/-- Proposition `prop:boost` (iv): another observer finds the same changes, the accumulated matrix `G M_k Gᴴ` and the same
number `tr (U_k⁻¹ M_k) / 2`; the normalization of the closures is the same for all observers too. -/
theorem accum_act {G : M} (hG : G.det = 1) (U ρ : ℕ → M) (m : ℕ) :
    (∀ k, LightClosure (act G (U k)) (act G (ρ k)) ↔ LightClosure (U k) (ρ k)) ∧
    (∀ k, change (act G (U (k + 1))) (act G (U k)) (act G (ρ (k + 1))) (act G (ρ k)) =
      change (U (k + 1)) (U k) (ρ (k + 1)) (ρ k)) ∧
    accum (fun k => act G (U k)) (fun k => act G (ρ k)) m = act G (accum U ρ m) ∧
    ((act G (U m))⁻¹ * accum (fun k => act G (U k)) (fun k => act G (ρ k)) m).trace = ((U m)⁻¹ * accum U ρ m).trace := by
  have h : accum (fun k => act G (U k)) (fun k => act G (ρ k)) m = act G (accum U ρ m) := by
    induction m with
    | zero => simp [accum, act]
    | succ m ih =>
      rw [accum, ih, act_boost_act hG, change_act hG, accum]
      simp only [act, mul_add, add_mul, mul_smul_comm, smul_mul_assoc]
  refine ⟨fun k => ?_, fun k => change_act hG _ _ _ _, h, by rw [h, inv_act_mul hG, trace_conj' hG]⟩
  have key : ∀ {G : M}, G.det = 1 → ∀ U ρ, LightClosure U ρ → LightClosure (act G U) (act G ρ) := fun hG U ρ h =>
    ⟨act_posSemidef _ h.posSemidef, by rw [det_act, h.det, mul_zero], by rw [inv_act_mul hG, trace_conj' hG, h.trace]⟩
  refine ⟨fun h => ?_, key hG _ _⟩
  have := key (det_inv_one hG) _ _ h
  rwa [act_inv_act hG, act_inv_act hG] at this

/-- Proposition `prop:boost` (iv): `det M_k` does not decrease. (The order of `ℂ` says also that these numbers have the same
imaginary part, which is 0.) -/
theorem accum_det_mono {U ρ : ℕ → M} (hU : ∀ k, FourVelocity (U k)) (hρ : ∀ k, LightClosure (U k) (ρ k)) :
    Monotone fun m => (accum U ρ m).det := by
  refine monotone_nat_of_le_succ fun m => ?_
  have h := det_le_det_add (act_posSemidef (boost (U (m + 1)) (U m)) (accum_posSemidef (U := U) (fun k => (hρ k).posSemidef) m))
    ((hρ (m + 1)).posSemidef.smul (a := (change (U (m + 1)) (U m) (ρ (m + 1)) (ρ m) : ℂ)) (by exact_mod_cast Real.sqrt_nonneg _))
  rw [det_act, boost_det (hU m) (hU (m + 1))] at h
  simpa [accum] using h

/-! ## The projection relative to a clock -/

/-- `g_U(ρ) = 2 ρ U⁻¹ ρ / tr (U⁻¹ ρ U⁻¹ ρ)`. -/
noncomputable def gClock (U ρ : M) : M := (2 / (U⁻¹ * ρ * U⁻¹ * ρ).trace) • (ρ * U⁻¹ * ρ)

/-- Proposition `prop:boost` (v): `g_{G U Gᴴ}(G ρ Gᴴ) = G g_U(ρ) Gᴴ`. -/
theorem gClock_act {G : M} (hG : G.det = 1) (U ρ : M) : gClock (act G U) (act G ρ) = act G (gClock U ρ) := by
  have h1 : (act G U)⁻¹ * act G ρ * (act G U)⁻¹ * act G ρ = Gᴴ⁻¹ * (U⁻¹ * ρ * U⁻¹ * ρ) * Gᴴ := by
    rw [mul_assoc _ (act G U)⁻¹, inv_act_mul hG,
      show Gᴴ⁻¹ * (U⁻¹ * ρ) * Gᴴ * (Gᴴ⁻¹ * (U⁻¹ * ρ) * Gᴴ) = Gᴴ⁻¹ * (U⁻¹ * ρ) * (Gᴴ * Gᴴ⁻¹) * (U⁻¹ * ρ) * Gᴴ by
        simp only [mul_assoc], mul_nonsing_inv _ (unit_of_det' hG)]
    simp only [mul_one, mul_assoc]
  have h2 : act G ρ * (act G U)⁻¹ * act G ρ = act G (ρ * U⁻¹ * ρ) := by
    rw [mul_assoc, inv_act_mul hG, act, act,
      show G * ρ * Gᴴ * (Gᴴ⁻¹ * (U⁻¹ * ρ) * Gᴴ) = G * ρ * (Gᴴ * Gᴴ⁻¹) * (U⁻¹ * ρ) * Gᴴ by simp only [mul_assoc],
      mul_nonsing_inv _ (unit_of_det' hG)]
    simp only [mul_one, mul_assoc]
  rw [gClock, h1, h2, trace_conj' hG, gClock]
  simp only [act, mul_smul_comm, smul_mul_assoc]

theorem gClock_act_iterate {G : M} (hG : G.det = 1) (U ρ : M) (k : ℕ) :
    (gClock (act G U))^[k] (act G ρ) = act G ((gClock U)^[k] ρ) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', ih, gClock_act hG, Function.iterate_succ_apply']

theorem gClock_one {X : M} (hX : X.IsHermitian) : gClock 1 X = g X := by
  rw [gClock, g, rho, hX.eq]; simp

theorem g_isHermitian (J : M) : (g J).IsHermitian := by
  have hs : star (rho J).trace = (rho J).trace := by rw [← trace_conjTranspose, (rho_isHermitian J).eq]
  rw [IsHermitian, g, conjTranspose_smul, (rho_isHermitian J).eq, star_div₀, hs]; simp

theorem gClock_one_iterate {X : M} (hX : X.IsHermitian) (k : ℕ) : (gClock 1)^[k] X = g^[k] X := by
  have h : ∀ k, (g^[k] X).IsHermitian := fun k => by
    cases k with
    | zero => exact hX
    | succ k => rw [Function.iterate_succ_apply']; exact g_isHermitian _
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', ih, gClock_one (h k), Function.iterate_succ_apply']

theorem act_continuous (G : M) : Continuous (act G) := by
  unfold act; exact (continuous_const.matrix_mul continuous_id).matrix_mul continuous_const

/-- Proposition `prop:boost` (v): repeated on a closure that is not a multiple of the clock `U`, the projection tends to a
light-like closure `ρ'` with `tr (U⁻¹ ρ') = 2`, and for the observer `G` it tends to `G ρ' Gᴴ`. A closure is a positive
semidefinite matrix; that `ρ` is not 0 follows, since 0 is the multiple 0 of `U`. -/
theorem gClock_tendsto {U ρ : M} (hU : FourVelocity U) (hρ : ρ.PosSemidef) (h : ¬∃ c : ℂ, ρ = c • U) :
    ∃ ρ' : M, LightClosure U ρ' ∧ Tendsto (fun k => (gClock U)^[k] ρ) atTop (𝓝 ρ') ∧
      ∀ G : M, G.det = 1 → Tendsto (fun k => (gClock (act G U))^[k] (act G ρ)) atTop (𝓝 (act G ρ')) := by
  obtain ⟨L, hL, -, -, e⟩ := exists_frame hU
  set X := act L⁻¹ ρ with hXd
  have hX : X.PosSemidef := act_posSemidef _ hρ
  have hρX : ρ = act L X := (act_act_inv hL ρ).symm
  have hne : ¬∃ c : ℂ, X = c • 1 := by
    rintro ⟨c, hc⟩
    refine h ⟨c, ?_⟩
    rw [hρX, hc, ← e]; simp only [act, mul_smul_comm, smul_mul_assoc]
  obtain ⟨p, q, n, hq, hpq, hn, hs⟩ := posSemidef_spec hX
  have hlt : q < p := by
    refine hpq.lt_of_ne fun hpq => hne ⟨p, ?_⟩
    rw [hs, hpq, spec_self]
  have hsv : SingVals X p q := singVals_iff_spec.2 ⟨hq, hpq, n, hn, by rw [hs, rho_spec _ _ hn]⟩
  have hX0 : X ≠ 0 := fun h0 => hne ⟨0, by rw [h0, zero_smul]⟩
  have hp : 0 < p := hq.trans_lt hlt
  have hlim := ((commit hX0 hsv).2.2 n hn (by rw [hs, rho_spec _ _ hn])).2.1 ((div_lt_one hp).2 hlt)
  have h1 : Tendsto (fun k => (gClock U)^[k] ρ) atTop (𝓝 (act L ((2 : ℂ) • P n))) := by
    have : (fun k => (gClock U)^[k] ρ) = fun k => act L (g^[k] X) := by
      funext k
      rw [hρX, ← gClock_one_iterate hX.isHermitian, ← gClock_act_iterate hL, e]
    rw [this]
    exact ((act_continuous L).tendsto _).comp hlim
  refine ⟨_, ⟨act_posSemidef _ ((P_posSemidef hn).smul zero_le_two), ?_, ?_⟩, h1, fun G hG => ?_⟩
  · have : (P n).det = 0 := by simpa [spec] using spec_det 1 0 hn
    rw [det_act, det_smul, this]; simp
  · rw [← e, inv_act_mul hL, trace_conj' hL, inv_one, one_mul, trace_smul, P_trace]; simp
  · simp only [gClock_act_iterate hG]
    exact ((act_continuous G).tendsto _).comp h1

/-- `X / √(det X)`, the clock along a time-like `X`. -/
noncomputable def normalize (X : M) : M := (((√X.det.re)⁻¹ : ℝ) : ℂ) • X

theorem normalize_clock {ρ : M} (hρ : ρ.PosSemidef) (hd : ρ.det ≠ 0) : 0 < ρ.det.re ∧ FourVelocity (normalize ρ) := by
  have h0 := Complex.le_def.1 hρ.det_nonneg
  have him : ρ.det = (ρ.det.re : ℂ) := Complex.ext rfl h0.2.symm
  have hpos : 0 < ρ.det.re := h0.1.lt_of_ne fun h => hd (by rw [him, ← h]; simp)
  have hs := Real.sqrt_pos.2 hpos
  have hdet : (normalize ρ).det = 1 := by
    rw [normalize, det_smul, Fintype.card_fin, him, ofReal_re, ← ofReal_pow, ← ofReal_mul, inv_pow, Real.sq_sqrt hpos.le,
      inv_mul_cancel₀ hpos.ne', ofReal_one]
  have hP : (normalize ρ).PosSemidef := hρ.smul (by exact_mod_cast (inv_pos.2 hs).le)
  refine ⟨hpos, ?_⟩
  obtain ⟨t, x, y, z, h⟩ := (isHermitian_iff _).1 hP.isHermitian
  have ht := hP.trace_nonneg
  rw [h, det_pos] at hdet
  rw [h, pos_eq, trace_fin_two_of, show (t : ℂ) + z + (t - z) = ((2 * t : ℝ) : ℂ) by push_cast; ring] at ht
  have ht' : 0 ≤ 2 * t := by exact_mod_cast ht
  have hd' : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1 := by exact_mod_cast hdet
  rw [h]
  exact pos_fourVelocity (lt_of_le_of_ne (by linarith) fun h => by rw [← h] at hd'; nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg z]) hd'

theorem normalize_smul {c : ℝ} (hc : 0 < c) (X : M) : normalize ((c : ℂ) • X) = normalize X := by
  have : (((c : ℂ) • X).det).re = c ^ 2 * X.det.re := by
    rw [det_smul, Fintype.card_fin, ← ofReal_pow, re_ofReal_mul]
  rw [normalize, this, Real.sqrt_mul (by positivity), Real.sqrt_sq hc.le, smul_smul, normalize, ← ofReal_mul]
  congr 2; field_simp

/-- For clocks `B R Bᴴ = R U⁻¹ R`, with the boost `B` from `U` to `R`. -/
theorem boost_twice {U R : M} (hU : FourVelocity U) (hR : FourVelocity R) : act (boost R U) R = R * U⁻¹ * R := by
  have hi : (U⁻¹)ᴴ = U⁻¹ := by rw [conjTranspose_nonsing_inv, hU.1.eq]
  have h : R * (boost R U)ᴴ = boost R U * R := by
    rw [boost, conjTranspose_smul, conjTranspose_add, conjTranspose_mul, hi, hR.1.eq, conjTranspose_one, mul_smul_comm,
      smul_mul_assoc, mul_add, add_mul, mul_assoc]
    simp
  rw [act, mul_assoc, h, ← mul_assoc, boost_sq hU hR]

/-- Proposition `prop:boost` (v): for a closure with `det ρ ≠ 0` and `R = ρ / √(det ρ)`, one step is `B ρ Bᴴ` up to a positive
factor, with the boost `B` from `U` to `R`, and it doubles the rapidity between the clock and the closure. -/
theorem gClock_doubles {U ρ : M} (hU : FourVelocity U) (hρ : ρ.PosSemidef) (hd : ρ.det ≠ 0) :
    FourVelocity (normalize ρ) ∧ (∃ c : ℝ, 0 < c ∧ gClock U ρ = (c : ℂ) • act (boost (normalize ρ) U) ρ) ∧
      rapidity (normalize (gClock U ρ)) U = 2 * rapidity (normalize ρ) U := by
  obtain ⟨hpos, hR⟩ := normalize_clock hρ hd
  set R := normalize ρ with hRd
  set s := √ρ.det.re with hs
  have hs0 : 0 < s := Real.sqrt_pos.2 hpos
  have hsc : (s : ℂ) ≠ 0 := by exact_mod_cast hs0.ne'
  have hρR : ρ = (s : ℂ) • R := by
    rw [hRd, normalize, smul_smul, ← hs, ← ofReal_mul, mul_inv_cancel₀ hs0.ne', ofReal_one, one_smul]
  obtain ⟨hc1, htr⟩ := clock_trace hU hR
  set t := coshRap R U with ht
  -- the trace of the square
  have hsq : (U⁻¹ * R * U⁻¹ * R).trace = ((2 * (2 * t ^ 2 - 1) : ℝ) : ℂ) := by
    have h1 := one_add_sq (det_quot hU hR)
    have h2 := congrArg trace h1
    rw [trace_smul, smul_eq_mul, mul_add, add_mul, add_mul, one_mul, mul_one, one_mul, trace_add, trace_add, trace_add, htr,
      trace_one, Fintype.card_fin] at h2
    have h3 : (U⁻¹ * R * U⁻¹ * R).trace = (R * U⁻¹ * (R * U⁻¹)).trace := by
      rw [show U⁻¹ * R * U⁻¹ * R = U⁻¹ * (R * U⁻¹ * R) by simp only [mul_assoc], trace_mul_comm]; simp only [mul_assoc]
    rw [h3]; push_cast at h2 ⊢; linear_combination h2
  have hw : 0 < 2 * t ^ 2 - 1 := by nlinarith
  have hstep : gClock U ρ = (((2 * t ^ 2 - 1)⁻¹ : ℝ) : ℂ) • act (boost R U) R := by
    have e1 : U⁻¹ * ρ * U⁻¹ * ρ = ((s : ℂ) * s) • (U⁻¹ * R * U⁻¹ * R) := by
      rw [hρR]; simp only [mul_smul_comm, smul_mul_assoc, smul_smul]
    have e2 : ρ * U⁻¹ * ρ = ((s : ℂ) * s) • (R * U⁻¹ * R) := by
      rw [hρR]; simp only [mul_smul_comm, smul_mul_assoc, smul_smul]
    have hwc : ((2 * t ^ 2 - 1 : ℝ) : ℂ) ≠ 0 := by exact_mod_cast hw.ne'
    rw [gClock, e1, e2, trace_smul, hsq, boost_twice hU hR, smul_smul]
    congr 1
    rw [ofReal_mul, ofReal_inv, smul_eq_mul]
    generalize ((2 * t ^ 2 - 1 : ℝ) : ℂ) = w at hwc
    push_cast; field_simp
  have hB : FourVelocity (act (boost R U) R) := act_clock (boost_det hU hR) hR
  have hN : normalize (gClock U ρ) = act (boost R U) R := by
    rw [hstep, normalize_smul (inv_pos.2 hw), normalize, hB.2.2]; simp
  refine ⟨hR, ⟨(2 * t ^ 2 - 1)⁻¹ * s⁻¹, by positivity, ?_⟩, ?_⟩
  · rw [hstep]
    conv_rhs => rw [hρR]
    simp only [act, mul_smul_comm, smul_mul_assoc, smul_smul]
    congr 1
    rw [← ofReal_mul]; congr 1; field_simp
  · have : coshRap (act (boost R U) R) U = Real.cosh (2 * rapidity R U) := by
      rw [Real.cosh_two_mul, Real.sinh_sq, rapidity, ← ht, Real.cosh_arcosh hc1, coshRap, boost_twice hU hR, trace_mul_comm,
        ← mul_assoc, ← mul_assoc, hsq, ofReal_re]; ring
    rw [hN, rapidity, this, Real.arcosh_cosh (mul_nonneg zero_le_two (cosh_rapidity hU hR).2)]


/-! ## The loop around three clocks -/

/-- The product of vectors `t² - x²`, polarized: `tr (X adj Y) / 2`. -/
noncomputable def minkProd (X Y : M) : ℝ := (X * Y.adjugate).trace.re / 2

theorem mink_comm (X Y : M) : minkProd X Y = minkProd Y X := by
  simp only [minkProd]; congr 2
  simp [adjugate_fin_two, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two]; ring

theorem mink_add_left (X Y Z : M) : minkProd (X + Y) Z = minkProd X Z + minkProd Y Z := by
  simp only [minkProd, add_mul, trace_add, add_re]; ring

theorem mink_smul_left (c : ℝ) (X Z : M) : minkProd (c • X) Z = c * minkProd X Z := by
  simp only [minkProd, smul_mul_assoc, trace_smul, Complex.smul_re, smul_eq_mul]; ring

theorem mink_add_right (X Y Z : M) : minkProd Z (X + Y) = minkProd Z X + minkProd Z Y := by
  rw [mink_comm, mink_add_left, mink_comm X, mink_comm Y]

theorem mink_smul_right (c : ℝ) (X Z : M) : minkProd Z (c • X) = c * minkProd Z X := by
  rw [mink_comm, mink_smul_left, mink_comm]

theorem minkProd_self (X : M) : minkProd X X = X.det.re := by
  rw [minkProd, mul_adjugate, trace_smul, trace_one, Fintype.card_fin, smul_eq_mul]; simp

theorem inv_eq_adjugate {U : M} (hU : U.det = 1) : U⁻¹ = U.adjugate := by
  rw [Matrix.inv_def, hU, Ring.inverse_one, one_smul]

theorem mink_clock {U₁ : M} (h : FourVelocity U₁) (U₂ : M) : minkProd U₂ U₁ = coshRap U₂ U₁ := by
  rw [minkProd, coshRap, inv_eq_adjugate h.2.2]

theorem coshRap_comm {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) : coshRap U₂ U₁ = coshRap U₁ U₂ := by
  rw [← mink_clock h₁, ← mink_clock h₂, mink_comm]

/-- Proposition `prop:boost` (iii): the boost back undoes the boost, `B₁₂ B₂₁ = 1`. -/
theorem boost_inverse {U₁ U₂ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) : boost U₁ U₂ * boost U₂ U₁ = 1 := by
  have hr : rapidity U₁ U₂ = rapidity U₂ U₁ := by rw [rapidity, rapidity, coshRap_comm h₁ h₂]
  have hX : (U₂ * U₁⁻¹).det = 1 := by rw [det_mul, h₂.2.2, det_inv_one h₁.2.2, one_mul]
  have hinv : U₁ * U₂⁻¹ * (U₂ * U₁⁻¹) = 1 := by
    rw [show U₁ * U₂⁻¹ * (U₂ * U₁⁻¹) = U₁ * (U₂⁻¹ * U₂) * U₁⁻¹ by simp only [mul_assoc],
      nonsing_inv_mul _ (unit_of_det h₂.2.2), mul_one, mul_nonsing_inv _ (unit_of_det h₁.2.2)]
  have e : boost U₁ U₂ * boost U₂ U₁ = U₁ * U₂⁻¹ * (boost U₂ U₁ * boost U₂ U₁) := by
    rw [boost, hr, boost, smul_mul_smul_comm, smul_mul_smul_comm, mul_smul_comm]
    congr 1
    have h : U₁ * U₂⁻¹ * (1 + U₂ * U₁⁻¹) = 1 + U₁ * U₂⁻¹ := by rw [mul_add, mul_one, hinv, add_comm]
    rw [← mul_assoc (U₁ * U₂⁻¹), h]
  rw [e, boost_sq h₁ h₂, hinv]

/-- The loop `B₁₃ B₃₂ B₂₁`. -/
noncomputable def loop (U₁ U₂ U₃ : M) : M := boost U₁ U₃ * boost U₃ U₂ * boost U₂ U₁

/-- Proposition `prop:boost` (iii): the loop has determinant 1 and leaves `U₁` unchanged. -/
theorem loop_clock {U₁ U₂ U₃ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃) :
    (loop U₁ U₂ U₃).det = 1 ∧ act (loop U₁ U₂ U₃) U₁ = U₁ := by
  refine ⟨by rw [loop, det_mul, det_mul, boost_det h₃ h₁, boost_det h₂ h₃, boost_det h₁ h₂]; simp, ?_⟩
  rw [loop, ← act_act, ← act_act, boost_clock h₁ h₂, boost_clock h₂ h₃, boost_clock h₃ h₁]

theorem loop_act {G : M} (hG : G.det = 1) (U₁ U₂ U₃ : M) :
    loop (act G U₁) (act G U₂) (act G U₃) = G * loop U₁ U₂ U₃ * G⁻¹ := by
  have h := nonsing_inv_mul _ (unit_of_det hG)
  rw [loop, boost_act hG, boost_act hG, boost_act hG, loop,
    show ∀ A B C : M, G * A * G⁻¹ * (G * B * G⁻¹) * (G * C * G⁻¹) = G * A * (G⁻¹ * G) * B * (G⁻¹ * G) * C * G⁻¹ from
      fun A B C => by simp only [mul_assoc], h]
  simp only [mul_one, mul_assoc]

/-! ### The area of a hyperbolic triangle -/

/-- The points of the geodesic triangle with the corners `U₁, U₂, U₃` on the unit hyperboloid: `U₁ + s U₂ + t U₃`, normalized, for
`s, t > 0`. -/
noncomputable def triPoint (U₁ U₂ U₃ : M) (s t : ℝ) : M := normalize (U₁ + s • U₂ + t • U₃)

/-- The area of the triangle: the integral of the area element `√(E G - F²)` of this parametrization, with the metric that the
unit hyperboloid has from `t² - x²`. The sign of the metric does not enter `E G - F²`. -/
noncomputable def triArea (U₁ U₂ U₃ : M) : ℝ :=
  ∫ s in Set.Ioi (0 : ℝ), ∫ t in Set.Ioi (0 : ℝ),
    √(minkProd (deriv (fun s => triPoint U₁ U₂ U₃ s t) s) (deriv (fun s => triPoint U₁ U₂ U₃ s t) s) *
        minkProd (deriv (fun t => triPoint U₁ U₂ U₃ s t) t) (deriv (fun t => triPoint U₁ U₂ U₃ s t) t) -
      minkProd (deriv (fun s => triPoint U₁ U₂ U₃ s t) s) (deriv (fun t => triPoint U₁ U₂ U₃ s t) t) ^ 2)

private theorem normalize_deriv {X₀ V : M} {s : ℝ} (hQ : 0 < minkProd (X₀ + s • V) (X₀ + s • V)) :
    deriv (fun s => normalize (X₀ + s • V)) s =
      (-(minkProd (X₀ + s • V) V) / (minkProd (X₀ + s • V) (X₀ + s • V) * √(minkProd (X₀ + s • V) (X₀ + s • V)))) • (X₀ + s • V) +
        (√(minkProd (X₀ + s • V) (X₀ + s • V)))⁻¹ • V := by
  have e : (fun s => normalize (X₀ + s • V)) = fun s : ℝ => (√(minkProd (X₀ + s • V) (X₀ + s • V)))⁻¹ • (X₀ + s • V) := by
    funext s; rw [normalize, ← minkProd_self, Complex.coe_smul]
  have hX : HasDerivAt (fun s : ℝ => X₀ + s • V) V s := by
    have := hasDerivAt_add (hasDerivAt_fixed X₀ s) (hasDerivAt_smul (hasDerivAt_id s) V)
    simpa using this
  have hq : HasDerivAt (fun s : ℝ => minkProd (X₀ + s • V) (X₀ + s • V)) (2 * minkProd (X₀ + s • V) V) s := by
    have e : (fun s : ℝ => minkProd (X₀ + s • V) (X₀ + s • V)) = fun s => minkProd X₀ X₀ + s * (2 * minkProd X₀ V) + s ^ 2 * minkProd V V := by
      funext s
      simp only [mink_add_left, mink_add_right, mink_smul_left, mink_smul_right, mink_comm V X₀]; ring
    rw [e]
    refine ((((hasDerivAt_id s).mul_const _).const_add _).add ((hasDerivAt_pow 2 s).mul_const _)).congr_deriv ?_
    simp only [mink_add_left, mink_smul_left]; push_cast; ring
  have hc := (hq.sqrt hQ.ne').inv (Real.sqrt_pos.2 hQ).ne'
  rw [e]
  have hs := Real.sq_sqrt hQ.le
  have hs0 := Real.sqrt_pos.2 hQ
  have h2 : HasDerivAt (fun s : ℝ => (√(minkProd (X₀ + s • V) (X₀ + s • V)))⁻¹ • (X₀ + s • V))
      ((√(minkProd (X₀ + s • V) (X₀ + s • V)))⁻¹ • V + (-(2 * minkProd (X₀ + s • V) V / (2 * √(minkProd (X₀ + s • V) (X₀ + s • V)))) /
        √(minkProd (X₀ + s • V) (X₀ + s • V)) ^ 2) • (X₀ + s • V)) s := by
    open scoped Matrix.Norms.Operator in exact hc.smul hX
  have h3 : deriv (fun s : ℝ => (√(minkProd (X₀ + s • V) (X₀ + s • V)))⁻¹ • (X₀ + s • V)) s =
      ((√(minkProd (X₀ + s • V) (X₀ + s • V)))⁻¹ • V + (-(2 * minkProd (X₀ + s • V) V / (2 * √(minkProd (X₀ + s • V) (X₀ + s • V)))) /
        √(minkProd (X₀ + s • V) (X₀ + s • V)) ^ 2) • (X₀ + s • V)) := by
    open scoped Matrix.Norms.Operator in exact h2.deriv
  rw [h3]
  rw [add_comm]
  congr 2
  rw [hs]; field_simp

private theorem elem_eq {x y z s t : ℝ} {U₁ U₂ U₃ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃)
    (hx : coshRap U₂ U₁ = x) (hy : coshRap U₃ U₁ = y) (hz : coshRap U₃ U₂ = z) (hs : 0 < s) (ht : 0 < t)
    (hD : 0 ≤ 1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2) :
    √(minkProd (deriv (fun s => triPoint U₁ U₂ U₃ s t) s) (deriv (fun s => triPoint U₁ U₂ U₃ s t) s) *
        minkProd (deriv (fun t => triPoint U₁ U₂ U₃ s t) t) (deriv (fun t => triPoint U₁ U₂ U₃ s t) t) -
      minkProd (deriv (fun s => triPoint U₁ U₂ U₃ s t) s) (deriv (fun t => triPoint U₁ U₂ U₃ s t) t) ^ 2) =
    √(1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2) *
      ((t ^ 2 + 2 * (y + s * z) * t + (1 + 2 * x * s + s ^ 2)) * √(t ^ 2 + 2 * (y + s * z) * t + (1 + 2 * x * s + s ^ 2)))⁻¹ := by
  have m11 : minkProd U₁ U₁ = 1 := by rw [minkProd_self, h₁.2.2, one_re]
  have m22 : minkProd U₂ U₂ = 1 := by rw [minkProd_self, h₂.2.2, one_re]
  have m33 : minkProd U₃ U₃ = 1 := by rw [minkProd_self, h₃.2.2, one_re]
  have m21 : minkProd U₂ U₁ = x := by rw [mink_clock h₁, hx]
  have m31 : minkProd U₃ U₁ = y := by rw [mink_clock h₁, hy]
  have m32 : minkProd U₃ U₂ = z := by rw [mink_clock h₂, hz]
  have m12 : minkProd U₁ U₂ = x := by rw [mink_comm, m21]
  have m13 : minkProd U₁ U₃ = y := by rw [mink_comm, m31]
  have m23 : minkProd U₂ U₃ = z := by rw [mink_comm, m32]
  have x1 : 1 ≤ x := hx ▸ (clock_trace h₁ h₂).1
  have y1 : 1 ≤ y := hy ▸ (clock_trace h₁ h₃).1
  have z1 : 1 ≤ z := hz ▸ (clock_trace h₂ h₃).1
  set X := U₁ + s • U₂ + t • U₃ with hX
  have hQ : minkProd X X = t ^ 2 + 2 * (y + s * z) * t + (1 + 2 * x * s + s ^ 2) := by
    simp only [hX, mink_add_left, mink_add_right, mink_smul_left, mink_smul_right, m11, m22, m33, m12, m13, m21, m23, m31, m32]; ring
  have hQ0 : 0 < minkProd X X := by rw [hQ]; positivity
  have hu : minkProd X U₂ = x + s + t * z := by
    simp only [hX, mink_add_left, mink_smul_left, m22, m12, m32]; ring
  have hv : minkProd X U₃ = y + s * z + t := by
    simp only [hX, mink_add_left, mink_smul_left, m33, m13, m23]; ring
  have d1 : deriv (fun s => triPoint U₁ U₂ U₃ s t) s = (-(minkProd X U₂) / (minkProd X X * √(minkProd X X))) • X + (√(minkProd X X))⁻¹ • U₂ := by
    have e : ∀ s : ℝ, U₁ + s • U₂ + t • U₃ = U₁ + t • U₃ + s • U₂ := fun s => by abel
    have e' : X = U₁ + t • U₃ + s • U₂ := e s
    simp only [triPoint, e]
    rw [e'] at hQ0 ⊢
    exact normalize_deriv hQ0
  have d2 : deriv (fun t => triPoint U₁ U₂ U₃ s t) t = (-(minkProd X U₃) / (minkProd X X * √(minkProd X X))) • X + (√(minkProd X X))⁻¹ • U₃ :=
    normalize_deriv hQ0
  rw [d1, d2]
  simp only [mink_add_left, mink_add_right, mink_smul_left, mink_smul_right, mink_comm U₂ X, mink_comm U₃ X, m22, m33, m23]
  have key : (x + s + t * z) ^ 2 + (y + s * z + t) ^ 2 - 2 * (x + s + t * z) * (y + s * z + t) * z + minkProd X X * (z ^ 2 - 1) =
      -(1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2) := by rw [hQ]; ring
  rw [hu, hv, ← hQ]
  generalize minkProd X X = Q at *
  have hr := Real.sq_sqrt hQ0.le
  have hr0 := Real.sqrt_pos.2 hQ0
  set r := √Q with hrd
  have hE : ∀ u : ℝ, -u / (Q * r) * (-u / (Q * r) * Q + r⁻¹ * u) + r⁻¹ * (-u / (Q * r) * u + r⁻¹ * 1) = (Q - u ^ 2) / Q ^ 2 := by
    intro u; rw [← hr]; field_simp; ring
  have hF : ∀ u v : ℝ, -v / (Q * r) * (-u / (Q * r) * Q + r⁻¹ * u) + r⁻¹ * (-u / (Q * r) * v + r⁻¹ * z) = (z * Q - u * v) / Q ^ 2 := by
    intro u v; rw [← hr]; field_simp; ring
  rw [hE, hE, hF]
  have hin : (Q - (x + s + t * z) ^ 2) / Q ^ 2 * ((Q - (y + s * z + t) ^ 2) / Q ^ 2) -
      ((z * Q - (x + s + t * z) * (y + s * z + t)) / Q ^ 2) ^ 2 =
      (1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2) * ((Q * r)⁻¹) ^ 2 := by
    rw [inv_pow, mul_pow, hr, ← neg_neg (1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2), ← key]
    field_simp; ring
  rw [hin, Real.sqrt_mul hD, Real.sqrt_sq (by positivity)]

private theorem inner_integral {β γ : ℝ} (hβ : 0 < β) (hγ : 0 < γ) :
    ∫ t in Set.Ioi (0 : ℝ), ((t ^ 2 + 2 * β * t + γ) * √(t ^ 2 + 2 * β * t + γ))⁻¹ = (√γ * (√γ + β))⁻¹ := by
  have hq : ∀ t : ℝ, 0 ≤ t → 0 < t ^ 2 + 2 * β * t + γ := fun t ht => by positivity
  have hd : ∀ t ∈ Set.Ici (0 : ℝ), HasDerivAt
      (fun t => -(t ^ 2 + 2 * β * t + γ + √(t ^ 2 + 2 * β * t + γ) * (t + β))⁻¹)
      ((t ^ 2 + 2 * β * t + γ) * √(t ^ 2 + 2 * β * t + γ))⁻¹ t := fun t ht => by
    have ht : 0 ≤ t := ht
    have h0 := hq t ht
    have h1 : HasDerivAt (fun t : ℝ => t ^ 2 + 2 * β * t + γ) (2 * (t + β)) t :=
      ((((hasDerivAt_pow 2 t).add ((hasDerivAt_id t).const_mul (2 * β))).add_const γ)).congr_deriv (by push_cast; ring)
    have h2 := h1.add ((h1.sqrt h0.ne').mul ((hasDerivAt_id t).add_const β))
    have hs := Real.sq_sqrt h0.le
    have hs0 := Real.sqrt_pos.2 h0
    have h3 := (h2.inv (by simp only [Pi.add_apply, Pi.mul_apply, id]; positivity)).neg
    refine h3.congr_deriv ?_
    simp only [Pi.add_apply, Pi.mul_apply, id]
    set r := √(t ^ 2 + 2 * β * t + γ) with hr
    rw [← hs]
    have : 0 < r + (t + β) := by positivity
    rw [show r ^ 2 + r * (t + β) = r * (r + (t + β)) by ring]
    field_simp; ring
  have hlim : Tendsto (fun t => -(t ^ 2 + 2 * β * t + γ + √(t ^ 2 + 2 * β * t + γ) * (t + β))⁻¹) atTop (𝓝 0) := by
    rw [← neg_zero]
    refine (tendsto_inv_atTop_zero.comp (tendsto_atTop_mono' _ ?_ (tendsto_id.const_mul_atTop (by positivity : 0 < 2 * β)))).neg
    filter_upwards [eventually_ge_atTop 0] with t ht
    have : 0 ≤ √(t ^ 2 + 2 * β * t + γ) * (t + β) := by positivity
    simp only [id]; nlinarith [sq_nonneg t]
  rw [MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonneg' hd (fun t ht => by have := hq t (le_of_lt ht); positivity) hlim]
  have hs := Real.sq_sqrt hγ.le
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_add, sub_neg_eq_add]
  congr 1; linear_combination -hs

private theorem outer_integral {x y z D : ℝ} (hx : 1 ≤ x) (hy : 1 ≤ y) (hz : 1 ≤ z) (hD : 0 < D)
    (hD2 : D ^ 2 = 1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2) :
    ∫ s in Set.Ioi (0 : ℝ), D * (√(1 + 2 * x * s + s ^ 2) * (√(1 + 2 * x * s + s ^ 2) + (y + s * z)))⁻¹ =
      2 * Real.arctan (D / (1 + x + y + z)) := by
  have hq : ∀ s : ℝ, 0 ≤ s → 0 < 1 + 2 * x * s + s ^ 2 := fun s hs => by positivity
  have hd : ∀ s ∈ Set.Ici (0 : ℝ), HasDerivAt
      (fun s => 2 * Real.arctan (((1 + z) * (s + √(1 + 2 * x * s + s ^ 2)) + (x + y)) / D))
      (D * (√(1 + 2 * x * s + s ^ 2) * (√(1 + 2 * x * s + s ^ 2) + (y + s * z)))⁻¹) s := fun s hs => by
    have hs : 0 ≤ s := hs
    have h0 := hq s hs
    have h1 : HasDerivAt (fun s : ℝ => 1 + 2 * x * s + s ^ 2) (2 * (s + x)) s :=
      ((((hasDerivAt_id s).const_mul (2 * x)).const_add 1).add (hasDerivAt_pow 2 s)).congr_deriv (by push_cast; ring)
    have h2 := ((((((hasDerivAt_id s).add (h1.sqrt h0.ne')).const_mul (1 + z)).add_const (x + y)).div_const D).arctan).const_mul 2
    have hs2 := Real.sq_sqrt h0.le
    have hs0 := Real.sqrt_pos.2 h0
    refine h2.congr_deriv ?_
    simp only [Pi.add_apply, id]
    set r := √(1 + 2 * x * s + s ^ 2) with hr
    have hA : 0 < r + (y + s * z) := by positivity
    have hw : 0 < s + r + x := by positivity
    have hden : D ^ 2 + ((1 + z) * (s + r) + (x + y)) ^ 2 = 2 * (1 + z) * (s + r + x) * (r + (y + s * z)) := by
      linear_combination hD2 + (z ^ 2 - 1) * hs2
    have e : 1 + (((1 + z) * (s + r) + (x + y)) / D) ^ 2 = 2 * (1 + z) * (s + r + x) * (r + (y + s * z)) / D ^ 2 := by
      rw [← hden]; field_simp
    rw [e]; field_simp; ring
  have hlim : Tendsto (fun s => 2 * Real.arctan (((1 + z) * (s + √(1 + 2 * x * s + s ^ 2)) + (x + y)) / D)) atTop (𝓝 (2 * (Real.pi / 2))) := by
    refine ((Real.tendsto_arctan_atTop.mono_right nhdsWithin_le_nhds).comp ?_).const_mul 2
    refine Tendsto.atTop_div_const hD (tendsto_atTop_mono' _ ?_ tendsto_id)
    filter_upwards [eventually_ge_atTop 0] with s hs
    have := Real.sqrt_nonneg (1 + 2 * x * s + s ^ 2)
    simp only [id]; nlinarith
  rw [MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonneg' hd (fun s hs => by
    have hs : 0 < s := hs
    have := hq s hs.le; positivity) hlim]
  have hS : 0 < D / (1 + x + y + z) := by positivity
  have := Real.arctan_inv_of_pos hS
  rw [inv_div] at this
  have e : ((1 + z) * (0 + √(1 + 2 * x * 0 + 0 ^ 2)) + (x + y)) / D = (1 + x + y + z) / D := by
    rw [show (1 : ℝ) + 2 * x * 0 + 0 ^ 2 = 1 by ring, Real.sqrt_one]; ring
  rw [e, this]; ring

theorem herm_adjugate (t : ℝ) (v : Fin 3 → ℝ) : (herm t v).adjugate = herm t (-v) := by
  rw [herm_eq, herm_eq, adjugate_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

theorem minkProd_herm (t s : ℝ) (v w : Fin 3 → ℝ) : minkProd (herm t v) (herm s w) = t * s - v ⬝ᵥ w := by
  rw [minkProd, herm_adjugate, herm_eq, herm_eq]
  simp [trace_fin_two, dotProduct, Fin.sum_univ_three]; ring

theorem exists_herm {X : M} (hX : X.IsHermitian) : ∃ (t : ℝ) (v : Fin 3 → ℝ), X = herm t v := by
  obtain ⟨t, x, y, z, h⟩ := (isHermitian_iff X).1 hX
  exact ⟨t, ![x, y, z], h⟩

/-- In a rest frame of `U₁`, in which the other clocks are `x + a·σ` and `y + b·σ`: the three products of the clocks, and
their Gram determinant, which is `|a × b|²`. -/
private theorem rest_data {U₁ U₂ U₃ L : M} (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃)
    (hL : L.det = 1) (hLU : L * Lᴴ = U₁) {x y : ℝ} {a b : Fin 3 → ℝ} (ha : act L⁻¹ U₂ = herm x a) (hb : act L⁻¹ U₃ = herm y b) :
    coshRap U₂ U₁ = x ∧ coshRap U₃ U₁ = y ∧ coshRap U₃ U₂ = x * y - a ⬝ᵥ b ∧
      a ⬝ᵥ a = x ^ 2 - 1 ∧ b ⬝ᵥ b = y ^ 2 - 1 ∧
      (a ⨯₃ b) ⬝ᵥ (a ⨯₃ b) = 1 + 2 * x * y * (x * y - a ⬝ᵥ b) - x ^ 2 - y ^ 2 - (x * y - a ⬝ᵥ b) ^ 2 := by
  have hi := det_inv_one hL
  have h1 : act L⁻¹ U₁ = 1 := by rw [← hLU, show L * Lᴴ = act L 1 by simp [act], act_inv_act hL]
  have h1' : (1 : M) = herm 1 0 := by simp [herm, pos]
  have c2 := act_clock hi h₂
  have c3 := act_clock hi h₃
  have ea : a ⬝ᵥ a = x ^ 2 - 1 := by
    have := minkProd_self (act L⁻¹ U₂)
    rw [c2.2.2, ha, minkProd_herm, one_re] at this; linarith
  have eb : b ⬝ᵥ b = y ^ 2 - 1 := by
    have := minkProd_self (act L⁻¹ U₃)
    rw [c3.2.2, hb, minkProd_herm, one_re] at this; linarith
  refine ⟨?_, ?_, ?_, ea, eb, ?_⟩
  · rw [← coshRap_act hi, h1, ← mink_clock one_fourVelocity, ha, h1', minkProd_herm]; simp
  · rw [← coshRap_act hi, h1, ← mink_clock one_fourVelocity, hb, h1', minkProd_herm]; simp
  · rw [← coshRap_act hi, ← mink_clock c2, ha, hb, minkProd_herm, dotProduct_comm]; ring
  · have : (a ⨯₃ b) ⬝ᵥ (a ⨯₃ b) = (a ⬝ᵥ a) * (b ⬝ᵥ b) - (a ⬝ᵥ b) ^ 2 := by
      simp [cross_apply, dotProduct, Fin.sum_univ_three]; ring
    rw [this, ea, eb]; ring

/-- The area of the triangle from the three products of the corners. -/
theorem triArea_eq {U₁ U₂ U₃ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃) :
    0 ≤ 1 + 2 * coshRap U₂ U₁ * coshRap U₃ U₁ * coshRap U₃ U₂ - coshRap U₂ U₁ ^ 2 - coshRap U₃ U₁ ^ 2 - coshRap U₃ U₂ ^ 2 ∧
    triArea U₁ U₂ U₃ = 2 * Real.arctan (√(1 + 2 * coshRap U₂ U₁ * coshRap U₃ U₁ * coshRap U₃ U₂ -
      coshRap U₂ U₁ ^ 2 - coshRap U₃ U₁ ^ 2 - coshRap U₃ U₂ ^ 2) / (1 + coshRap U₂ U₁ + coshRap U₃ U₁ + coshRap U₃ U₂)) := by
  have x1 := (clock_trace h₁ h₂).1
  have y1 := (clock_trace h₁ h₃).1
  have z1 := (clock_trace h₂ h₃).1
  have hD : 0 ≤ 1 + 2 * coshRap U₂ U₁ * coshRap U₃ U₁ * coshRap U₃ U₂ - coshRap U₂ U₁ ^ 2 - coshRap U₃ U₁ ^ 2 - coshRap U₃ U₂ ^ 2 := by
    obtain ⟨L, hL, -, -, e⟩ := exists_frame h₁
    have e : L * Lᴴ = U₁ := by simpa [act] using e
    obtain ⟨x, a, ha⟩ := exists_herm (act_clock (det_inv_one hL) h₂).1
    obtain ⟨y, b, hb⟩ := exists_herm (act_clock (det_inv_one hL) h₃).1
    obtain ⟨e1, e2, e3, -, -, e4⟩ := rest_data h₂ h₃ hL e ha hb
    rw [e1, e2, e3, ← e4]
    simp only [dotProduct, Fin.sum_univ_three]
    nlinarith [mul_self_nonneg ((a ⨯₃ b) 0), mul_self_nonneg ((a ⨯₃ b) 1), mul_self_nonneg ((a ⨯₃ b) 2)]
  refine ⟨hD, ?_⟩
  have step1 : triArea U₁ U₂ U₃ = ∫ s in Set.Ioi (0 : ℝ), √(1 + 2 * coshRap U₂ U₁ * coshRap U₃ U₁ * coshRap U₃ U₂ -
      coshRap U₂ U₁ ^ 2 - coshRap U₃ U₁ ^ 2 - coshRap U₃ U₂ ^ 2) * (√(1 + 2 * coshRap U₂ U₁ * s + s ^ 2) *
        (√(1 + 2 * coshRap U₂ U₁ * s + s ^ 2) + (coshRap U₃ U₁ + s * coshRap U₃ U₂)))⁻¹ := by
    refine MeasureTheory.setIntegral_congr_fun measurableSet_Ioi fun s hs => ?_
    have hs : 0 < s := hs
    refine (MeasureTheory.setIntegral_congr_fun measurableSet_Ioi fun t ht => elem_eq h₁ h₂ h₃ rfl rfl rfl hs ht hD).trans ?_
    rw [MeasureTheory.integral_const_mul, inner_integral (by positivity) (by positivity)]
  rw [step1]
  rcases hD.eq_or_lt with h0 | h0
  · rw [← h0]; simp
  · exact outer_integral x1 y1 z1 (Real.sqrt_pos.2 h0) (Real.sq_sqrt h0.le)

/-- The rotation by the angle `θ` about the unit vector `k`, right-handed (Rodrigues). -/
noncomputable def rotate (k : Fin 3 → ℝ) (θ : ℝ) (v : Fin 3 → ℝ) : Fin 3 → ℝ :=
  Real.cos θ • v + Real.sin θ • (k ⨯₃ v) + ((1 - Real.cos θ) * (k ⬝ᵥ v)) • k

/-- `cos (A/2) + h sin (A/2) k·σ` turns by the angle `-A` about `k`. -/
theorem act_rotation {k : Fin 3 → ℝ} (hk : IsUnitVec k) (A t : ℝ) (v : Fin 3 → ℝ) :
    act (((Real.cos (A / 2) : ℝ) : ℂ) • 1 + (I * ((Real.sin (A / 2) : ℝ) : ℂ)) • herm 0 k) (herm t v) = herm t (rotate k (-A) v) := by
  have hcs := Real.sin_sq_add_cos_sq (A / 2)
  have hc : Real.cos A = 2 * Real.cos (A / 2) ^ 2 - 1 := by rw [← Real.cos_two_mul]; congr 1; ring
  have hs : Real.sin A = 2 * Real.sin (A / 2) * Real.cos (A / 2) := by rw [← Real.sin_two_mul]; congr 1; ring
  simp only [rotate, Real.cos_neg, Real.sin_neg]
  generalize Real.cos A = C at *
  generalize Real.sin A = S at *
  generalize Real.cos (A / 2) = c at *
  generalize Real.sin (A / 2) = s at *
  have hs2 : s ^ 2 = 1 - c ^ 2 := by linarith
  have hk' : k 2 ^ 2 = 1 - k 0 ^ 2 - k 1 ^ 2 := by have := hk; simp only [IsUnitVec] at this; linarith
  simp only [act, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two, cross_apply, dotProduct, Fin.sum_univ_three] <;> (try simp [hc, hs, vecHead, vecTail]) <;> ring_nf <;>
    simp only [hs2, hk'] <;> ring_nf

/-- The loop in the rest frame of `U₁`. -/
private theorem loop_rest {U₂ U₃ : M} (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃) {x y : ℝ} {a b : Fin 3 → ℝ}
    (ha : U₂ = herm x a) (hb : U₃ = herm y b) :
    (1 + U₃⁻¹) * (1 + U₃ * U₂⁻¹) * (1 + U₂) =
      ((2 * (1 + x + y + (x * y - a ⬝ᵥ b)) : ℝ) : ℂ) • 1 + (I * 2) • herm 0 (a ⨯₃ b) := by
  have e : (1 + U₃⁻¹) * (1 + U₃ * U₂⁻¹) * (1 + U₂) = (1 + U₃⁻¹) * (1 + U₂) + (1 + U₃) * (1 + U₂⁻¹) := by
    have h3 := nonsing_inv_mul _ (unit_of_det h₃.2.2)
    have h2 := nonsing_inv_mul _ (unit_of_det h₂.2.2)
    calc _ = (1 + U₃⁻¹) * (1 + U₂) + (U₃ + U₃⁻¹ * U₃) * (U₂⁻¹ + U₂⁻¹ * U₂) := by noncomm_ring
      _ = _ := by rw [h3, h2, add_comm U₃, add_comm U₂⁻¹]
  rw [e, inv_eq_adjugate h₂.2.2, inv_eq_adjugate h₃.2.2, ha, hb, herm_adjugate, herm_adjugate]
  simp only [herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two, cross_apply, dotProduct, Fin.sum_univ_three] <;> ring

/-- The loop as `cos (A/2) + (h/…) (a × b)·σ` with the area `A`. -/
private theorem loop_eq {U₁ U₂ U₃ L : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃)
    (hL : L.det = 1) (hLU : L * Lᴴ = U₁) {x y : ℝ} {a b : Fin 3 → ℝ} (ha : act L⁻¹ U₂ = herm x a) (hb : act L⁻¹ U₃ = herm y b) :
    ∃ q : ℝ, 0 < q ∧ Real.sin (triArea U₁ U₂ U₃ / 2) = q * √((a ⨯₃ b) ⬝ᵥ (a ⨯₃ b)) ∧
      L⁻¹ * loop U₁ U₂ U₃ * L = ((Real.cos (triArea U₁ U₂ U₃ / 2) : ℝ) : ℂ) • 1 + (I * (q : ℂ)) • herm 0 (a ⨯₃ b) := by
  obtain ⟨e1, e2, e3, -, -, e4⟩ := rest_data h₂ h₃ hL hLU ha hb
  have x1 := e1 ▸ (clock_trace h₁ h₂).1
  have y1 := e2 ▸ (clock_trace h₁ h₃).1
  have z1 := e3 ▸ (clock_trace h₂ h₃).1
  obtain ⟨hD, hA⟩ := triArea_eq h₁ h₂ h₃
  rw [e1, e2, e3] at hA hD
  rw [← e4] at hA hD
  have hi := det_inv_one hL
  have h1 : act L⁻¹ U₁ = 1 := by rw [← hLU, show L * Lᴴ = act L 1 by simp [act], act_inv_act hL]
  have hloop : L⁻¹ * loop U₁ U₂ U₃ * L = loop 1 (act L⁻¹ U₂) (act L⁻¹ U₃) := by
    have := loop_act hi U₁ U₂ U₃
    rwa [h1, nonsing_inv_nonsing_inv _ (unit_of_det hL), eq_comm] at this
  have c2 := act_clock hi h₂
  have c3 := act_clock hi h₃
  have r1 : rapidity (act L⁻¹ U₂) 1 = Real.arcosh x := by rw [← h1, rapidity_act hi, rapidity, e1]
  have r2 : rapidity 1 (act L⁻¹ U₃) = Real.arcosh y := by
    rw [← h1, rapidity_act hi, rapidity, ← coshRap_comm h₁ h₃, e2]
  have r3 : rapidity (act L⁻¹ U₃) (act L⁻¹ U₂) = Real.arcosh (x * y - a ⬝ᵥ b) := by rw [rapidity_act hi, rapidity, e3]
  set z := x * y - a ⬝ᵥ b with hz
  set N := (a ⨯₃ b) ⬝ᵥ (a ⨯₃ b) with hN
  set q0 := (√(2 + 2 * y))⁻¹ * (√(2 + 2 * z))⁻¹ * (√(2 + 2 * x))⁻¹ with hq0
  have hq0p : 0 < q0 := by positivity
  have hS : 0 < 1 + x + y + z := by positivity
  have hq02 : q0 ^ 2 * (4 * ((1 + x + y + z) ^ 2 + N)) = 1 := by
    have hs : q0 ^ 2 = ((2 + 2 * y) * (2 + 2 * z) * (2 + 2 * x))⁻¹ := by
      rw [hq0, mul_pow, mul_pow, inv_pow, inv_pow, inv_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity),
        Real.sq_sqrt (by positivity), mul_inv, mul_inv]
    rw [hs, e4, show 4 * ((1 + x + y + z) ^ 2 + (1 + 2 * x * y * z - x ^ 2 - y ^ 2 - z ^ 2)) = (2 + 2 * y) * (2 + 2 * z) * (2 + 2 * x) by ring]
    exact inv_mul_cancel₀ (by positivity)
  have hroot : (√(1 + (√N / (1 + x + y + z)) ^ 2))⁻¹ = q0 * (2 * (1 + x + y + z)) := by
    have hW : (q0 * (2 * (1 + x + y + z))) ^ 2 * (1 + (√N / (1 + x + y + z)) ^ 2) = 1 := by
      rw [div_pow, Real.sq_sqrt hD]; field_simp; linear_combination hq02
    have hW' : 1 + (√N / (1 + x + y + z)) ^ 2 = ((q0 * (2 * (1 + x + y + z)))⁻¹) ^ 2 := by
      rw [inv_pow]; exact eq_inv_of_mul_eq_one_right hW
    rw [hW', Real.sqrt_sq (by positivity), inv_inv]
  have hhalf : triArea U₁ U₂ U₃ / 2 = Real.arctan (√N / (1 + x + y + z)) := by rw [hA]; ring
  refine ⟨q0 * 2, by positivity, ?_, ?_⟩
  · rw [hhalf, Real.sin_arctan, div_eq_mul_inv, hroot]; field_simp
  · rw [hhalf, Real.cos_arctan, one_div, hroot, hloop, loop, boost, boost, boost, r1, r2, r3, Real.cosh_arcosh x1,
      Real.cosh_arcosh y1, Real.cosh_arcosh z1, inv_one, mul_one, one_mul, smul_mul_smul_comm, smul_mul_smul_comm,
      loop_rest c2 c3 ha hb, ← hz, smul_add, smul_smul, smul_smul, ← ofReal_mul, ← ofReal_mul, ← hq0, ← ofReal_mul]
    congr 2
    push_cast; ring

/-- Proposition `prop:boost` (iii), the rotation. Let `L` be a rest frame of `U₁`, `L Lᴴ = U₁`, in which the other two clocks are `x + a·σ`
and `y + b·σ`. If the triangle is not degenerate, `a × b ≠ 0`, let `k` be the unit vector along `a × b`, about which the triangle
`U₁, U₂, U₃` is run through in the positive sense. The loop `B₁₃ B₃₂ B₂₁`, read in that frame, turns every vector about `k` by the
angle `-A`, where `A` is the area of the hyperbolic triangle, `0 < A < π`: by the area and against that sense. -/
theorem loop_rotation {U₁ U₂ U₃ L : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃)
    (hL : L.det = 1) (hLU : L * Lᴴ = U₁) {x y : ℝ} {a b : Fin 3 → ℝ} (ha : act L⁻¹ U₂ = herm x a) (hb : act L⁻¹ U₃ = herm y b)
    (hab : a ⨯₃ b ≠ 0) :
    0 < triArea U₁ U₂ U₃ ∧ triArea U₁ U₂ U₃ < Real.pi ∧
      ∃ (l : ℝ) (k : Fin 3 → ℝ), 0 < l ∧ IsUnitVec k ∧ a ⨯₃ b = l • k ∧
        ∀ (t : ℝ) (v : Fin 3 → ℝ), act (L⁻¹ * loop U₁ U₂ U₃ * L) (herm t v) = herm t (rotate k (-triArea U₁ U₂ U₃) v) := by
  obtain ⟨e1, e2, e3, -, -, e4⟩ := rest_data h₂ h₃ hL hLU ha hb
  have x1 := e1 ▸ (clock_trace h₁ h₂).1
  have y1 := e2 ▸ (clock_trace h₁ h₃).1
  have z1 := e3 ▸ (clock_trace h₂ h₃).1
  have hA := (triArea_eq h₁ h₂ h₃).2
  rw [e1, e2, e3, ← e4] at hA
  obtain ⟨q, hq, hsin, hloop⟩ := loop_eq h₁ h₂ h₃ hL hLU ha hb
  have hN : 0 < (a ⨯₃ b) ⬝ᵥ (a ⨯₃ b) := by
    refine lt_of_le_of_ne ?_ fun h => hab (dotProduct_self_eq_zero.1 h.symm)
    simp only [dotProduct]; exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hl := Real.sqrt_pos.2 hN
  have hl2 := Real.sq_sqrt hN.le
  set l := √((a ⨯₃ b) ⬝ᵥ (a ⨯₃ b)) with hld
  have hk : a ⨯₃ b = l • (l⁻¹ • (a ⨯₃ b)) := by rw [smul_smul, mul_inv_cancel₀ hl.ne', one_smul]
  have hku : IsUnitVec (l⁻¹ • (a ⨯₃ b)) := by
    rw [dotProduct, Fin.sum_univ_three] at hl2
    simp only [IsUnitVec, Pi.smul_apply, smul_eq_mul]
    field_simp; linear_combination -hl2
  refine ⟨?_, ?_, l, _, hl, hku, hk, fun t v => ?_⟩
  · rw [hA]
    have : 0 < Real.arctan (l / (1 + x + y + (x * y - a ⬝ᵥ b))) := by
      rw [← Real.arctan_zero]; exact Real.arctan_strictMono (by positivity)
    linarith
  · rw [hA]; linarith [Real.arctan_lt_pi_div_two (l / (1 + x + y + (x * y - a ⬝ᵥ b)))]
  · rw [← act_rotation hku, hloop, hsin]
    congr 2
    conv_lhs => rw [hk]
    have : ∀ (c : ℝ) (w : Fin 3 → ℝ), herm 0 (c • w) = (c : ℂ) • herm 0 w := fun c w => by
      rw [herm_eq, herm_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring
    rw [this l, smul_smul]; congr 1; push_cast; ring

/-- Proposition `prop:boost` (iii): the loop is 1 if the three clocks lie in one plane of dimension two through the origin, that is, if
they are linearly dependent over the real numbers. -/
theorem loop_plane {U₁ U₂ U₃ : M} (h₁ : FourVelocity U₁) (h₂ : FourVelocity U₂) (h₃ : FourVelocity U₃)
    (hd : ¬LinearIndependent ℝ ![U₁, U₂, U₃]) : loop U₁ U₂ U₃ = 1 := by
  obtain ⟨L, hL, -, -, e⟩ := exists_frame h₁
  have hLU : L * Lᴴ = U₁ := by simpa [act] using e
  obtain ⟨x, a, ha⟩ := exists_herm (act_clock (det_inv_one hL) h₂).1
  obtain ⟨y, b, hb⟩ := exists_herm (act_clock (det_inv_one hL) h₃).1
  obtain ⟨e1, e2, e3, -, -, e4⟩ := rest_data h₂ h₃ hL hLU ha hb
  obtain ⟨q, hq, hsin, hloop⟩ := loop_eq h₁ h₂ h₃ hL hLU ha hb
  have hA := (triArea_eq h₁ h₂ h₃).2
  rw [e1, e2, e3, ← e4] at hA
  rw [Fintype.not_linearIndependent_iff] at hd
  obtain ⟨c, hc, i, hi⟩ := hd
  simp only [Fin.sum_univ_three, cons_val] at hc
  have m11 : minkProd U₁ U₁ = 1 := by rw [minkProd_self, h₁.2.2, one_re]
  have m22 : minkProd U₂ U₂ = 1 := by rw [minkProd_self, h₂.2.2, one_re]
  have m33 : minkProd U₃ U₃ = 1 := by rw [minkProd_self, h₃.2.2, one_re]
  have m21 : minkProd U₂ U₁ = x := by rw [mink_clock h₁, e1]
  have m31 : minkProd U₃ U₁ = y := by rw [mink_clock h₁, e2]
  have m32 : minkProd U₃ U₂ = x * y - a ⬝ᵥ b := by rw [mink_clock h₂, e3]
  set z := x * y - a ⬝ᵥ b with hz
  have m0 : ∀ Z, minkProd (0 : M) Z = 0 := fun Z => by simp [minkProd]
  have E1 := congrArg (fun X => minkProd X U₁) hc
  have E2 := congrArg (fun X => minkProd X U₂) hc
  have E3 := congrArg (fun X => minkProd X U₃) hc
  simp only [mink_add_left, mink_smul_left, m0, m11, m22, m33, m21, m31, m32, mink_comm U₁ U₂, mink_comm U₁ U₃, mink_comm U₂ U₃] at E1 E2 E3
  have hN : (a ⨯₃ b) ⬝ᵥ (a ⨯₃ b) = 0 := by
    rw [e4]
    refine (mul_eq_zero.1 (?_ : _ * c i = 0)).resolve_right hi
    fin_cases i <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk]
    · linear_combination (1 - z ^ 2) * E1 + (y * z - x) * E2 + (x * z - y) * E3
    · linear_combination (y * z - x) * E1 + (1 - y ^ 2) * E2 + (x * y - z) * E3
    · linear_combination (x * z - y) * E1 + (x * y - z) * E2 + (1 - x ^ 2) * E3
  have hab : a ⨯₃ b = 0 := dotProduct_self_eq_zero.1 hN
  have hA0 : triArea U₁ U₂ U₃ = 0 := by rw [hA, hN]; simp
  have h0 : herm 0 (0 : Fin 3 → ℝ) = 0 := by simp [herm, pos]
  rw [hab, h0, hA0, smul_zero, add_zero, zero_div, Real.cos_zero, ofReal_one, one_smul] at hloop
  have hu := mul_nonsing_inv _ (unit_of_det hL)
  calc loop U₁ U₂ U₃ = (L * L⁻¹) * loop U₁ U₂ U₃ * (L * L⁻¹) := by rw [hu, one_mul, mul_one]
    _ = L * (L⁻¹ * loop U₁ U₂ U₃ * L) * L⁻¹ := by simp only [mul_assoc]
    _ = 1 := by rw [hloop, mul_one, hu]

end CausalDynamics
