import CausalDynamics.Solutions
import Mathlib.LinearAlgebra.Basis.Basic
import Mathlib.Analysis.Polynomial.Basic
import Mathlib.Topology.Algebra.Polynomial

/-! # Frames: bounded channels, rest frames, light-like sources, loops

Exclusion 1 (`thm:four`), the rest frame of a time-like source (`prop:rest`), the invariant of one source (`prop:orbit`),
light-like sources (`prop:null`), the closure relation under a change of frame (`prop:lab`), frames around a loop (`thm:loop`),
and the source form for tensors in every spacetime frame (text after `eq:cal`).
A change of frame is a matrix `G` with `G.det = 1`. -/

open Matrix Complex Custodes.BoostFlow

namespace CausalDynamics

/-- The definition of the paper: `n ≥ 2` requirements are a minimal conflict if no object satisfies all of them, and for each
requirement some object satisfies all the others. -/
def MinimalConflict {X : Type*} {n : ℕ} (R : Fin n → X → Prop) : Prop :=
  2 ≤ n ∧ (¬ ∃ x, ∀ i, R i x) ∧ ∀ i, ∃ x, ∀ j, j ≠ i → R j x

/-! ## Channels as coordinates -/

/-- The channels of a matrix in the units `1, e₁, e₂, e₃`. -/
noncomputable def chan (J : M) : Fin 4 → ℂ :=
  ![(J 0 0 + J 1 1) / 2, I * (J 0 1 + J 1 0) / 2, (J 1 0 - J 0 1) / 2, I * (J 0 0 - J 1 1) / 2]

theorem src_chan (J : M) : src (chan J) = J := by
  rw [src_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [chan]
  · linear_combination (-(J 0 0 - J 1 1) / 2) * I_sq
  · linear_combination (-(J 0 1 + J 1 0) / 2) * I_sq
  · linear_combination (-(J 0 1 + J 1 0) / 2) * I_sq
  · linear_combination ((J 0 0 - J 1 1) / 2) * I_sq

theorem chan_src (Z : Fin 4 → ℂ) : chan (src Z) = Z := src_injective (src_chan _)

/-- Channels and source determine each other linearly. -/
noncomputable def chanEquiv : M ≃ₗ[ℂ] (Fin 4 → ℂ) where
  toFun := chan
  invFun := src
  left_inv := src_chan
  right_inv := chan_src
  map_add' J K := by
    funext a
    fin_cases a <;> simp [chan] <;> ring
  map_smul' c J := by
    funext a
    fin_cases a <;> simp [chan] <;> ring

/-- The units `1, e₁, e₂, e₃` as a basis of the carrier. -/
noncomputable def eBasis : Module.Basis (Fin 4) ℂ M := Module.Basis.ofEquivFun chanEquiv

theorem eBasis_repr (J : M) (a : Fin 4) : eBasis.repr J a = chan J a := rfl

theorem eBasis_apply (a : Fin 4) : eBasis a = e a := by
  have h : eBasis a = src (Pi.single a 1) := by
    simp [eBasis, chanEquiv]
  rw [h, src, Finset.sum_eq_single a]
  · simp
  · intro b _ hb; simp [hb]
  · simp

/-! ## Exclusion 1 -/

/-- Upper and lower unipotent changes of frame. -/
def up (s : ℂ) : M := !![1, s; 0, 1]
/-- Lower unipotent change of frame. -/
def lo (s : ℂ) : M := !![1, 0; s, 1]

theorem det_up (s : ℂ) : (up s).det = 1 := by simp [up, det_fin_two_of]
theorem det_lo (s : ℂ) : (lo s).det = 1 := by simp [lo, det_fin_two_of]

/-- If the imaginary part of `α + s β` is bounded for all complex `s`, then `β = 0`. -/
theorem eq_zero_of_im_bounded {α β : ℂ} {C : ℝ} (h : ∀ s : ℂ, |(α + s * β).im| ≤ C) : β = 0 := by
  by_contra hb
  have hp : 0 < normSq β := normSq_pos.2 hb
  have h1 := h (I * (((C + |α.im| + 1) / normSq β : ℝ) : ℂ) * star β)
  have e1 : (α + I * (((C + |α.im| + 1) / normSq β : ℝ) : ℂ) * star β * β).im = α.im + (C + |α.im| + 1) := by
    have : I * (((C + |α.im| + 1) / normSq β : ℝ) : ℂ) * star β * β = I * ((C + |α.im| + 1 : ℝ) : ℂ) := by
      rw [mul_assoc, show star β * β = ((normSq β : ℝ) : ℂ) from normSq_eq_conj_mul_self.symm, mul_assoc, ← ofReal_mul,
        div_mul_cancel₀ _ hp.ne']
    rw [this, add_im, I_mul_im, ofReal_re]
  rw [e1] at h1
  have h2 := (abs_le.1 h1).2
  have h3 := neg_abs_le α.im
  linarith

/-- A linear readout whose imaginary part stays bounded in all frames vanishes on the source. -/
theorem readout_eq_zero (f : M →ₗ[ℂ] ℂ) (J : M) (C : ℝ) (h : ∀ G : M, G.det = 1 → |(f (G * J)).im| ≤ C) : f J = 0 := by
  have hu : ∀ G : M, G.det = 1 → f (!![0, 1; 0, 0] * (G * J)) = 0 := by
    intro G hG
    refine eq_zero_of_im_bounded (α := f (G * J)) (C := C) fun s => ?_
    have := h (up s * G) (by rw [det_mul, det_up, hG, one_mul])
    have e1 : up s * G * J = G * J + s • (!![0, 1; 0, 0] * (G * J)) := by
      have : up s = 1 + s • !![0, 1; 0, 0] := by
        ext i j; fin_cases i <;> fin_cases j <;> simp [up]
      rw [this, Matrix.mul_assoc, Matrix.add_mul, Matrix.one_mul, Matrix.smul_mul]
    rwa [e1, map_add, map_smul, smul_eq_mul] at this
  have hl : ∀ G : M, G.det = 1 → f (!![0, 0; 1, 0] * (G * J)) = 0 := by
    intro G hG
    refine eq_zero_of_im_bounded (α := f (G * J)) (C := C) fun s => ?_
    have := h (lo s * G) (by rw [det_mul, det_lo, hG, one_mul])
    have e1 : lo s * G * J = G * J + s • (!![0, 0; 1, 0] * (G * J)) := by
      have : lo s = 1 + s • !![0, 0; 1, 0] := by
        ext i j; fin_cases i <;> fin_cases j <;> simp [lo]
      rw [this, Matrix.mul_assoc, Matrix.add_mul, Matrix.one_mul, Matrix.smul_mul]
    rwa [e1, map_add, map_smul, smul_eq_mul] at this
  have e : J = (!![0, 1; 0, 0] * (lo 1 * J) - !![0, 1; 0, 0] * (1 * J)) +
      (!![0, 0; 1, 0] * (up 1 * J) - !![0, 0; 1, 0] * (1 * J)) := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [up, lo, vecMul, dotProduct, Fin.sum_univ_two]
  rw [e, map_add, map_sub, map_sub, hu _ (det_lo 1), hu _ det_one, hl _ (det_up 1), hl _ det_one]
  simp

/-- A set of sources together with the units in which each source is read. -/
structure Reading where
  /-- The set of sources. -/
  S : Set M
  /-- The units used at a source. -/
  units : M → Module.Basis (Fin 4) ℂ M

namespace Reading

/-- The channels of `J`: its coordinates in the units used at `J`. -/
noncomputable def channels (R : Reading) (J : M) (a : Fin 4) : ℂ := (R.units J).repr J a

/-- Requirement (a): there is a source other than 0. -/
def HasNonzero (R : Reading) : Prop := ∃ J ∈ R.S, J ≠ 0
/-- Requirement (b): the imaginary parts of the channels are bounded. -/
def ImBounded (R : Reading) : Prop := ∃ C : ℝ, ∀ J ∈ R.S, ∀ a, |(R.channels J a).im| ≤ C
/-- Requirement (c): the channels are the coordinates in the one fixed basis `1, e₁, e₂, e₃`. -/
def FixedUnits (R : Reading) : Prop := ∀ J ∈ R.S, R.units J = eBasis
/-- Requirement (d): every change of frame takes sources to sources. -/
def FrameClosed (R : Reading) : Prop := ∀ J ∈ R.S, ∀ G : M, G.det = 1 → G * J ∈ R.S

/-- The four requirements of Theorem `thm:four`, in the order (a), (b), (c), (d). -/
def four : Fin 4 → Reading → Prop := ![HasNonzero, ImBounded, FixedUnits, FrameClosed]

end Reading

/-- Theorem `thm:four`, the conflict, for any one fixed basis `b` in the place of `1, e₁, e₂, e₃`: requirements (a), (b), (d)
cannot hold together if all sources are read in `b`. -/
theorem four_conflict (b : Module.Basis (Fin 4) ℂ M) (R : Reading) (hc : ∀ J ∈ R.S, R.units J = b) (ha : R.HasNonzero)
    (hb : R.ImBounded) (hd : R.FrameClosed) : False := by
  obtain ⟨J, hJ, h0⟩ := ha
  obtain ⟨C, hC⟩ := hb
  apply h0
  apply b.ext_elem
  intro a
  rw [map_zero, Finsupp.zero_apply]
  refine readout_eq_zero (Finsupp.lapply a ∘ₗ b.repr.toLinearMap) J C fun G hG => ?_
  have h1 := hC _ (hd J hJ G hG) a
  rwa [Reading.channels, hc _ (hd J hJ G hG)] at h1

/-- Left multiplication by an invertible matrix. -/
noncomputable def leftMul (G : M) (hG : IsUnit G.det) : M ≃ₗ[ℂ] M where
  toFun X := G * X
  invFun X := G⁻¹ * X
  left_inv X := by simp [nonsing_inv_mul_cancel_left _ _ hG]
  right_inv X := by simp [mul_nonsing_inv_cancel_left _ _ hG]
  map_add' X Y := Matrix.mul_add _ _ _
  map_smul' c X := Matrix.mul_smul _ _ _

open Classical in
/-- The units `G, G e₁, G e₂, G e₃` that turn with the source `G`. -/
noncomputable def turningUnits (G : M) : Module.Basis (Fin 4) ℂ M :=
  if h : IsUnit G.det then eBasis.map (leftMul G h) else eBasis

/-- The units of `turningUnits` are `G e_I`. -/
theorem turningUnits_apply {G : M} (hG : G.det = 1) (a : Fin 4) : turningUnits G a = G * e a := by
  have h : IsUnit G.det := by rw [hG]; exact isUnit_one
  rw [turningUnits, dite_eq_left h, Module.Basis.map_apply, eBasis_apply]
  rfl

/-- The sources with `∑ |Z_I|² ≤ r²`. -/
def ball (r : ℝ) : Set M := {J | ∑ a, ‖chan J a‖ ^ 2 ≤ r ^ 2}

theorem ball_three {r : ℝ} (hr : 0 < r) :
    let R : Reading := ⟨ball r, fun _ => eBasis⟩
    R.HasNonzero ∧ R.ImBounded ∧ R.FixedUnits := by
  refine ⟨⟨src ![r, 0, 0, 0], ?_, ?_⟩, ⟨r, fun J hJ a => ?_⟩, fun _ _ => rfl⟩
  · simp [ball, chan_src, Fin.sum_univ_four]
  · intro h
    have h1 := congrArg chan h
    rw [chan_src] at h1
    have h2 := congrFun h1 0
    simp [chan, hr.ne'] at h2
  · show |(chan J a).im| ≤ r
    refine (abs_im_le_norm _).trans (abs_le_of_sq_le_sq' ?_ hr.le).2
    exact (Finset.single_le_sum (f := fun a => ‖chan J a‖ ^ 2) (fun _ _ => by positivity) (Finset.mem_univ a)).trans hJ

/-- Theorem `thm:four`: the requirements (a) a source other than 0, (b) bounded imaginary parts of the channels, (c) one fixed
channel basis `1, e₁, e₂, e₃`, (d) every change of frame takes sources to sources, are a minimal conflict: no set of sources,
read in units that may depend on the source, meets all four, and each three can be met together. -/
theorem four_minimal_conflict : MinimalConflict Reading.four := by
  refine ⟨by norm_num, ?_, ?_⟩
  · rintro ⟨R, h⟩
    exact four_conflict eBasis R (h 2) (h 0) (h 1) (h 3)
  · intro i
    fin_cases i
    · refine ⟨⟨{0}, fun _ => eBasis⟩, fun j hj => ?_⟩
      fin_cases j
      · exact absurd rfl hj
      · refine ⟨0, fun J hJ a => ?_⟩
        rw [Set.mem_singleton_iff.1 hJ]
        simp [Reading.channels]
      · exact fun _ _ => rfl
      · intro J hJ G _
        rw [Set.mem_singleton_iff.1 hJ, Matrix.mul_zero]
        exact Set.mem_singleton _
    · refine ⟨⟨Set.univ, fun _ => eBasis⟩, fun j hj => ?_⟩
      fin_cases j
      · exact ⟨1, Set.mem_univ _, one_ne_zero⟩
      · exact absurd rfl hj
      · exact fun _ _ => rfl
      · exact fun _ _ _ _ => Set.mem_univ _
    · refine ⟨⟨{G | G.det = 1}, turningUnits⟩, fun j hj => ?_⟩
      fin_cases j
      · exact ⟨1, det_one, one_ne_zero⟩
      · refine ⟨0, fun J hJ a => ?_⟩
        have h : IsUnit J.det := by rw [show J.det = 1 from hJ]; exact isUnit_one
        have e1 : (turningUnits J).repr J a = chan 1 a := by
          rw [turningUnits, dite_eq_left h, Module.Basis.map_repr, LinearEquiv.trans_apply]
          have : (leftMul J h).symm J = 1 := nonsing_inv_mul _ h
          rw [this, eBasis_repr]
        rw [Reading.channels, e1]
        fin_cases a <;> simp [chan]
      · exact absurd rfl hj
      · intro J hJ G hG
        show (G * J).det = 1
        rw [det_mul, hG, show J.det = 1 from hJ, one_mul]
    · obtain ⟨h1, h2, h3⟩ := ball_three one_pos
      refine ⟨⟨ball 1, fun _ => eBasis⟩, fun j hj => ?_⟩
      fin_cases j
      · exact h1
      · exact h2
      · exact h3
      · exact absurd rfl hj

/-- Text after `thm:four`: a source other than 0 cannot have the source form in the fixed units `1, e₁, e₂, e₃` in every frame,
for costs of either sign that may depend on the frame. -/
theorem source_form_not_in_every_frame {τE hb ε : ℝ} (hε : ε = 1 ∨ ε = -1) {J : M} (hJ : J ≠ 0) :
    ¬ ∀ G : M, G.det = 1 → ∀ a, ∃ H : ℝ, Channel τE hb ε H (chan (G * J) a) := by
  intro h
  refine four_conflict eBasis ⟨{K | ∃ G : M, G.det = 1 ∧ K = G * J}, fun _ => eBasis⟩ (fun _ _ => rfl)
    ⟨J, ⟨1, det_one, (Matrix.one_mul J).symm⟩, hJ⟩ ⟨1, ?_⟩ ?_
  · rintro _ ⟨G, hG, rfl⟩ a
    obtain ⟨H, hH⟩ := h G hG a
    exact hH.abs_im_le hε
  · rintro _ ⟨G, hG, rfl⟩ G' hG'
    exact ⟨G' * G, by rw [det_mul, hG, hG', one_mul], (Matrix.mul_assoc _ _ _).symm⟩

/-! ## The rest frame -/

/-- The closure in terms of `Z_I = x_I + h y_I`: the time part is `∑ |Z_I|²` and the space part is
`2 (x₀ y - y₀ x + x × y)` (proof of `prop:rest`). -/
theorem rho_src (Z : Fin 4 → ℂ) :
    rho (src Z) = herm (∑ a, ‖Z a‖ ^ 2)
      ![2 * ((Z 0).re * (Z 1).im - (Z 0).im * (Z 1).re + ((Z 2).re * (Z 3).im - (Z 3).re * (Z 2).im)),
        2 * ((Z 0).re * (Z 2).im - (Z 0).im * (Z 2).re + ((Z 3).re * (Z 1).im - (Z 1).re * (Z 3).im)),
        2 * ((Z 0).re * (Z 3).im - (Z 0).im * (Z 3).re + ((Z 1).re * (Z 2).im - (Z 2).re * (Z 1).im))] := by
  rw [rho, src_eq, herm_eq]
  simp only [Complex.sq_norm, normSq_apply, Fin.sum_univ_four]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;> constructor <;> ring

/-- Multiplication from the left by a unitary matrix, so in particular by an element of `SU(2)`, maps the ball into itself. -/
theorem ball_unitary {r : ℝ} {J V : M} (hV : Vᴴ * V = 1) (hJ : J ∈ ball r) : V * J ∈ ball r := by
  have h : ∀ K : M, (rho K).trace = ((2 * ∑ a, ‖chan K a‖ ^ 2 : ℝ) : ℂ) := by
    intro K
    conv_lhs => rw [← src_chan K, rho_src, herm_eq]
    rw [trace_fin_two_of]
    push_cast
    ring
  have h1 : (rho (V * J)).trace = (rho J).trace := by
    rw [rho_mul, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hV, Matrix.one_mul]
  rw [h, h, ofReal_inj] at h1
  have h2 : ∑ a, ‖chan (V * J) a‖ ^ 2 = ∑ a, ‖chan J a‖ ^ 2 := by linarith
  show ∑ a, ‖chan (V * J) a‖ ^ 2 ≤ r ^ 2
  rw [h2]
  exact hJ

/-- The ball is not preserved by all changes of frame. -/
theorem ball_not_frameClosed {r : ℝ} (hr : 0 < r) : ¬ ∀ J ∈ ball r, ∀ G : M, G.det = 1 → G * J ∈ ball r := by
  intro h
  obtain ⟨h1, h2, h3⟩ := ball_three hr
  exact four_conflict eBasis _ h3 h1 h2 h

/-- The clock `J Jᴴ / |det J|` of a time-like source. -/
noncomputable def clockOf (J : M) : M := ((‖J.det‖⁻¹ : ℝ) : ℂ) • rho J

/-- Proposition `prop:rest`, first part: if `det J ≠ 0`, then `U = J Jᴴ / |det J|` is Hermitian, positive and of determinant 1. -/
theorem clockOf_fourVelocity {J : M} (hJ : J.det ≠ 0) : FourVelocity (clockOf J) := by
  have hn : 0 < ‖J.det‖⁻¹ := inv_pos.2 (norm_pos_iff.2 hJ)
  refine ⟨?_, ?_, ?_⟩
  · rw [Matrix.IsHermitian, clockOf, conjTranspose_smul, (rho_isHermitian J).eq]
    simp
  · intro v hv
    have hw : Jᴴ *ᵥ v ≠ 0 := by
      intro h0
      refine hv (Matrix.eq_zero_of_mulVec_eq_zero (M := Jᴴ) ?_ h0)
      rw [det_conjTranspose]
      exact star_ne_zero.2 hJ
    have e1 : star v ⬝ᵥ (clockOf J *ᵥ v) = ((‖J.det‖⁻¹ : ℝ) : ℂ) * (star (Jᴴ *ᵥ v) ⬝ᵥ (Jᴴ *ᵥ v)) := by
      rw [clockOf, smul_mulVec, dotProduct_smul, smul_eq_mul, rho, ← mulVec_mulVec, star_mulVec, conjTranspose_conjTranspose,
        dotProduct_mulVec]
    have h2 : 0 < (star (Jᴴ *ᵥ v) ⬝ᵥ (Jᴴ *ᵥ v)).re := by
      have e2 : (star (Jᴴ *ᵥ v) ⬝ᵥ (Jᴴ *ᵥ v)).re = normSq ((Jᴴ *ᵥ v) 0) + normSq ((Jᴴ *ᵥ v) 1) := by
        simp only [dotProduct, Fin.sum_univ_two, Pi.star_apply, add_re, normSq_apply, mul_re, star_def, conj_re, conj_im]
        ring
      rw [e2]
      by_contra hcon
      have p0 := normSq_nonneg ((Jᴴ *ᵥ v) 0)
      have p1 := normSq_nonneg ((Jᴴ *ᵥ v) 1)
      have z0 : normSq ((Jᴴ *ᵥ v) 0) = 0 := by linarith
      have z1 : normSq ((Jᴴ *ᵥ v) 1) = 0 := by linarith
      apply hw
      funext i
      fin_cases i
      · exact normSq_eq_zero.1 z0
      · exact normSq_eq_zero.1 z1
    rw [e1, re_ofReal_mul]
    exact mul_pos hn h2
  · have hd : J.det * star J.det = ((‖J.det‖ ^ 2 : ℝ) : ℂ) := by
      rw [Complex.sq_norm]; exact mul_conj _
    rw [clockOf, det_smul, rho, det_mul, det_conjTranspose, hd, Fintype.card_fin, ← ofReal_pow, ← ofReal_mul, ← mul_pow,
      inv_mul_cancel₀ (norm_ne_zero_iff.2 hJ)]
    simp

/-- Proposition `prop:rest`, second part: `U ↦ G U Gᴴ` under a change of frame. -/
theorem clockOf_mul {G : M} (hG : G.det = 1) (J : M) : clockOf (G * J) = G * clockOf J * Gᴴ := by
  rw [clockOf, clockOf, det_mul, hG, one_mul, rho_mul, Matrix.mul_smul, Matrix.smul_mul]

/-- There is a frame with `U = 1` for every source with `det J ≠ 0`. -/
theorem exists_rest_frame {J : M} (hJ : J.det ≠ 0) : ∃ G : M, G.det = 1 ∧ clockOf (G * J) = 1 := by
  obtain ⟨c, hc⟩ : ∃ c : ℂ, c ^ 2 = J.det :=
    ⟨Complex.exp (Complex.log J.det / 2), by
      rw [← Complex.exp_nat_mul, Nat.cast_ofNat, mul_div_cancel₀ _ (two_ne_zero' ℂ), Complex.exp_log hJ]⟩
  have hu : IsUnit J.det := isUnit_iff_ne_zero.2 hJ
  have e1 : (c • J⁻¹).det = 1 := by
    rw [det_smul, det_nonsing_inv, Fintype.card_fin, hc, Ring.mul_inverse_cancel _ hu]
  refine ⟨c • J⁻¹, e1, ?_⟩
  have hd : ‖J.det‖ = ‖c‖ ^ 2 := by rw [← hc, norm_pow]
  have hc0 : c ≠ 0 := by rintro rfl; exact hJ (by rw [← hc]; simp)
  have hcc : c * star c = ((‖c‖ ^ 2 : ℝ) : ℂ) := by rw [Complex.sq_norm]; exact mul_conj _
  rw [clockOf, det_mul, e1, one_mul, Matrix.smul_mul, nonsing_inv_mul _ hu, rho, conjTranspose_smul, conjTranspose_one,
    smul_mul_smul_comm, Matrix.one_mul, hcc, smul_smul, hd, ← ofReal_mul, inv_mul_cancel₀ (by positivity)]
  simp

/-- Proposition `prop:rest`, the converse: channels `Z_I = r e^{h φ} q_I` with a real unit vector `q` and a number `r ≠ 0`
have `U = 1`. -/
theorem clockOf_eq_one_of_common_phase {r φ : ℝ} (hr : r ≠ 0) {q : Fin 4 → ℝ} (hq : ∑ a, q a ^ 2 = 1) :
    clockOf (src fun a => r * Complex.exp (I * φ) * q a) = 1 := by
  have h1 : src (fun a => r * Complex.exp (I * φ) * q a) = ((r : ℂ) * Complex.exp (I * φ)) • src fun a => (q a : ℂ) := by
    simp only [src, Finset.smul_sum, smul_smul]
  have h2 : rho (src fun a => (q a : ℂ)) = 1 := by
    rw [rho_src]
    simp only [norm_real, Real.norm_eq_abs, sq_abs, hq, ofReal_im, mul_zero, zero_mul, sub_zero, add_zero]
    rw [herm_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp
  have h3 : (src fun a => (q a : ℂ)).det = 1 := by
    rw [det_src]
    rw [Fin.sum_univ_four] at hq
    exact_mod_cast hq
  set c : ℂ := (r : ℂ) * Complex.exp (I * φ) with hc
  have hcn : ‖c‖ ^ 2 = r ^ 2 := by
    rw [hc, norm_mul, norm_exp_I_mul, mul_one, norm_real, Real.norm_eq_abs, sq_abs]
  have hcc : c * star c = ((‖c‖ ^ 2 : ℝ) : ℂ) := by rw [Complex.sq_norm]; exact mul_conj _
  rw [h1, clockOf, det_smul, h3, mul_one, Fintype.card_fin, norm_pow, hcn, rho, conjTranspose_smul, smul_mul_smul_comm]
  rw [rho] at h2
  rw [h2, hcc, hcn, smul_smul, ← ofReal_mul, inv_mul_cancel₀ (pow_ne_zero 2 hr)]
  simp

/-- Proposition `prop:rest`, the channels at rest: for `det J ≠ 0`, `U = 1` holds exactly if the four channels share one phase up
to sign, `Z_I = r e^{h φ} q_I` with `r = √|det J|` and a real unit vector `q`. -/
theorem clockOf_eq_one_iff {Z : Fin 4 → ℂ} (hJ : (src Z).det ≠ 0) :
    clockOf (src Z) = 1 ↔ ∃ (φ : ℝ) (q : Fin 4 → ℝ), ∑ a, q a ^ 2 = 1 ∧
      ∀ a, Z a = (√‖(src Z).det‖ : ℝ) * Complex.exp (I * φ) * q a := by
  constructor
  · intro h
    set d := (src Z).det with hd
    have hn : (‖d‖ : ℂ) ≠ 0 := by exact_mod_cast norm_ne_zero_iff.2 hJ
    have h1 : src Z * (src Z)ᴴ = (‖d‖ : ℂ) • (1 : M) := by
      rw [← h, clockOf, smul_smul, ← hd, ofReal_inv, mul_inv_cancel₀ hn, one_smul]; rfl
    have h2 : d • (src Z)ᴴ = (‖d‖ : ℂ) • adjugate (src Z) := by
      have := congrArg (fun X => adjugate (src Z) * X) h1
      simpa [← Matrix.mul_assoc, adjugate_mul, ← hd] using this
    rw [src_eq, adjugate_fin_two_of] at h2
    have h00 := congrFun (congrFun h2 0) 0
    have h01 := congrFun (congrFun h2 0) 1
    have h10 := congrFun (congrFun h2 1) 0
    have h11 := congrFun (congrFun h2 1) 1
    simp at h00 h01 h10 h11
    have hreal : ∀ a, d * star (Z a) = ‖d‖ * Z a := by
      intro a
      fin_cases a
      · show d * star (Z 0) = ‖d‖ * Z 0
        simp only [star_def]
        linear_combination (h00 + h11) / 2
      · show d * star (Z 1) = ‖d‖ * Z 1
        simp only [star_def]
        linear_combination (-I / 2) * (h01 + h10) + (d * (starRingEnd ℂ) (Z 1) - ‖d‖ * Z 1) * I_sq
      · show d * star (Z 2) = ‖d‖ * Z 2
        simp only [star_def]
        linear_combination (h01 - h10) / 2
      · show d * star (Z 3) = ‖d‖ * Z 3
        simp only [star_def]
        linear_combination (-I / 2) * (h00 - h11) + (d * (starRingEnd ℂ) (Z 3) - ‖d‖ * Z 3) * I_sq
    set r : ℝ := √‖d‖ with hr
    have hr0 : 0 < r := Real.sqrt_pos.2 (norm_pos_iff.2 hJ)
    have hr2 : r ^ 2 = ‖d‖ := Real.sq_sqrt (norm_nonneg _)
    set u : ℂ := Complex.exp (I * (arg d / 2 : ℝ)) with hu
    have hun : ‖u‖ = 1 := norm_exp_I_mul _
    have hu0 : u ≠ 0 := Complex.exp_ne_zero _
    have huc : u * star u = 1 := by
      rw [show u * star u = ((normSq u : ℝ) : ℂ) from mul_conj _, ← Complex.sq_norm, hun]; simp
    have hdu : d = ‖d‖ * u ^ 2 := by
      conv_lhs => rw [← Complex.norm_mul_exp_arg_mul_I d]
      rw [hu, ← Complex.exp_nat_mul]
      congr 2
      push_cast
      ring
    have hrc : (r : ℂ) ≠ 0 := by exact_mod_cast hr0.ne'
    -- the channels, divided by the common factor, are real
    have hq : ∀ a, star (star u * Z a) = star u * Z a := by
      intro a
      have e1 : u ^ 2 * star (Z a) = Z a := by
        apply mul_left_cancel₀ hn
        rw [← hreal a]
        conv_rhs => rw [hdu]
        ring
      rw [star_mul', star_star]
      calc u * star (Z a) = (u * star u) * (u * star (Z a)) := by rw [huc, one_mul]
        _ = star u * (u ^ 2 * star (Z a)) := by ring
        _ = _ := by rw [e1]
    have hZ : ∀ a, Z a = r * u * ((star u * Z a).re / r : ℝ) := by
      intro a
      have e1 : (((star u * Z a).re : ℝ) : ℂ) = star u * Z a := conj_eq_iff_re.1 (hq a)
      rw [ofReal_div, e1]
      field_simp
      calc Z a = (u * star u) * Z a := by rw [huc, one_mul]
        _ = _ := by ring
    refine ⟨arg d / 2, fun a => (star u * Z a).re / r, ?_, hZ⟩
    have hs : d = r ^ 2 * u ^ 2 * ((∑ a, ((star u * Z a).re / r) ^ 2 : ℝ) : ℂ) := by
      have : d = Z 0 ^ 2 + Z 1 ^ 2 + Z 2 ^ 2 + Z 3 ^ 2 := by rw [hd, det_src]
      rw [this, Fin.sum_univ_four]
      push_cast
      have h0 := hZ 0
      have h1 := hZ 1
      have h2 := hZ 2
      have h3 := hZ 3
      push_cast at h0 h1 h2 h3
      conv_lhs => rw [h0, h1, h2, h3]
      ring
    have hs2 : (r : ℂ) ^ 2 * u ^ 2 = d := by rw [← ofReal_pow, hr2]; exact hdu.symm
    rw [hs2] at hs
    have h5 : ((∑ a, ((star u * Z a).re / r) ^ 2 : ℝ) : ℂ) = 1 := by
      apply mul_left_cancel₀ (show d ≠ 0 from hJ)
      rw [← hs, mul_one]
    exact_mod_cast h5
  · rintro ⟨φ, q, hq, hZ⟩
    have hr0 : √‖(src Z).det‖ ≠ 0 := (Real.sqrt_pos.2 (norm_pos_iff.2 hJ)).ne'
    have := clockOf_eq_one_of_common_phase (φ := φ) hr0 hq
    rwa [← funext hZ] at this

/-! ## The invariant of one source -/

/-- Proposition `prop:orbit`, first part: two sources with nonzero determinant are related by a change of frame exactly if their
determinants are equal. -/
theorem orbit_iff {J₁ J₂ : M} (h₁ : J₁.det ≠ 0) (_h₂ : J₂.det ≠ 0) :
    (∃ G : M, G.det = 1 ∧ J₂ = G * J₁) ↔ J₁.det = J₂.det := by
  have hu : IsUnit J₁.det := isUnit_iff_ne_zero.2 h₁
  constructor
  · rintro ⟨G, hG, rfl⟩
    rw [det_mul, hG, one_mul]
  · intro h
    refine ⟨J₂ * J₁⁻¹, ?_, ?_⟩
    · rw [det_mul, det_nonsing_inv, ← h, Ring.mul_inverse_cancel _ hu]
    · rw [Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.mul_one]

/-- Proposition `prop:orbit`, second part: a quantity `f` of one source with nonzero determinant, with values in any type, is
unchanged by all changes of frame exactly if it is a function of `det J`. (The formula for `det J` in the channels is `det_src` in Core.) -/
theorem invariant_iff_function_of_det {β : Type*} [Nonempty β] (f : M → β) :
    (∀ J : M, J.det ≠ 0 → ∀ G : M, G.det = 1 → f (G * J) = f J) ↔ ∃ g : ℂ → β, ∀ J : M, J.det ≠ 0 → f J = g J.det := by
  classical
  constructor
  · intro h
    refine ⟨fun d => if hd : ∃ J : M, J.det ≠ 0 ∧ J.det = d then f hd.choose else Classical.arbitrary β, fun J hJ => ?_⟩
    have hd : ∃ K : M, K.det ≠ 0 ∧ K.det = J.det := ⟨J, hJ, rfl⟩
    simp only [dite_eq_left hd]
    obtain ⟨G, hG, hGJ⟩ := (orbit_iff hd.choose_spec.1 hJ).2 hd.choose_spec.2
    conv_lhs => rw [hGJ]
    exact h _ hd.choose_spec.1 G hG
  · rintro ⟨g, hg⟩ J hJ G hG
    have e1 : (G * J).det = J.det := by rw [det_mul, hG, one_mul]
    rw [hg _ (e1 ▸ hJ), hg _ hJ, e1]

/-! ## Light-like sources -/

/-- A time-like Hermitian matrix: its determinant, the squared length, is positive. -/
def TimeLike (X : M) : Prop := X.IsHermitian ∧ 0 < X.det.re

/-- A Hermitian matrix that the null rotation `up 1` leaves unchanged is not time-like. -/
theorem not_timeLike_of_up_fixed {X : M} (hX : X.IsHermitian) (h : up 1 * X * (up 1)ᴴ = X) : X.det.re ≤ 0 := by
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff X).1 hX
  rw [det_pos, ofReal_re]
  rw [pos_eq] at h
  have h00 := congrArg re (congrFun (congrFun h 0) 0)
  have h01 := congrArg re (congrFun (congrFun h 0) 1)
  simp [up, Matrix.mul_apply, Fin.sum_univ_two] at h00 h01
  have h1 : t = z := by linarith
  have h2 : x = 0 := by linarith
  subst h1 h2
  nlinarith [sq_nonneg y]

/-- A light-like source can be brought to a form with second row 0. -/
theorem exists_second_row_zero {J : M} (hd : J.det = 0) :
    ∃ G : M, G.det = 1 ∧ ∀ j, (G * J) 1 j = 0 := by
  rw [det_fin_two] at hd
  have key : ∀ a b : ℂ, (a ≠ 0 ∨ b ≠ 0) → (-b * J 0 0 + a * J 1 0 = 0) → (-b * J 0 1 + a * J 1 1 = 0) →
      ∃ G : M, G.det = 1 ∧ ∀ j, (G * J) 1 j = 0 := by
    intro a b hab h0 h1
    rcases hab with ha | hb
    · refine ⟨!![a⁻¹, 0; -b, a], by rw [det_fin_two_of]; field_simp; ring, fun j => ?_⟩
      fin_cases j
      · simpa [Matrix.mul_apply, Fin.sum_univ_two] using h0
      · simpa [Matrix.mul_apply, Fin.sum_univ_two] using h1
    · refine ⟨!![0, b⁻¹; -b, a], by rw [det_fin_two_of]; field_simp; ring, fun j => ?_⟩
      fin_cases j
      · simpa [Matrix.mul_apply, Fin.sum_univ_two] using h0
      · simpa [Matrix.mul_apply, Fin.sum_univ_two] using h1
  by_cases h1 : J 0 0 ≠ 0 ∨ J 1 0 ≠ 0
  · exact key _ _ h1 (by ring) (by linear_combination hd)
  · by_cases h2 : J 0 1 ≠ 0 ∨ J 1 1 ≠ 0
    · exact key _ _ h2 (by linear_combination -hd) (by ring)
    · push Not at h1 h2
      exact ⟨1, det_one, fun j => by fin_cases j <;> simp [h1, h2]⟩

/-- For each single light-like source: no time-like matrix is left unchanged by all the changes of frame that leave the source
unchanged. So the obstruction of `prop:null` holds on every single orbit. -/
theorem null_stabilizer {J X : M} (hd : J.det = 0) (hX : TimeLike X) :
    ∃ G : M, G.det = 1 ∧ G * J = J ∧ G * X * Gᴴ ≠ X := by
  obtain ⟨K, hK, hr⟩ := exists_second_row_zero hd
  have hu : IsUnit K.det := by rw [hK]; exact isUnit_one
  have hfix : up 1 * (K * J) = K * J := by
    ext i j
    fin_cases i <;> simp [up, Matrix.mul_apply (M := !![(1 : ℂ), 1; 0, 1]), Fin.sum_univ_two, hr]
  refine ⟨K⁻¹ * up 1 * K, ?_, ?_, ?_⟩
  · rw [det_mul, det_mul, det_up, hK, det_nonsing_inv, hK]; simp
  · rw [Matrix.mul_assoc, Matrix.mul_assoc, hfix, nonsing_inv_mul_cancel_left _ _ hu]
  · intro h
    have h1 : up 1 * (K * X * Kᴴ) * (up 1)ᴴ = K * X * Kᴴ := by
      have h2 := congrArg (fun Y => K * Y * Kᴴ) h
      conv_rhs => rw [← h2]
      simp only [conjTranspose_mul, Matrix.mul_assoc]
      rw [mul_nonsing_inv_cancel_left _ _ hu]
      have e1 : (K⁻¹)ᴴ * Kᴴ = 1 := by rw [← conjTranspose_mul, mul_nonsing_inv _ hu, conjTranspose_one]
      rw [e1, Matrix.mul_one]
    have h3 := not_timeLike_of_up_fixed (isHermitian_mul_mul_conjTranspose K hX.1) h1
    rw [det_mul, det_mul, det_conjTranspose, hK, one_mul, star_one, mul_one] at h3
    exact absurd hX.2 (not_lt.2 h3)

/-- Proposition `prop:null`, for maps of the source: there is no map `Ξ` from the sources `J ≠ 0` with `det J = 0` to time-like
Hermitian matrices with `Ξ (G J) = G Ξ(J) Gᴴ` for all changes of frame `G`. -/
theorem null_no_clock :
    ¬ ∃ Ξ : {J : M // J ≠ 0 ∧ J.det = 0} → {X : M // TimeLike X},
      ∀ (J J' : {J : M // J ≠ 0 ∧ J.det = 0}) (G : M), G.det = 1 → J'.1 = G * J.1 → (Ξ J').1 = G * (Ξ J).1 * Gᴴ := by
  rintro ⟨Ξ, h⟩
  let J : {J : M // J ≠ 0 ∧ J.det = 0} :=
    ⟨!![1, 0; 0, 0], fun h0 => one_ne_zero (congrFun (congrFun h0 0) 0), by simp [det_fin_two_of]⟩
  obtain ⟨G, hG, hGJ, hne⟩ := null_stabilizer J.2.2 (Ξ J).2
  exact hne (h J J G hG hGJ.symm).symm

/-- Proposition `prop:null`, for maps of the closure: there is no map `Ξ` from the closures `J Jᴴ` of the sources `J ≠ 0` with
`det J = 0` to time-like Hermitian matrices with `Ξ (G ρ Gᴴ) = G Ξ(ρ) Gᴴ` for all changes of frame `G`. -/
theorem null_no_clock_closure :
    ¬ ∃ Ξ : {ρ : M // ∃ J : M, J ≠ 0 ∧ J.det = 0 ∧ ρ = rho J} → {X : M // TimeLike X},
      ∀ (ρ ρ' : {ρ : M // ∃ J : M, J ≠ 0 ∧ J.det = 0 ∧ ρ = rho J}) (G : M), G.det = 1 → ρ'.1 = G * ρ.1 * Gᴴ →
        (Ξ ρ').1 = G * (Ξ ρ).1 * Gᴴ := by
  rintro ⟨Ξ, h⟩
  refine null_no_clock ⟨fun J => Ξ ⟨rho J.1, J.1, J.2.1, J.2.2, rfl⟩, fun J J' G hG hJ => ?_⟩
  exact h _ _ G hG (by show rho J'.1 = _; rw [hJ, rho_mul])

/-! ## The closure relation in other frames -/

/-- Proposition `prop:lab`: if `J` solves `2J = J Jᴴ` and `G` is a change of frame, then `G J` solves it exactly if `G J = J`. -/
theorem lab {J G : M} (hJ : (2 : ℂ) • J = rho J) (_hG : G.det = 1) : (2 : ℂ) • (G * J) = rho (G * J) ↔ G * J = J := by
  constructor
  · intro h
    have h2 : (2 : ℂ) ≠ 0 := two_ne_zero
    have hu : IsUnit G.det := by rw [_hG]; exact isUnit_one
    rw [rho_mul, ← hJ, Matrix.mul_smul, Matrix.smul_mul] at h
    have h3 : G * J = G * J * Gᴴ := smul_right_injective M h2 h
    rw [Matrix.mul_assoc] at h3
    have h4 : J = J * Gᴴ := by
      have := congrArg (fun X => G⁻¹ * X) h3
      simpa [nonsing_inv_mul_cancel_left _ _ hu] using this
    have h5 := congrArg conjTranspose h4
    rw [conjTranspose_mul, conjTranspose_conjTranspose, (isHermitian_of_solution hJ).eq] at h5
    exact h5.symm
  · intro h
    rw [h]
    exact hJ

/-! ## Frames around a loop -/

section Loop

variable {Γ : Type*} [Group Γ] {n : ℕ} [NeZero n]

/-- The product `Λ₀ Λ₁ ⋯ Λ_{k-1}` of the first `k` transports (indices modulo `n`). -/
def partialHol (Λ : Fin n → Γ) (k : ℕ) : Γ := ((List.range k).map fun i => Λ (Fin.ofNat n i)).prod

/-- The holonomy `Λ₀ Λ₁ ⋯ Λ_{n-1}`. -/
def holonomy (Λ : Fin n → Γ) : Γ := (List.ofFn Λ).prod

theorem partialHol_succ (Λ : Fin n → Γ) (k : ℕ) : partialHol Λ (k + 1) = partialHol Λ k * Λ (Fin.ofNat n k) := by
  simp [partialHol, List.range_succ]

theorem partialHol_self (Λ : Fin n → Γ) : partialHol Λ n = holonomy Λ := by
  rw [partialHol, holonomy, List.ofFn_eq_map, ← List.map_coe_finRange_eq_range, List.map_map]
  congr 1
  apply List.map_congr_left
  intro i _
  simp

/-- The requirement of link `i` on the frames `F`: `F_i = Λ_i F_{i+1}`, with `i + 1` modulo `n`. -/
def LinkReq (Λ : Fin n → Γ) (i : Fin n) (F : Fin n → Γ) : Prop := F i = Λ i * F (i + 1)

theorem ofNat_val_succ (i : Fin n) : Fin.ofNat n (i.val + 1) = i + 1 := by
  apply Fin.ext
  simp [Fin.val_add]

theorem frame_zero_eq {Λ : Fin n → Γ} {F : Fin n → Γ} (h : ∀ i, LinkReq Λ i F) (k : ℕ) :
    F 0 = partialHol Λ k * F (Fin.ofNat n k) := by
  induction k with
  | zero => simp [partialHol]
  | succ k ih =>
    have h1 := h (Fin.ofNat n k)
    have h2 : Fin.ofNat n k + 1 = Fin.ofNat n (k + 1) := by
      apply Fin.ext
      simp [Fin.val_add]
    rw [LinkReq, h2] at h1
    rw [ih, partialHol_succ, h1, mul_assoc]

/-- Theorem `thm:loop`, first part: any `n - 1` of the requirements can be satisfied. -/
theorem loop_omit_one (Λ : Fin n → Γ) (j : Fin n) : ∃ F : Fin n → Γ, ∀ i, i ≠ j → LinkReq Λ i F := by
  refine ⟨fun i => (partialHol Λ i.val)⁻¹ * if i ≤ j then (holonomy Λ)⁻¹ else 1, fun i hij => ?_⟩
  have hs : (partialHol Λ i.val)⁻¹ = Λ i * (partialHol Λ (i.val + 1))⁻¹ := by
    rw [partialHol_succ]; simp
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  show _ = _
  simp only
  by_cases hi : i.val + 1 < n
  · have hv : (i + 1).val = i.val + 1 := by
      rw [← ofNat_val_succ]; simp [Nat.mod_eq_of_lt hi]
    rw [hv, hs, mul_assoc]
    congr 2
    have : i ≤ j ↔ i + 1 ≤ j := by
      rw [Fin.le_def, Fin.le_def, hv]; omega
    simp only [this]
  · have hn : i.val + 1 = n := by have := i.2; omega
    have hv : (i + 1).val = 0 := by
      rw [← ofNat_val_succ]; simp [hn]
    have h1 : ¬ i ≤ j := by rw [Fin.le_def]; have := j.2; omega
    have h2 : i + 1 ≤ j := by rw [Fin.le_def, hv]; omega
    rw [ite_eq_right h1, ite_eq_left h2, hs, hv, hn, partialHol_self]
    simp [partialHol]

/-- Theorem `thm:loop`, second part: all `n` requirements can be satisfied exactly if the holonomy `Λ₀ Λ₁ ⋯ Λ_{n-1}` is 1. -/
theorem loop_all_iff (Λ : Fin n → Γ) : (∃ F : Fin n → Γ, ∀ i, LinkReq Λ i F) ↔ holonomy Λ = 1 := by
  constructor
  · rintro ⟨F, h⟩
    have h1 := frame_zero_eq h n
    have h2 : Fin.ofNat n n = 0 := by apply Fin.ext; simp
    rw [h2, partialHol_self] at h1
    exact mul_eq_right.1 h1.symm
  · intro h
    -- omit the last requirement; with trivial holonomy it holds as well
    refine ⟨fun i => (partialHol Λ i.val)⁻¹, fun i => ?_⟩
    have hs : (partialHol Λ i.val)⁻¹ = Λ i * (partialHol Λ (i.val + 1))⁻¹ := by
      rw [partialHol_succ]; simp
    show _ = _
    simp only
    by_cases hi : i.val + 1 < n
    · have hv : (i + 1).val = i.val + 1 := by
        rw [← ofNat_val_succ]; simp [Nat.mod_eq_of_lt hi]
      rw [hv, hs]
    · have hn : i.val + 1 = n := by have := i.2; omega
      have hv : (i + 1).val = 0 := by
        rw [← ofNat_val_succ]; simp [hn]
      rw [hs, hv, hn, partialHol_self, h]
      simp [partialHol]

/-- Theorem `thm:loop`, conclusion: for `n ≥ 2` the `n` requirements `F_i = Λ_i F_{i+1}` around a closed chain are a minimal
conflict exactly if the holonomy of the loop is not 1. The group is arbitrary. -/
theorem loop_minimal_conflict_iff (hn : 2 ≤ n) (Λ : Fin n → Γ) : MinimalConflict (LinkReq Λ) ↔ holonomy Λ ≠ 1 := by
  rw [Ne, ← loop_all_iff]
  exact ⟨fun h => h.2.1, fun h => ⟨hn, h, loop_omit_one Λ⟩⟩

end Loop

/-! ## The source form for a tensor in every spacetime frame

The text after `eq:cal` (Section "The full law and what requires each part"): if the components of a tensor have the source form in
every spacetime frame, the tensor is invariant. Spacetime frames are changed by the Lorentz matrices `lor G` of the changes of
frame `G`. The number of slots is arbitrary, and each slot is contravariant or covariant. -/

section Tensor

open Polynomial in
/-- A polynomial that is bounded by `C s ^ N` for all `s > 0` is a multiple of `X ^ N`. -/
theorem poly_eq_of_bound (N : ℕ) : ∀ (Q : ℝ[X]) (C : ℝ), (∀ s : ℝ, 0 < s → |Q.eval s| ≤ C * s ^ N) →
    ∃ c : ℝ, Q = Polynomial.C c * X ^ N := by
  induction N with
  | zero =>
    intro Q C h
    have h1 : Q.degree ≤ 0 := by
      rw [← Q.isBoundedUnder_abs_atTop_iff]
      refine ⟨C, ?_⟩
      rw [Filter.eventually_map]
      filter_upwards [Filter.eventually_gt_atTop 0] with s hs
      simpa using h s hs
    exact ⟨Q.coeff 0, by simpa using Polynomial.eq_C_of_degree_le_zero h1⟩
  | succ N ih =>
    intro Q C h
    have h0 : Q.eval 0 = 0 := by
      have t1 : Filter.Tendsto (fun s => |Q.eval s|) (nhdsWithin 0 (Set.Ioi 0)) (nhds |Q.eval 0|) :=
        (Q.continuous.abs.tendsto 0).mono_left nhdsWithin_le_nhds
      have t2 : Filter.Tendsto (fun s : ℝ => C * s ^ (N + 1)) (nhdsWithin 0 (Set.Ioi 0)) (nhds 0) := by
        have : Continuous fun s : ℝ => C * s ^ (N + 1) := by fun_prop
        simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
      have t3 := le_of_tendsto_of_tendsto t1 t2 (by
        filter_upwards [self_mem_nhdsWithin] with s hs using h s hs)
      exact abs_eq_zero.1 (le_antisymm t3 (abs_nonneg _))
    obtain ⟨R, rfl⟩ := (Polynomial.X_dvd_iff (f := Q)).2 (by rw [Polynomial.coeff_zero_eq_eval_zero, h0])
    obtain ⟨c, rfl⟩ := ih R C fun s hs => by
      have h1 := h s hs
      rw [Polynomial.eval_mul, Polynomial.eval_X, abs_mul, abs_of_pos hs, pow_succ] at h1
      refine le_of_mul_le_mul_left ?_ hs
      linarith
    exact ⟨c, by ring⟩

/-- The Hermitian units `1, σ₁, σ₂, σ₃`, with `σ_k = h e_k`. -/
def sg : Fin 4 → M := ![1, I • qi, I • qj, I • qk]

/-- The Lorentz matrix of a change of frame, `Λ_{μν} = ½ Re tr (σ_μ G σ_ν Gᴴ)`. -/
noncomputable def lor (G : M) : Matrix (Fin 4) (Fin 4) ℝ := Matrix.of fun μ ν => 1 / 2 * (sg μ * (G * sg ν * Gᴴ)).trace.re

theorem sg_isHermitian (ν : Fin 4) : (sg ν).IsHermitian := by
  have h : ∀ i j, star (sg ν j i) = sg ν i j := by
    intro i j
    fin_cases ν <;> fin_cases i <;> fin_cases j <;> simp [sg, qi, qj, qk]
  exact Matrix.ext h

/-- A Hermitian matrix in the units `sg`. -/
theorem hermitian_expand {X : M} (hX : X.IsHermitian) :
    X = ∑ ν, ((1 / 2 * (sg ν * X).trace.re : ℝ) : ℂ) • sg ν := by
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff X).1 hX
  rw [pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [sg, qi, qj, qk, Fin.sum_univ_four, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] <;>
    first | ring1 | (constructor <;> ring1)

/-- `lor G` is the action of `G` on spacetime vectors: `G X Gᴴ` has the components `Λ x`. -/
theorem lor_act (G : M) (x : Fin 4 → ℝ) :
    G * (∑ ν, (x ν : ℂ) • sg ν) * Gᴴ = ∑ μ, (((lor G *ᵥ x) μ : ℝ) : ℂ) • sg μ := by
  have hs : (∑ ν, (x ν : ℂ) • sg ν).IsHermitian := by
    rw [Matrix.IsHermitian, conjTranspose_sum]
    refine Finset.sum_congr rfl fun ν _ => ?_
    rw [conjTranspose_smul, (sg_isHermitian ν).eq]
    simp
  rw [hermitian_expand (isHermitian_mul_mul_conjTranspose G hs)]
  refine Finset.sum_congr rfl fun μ _ => ?_
  congr 2
  simp only [mulVec, dotProduct, lor, Matrix.of_apply, Finset.mul_sum, Finset.sum_mul, Matrix.mul_smul, Matrix.smul_mul,
    trace_sum, trace_smul, re_sum, smul_eq_mul, re_ofReal_mul]
  refine Finset.sum_congr rfl fun ν _ => by ring

theorem lor_mul (G H : M) : lor (G * H) = lor G * lor H := by
  ext μ ν
  have h := hermitian_expand (isHermitian_mul_mul_conjTranspose H (sg_isHermitian ν))
  have e1 : G * H * sg ν * (G * H)ᴴ = G * (H * sg ν * Hᴴ) * Gᴴ := by
    simp only [conjTranspose_mul, Matrix.mul_assoc]
  rw [lor, Matrix.of_apply, e1, h, Matrix.mul_apply]
  simp only [lor, Matrix.of_apply, Finset.mul_sum, Finset.sum_mul, Matrix.mul_smul, Matrix.smul_mul,
    trace_sum, trace_smul, re_sum, smul_eq_mul, re_ofReal_mul]
  refine Finset.sum_congr rfl fun ν _ => by ring

theorem lor_one : lor 1 = 1 := by
  ext μ ν
  fin_cases μ <;> fin_cases ν <;>
    simp [lor, sg, qi, qj, qk, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num

/-- The matrix that acts on one slot: `Λ(G)` for a contravariant index, the transposed inverse for a covariant one. -/
noncomputable def slot (up? : Bool) (G : M) : Matrix (Fin 4) (Fin 4) ℝ := if up? then lor G else (lor (adjugate G))ᵀ

theorem slot_mul (b : Bool) (G H : M) : slot b (G * H) = slot b G * slot b H := by
  cases b
  · simp [slot, adjugate_mul_distrib, lor_mul, transpose_mul]
  · simp [slot, lor_mul]

theorem slot_one (b : Bool) : slot b 1 = 1 := by cases b <;> simp [slot, lor_one]

variable {k : ℕ} (u : Fin k → Bool)

/-- The coefficients of a change of frame on tensors with the slots `u`. -/
noncomputable def tcoef (G : M) (i j : Fin k → Fin 4) : ℝ := ∏ m, slot (u m) G (i m) (j m)

/-- A change of frame on the components of a real tensor with the slots `u`. -/
noncomputable def tact (G : M) (X : (Fin k → Fin 4) → ℝ) : (Fin k → Fin 4) → ℝ := fun i => ∑ j, tcoef u G i j * X j

/-- A change of frame on the components of a complex tensor with the slots `u`. -/
noncomputable def ctact (G : M) (X : (Fin k → Fin 4) → ℂ) : (Fin k → Fin 4) → ℂ := fun i => ∑ j, (tcoef u G i j : ℂ) * X j

theorem tcoef_mul (G H : M) (i l : Fin k → Fin 4) : tcoef u (G * H) i l = ∑ j, tcoef u G i j * tcoef u H j l := by
  simp only [tcoef, slot_mul, Matrix.mul_apply, Finset.prod_univ_sum, Fintype.piFinset_univ, Finset.prod_mul_distrib]

theorem tact_mul (G H : M) (X : (Fin k → Fin 4) → ℝ) : tact u (G * H) X = tact u G (tact u H X) := by
  funext i
  simp only [tact, tcoef_mul, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem tact_one (X : (Fin k → Fin 4) → ℝ) : tact u 1 X = X := by
  funext i
  rw [tact, Finset.sum_eq_single i]
  · simp [tcoef, slot_one]
  · intro j _ hj
    obtain ⟨m, hm⟩ := Function.ne_iff.1 hj
    have : tcoef u 1 i j = 0 := Finset.prod_eq_zero (Finset.mem_univ m) (by rw [slot_one, Matrix.one_apply_ne hm.symm])
    rw [this, zero_mul]
  · simp

theorem tact_smul (G : M) (c : ℝ) (X : (Fin k → Fin 4) → ℝ) : tact u G (c • X) = c • tact u G X := by
  funext i
  simp only [tact, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- The boost `diag(s, 1/s)`. -/
noncomputable def bst (s : ℝ) : M := !![(s : ℂ), 0; 0, (s : ℂ)⁻¹]

theorem det_bst {s : ℝ} (hs : s ≠ 0) : (bst s).det = 1 := by
  have : (s : ℂ) ≠ 0 := by exact_mod_cast hs
  rw [bst, det_fin_two_of]; field_simp; simp

theorem bst_mul (s t : ℝ) : bst s * bst t = bst (s * t) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [bst, mul_comm]

theorem bst_one : bst 1 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [bst]

theorem adjugate_bst (s : ℝ) : adjugate (bst s) = bst s⁻¹ := by
  rw [bst, adjugate_fin_two_of]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [bst]

theorem det_qi : qi.det = 1 := by simp [qi, det_fin_two_of]

theorem qi_bst (s : ℝ) : qi * bst s = bst s⁻¹ * qi := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [bst, qi, mul_comm]

theorem lor_bst (s : ℝ) (hs : s ≠ 0) : lor (bst s) =
    !![(s ^ 2 + (s⁻¹) ^ 2) / 2, 0, 0, (s ^ 2 - (s⁻¹) ^ 2) / 2; 0, 1, 0, 0; 0, 0, 1, 0;
      (s ^ 2 - (s⁻¹) ^ 2) / 2, 0, 0, (s ^ 2 + (s⁻¹) ^ 2) / 2] := by
  ext μ ν
  fin_cases μ <;> fin_cases ν <;>
    simp [lor, sg, qi, qj, qk, bst, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, vecMul, dotProduct, ← ofReal_inv, hs]
      <;> ring

/-- The signs of the components under the half turn about the first axis. -/
def sgn4 : Fin 4 → ℝ := ![1, 1, -1, -1]

theorem slot_qi (b : Bool) : slot b qi = Matrix.diagonal sgn4 := by
  have h : adjugate qi = -qi := by
    rw [qi, adjugate_fin_two_of]
    ext i j
    fin_cases i <;> fin_cases j <;> simp
  cases b <;> ext μ ν <;> fin_cases μ <;> fin_cases ν <;>
    simp [slot, lor, sg, qi, qj, qk, trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two, vecMul, dotProduct, sgn4,
      Matrix.diagonal] <;> norm_num

/-- The half turn multiplies each component by a sign. -/
theorem tact_qi (X : (Fin k → Fin 4) → ℝ) (i : Fin k → Fin 4) : tact u qi X i = (∏ m, sgn4 (i m)) * X i := by
  rw [tact, Finset.sum_eq_single i]
  · simp [tcoef, slot_qi]
  · intro j _ hj
    obtain ⟨m, hm⟩ := Function.ne_iff.1 hj
    have : tcoef u qi i j = 0 :=
      Finset.prod_eq_zero (Finset.mem_univ m) (by rw [slot_qi, Matrix.diagonal_apply_ne _ hm.symm])
    rw [this, zero_mul]
  · simp

theorem prod_sgn (i : Fin k → Fin 4) : ∏ m, sgn4 (i m) = 1 ∨ ∏ m, sgn4 (i m) = -1 := by
  have h : ∀ a, sgn4 a = 1 ∨ sgn4 a = -1 := by intro a; fin_cases a <;> simp [sgn4]
  refine Finset.prod_induction _ (fun x : ℝ => x = 1 ∨ x = -1) ?_ (Or.inl rfl) fun m _ => h _
  rintro a b (rfl | rfl) (rfl | rfl) <;> norm_num

open Polynomial in
/-- `s²` times a slot matrix of the boost has polynomial entries. -/
theorem slot_poly (b : Bool) (μ ν : Fin 4) : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * slot b (bst s) μ ν = q.eval s := by
  have h1 : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * ((s ^ 2 + (s⁻¹) ^ 2) / 2) = q.eval s :=
    ⟨Polynomial.C (1 / 2) * (X ^ 4 + 1), fun s hs => by simp; field_simp⟩
  have h2 : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * ((s ^ 2 - (s⁻¹) ^ 2) / 2) = q.eval s :=
    ⟨Polynomial.C (1 / 2) * (X ^ 4 - 1), fun s hs => by simp; field_simp⟩
  have h3 : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * (((s⁻¹) ^ 2 + s ^ 2) / 2) = q.eval s :=
    ⟨Polynomial.C (1 / 2) * (X ^ 4 + 1), fun s hs => by simp; field_simp; ring⟩
  have h4 : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * (((s⁻¹) ^ 2 - s ^ 2) / 2) = q.eval s :=
    ⟨Polynomial.C (1 / 2) * (1 - X ^ 4), fun s hs => by simp; field_simp⟩
  have h5 : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * 0 = q.eval s := ⟨0, fun s _ => by simp⟩
  have h6 : ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * 1 = q.eval s := ⟨X ^ 2, fun s _ => by simp⟩
  have e1 : ∀ (f g : ℝ → ℝ), (∀ s, 0 < s → f s = g s) → (∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * g s = q.eval s) →
      ∃ q : ℝ[X], ∀ s : ℝ, 0 < s → s ^ 2 * f s = q.eval s :=
    fun f g hfg ⟨q, hq⟩ => ⟨q, fun s hs => by rw [hfg s hs, hq s hs]⟩
  cases b
  · refine e1 _ (fun s => (lor (bst s⁻¹))ᵀ μ ν) (fun s _ => by simp [slot, adjugate_bst]) ?_
    refine e1 _ (fun s => (!![((s⁻¹) ^ 2 + s ^ 2) / 2, 0, 0, ((s⁻¹) ^ 2 - s ^ 2) / 2; 0, 1, 0, 0; 0, 0, 1, 0;
      ((s⁻¹) ^ 2 - s ^ 2) / 2, 0, 0, ((s⁻¹) ^ 2 + s ^ 2) / 2] : Matrix (Fin 4) (Fin 4) ℝ)ᵀ μ ν)
      (fun s hs => by rw [lor_bst _ (inv_ne_zero hs.ne'), inv_inv]) ?_
    fin_cases μ <;> fin_cases ν <;> first | exact h3 | exact h4 | exact h5 | exact h6
  · refine e1 _ (fun s => !![(s ^ 2 + (s⁻¹) ^ 2) / 2, 0, 0, (s ^ 2 - (s⁻¹) ^ 2) / 2; 0, 1, 0, 0; 0, 0, 1, 0;
      (s ^ 2 - (s⁻¹) ^ 2) / 2, 0, 0, (s ^ 2 + (s⁻¹) ^ 2) / 2] μ ν)
      (fun s hs => by simp only [slot, ite_true]; rw [lor_bst _ hs.ne']) ?_
    fin_cases μ <;> fin_cases ν <;> first | exact h1 | exact h2 | exact h5 | exact h6

open Polynomial in
theorem tact_poly (X : (Fin k → Fin 4) → ℝ) :
    ∃ Q : (Fin k → Fin 4) → ℝ[X], ∀ i, ∀ s : ℝ, 0 < s → s ^ (2 * k) * tact u (bst s) X i = (Q i).eval s := by
  choose q hq using slot_poly
  refine ⟨fun i => ∑ j, (∏ m, q (u m) (i m) (j m)) * Polynomial.C (X j), fun i s hs => ?_⟩
  rw [tact, Finset.mul_sum, Polynomial.eval_finsetSum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_prod, tcoef, ← mul_assoc]
  congr 1
  simp only [← hq _ _ _ s hs]
  rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin, ← pow_mul]

/-- All components of the tensor are at least `-1` in every frame. -/
def BoundedBelow (X : (Fin k → Fin 4) → ℝ) : Prop := ∀ G : M, G.det = 1 → ∀ i, -1 ≤ tact u G X i

variable {u}

theorem BoundedBelow.tact {X : (Fin k → Fin 4) → ℝ} (h : BoundedBelow u X) {G : M} (hG : G.det = 1) :
    BoundedBelow u (tact u G X) := by
  intro H hH i
  rw [← tact_mul]
  exact h _ (by rw [det_mul, hH, hG, one_mul]) i

open Polynomial in
/-- A tensor that is bounded below in every frame is left unchanged by the boosts along the third axis. -/
theorem BoundedBelow.boost_fixed {X : (Fin k → Fin 4) → ℝ} (h : BoundedBelow u X) {s : ℝ} (hs : 0 < s) :
    CausalDynamics.tact u (bst s) X = X := by
  obtain ⟨Q, hQ⟩ := tact_poly u X
  -- a component that the half turn reverses is bounded along all boosts
  have hodd : ∀ i, ∏ m, sgn4 (i m) = -1 → ∀ n, n ≠ 2 * k → (Q i).coeff n = 0 := by
    intro i hi n hn
    obtain ⟨c, hc⟩ := poly_eq_of_bound (2 * k) (Q i) 1 fun t ht => by
      have h1 := h (bst t) (det_bst ht.ne') i
      have h2 := h (qi * bst t) (by rw [det_mul, det_qi, det_bst ht.ne', one_mul]) i
      rw [tact_mul, tact_qi, hi] at h2
      rw [← hQ i t ht, abs_mul, abs_of_pos (pow_pos ht _), mul_comm]
      exact mul_le_mul_of_nonneg_right (abs_le.2 ⟨h1, by linarith⟩) (pow_pos ht _).le
    rw [hc, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow, ite_eq_right hn, mul_zero]
  -- the coefficients are eigenvectors of the boosts
  have heig : ∀ t : ℝ, 0 < t → ∀ n i,
      t ^ (2 * k) * CausalDynamics.tact u (bst t) (fun j => (Q j).coeff n) i = t ^ n * (Q i).coeff n := by
    intro t ht n i
    have hpoly : (Q i).comp (Polynomial.C t * Polynomial.X) =
        Polynomial.C (t ^ (2 * k)) * ∑ j, Polynomial.C (tcoef u (bst t) i j) * Q j := by
      apply Polynomial.eq_of_infinite_eval_eq
      refine (Set.Ioi_infinite (0 : ℝ)).mono fun r (hr : 0 < r) => ?_
      show Polynomial.eval r _ = Polynomial.eval r _
      rw [Polynomial.eval_comp, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X, ← hQ i _ (mul_pos ht hr),
        Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_finsetSum, ← bst_mul, tact_mul, mul_pow, mul_assoc]
      congr 1
      conv_lhs => rw [CausalDynamics.tact]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Polynomial.eval_mul, Polynomial.eval_C, ← hQ j r hr]
      ring
    have h1 := congrArg (fun q : ℝ[X] => q.coeff n) hpoly
    simp only [Polynomial.comp_C_mul_X_coeff, Polynomial.coeff_C_mul, Polynomial.finsetSum_coeff] at h1
    rw [CausalDynamics.tact, ← h1, mul_comm]
  -- so all but the middle coefficient vanish
  have hzero : ∀ n, n ≠ 2 * k → ∀ i, (Q i).coeff n = 0 := by
    intro n hn i
    set W : (Fin k → Fin 4) → ℝ := fun j => (Q j).coeff n with hW
    have hR : CausalDynamics.tact u qi W = W := by
      funext j
      rw [tact_qi]
      rcases prod_sgn j with h1 | h1
      · rw [h1, one_mul]
      · rw [show W j = 0 from hodd j h1 n hn, mul_zero]
    have e2 : ∀ t : ℝ, 0 < t → CausalDynamics.tact u (bst t) W = (t ^ n / t ^ (2 * k)) • W := by
      intro t ht
      funext j
      have := heig t ht n j
      have hp : t ^ (2 * k) ≠ 0 := (pow_pos ht _).ne'
      rw [Pi.smul_apply, smul_eq_mul, div_mul_eq_mul_div, eq_div_iff hp, mul_comm]
      exact this
    have e3 : CausalDynamics.tact u (qi * bst 2) W = CausalDynamics.tact u (bst 2⁻¹ * qi) W := by rw [qi_bst]
    rw [tact_mul, tact_mul, hR, e2 2 two_pos, tact_smul, hR, e2 2⁻¹ (by norm_num)] at e3
    have e4 := congrFun e3 i
    simp only [Pi.smul_apply, smul_eq_mul] at e4
    rcases mul_eq_mul_right_iff.1 e4 with h1 | h1
    · exfalso
      have p1 : (0 : ℝ) < 2 ^ n := by positivity
      have p2 : (0 : ℝ) < 2 ^ (2 * k) := by positivity
      rw [inv_pow, inv_pow, div_eq_div_iff p2.ne' (inv_pos.2 p2).ne'] at h1
      have h2 : ((2 : ℝ) ^ n) ^ 2 = (2 ^ (2 * k)) ^ 2 := by
        field_simp at h1
        linarith
      have h3 : (2 : ℝ) ^ n = 2 ^ (2 * k) := (sq_eq_sq₀ p1.le p2.le).1 h2
      exact hn (pow_right_injective₀ (by norm_num) (by norm_num) h3)
    · exact h1
  have hconst : ∀ i, ∀ t : ℝ, 0 < t → CausalDynamics.tact u (bst t) X i = (Q i).coeff (2 * k) := by
    intro i t ht
    have h1 : Q i = Polynomial.C ((Q i).coeff (2 * k)) * Polynomial.X ^ (2 * k) := by
      ext n
      rw [Polynomial.coeff_C_mul, Polynomial.coeff_X_pow]
      by_cases hn : n = 2 * k
      · simp [hn]
      · rw [hzero n hn i, ite_eq_right hn, mul_zero]
    have h2 := hQ i t ht
    rw [h1] at h2
    simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X] at h2
    refine mul_left_cancel₀ (pow_pos ht (2 * k)).ne' ?_
    rw [h2, mul_comm]
  funext i
  have h1 := hconst i 1 one_pos
  rw [bst_one, tact_one] at h1
  rw [hconst i s hs, h1]

/-- The step from the boosts to all changes of frame. -/
theorem BoundedBelow.invariant {X : (Fin k → Fin 4) → ℝ} (h : BoundedBelow u X) {G : M} (hG : G.det = 1) :
    CausalDynamics.tact u G X = X := by
  have hconj : ∀ H : M, H.det = 1 → ∀ s : ℝ, 0 < s → CausalDynamics.tact u (H * bst s * adjugate H) X = X := by
    intro H hH s hs
    have hA : (adjugate H).det = 1 := by simp [det_adjugate, hH]
    rw [tact_mul, tact_mul, (h.tact hA).boost_fixed hs, ← tact_mul, mul_adjugate, hH, one_smul, tact_one]
  have hc2 : ((2 : ℝ) : ℂ) = 2 := by norm_num
  have hup : ∀ c : ℂ, CausalDynamics.tact u (up c) X = X := by
    intro c
    have e1 : up c = (up (-c / 3) * bst 2 * adjugate (up (-c / 3))) * bst 2⁻¹ := by
      rw [up, up, adjugate_fin_two_of]
      ext i j
      fin_cases i <;> fin_cases j <;> simp [bst]
      ring
    rw [e1, tact_mul, h.boost_fixed (by norm_num), hconj _ (det_up _) 2 two_pos]
  have hlo : ∀ c : ℂ, CausalDynamics.tact u (lo c) X = X := by
    intro c
    have e1 : lo c = (lo (4 * c / 3) * bst 2 * adjugate (lo (4 * c / 3))) * bst 2⁻¹ := by
      rw [lo, lo, adjugate_fin_two_of]
      ext i j
      fin_cases i <;> fin_cases j <;> simp [bst]
      ring
    rw [e1, tact_mul, h.boost_fixed (by norm_num), hconj _ (det_lo _) 2 two_pos]
  have hgen : ∀ K : M, K.det = 1 → K 1 0 ≠ 0 → CausalDynamics.tact u K X = X := by
    intro K hK h0
    have e1 : K = up ((K 0 0 - 1) / K 1 0) * lo (K 1 0) * up ((K 1 1 - 1) / K 1 0) := by
      rw [det_fin_two] at hK
      ext i j
      fin_cases i <;> fin_cases j <;> simp [up, lo] <;> field_simp
      · ring
      · linear_combination -hK
      · ring
    rw [e1, tact_mul, tact_mul, hup, hlo, hup]
  by_cases h0 : G 1 0 = 0
  · have h00 : G 0 0 ≠ 0 := by
      rintro h1
      rw [det_fin_two, h0, h1] at hG
      simp at hG
    have e1 : G = lo (-1) * (lo 1 * G) := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [lo, Matrix.mul_apply, Fin.sum_univ_two, vecMul, dotProduct]
    rw [e1, tact_mul, hgen (lo 1 * G) (by rw [det_mul, det_lo, hG, one_mul]) ?_, hlo]
    simpa [lo, Matrix.mul_apply, Fin.sum_univ_two, vecMul, dotProduct, h0] using h00
  · exact hgen G hG h0

/-- Text after `eq:cal`: let `J` be a complex tensor with any number of upper and lower spacetime indices and a channel index `a`.
If for all spacetime indices and all four channels the components have the source form in every spacetime frame, for costs of either
sign that may depend on the frame, then `J` is an invariant tensor. Difference in form: frames are the matrices `lor G` with
`G.det = 1`; that these are all proper orthochronous Lorentz matrices is known and is not proved here. -/
theorem tensor_source_form_invariant {τE hb ε : ℝ} (hε : ε = 1 ∨ ε = -1) (J : (Fin k → Fin 4) → Fin 4 → ℂ)
    (h : ∀ G : M, G.det = 1 → ∀ i a, ∃ H : ℝ, Channel τE hb ε H (ctact u G (fun j => J j a) i)) :
    ∀ G : M, G.det = 1 → ∀ a, ctact u G (fun j => J j a) = fun j => J j a := by
  have hre : ∀ G (Y : (Fin k → Fin 4) → ℂ) i, (ctact u G Y i).re = tact u G (fun j => (Y j).re) i := by
    intro G Y i; simp [ctact, tact, re_sum]
  have him : ∀ G (Y : (Fin k → Fin 4) → ℂ) i, (ctact u G Y i).im = tact u G (fun j => (Y j).im) i := by
    intro G Y i; simp [ctact, tact, im_sum]
  intro G hG a
  have h1 : BoundedBelow u fun j => (J j a).re := by
    intro H hH i
    obtain ⟨c, hc⟩ := h H hH i a
    rw [← hre H fun j => J j a]
    exact hc.neg_one_le_re hε
  have h2 : BoundedBelow u fun j => (J j a).im := by
    intro H hH i
    obtain ⟨c, hc⟩ := h H hH i a
    rw [← him H fun j => J j a]
    exact (abs_le.1 (hc.abs_im_le hε)).1
  funext i
  apply Complex.ext
  · rw [hre, h1.invariant hG]
  · rw [him, h2.invariant hG]

/-- The premise of `tensor_source_form_invariant` can be satisfied: every invariant tensor with components of modulus at most 1 has
the source form in every frame, with cost 0. An example is the unit tensor with one upper and one lower index. -/
theorem tensor_source_form_of_invariant {τE hb ε : ℝ} (hhb : hb ≠ 0) (hε : ε = 1 ∨ ε = -1) (J : (Fin k → Fin 4) → Fin 4 → ℂ)
    (hJ : ∀ G : M, G.det = 1 → ∀ a, ctact u G (fun j => J j a) = fun j => J j a) (h1 : ∀ i a, ‖J i a‖ ≤ 1) :
    ∀ G : M, G.det = 1 → ∀ i a, ∃ H : ℝ, Channel τE hb ε H (ctact u G (fun j => J j a) i) :=
  fun G hG i a => ⟨0, by rw [hJ G hG a]; exact channel_of_norm_le_one hhb hε (h1 i a)⟩

/-- The unit tensor with one upper and one lower index is invariant. -/
theorem unit_tensor_invariant {G : M} (hG : G.det = 1) :
    ctact ![true, false] G (fun j => if j 0 = j 1 then 1 else 0) = fun j => if j 0 = j 1 then 1 else 0 := by
  funext i
  have h1 : lor G * lor (adjugate G) = 1 := by rw [← lor_mul, mul_adjugate, hG, one_smul, lor_one]
  have h2 := congrFun (congrFun h1 (i 0)) (i 1)
  rw [Matrix.mul_apply, Matrix.one_apply] at h2
  have h3 : ctact ![true, false] G (fun j => if j 0 = j 1 then 1 else 0) i =
      ((∑ a, lor G (i 0) a * lor (adjugate G) a (i 1) : ℝ) : ℂ) := by
    rw [ctact, ← (finTwoArrowEquiv (Fin 4)).symm.sum_comp, Fintype.sum_prod_type]
    simp [tcoef, slot, Fin.prod_univ_two, finTwoArrowEquiv]
  rw [h3, h2]
  split_ifs <;> simp

end Tensor
end CausalDynamics
