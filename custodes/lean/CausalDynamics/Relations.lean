import Mathlib.LinearAlgebra.QuadraticForm.Basic
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.FDeriv.Star
import Mathlib.Analysis.Calculus.FDeriv.Mul
import CausalDynamics.Core

/-! # Relations between sources, the closure relation in every frame, and the connection

The results `prop:relation`, `prop:positive`, `prop:frame`, `prop:rhorel` and `prop:connection` of the working draft
"What a Dynamics of Causal Accumulation Cannot Be". A change of frame is `G` with `G.det = 1`; `U` is `FourVelocity U` of
`Custodes.BoostFlow` (Hermitian, positive, of determinant 1), and `act G U = G U Gᴴ`. -/

open Matrix Complex Custodes.BoostFlow

namespace CausalDynamics.Relations

/-! ## The relation of two sources -/

/-- The relation `adj(J_A) J_B`. -/
def rel (A B : M) : M := A.adjugate * B

/-- Proposition `prop:relation`, part 1: a common change of frame leaves `adj(J_A) J_B` unchanged. -/
theorem rel_invariant {G : M} (hG : G.det = 1) (A B : M) : rel (G * A) (G * B) = rel A B := by
  rw [rel, rel, adjugate_mul_distrib, Matrix.mul_assoc, ← Matrix.mul_assoc G.adjugate, adjugate_mul, hG, one_smul,
    Matrix.one_mul]

/-- Proposition `prop:relation`, part 2: `adj(J) J = det J`. -/
theorem rel_self (A : M) : rel A A = A.det • 1 := adjugate_mul A

/-- Proposition `prop:relation`, part 3: with a transport `T` from `y` to `x`, which changes to `Gx T Gy⁻¹`, the matrix
`adj(J_A) T J_B` is unchanged for independent changes of frame at `x` and `y`. -/
theorem rel_transport {Gx Gy : M} (hx : Gx.det = 1) (hy : Gy.det = 1) (A B T : M) :
    rel (Gx * A) ((Gx * T * Gy⁻¹) * (Gy * B)) = rel A (T * B) := by
  have h : (Gx * T * Gy⁻¹) * (Gy * B) = Gx * (T * B) := by
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc Gy⁻¹, nonsing_inv_mul _ (by rw [hy]; exact isUnit_one), Matrix.one_mul,
      Matrix.mul_assoc]
  rw [h, rel_invariant hx]

/-- Proposition `prop:relation`, part 4: for `det J_A ≠ 0` two pairs differ by a common change of frame exactly when `det J_A` and
`adj(J_A) J_B` agree. -/
theorem rel_complete {A : M} (hA : A.det ≠ 0) (B A' B' : M) :
    (∃ G : M, G.det = 1 ∧ A' = G * A ∧ B' = G * B) ↔ A'.det = A.det ∧ rel A' B' = rel A B := by
  constructor
  · rintro ⟨G, hG, rfl, rfl⟩
    exact ⟨by rw [det_mul, hG, one_mul], rel_invariant hG A B⟩
  · rintro ⟨hd, hr⟩
    have hu : IsUnit A.det := hA.isUnit
    have key : ∀ X Y : M, X * rel X Y = X.det • Y := fun X Y => by
      rw [rel, ← Matrix.mul_assoc, mul_adjugate, smul_mul_assoc, Matrix.one_mul]
    refine ⟨A' * A⁻¹, ?_, ?_, ?_⟩
    · rw [det_mul, det_nonsing_inv, hd, Ring.inverse_eq_inv', mul_inv_cancel₀ hA]
    · rw [Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.mul_one]
    · have h1 := key A' B'
      rw [hr, hd] at h1
      have h2 : A⁻¹ * (A.det • B) = rel A B := by
        rw [← key A B, ← Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.one_mul]
      apply smul_right_injective M hA
      change A.det • B' = A.det • (A' * A⁻¹ * B)
      rw [← h1, ← h2, Matrix.mul_smul, Matrix.mul_smul, Matrix.mul_assoc]

/-! ## A positive form, given a direction of time -/

/-- `adj(G U Gᴴ) = (Gᴴ)⁻¹ adj(U) G⁻¹` in the form used here, for `|det G| = 1`. -/
theorem adj_act {G : M} (hG : ‖G.det‖ = 1) (U : M) : Gᴴ * (act G U).adjugate * G = U.adjugate := by
  have h1 : (Gᴴ).det * G.det = 1 := by
    rw [det_conjTranspose, mul_comm]
    change G.det * (starRingEnd ℂ) G.det = 1
    rw [Complex.mul_conj', hG]; simp
  rw [act, adjugate_mul_distrib, adjugate_mul_distrib]
  calc Gᴴ * (Gᴴ.adjugate * (U.adjugate * G.adjugate)) * G
      = (Gᴴ * Gᴴ.adjugate) * U.adjugate * (G.adjugate * G) := by simp only [Matrix.mul_assoc]
    _ = U.adjugate := by
      rw [mul_adjugate, adjugate_mul, smul_mul_assoc, Matrix.one_mul, Matrix.mul_smul, Matrix.mul_one, smul_smul,
        mul_comm, h1, one_smul]

/-- The number `tr(adj(U) K Kᴴ)`. -/
def size (U K : M) : ℂ := (U.adjugate * rho K).trace

/-- `tr(adj(U) K Kᴴ)` does not change when `U ↦ G U Gᴴ` and `K ↦ G K` with `|det G| = 1`. -/
theorem size_invariant {G : M} (hG : ‖G.det‖ = 1) (U K : M) : size (act G U) (G * K) = size U K := by
  have h := adj_act hG U
  calc size (act G U) (G * K) = (((act G U).adjugate * (G * rho K)) * Gᴴ).trace := by
        rw [size, rho_mul, ← Matrix.mul_assoc]
    _ = ((Gᴴ * (act G U).adjugate * G) * rho K).trace := by rw [Matrix.trace_mul_comm]; simp only [Matrix.mul_assoc]
    _ = size U K := by rw [h, size]

/-- The real quadratic form `K ↦ Re tr(adj(U) K Kᴴ)`. -/
noncomputable def timeForm (U : M) : QuadraticForm ℝ M :=
  LinearMap.BilinMap.toQuadraticMap (LinearMap.mk₂ ℝ (fun K L : M => ((U.adjugate * (K * Lᴴ)).trace).re)
    (fun _ _ _ => by simp [Matrix.add_mul, Matrix.mul_add])
    (fun _ _ _ => by simp)
    (fun _ _ _ => by simp [Matrix.mul_add])
    (fun _ _ _ => by simp))

theorem timeForm_apply (U K : M) : timeForm U K = (size U K).re := rfl

theorem adj_pos (t x y z : ℝ) : (pos t x y z).adjugate = pos t (-x) (-y) (-z) := by
  rw [pos_eq, pos_eq, adjugate_fin_two_of]
  ext i j; fin_cases i <;> fin_cases j <;> simp [sub_eq_add_neg] <;> ring

theorem adj_fourVelocity {U : M} (hU : FourVelocity U) : FourVelocity U.adjugate := by
  obtain ⟨x, y, z, rfl⟩ := (fourVelocity_iff U).1 hU
  rw [adj_pos]
  exact (fourVelocity_iff _).2 ⟨-x, -y, -z, by simp⟩

/-- Proposition `prop:positive`: for `U` Hermitian, positive, of determinant 1, the number `tr(adj(U) K Kᴴ)` is real, it is
unchanged under `U ↦ G U Gᴴ`, `K ↦ G K` for every change of frame, and it is a positive definite real quadratic form of `K`. -/
theorem positive_form {U : M} (hU : FourVelocity U) :
    (∀ K, size U K = (timeForm U K : ℝ)) ∧
      (∀ G : M, G.det = 1 → FourVelocity (act G U) ∧ ∀ K, size (act G U) (G * K) = size U K) ∧ (timeForm U).PosDef := by
  have hA := adj_fourVelocity hU
  refine ⟨fun K => ?_, fun G hG => ?_, fun K hK => ?_⟩
  · rw [timeForm_apply]
    refine ((Complex.conj_eq_iff_re).1 ?_).symm
    change star (size U K) = _
    rw [size, ← trace_conjTranspose, conjTranspose_mul, (rho_isHermitian K).eq, hA.1.eq, Matrix.trace_mul_comm]
  · have hn : ‖G.det‖ = 1 := by rw [hG, norm_one]
    exact ⟨act_fourVelocity hn hU, fun K => size_invariant hn U K⟩
  · have e : size U K = (star (fun i => K i 0) ⬝ᵥ (U.adjugate *ᵥ fun i => K i 0)) +
        (star (fun i => K i 1) ⬝ᵥ (U.adjugate *ᵥ fun i => K i 1)) := by
      rw [size, rho]
      generalize U.adjugate = X
      simp [Matrix.trace, Matrix.mul_apply, dotProduct, mulVec, Fin.sum_univ_two]
      ring
    have h0 : ∀ v : Fin 2 → ℂ, 0 ≤ (star v ⬝ᵥ (U.adjugate *ᵥ v)).re := fun v => by
      by_cases hv : v = 0
      · simp [hv]
      · exact (hA.2.1 v hv).le
    rw [timeForm_apply, e, Complex.add_re]
    by_cases h : (fun i => K i 0) = 0
    · have h' : (fun i => K i 1) ≠ 0 := fun h' => hK (by
        ext i j; fin_cases j
        · exact congrFun h i
        · exact congrFun h' i)
      exact add_pos_of_nonneg_of_pos (h0 _) (hA.2.1 _ h')
    · exact add_pos_of_pos_of_nonneg (hA.2.1 _ h) (h0 _)

/-! ## The closure relation with a frame -/

/-- The closure relation `2 J = J Jᴴ`. -/
def Closed (J : M) : Prop := (2 : ℂ) • J = rho J

/-- The closure relation with a frame, `2 J = J Jᴴ (Lᴴ)⁻¹`. -/
def RelFrame (J L : M) : Prop := (2 : ℂ) • J = rho J * (Lᴴ)⁻¹

theorem isUnit_of_norm {L : M} (hL : ‖L.det‖ = 1) : IsUnit L.det :=
  isUnit_iff_ne_zero.2 fun h => by rw [h, norm_zero] at hL; exact zero_ne_one hL

theorem mul_left_cancel_iff {G X Y : M} (hG : IsUnit G.det) : G * X = G * Y ↔ X = Y := by
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  have := congrArg (G⁻¹ * ·) h
  simpa only [← Matrix.mul_assoc, nonsing_inv_mul _ hG, Matrix.one_mul] using this

theorem isUnit_star {L : M} (hL : IsUnit L.det) : IsUnit (Lᴴ).det := by
  rw [det_conjTranspose]; exact hL.star

/-- A change of frame, more generally every invertible `G`, takes solutions `(J, L)` to solutions `(G J, G L)` and back. -/
theorem relFrame_mul {G : M} (hG : IsUnit G.det) (J L : M) : RelFrame (G * J) (G * L) ↔ RelFrame J L := by
  have h : rho (G * J) * ((G * L)ᴴ)⁻¹ = G * (rho J * (Lᴴ)⁻¹) := by
    rw [rho_mul, conjTranspose_mul, Matrix.mul_inv_rev]
    calc G * rho J * Gᴴ * ((Gᴴ)⁻¹ * (Lᴴ)⁻¹) = G * rho J * (Gᴴ * (Gᴴ)⁻¹) * (Lᴴ)⁻¹ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [mul_nonsing_inv _ (isUnit_star hG), Matrix.mul_one, Matrix.mul_assoc]
  rw [RelFrame, h, ← Matrix.mul_smul, mul_left_cancel_iff hG, RelFrame]

theorem relFrame_one (J : M) : RelFrame J 1 ↔ Closed J := by simp [RelFrame, Closed]

theorem relFrame_iff_closed {L : M} (hL : IsUnit L.det) (J₀ : M) : RelFrame (L * J₀) L ↔ Closed J₀ := by
  have := relFrame_mul hL J₀ 1
  rwa [Matrix.mul_one, relFrame_one] at this

/-- Proposition `prop:frame` (i): for `|det L| = 1`, a change of frame takes the solution `(J, L)` to the solution `(G J, G L)`, with
`|det (G L)| = 1`; the solutions for `L` are exactly `J = L J₀` with `2 J₀ = J₀ J₀ᴴ`; and the number
`tr(adj(L Lᴴ) J Jᴴ)` has the same value in every frame and equals `tr(J₀ J₀ᴴ)` for `J = L J₀`. -/
theorem frame_i {L : M} (hL : ‖L.det‖ = 1) (J : M) :
    (∀ G : M, G.det = 1 → ‖(G * L).det‖ = 1 ∧ (RelFrame J L → RelFrame (G * J) (G * L)) ∧
        size (rho (G * L)) (G * J) = size (rho L) J) ∧
      (RelFrame J L ↔ ∃ J₀, Closed J₀ ∧ J = L * J₀) ∧
      ∀ J₀, J = L * J₀ → size (rho L) J = (rho J₀).trace := by
  have hu := isUnit_of_norm hL
  refine ⟨fun G hG => ⟨by rw [det_mul, hG, one_mul, hL], (relFrame_mul (by rw [hG]; exact isUnit_one) J L).2, ?_⟩,
    ⟨fun h => ⟨L⁻¹ * J, ?_, ?_⟩, ?_⟩, ?_⟩
  · rw [rho_mul]; exact size_invariant (by rw [hG, norm_one]) _ _
  · rw [← relFrame_iff_closed hu, ← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]; exact h
  · rw [← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
  · rintro ⟨J₀, h, rfl⟩; exact (relFrame_iff_closed hu J₀).2 h
  · rintro J₀ rfl
    have := size_invariant hL 1 J₀
    rw [act, Matrix.mul_one] at this
    rw [rho, this, size, adjugate_one, Matrix.one_mul]

/-- The channels of a matrix. -/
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

theorem chan_src (Z : Fin 4 → ℂ) : chan (src Z) = Z := by
  rw [src_eq]
  funext i
  fin_cases i <;> simp [chan] <;> ring_nf <;> simp [I_sq]

theorem channel_im {τE hb ε H : ℝ} (hε : ε = 1 ∨ ε = -1) {Z : ℂ} (h : Channel τE hb ε H Z) : |Z.im| ≤ 1 := by
  obtain ⟨A, B, S, hA, hB, hAB, rfl⟩ := h
  have h1 : (((A * Real.exp (-H / τE) : ℝ) : ℂ) + (ε * B : ℝ) * Complex.exp (I * (S / hb : ℝ))).im =
      ε * B * Real.sin (S / hb) := by
    rw [mul_comm I, Complex.add_im, Complex.ofReal_im, zero_add, Complex.im_ofReal_mul, Complex.exp_ofReal_mul_I_im]
  rw [h1, abs_mul, abs_mul, abs_of_nonneg hB]
  have h2 := Real.abs_sin_le_one (S / hb)
  have h3 : |ε| = 1 := by rcases hε with rfl | rfl <;> simp
  rw [h3, one_mul]
  nlinarith [abs_nonneg (Real.sin (S / hb))]

/-- The pairs `(J, L)` with `|det L| = 1` that solve the relation with a frame, and for which the channels of `L⁻¹ J` have the
source form with costs that are not negative. -/
def pairs (τE hb ε : ℝ) : Set (M × M) :=
  {p | ‖p.2.det‖ = 1 ∧ RelFrame p.1 p.2 ∧ ∀ a, ∃ H, 0 ≤ H ∧ Channel τE hb ε H (chan (p.2⁻¹ * p.1) a)}

/-- Proposition `prop:frame` (ii): the matrix `L⁻¹ J`, and so its channels, are the same in every frame; they are the coordinates of `J` in the
units `L e_I`, and no other numbers are. Read in them, the source form is compatible with (a), (b) and (d) of `thm:four` for pairs: the set
`pairs` of solutions with this form contains a pair with `J ≠ 0`, the imaginary parts of the channels are bounded on it, and it is
taken to itself by every change of frame. -/
theorem frame_ii {τE hb ε : ℝ} (hh : 0 < hb) (hε : ε = 1 ∨ ε = -1) :
    (∀ G J L : M, G.det = 1 → (G * L)⁻¹ * (G * J) = L⁻¹ * J) ∧
      (∀ J L : M, ‖L.det‖ = 1 → ∀ Z : Fin 4 → ℂ, J = ∑ a, Z a • (L * e a) ↔ Z = chan (L⁻¹ * J)) ∧
      (∃ p ∈ pairs τE hb ε, p.1 ≠ 0) ∧
      (∃ C : ℝ, ∀ p ∈ pairs τE hb ε, ∀ a, |(chan (p.2⁻¹ * p.1) a).im| ≤ C) ∧
      ∀ p ∈ pairs τE hb ε, ∀ G : M, G.det = 1 → (G * p.1, G * p.2) ∈ pairs τE hb ε := by
  have key : ∀ G J L : M, G.det = 1 → (G * L)⁻¹ * (G * J) = L⁻¹ * J := fun G J L hG => by
    rw [Matrix.mul_inv_rev, Matrix.mul_assoc, ← Matrix.mul_assoc G⁻¹, nonsing_inv_mul _ (by rw [hG]; exact isUnit_one),
      Matrix.one_mul]
  refine ⟨key, fun J L hL Z => ?_, ?_, ⟨1, fun p hp a => ?_⟩, fun p hp G hG => ⟨?_, ?_, ?_⟩⟩
  · have hu := isUnit_of_norm hL
    have e1 : ∑ a, Z a • (L * e a) = L * src Z := by simp only [src, Matrix.mul_sum, Matrix.mul_smul]
    rw [e1]
    constructor
    · rintro rfl
      rw [← Matrix.mul_assoc, nonsing_inv_mul _ hu, Matrix.one_mul, chan_src]
    · rintro rfl
      rw [src_chan, ← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
  · have hP : (src ![1, 0, 0, I] : M) = !![2, 0; 0, 0] := by
      rw [src_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp; norm_num
    refine ⟨(src ![1, 0, 0, I], 1), ⟨by simp, ?_, fun a => ⟨0, le_rfl, ?_⟩⟩, fun h => ?_⟩
    · rw [relFrame_one, Closed, hP, rho]
      ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
      exact (Complex.conj_eq_iff_real.2 ⟨2, by simp⟩).symm
    · have hx : ∀ θ : ℝ, ((hb * θ / hb : ℝ) : ℂ) = θ := fun θ => by rw [mul_div_cancel_left₀ _ hh.ne']
      simp only [inv_one, Matrix.one_mul, chan_src]
      have c1 : Channel τE hb ε 0 1 := ⟨1, 0, 0, by norm_num, le_rfl, by norm_num, by simp⟩
      have c0 : Channel τE hb ε 0 0 := by
        rcases hε with rfl | rfl
        · refine ⟨1 / 2, 1 / 2, hb * Real.pi, by norm_num, by norm_num, by norm_num, ?_⟩
          rw [hx, mul_comm I, Complex.exp_pi_mul_I]; simp
        · refine ⟨1 / 2, 1 / 2, 0, by norm_num, by norm_num, by norm_num, ?_⟩
          simp
      have cI : Channel τE hb ε 0 I := by
        rcases hε with rfl | rfl
        · refine ⟨0, 1, hb * (Real.pi / 2), le_rfl, by norm_num, by norm_num, ?_⟩
          rw [hx, mul_comm I]; push_cast; rw [Complex.exp_pi_div_two_mul_I]; simp
        · refine ⟨0, 1, hb * (-(Real.pi / 2)), le_rfl, by norm_num, by norm_num, ?_⟩
          have h3 : Complex.exp (-((Real.pi : ℂ) / 2) * I) = -I := by
            rw [neg_mul, Complex.exp_neg, Complex.exp_pi_div_two_mul_I, Complex.inv_I]
          rw [hx, mul_comm I]; push_cast; rw [h3]; simp
      fin_cases a
      · exact c1
      · exact c0
      · exact c0
      · exact cI
    · have := congrFun (congrFun h 0) 0
      simp only [hP] at this
      simp at this
  · obtain ⟨H, -, hc⟩ := hp.2.2 a
    exact channel_im hε hc
  · rw [det_mul, hG, one_mul]; exact hp.1
  · exact (relFrame_mul (by rw [hG]; exact isUnit_one) _ _).2 hp.2.1
  · simp only [key G p.1 p.2 hG]; exact hp.2.2

/-- The class of a pair under the common right action of `U(2)`. -/
def commonClass (J L : M) : Set (M × M) := {p | ∃ R ∈ unitaryGroup (Fin 2) ℂ, p = (J * R, L * R)}

/-- The set of solutions for a given `L`, modulo the common right action. -/
def solClasses (L : M) : Set (Set (M × M)) := {O | ∃ J, RelFrame J L ∧ O = commonClass J L}

theorem rho_mul_unitary {R : M} (hR : R ∈ unitaryGroup (Fin 2) ℂ) (J : M) : rho (J * R) = rho J := by
  have h : R * Rᴴ = 1 := (mem_unitaryGroup_iff).1 hR
  rw [rho, conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc R, h, Matrix.one_mul, rho]

theorem relFrame_right {R : M} (hR : R ∈ unitaryGroup (Fin 2) ℂ) {J L : M} (h : RelFrame J L) :
    RelFrame (J * R) (L * R) := by
  have h1 : R * Rᴴ = 1 := (mem_unitaryGroup_iff).1 hR
  have h2 : (Rᴴ)⁻¹ = R := inv_eq_left_inv h1
  rw [RelFrame, rho_mul_unitary hR, conjTranspose_mul, Matrix.mul_inv_rev, h2, ← Matrix.mul_assoc, ← h, smul_mul_assoc]

theorem commonClass_right {R : M} (hR : R ∈ unitaryGroup (Fin 2) ℂ) (J L : M) :
    commonClass (J * R) (L * R) = commonClass J L := by
  ext p
  constructor
  · rintro ⟨S, hS, rfl⟩
    exact ⟨R * S, mul_mem hR hS, by simp only [Matrix.mul_assoc]⟩
  · rintro ⟨S, hS, rfl⟩
    have h : R * (Rᴴ * S) = S := by
      rw [← Matrix.mul_assoc, show R * Rᴴ = 1 from (mem_unitaryGroup_iff).1 hR, Matrix.one_mul]
    exact ⟨Rᴴ * S, mul_mem (Unitary.star_mem hR) hS, by rw [Matrix.mul_assoc, Matrix.mul_assoc, h]⟩

theorem right_of_rho_eq {L L' : M} (hL : IsUnit L.det) (h : rho L = rho L') :
    ∃ R ∈ unitaryGroup (Fin 2) ℂ, L' = L * R := by
  refine ⟨L⁻¹ * L', (mem_unitaryGroup_iff).2 ?_, by rw [← Matrix.mul_assoc, mul_nonsing_inv _ hL, Matrix.one_mul]⟩
  have h1 : rho (L⁻¹ * L') = 1 := by
    rw [rho_mul, ← h, rho, ← Matrix.mul_assoc, nonsing_inv_mul _ hL, Matrix.one_mul, ← conjTranspose_mul,
      nonsing_inv_mul _ hL, conjTranspose_one]
  exact h1

/-- Proposition `prop:frame` (iii): `(J R, L R)` is a solution for every solution `(J, L)` and every `R` in `U(2)`, and the set of solutions for `L`
modulo this common action depends on `L` through `L Lᴴ` only. It determines `L Lᴴ` as well, so the two sets are equal exactly when
the two closures are. -/
theorem frame_iii :
    (∀ J L R : M, RelFrame J L → R ∈ unitaryGroup (Fin 2) ℂ → RelFrame (J * R) (L * R)) ∧
      ∀ L L' : M, ‖L.det‖ = 1 → ‖L'.det‖ = 1 → (solClasses L = solClasses L' ↔ rho L = rho L') := by
  refine ⟨fun J L R h hR => relFrame_right hR h, fun L L' hL hL' => ⟨fun h => ?_, fun h => ?_⟩⟩
  · have h0 : commonClass 0 L ∈ solClasses L := ⟨0, by simp [RelFrame, rho], rfl⟩
    rw [h] at h0
    obtain ⟨J, -, hJ⟩ := h0
    have h1 : ((0 : M), L) ∈ commonClass 0 L := ⟨1, one_mem _, by simp⟩
    rw [hJ] at h1
    obtain ⟨R, hR, he⟩ := h1
    have h2 : L = L' * R := (Prod.ext_iff.1 he).2
    rw [h2]; exact rho_mul_unitary hR L'
  · have sub : ∀ L L' : M, ‖L.det‖ = 1 → rho L = rho L' → solClasses L ⊆ solClasses L' := by
      rintro L L' hL h _ ⟨J, hJ, rfl⟩
      obtain ⟨R, hR, rfl⟩ := right_of_rho_eq (isUnit_of_norm hL) h
      exact ⟨J * R, relFrame_right hR hJ, (commonClass_right hR J L).symm⟩
    exact (sub L L' hL h).antisymm (sub L' L hL' h.symm)

/-! ## The closure relation with a direction of time -/

/-- The relation `4 ρ = ρ U⁻¹ ρ`. -/
def RelRho (ρ U : M) : Prop := (4 : ℂ) • ρ = ρ * U⁻¹ * ρ

/-- `4 ρ = ρ U⁻¹ ρ` is unchanged under `ρ ↦ G ρ Gᴴ`, `U ↦ G U Gᴴ` for invertible `G`. -/
theorem relRho_act {G : M} (hG : IsUnit G.det) (ρ U : M) : RelRho (act G ρ) (act G U) ↔ RelRho ρ U := by
  have hs := isUnit_star hG
  have h : act G ρ * (act G U)⁻¹ * act G ρ = G * (ρ * U⁻¹ * ρ) * Gᴴ := by
    rw [act, act, Matrix.mul_inv_rev, Matrix.mul_inv_rev]
    calc G * ρ * Gᴴ * ((Gᴴ)⁻¹ * (U⁻¹ * G⁻¹)) * (G * ρ * Gᴴ)
        = G * ρ * (Gᴴ * (Gᴴ)⁻¹) * U⁻¹ * (G⁻¹ * G) * ρ * Gᴴ := by simp only [Matrix.mul_assoc]
      _ = _ := by
        rw [mul_nonsing_inv _ hs, nonsing_inv_mul _ hG]; simp only [Matrix.mul_one, Matrix.mul_assoc]
  rw [RelRho, h, act, ← smul_mul_assoc, ← Matrix.mul_smul]
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  have := congrArg (· * (Gᴴ)⁻¹) h
  simp only [Matrix.mul_assoc _ Gᴴ, mul_nonsing_inv _ hs, Matrix.mul_one] at this
  exact (mul_left_cancel_iff hG).1 this

theorem relRho_frame {L : M} (hL : IsUnit L.det) (r : M) : RelRho (act L r) (rho L) ↔ (4 : ℂ) • r = r * r := by
  have e : RelRho r 1 ↔ (4 : ℂ) • r = r * r := by rw [RelRho, inv_one, Matrix.mul_one]
  have h1 : act L 1 = rho L := by rw [act, Matrix.mul_one, rho]
  rw [← e, ← h1]; exact relRho_act hL r 1

theorem pos_mul_self (t x y z : ℝ) :
    pos t x y z * pos t x y z = pos (t ^ 2 + x ^ 2 + y ^ 2 + z ^ 2) (2 * t * x) (2 * t * y) (2 * t * z) := by
  rw [pos_eq, pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  · linear_combination (-(y : ℂ) ^ 2) * I_sq
  · ring
  · ring
  · linear_combination (-(y : ℂ) ^ 2) * I_sq

theorem smul_pos (c t x y z : ℝ) : (c : ℂ) • pos t x y z = pos (c * t) (c * x) (c * y) (c * z) := by
  rw [pos_eq, pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

theorem four_P (n : Fin 3 → ℝ) : (4 : ℂ) • P n = pos 2 (2 * n 0) (2 * n 1) (2 * n 2) := by
  have := smul_pos 2 1 (n 0) (n 1) (n 2)
  rw [P, herm, smul_smul, show (4 : ℂ) * (1 / 2) = ((2 : ℝ) : ℂ) by norm_num, this]; norm_num

/-- The Hermitian `r` with `4 r = r²`. -/
theorem four_projector {r : M} (hr : r.IsHermitian) :
    (4 : ℂ) • r = r * r ↔ r = 0 ∨ r = (4 : ℂ) • 1 ∨ ∃ n, IsUnitVec n ∧ r = (4 : ℂ) • P n := by
  constructor
  · intro h
    obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff r).1 hr
    rw [pos_mul_self, show (4 : ℂ) = ((4 : ℝ) : ℂ) by norm_num, smul_pos] at h
    obtain ⟨h0, h1, h2, h3⟩ := pos_injective h
    by_cases ht : t = 2
    · subst ht
      refine Or.inr (Or.inr ⟨![x / 2, y / 2, z / 2], ?_, ?_⟩)
      · simp only [IsUnitVec, cons_val]; nlinarith
      · rw [four_P]; simp only [cons_val]; congr 1 <;> ring
    · have h4 : (4 : ℝ) - 2 * t ≠ 0 := fun h => ht (by linarith)
      have hx : x = 0 := (mul_eq_zero.1 (show (4 - 2 * t) * x = 0 by linarith)).resolve_left h4
      have hy : y = 0 := (mul_eq_zero.1 (show (4 - 2 * t) * y = 0 by linarith)).resolve_left h4
      have hz : z = 0 := (mul_eq_zero.1 (show (4 - 2 * t) * z = 0 by linarith)).resolve_left h4
      subst hx hy hz
      rcases mul_eq_zero.1 (show t * (t - 4) = 0 by linarith) with h5 | h5
      · left; simp [h5, pos]
      · right; left; rw [show t = 4 by linarith]; simp [pos]
  · rintro (rfl | rfl | ⟨n, hn, rfl⟩)
    · simp
    · simp
    · rw [four_P, pos_mul_self, show (4 : ℂ) = ((4 : ℝ) : ℂ) by norm_num, smul_pos]
      have : n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1 := hn
      congr 1 <;> linarith

/-- Every four-velocity is `L Lᴴ` with `det L = 1`. -/
theorem exists_frame {U : M} (hU : FourVelocity U) : ∃ L : M, L.det = 1 ∧ rho L = U := by
  obtain ⟨h, hp, hd⟩ := hU
  obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff U).1 h
  have h0 := hp ![1, 0] fun h => by simpa using congrFun h 0
  rw [det_pos] at hd
  have hd' : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1 := by exact_mod_cast hd
  rw [pos_eq] at h0
  simp [dotProduct, mulVec, Fin.sum_univ_two] at h0
  obtain ⟨a, ha, hta⟩ : ∃ a : ℝ, 0 < a ∧ t + z = a ^ 2 := ⟨√(t + z), Real.sqrt_pos.2 h0, (Real.sq_sqrt h0.le).symm⟩
  have hac : (a : ℂ) ≠ 0 := by exact_mod_cast ha.ne'
  have hta' : (t : ℂ) + z = a ^ 2 := by exact_mod_cast hta
  have hdc : (t : ℂ) ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1 := by exact_mod_cast hd'
  refine ⟨!![(a : ℂ), 0; (x + I * y) / a, 1 / a], by rw [det_fin_two_of]; field_simp; simp, ?_⟩
  rw [rho, pos_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  · rw [hta']; ring
  · field_simp; ring
  · field_simp
  · field_simp
    linear_combination (-(y : ℂ) ^ 2) * I_sq - hdc + (t - z : ℂ) * hta'

theorem act_isHermitian_iff {L : M} (hL : IsUnit L.det) {ρ : M} (h : ρ.IsHermitian) :
    ∃ r : M, r.IsHermitian ∧ ρ = act L r := by
  refine ⟨act L⁻¹ ρ, act_isHermitian _ h, ?_⟩
  have h1 : (L⁻¹)ᴴ * Lᴴ = 1 := by rw [← conjTranspose_mul, mul_nonsing_inv _ hL, conjTranspose_one]
  calc ρ = L * L⁻¹ * ρ * ((L⁻¹)ᴴ * Lᴴ) := by rw [h1, mul_nonsing_inv _ hL, Matrix.one_mul, Matrix.mul_one]
    _ = _ := by simp only [act, Matrix.mul_assoc]

/-- Proposition `prop:rhorel`, the invariances: for `U` Hermitian, positive, of determinant 1, the relation `4 ρ = ρ U⁻¹ ρ` with `ρ = J Jᴴ` is
unchanged under changes of frame, which keep these properties of `U`, and under `J ↦ J V` with `V` in `U(2)`. -/
theorem rho_invariant {U : M} (hU : FourVelocity U) (J : M) :
    (∀ G : M, G.det = 1 → FourVelocity (act G U) ∧ (RelRho (rho (G * J)) (act G U) ↔ RelRho (rho J) U)) ∧
      ∀ V ∈ unitaryGroup (Fin 2) ℂ, (RelRho (rho (J * V)) U ↔ RelRho (rho J) U) := by
  refine ⟨fun G hG => ⟨act_fourVelocity (by rw [hG, norm_one]) hU, ?_⟩, fun V hV => by rw [rho_mul_unitary hV]⟩
  rw [rho_mul]; exact relRho_act (by rw [hG]; exact isUnit_one) _ _

/-- Proposition `prop:rhorel`, the solutions: for every `L` with `L Lᴴ = U` (one exists), the Hermitian solutions of `4 ρ = ρ U⁻¹ ρ` are exactly
`0`, `4 U` and `4 L P(n) Lᴴ` with a unit vector `n`, and each solution is a closure `J Jᴴ`. -/
theorem rho_solutions {U : M} (hU : FourVelocity U) :
    (∃ L : M, L.det = 1 ∧ rho L = U) ∧ ∀ L : M, rho L = U → ∀ ρ : M,
      ((ρ.IsHermitian ∧ RelRho ρ U ↔ ρ = 0 ∨ ρ = (4 : ℂ) • U ∨ ∃ n, IsUnitVec n ∧ ρ = (4 : ℂ) • (L * P n * Lᴴ)) ∧
        (ρ.IsHermitian ∧ RelRho ρ U → ∃ J, ρ = rho J)) := by
  refine ⟨exists_frame hU, fun L hL ρ => ?_⟩
  have hu : IsUnit L.det := by
    have := (closure_fourVelocity_iff L).1 (by rw [← hL] at hU; exact hU)
    exact isUnit_of_norm this
  subst hL
  have hP : ∀ n, (P n).IsHermitian := fun n => by
    have : P n = pos (1 / 2) (n 0 / 2) (n 1 / 2) (n 2 / 2) := by
      have := smul_pos (1 / 2) 1 (n 0) (n 1) (n 2)
      rw [P, herm, show (1 / 2 : ℂ) = ((1 / 2 : ℝ) : ℂ) by norm_num, this]; congr 1 <;> ring
    rw [this]; exact pos_isHermitian _ _ _ _
  constructor
  · constructor
    · rintro ⟨h, hr⟩
      obtain ⟨r, hrh, rfl⟩ := act_isHermitian_iff hu h
      rw [relRho_frame hu, four_projector hrh] at hr
      rcases hr with rfl | rfl | ⟨n, hn, rfl⟩
      · left; simp [act]
      · right; left; simp [act, rho]
      · right; right; exact ⟨n, hn, by simp [act]⟩
    · have hh : ∀ r : M, r.IsHermitian → (r = 0 ∨ r = (4 : ℂ) • 1 ∨ ∃ n, IsUnitVec n ∧ r = (4 : ℂ) • P n) →
          (act L r).IsHermitian ∧ RelRho (act L r) (rho L) := fun r hr h =>
        ⟨act_isHermitian L hr, (relRho_frame hu r).2 ((four_projector hr).2 h)⟩
      have h4 : ∀ X : M, X.IsHermitian → ((4 : ℂ) • X).IsHermitian := fun X hX => by
        rw [IsHermitian, conjTranspose_smul, hX.eq]; simp
      rintro (rfl | rfl | ⟨n, hn, rfl⟩)
      · simpa [act] using hh 0 isHermitian_zero (Or.inl rfl)
      · simpa [act, rho] using hh _ (h4 1 isHermitian_one) (Or.inr (Or.inl rfl))
      · simpa [act] using hh _ (h4 _ (hP n)) (Or.inr (Or.inr ⟨n, hn, rfl⟩))
  · rintro ⟨h, hr⟩
    obtain ⟨r, hrh, rfl⟩ := act_isHermitian_iff hu h
    rw [relRho_frame hu] at hr
    refine ⟨L * ((1 / 2 : ℂ) • r), ?_⟩
    rw [rho_mul, rho, conjTranspose_smul, hrh.eq, smul_mul_smul_comm, ← hr, smul_smul, act]
    norm_num

open scoped ComplexOrder in
/-- Two square matrices with the closure `S²`, where `4 S = 2 S²` and `S` is Hermitian: they differ by a unitary factor on the right. -/
theorem polar {K S : M} (hS : S.IsHermitian) (h2 : (2 : ℂ) • S = S * S) (hK : rho K = S * S) :
    ∃ V ∈ unitaryGroup (Fin 2) ℂ, K * V = S := by
  have hd : S.det * (S.det - 4) = 0 := by
    have := congrArg det h2
    rw [det_smul, det_mul, Fintype.card_fin] at this
    linear_combination -this
  have hKd : K.det * star K.det = S.det * S.det := by
    have := congrArg det hK
    rwa [rho, det_mul, det_mul, det_conjTranspose] at this
  rcases mul_eq_zero.1 hd with h0 | h4
  · -- the singular case
    have hK0 : K.det = 0 := by
      rw [h0, mul_zero] at hKd
      rcases mul_eq_zero.1 hKd with h | h
      · exact h
      · exact star_eq_zero.1 h
    by_cases hS0 : S = 0
    · subst hS0
      refine ⟨1, one_mem _, ?_⟩
      rw [rho, Matrix.mul_zero] at hK
      rw [Matrix.mul_one]; exact self_mul_conjTranspose_eq_zero.1 hK
    -- the trace of `S` is 2
    have hT : S.trace = 2 := by
      have hc : S * S = S.trace • S := by
        have := S.det_fin_two
        rw [h0] at this
        ext i j
        fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two, trace_fin_two]
        · linear_combination this
        · ring
        · ring
        · linear_combination this
      rw [hc, ← sub_eq_zero, ← sub_smul, smul_eq_zero] at h2
      rcases h2 with h | h
      · linear_combination -h
      · exact absurd h hS0
    set W : M := (1 / 4 : ℂ) • (Kᴴ * S) with hW
    have hKW : K * W = S := by
      rw [hW, Matrix.mul_smul, ← Matrix.mul_assoc, ← rho, hK, ← h2, smul_mul_assoc, ← h2, smul_smul, smul_smul]
      norm_num
    have hWd : W.det = 0 := by rw [hW, det_smul, det_mul, h0]; simp
    have hWa : K * (W.adjugate)ᴴ = 0 := by
      rw [hW, adjugate_smul, adjugate_mul_distrib, conjTranspose_smul, conjTranspose_mul, adjugate_conjTranspose,
        conjTranspose_conjTranspose, Matrix.mul_smul, ← Matrix.mul_assoc, mul_adjugate, hK0]
      simp
    have hWt : (W * Wᴴ).trace = 1 := by
      have e1 : W * Wᴴ = (1 / 16 : ℂ) • (Kᴴ * (S * S) * K) := by
        rw [hW, conjTranspose_smul, conjTranspose_mul, conjTranspose_conjTranspose, hS.eq, smul_mul_smul_comm]
        congr 1
        · simp; norm_num
        · simp only [Matrix.mul_assoc]
      rw [e1, trace_smul, Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc, ← rho, hK, ← h2,
        smul_mul_smul_comm, ← h2, smul_smul, trace_smul, hT]
      norm_num
    have hq : ∀ W : M, (W + (W.adjugate)ᴴ) * (W + (W.adjugate)ᴴ)ᴴ =
        ((W * Wᴴ).trace + W.det + star W.det) • (1 : M) := fun W => by
      rw [adjugate_fin_two]
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Fin.sum_univ_two, trace_fin_two, det_fin_two] <;> ring
    refine ⟨W + (W.adjugate)ᴴ, (mem_unitaryGroup_iff).2 ?_, by rw [Matrix.mul_add, hKW, hWa, add_zero]⟩
    rw [star_eq_conjTranspose, hq, hWt, hWd]; simp
  · -- the regular case
    have hSd : S.det = 4 := by linear_combination h4
    have hSu : IsUnit S.det := by rw [hSd]; norm_num
    have hS2 : S = (2 : ℂ) • 1 := by
      have : S * ((2 : ℂ) • 1) = S * S := by rw [← h2]; simp
      exact ((mul_left_cancel_iff hSu).1 this).symm
    have h1 : ((1 / 2 : ℂ) • K) * ((1 / 2 : ℂ) • Kᴴ) = 1 := by
      rw [smul_mul_smul_comm, ← rho, hK, hS2, smul_mul_smul_comm, smul_smul, Matrix.one_mul]; norm_num
    have h1' := mul_eq_one_comm.1 h1
    refine ⟨(1 / 2 : ℂ) • Kᴴ, (mem_unitaryGroup_iff).2 ?_, ?_⟩
    · rw [star_eq_conjTranspose, conjTranspose_smul, conjTranspose_conjTranspose]
      convert h1' using 2
      simp
    · rw [Matrix.mul_smul, ← rho, hK, hS2, smul_mul_smul_comm, smul_smul, Matrix.one_mul]; norm_num

/-- Proposition `prop:rhorel`, the link to the relation with a frame: if `J` solves `2 J = J Jᴴ (Lᴴ)⁻¹` with `|det L| = 1`, then `J Jᴴ` solves
`4 ρ = ρ U⁻¹ ρ` with `U = L Lᴴ`. If `J Jᴴ` solves the latter and `L Lᴴ = U`, then `J V` solves the former for some `V` in `U(2)`. -/
theorem rho_frame :
    (∀ J L : M, ‖L.det‖ = 1 → RelFrame J L → FourVelocity (rho L) ∧ RelRho (rho J) (rho L)) ∧
      ∀ J L U : M, FourVelocity U → RelRho (rho J) U → rho L = U →
        ∃ V ∈ unitaryGroup (Fin 2) ℂ, RelFrame (J * V) L := by
  constructor
  · intro J L hL h
    refine ⟨(closure_fourVelocity_iff L).2 hL, ?_⟩
    obtain ⟨J₀, h0, rfl⟩ := (frame_i hL J).2.1.1 h
    have hh : J₀ᴴ = J₀ := by
      have h1 : ((2 : ℂ) • J₀)ᴴ = (2 : ℂ) • J₀ := by rw [show (2 : ℂ) • J₀ = rho J₀ from h0]; exact rho_isHermitian J₀
      rw [conjTranspose_smul, show star (2 : ℂ) = 2 by simp] at h1
      exact smul_right_injective M (two_ne_zero (α := ℂ)) h1
    rw [rho_mul]
    refine (relRho_frame (isUnit_of_norm hL) _).2 ?_
    have h2 : rho J₀ = (2 : ℂ) • J₀ := h0.symm
    have h3 : J₀ * J₀ = (2 : ℂ) • J₀ := by rw [← h2, rho, hh]
    rw [h2, smul_mul_smul_comm, h3, smul_smul, smul_smul]; norm_num
  · rintro J L U hU h rfl
    have hu := isUnit_of_norm ((closure_fourVelocity_iff L).1 hU)
    have hJ : L * (L⁻¹ * J) = J := by rw [← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
    generalize L⁻¹ * J = K at hJ
    subst hJ
    rw [rho_mul] at h
    have h1 := (relRho_frame hu _).1 h
    have hSh : ((1 / 2 : ℂ) • rho K).IsHermitian := by
      rw [IsHermitian, conjTranspose_smul, (rho_isHermitian K).eq]; simp
    obtain ⟨V, hV, hKV⟩ := polar (K := K) (S := (1 / 2 : ℂ) • rho K) hSh
      (by rw [smul_mul_smul_comm, ← h1, smul_smul, smul_smul]; norm_num)
      (by rw [smul_mul_smul_comm, ← h1, smul_smul]; norm_num)
    refine ⟨V, hV, ?_⟩
    rw [Matrix.mul_assoc, relFrame_iff_closed hu, Closed, rho_mul_unitary hV, hKV, smul_smul]; norm_num

/-! ## The connection -/

section Connection

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-! The product rules are proved in any normed algebra with a continuous star, and used for matrices. -/

section General

variable {𝔸 : Type*} [NormedRing 𝔸] [NormedAlgebra ℝ 𝔸] [StarRing 𝔸] [StarModule ℝ 𝔸]

omit [StarRing 𝔸] [StarModule ℝ 𝔸] in
theorem gen_mul {A B : E → 𝔸} {A' B' : E →L[ℝ] 𝔸} {x : E} (hA : HasFDerivAt A A' x) (hB : HasFDerivAt B B' x) :
    ∃ D : E →L[ℝ] 𝔸, HasFDerivAt (fun y => A y * B y) D x ∧ ∀ u, D u = A' u * B x + A x * B' u :=
  ⟨_, hA.mul' hB, fun u => by simp [add_comm]⟩

theorem gen_star (hc : Continuous (star : 𝔸 → 𝔸)) {A : E → 𝔸} {A' : E →L[ℝ] 𝔸} {x : E} (hA : HasFDerivAt A A' x) :
    ∃ D : E →L[ℝ] 𝔸, HasFDerivAt (fun y => star (A y)) D x ∧ ∀ u, D u = star (A' u) := by
  have : ContinuousStar 𝔸 := ⟨hc⟩
  exact ⟨_, hA.star, fun u => by simp⟩

theorem gen_closure (hc : Continuous (star : 𝔸 → 𝔸)) {J : E → 𝔸} {x : E} (hJ : DifferentiableAt ℝ J x) (u : E) :
    fderiv ℝ (fun y => J y * star (J y)) x u = fderiv ℝ J x u * star (J x) + J x * star (fderiv ℝ J x u) := by
  obtain ⟨S, hS, hS'⟩ := gen_star hc hJ.hasFDerivAt
  obtain ⟨D, hD, hD'⟩ := gen_mul hJ.hasFDerivAt hS
  rw [hD.fderiv, hD', hS']

theorem gen_second (hc : Continuous (star : 𝔸 → 𝔸)) {Ω : E → E →L[ℝ] 𝔸} {ρ : E → 𝔸} {x : E}
    (hρ : DifferentiableAt ℝ ρ x) (hρ' : DifferentiableAt ℝ (fderiv ℝ ρ) x) (hΩ : DifferentiableAt ℝ Ω x) (v u : E) :
    fderiv ℝ (fun y => fderiv ℝ ρ y v + Ω y v * ρ y + ρ y * star (Ω y v)) x u = fderiv ℝ (fderiv ℝ ρ) x u v +
      (fderiv ℝ Ω x u v * ρ x + Ω x v * fderiv ℝ ρ x u) +
      (fderiv ℝ ρ x u * star (Ω x v) + ρ x * star (fderiv ℝ Ω x u v)) := by
  have ev : ∀ {B : E → E →L[ℝ] 𝔸} {B' : E →L[ℝ] E →L[ℝ] 𝔸}, HasFDerivAt B B' x → ∀ v,
      ∃ D : E →L[ℝ] 𝔸, HasFDerivAt (fun y => B y v) D x ∧ ∀ u, D u = B' u v := fun hB v =>
    ⟨_, hB.clm_apply (hasFDerivAt_const v x), fun u => by simp⟩
  obtain ⟨A, hA, hA'⟩ := ev hρ'.hasFDerivAt v
  obtain ⟨B, hB, hB'⟩ := ev hΩ.hasFDerivAt v
  obtain ⟨C, hC, hC'⟩ := gen_star hc hB
  obtain ⟨D, hD, hD'⟩ := gen_mul hB hρ.hasFDerivAt
  obtain ⟨F, hF, hF'⟩ := gen_mul hρ.hasFDerivAt hC
  have h := ((hA.add hD).add hF).fderiv
  change fderiv ℝ (fun y => fderiv ℝ ρ y v + Ω y v * ρ y + ρ y * star (Ω y v)) x = _ at h
  rw [h]
  simp only [_root_.add_apply, hA', hB', hC', hD', hF']

omit [StarRing 𝔸] [StarModule ℝ 𝔸] in
theorem gen_symm {ρ : E → 𝔸} {x : E} (hρ : ∀ᶠ y in nhds x, DifferentiableAt ℝ ρ y)
    (hρ' : DifferentiableAt ℝ (fderiv ℝ ρ) x) (u v : E) :
    fderiv ℝ (fderiv ℝ ρ) x u v = fderiv ℝ (fderiv ℝ ρ) x v u :=
  second_derivative_symmetric_of_eventually (hρ.mono fun _ h => h.hasFDerivAt) hρ'.hasFDerivAt u v

omit [StarRing 𝔸] [StarModule ℝ 𝔸] in
theorem gen_form (a b : 𝔸) (A B : E →L[ℝ] 𝔸) : ∃ N : E →L[ℝ] 𝔸, ∀ u, N u = a * (A u + B u * b) :=
  ⟨(ContinuousLinearMap.mul ℝ 𝔸 a) ∘L (A + ((ContinuousLinearMap.mul ℝ 𝔸).flip b) ∘L B), fun u => by simp [mul_add]⟩

end General

/-- `D_u J = ∂_u J + Ω_u J`, for a field `J` and a one-form `Ω` with matrix values. -/
noncomputable def covJ (Ω : E → E →L[ℝ] M) (J : E → M) (u x : E) : M := fderiv ℝ J x u + Ω x u * J x

/-- `D_u ρ = ∂_u ρ + Ω_u ρ + ρ Ω_uᴴ`. -/
noncomputable def covR (Ω : E → E →L[ℝ] M) (ρ : E → M) (u x : E) : M :=
  fderiv ℝ ρ x u + Ω x u * ρ x + ρ x * (Ω x u)ᴴ

/-- The curvature `F_uv = ∂_u Ω_v - ∂_v Ω_u + [Ω_u, Ω_v]`. -/
noncomputable def curv (Ω : E → E →L[ℝ] M) (u v x : E) : M :=
  fderiv ℝ Ω x u v - fderiv ℝ Ω x v u + (Ω x u * Ω x v - Ω x v * Ω x u)

theorem continuous_star_M : Continuous (star : M → M) := continuous_id.matrix_conjTranspose

/-- Proposition `prop:connection`, the first identity: `D ρ = (D J) Jᴴ + J (D J)ᴴ` for `ρ = J Jᴴ`, at each point where `J` is
differentiable. The field lives on a normed space `E`, that is, in a chart. -/
theorem connection_product (Ω : E → E →L[ℝ] M) {J : E → M} {x : E} (hJ : DifferentiableAt ℝ J x) (u : E) :
    covR Ω (fun y => rho (J y)) u x = covJ Ω J u x * (J x)ᴴ + J x * (covJ Ω J u x)ᴴ := by
  have h : fderiv ℝ (fun y => rho (J y)) x u = fderiv ℝ J x u * (J x)ᴴ + J x * (fderiv ℝ J x u)ᴴ := by
    open scoped Matrix.Norms.Operator in exact gen_closure (𝔸 := M) continuous_star_M hJ u
  rw [covR, h, covJ]
  simp only [rho, conjTranspose_add, conjTranspose_mul, Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
  abel

/-- Proposition `prop:connection`, the second identity: `[D_u, D_v] ρ = F_uv ρ + ρ F_uvᴴ` for constant `u`, `v`, for `ρ` differentiable
near the point and twice differentiable at it, and `Ω` differentiable at it. It holds for every one-form with matrix values. -/
theorem connection_curvature {Ω : E → E →L[ℝ] M} {ρ : E → M} {x : E} (hρ : ∀ᶠ y in nhds x, DifferentiableAt ℝ ρ y)
    (hρ' : DifferentiableAt ℝ (fderiv ℝ ρ) x) (hΩ : DifferentiableAt ℝ Ω x) (u v : E) :
    covR Ω (covR Ω ρ v) u x - covR Ω (covR Ω ρ u) v x = curv Ω u v x * ρ x + ρ x * (curv Ω u v x)ᴴ := by
  have hs : fderiv ℝ (fderiv ℝ ρ) x u v = fderiv ℝ (fderiv ℝ ρ) x v u := by
    open scoped Matrix.Norms.Operator in exact gen_symm (𝔸 := M) hρ hρ' u v
  have key : ∀ v u, fderiv ℝ (covR Ω ρ v) x u = fderiv ℝ (fderiv ℝ ρ) x u v +
      (fderiv ℝ Ω x u v * ρ x + Ω x v * fderiv ℝ ρ x u) +
      (fderiv ℝ ρ x u * (Ω x v)ᴴ + ρ x * (fderiv ℝ Ω x u v)ᴴ) := fun v u => by
    open scoped Matrix.Norms.Operator in exact gen_second (𝔸 := M) continuous_star_M hρ.self_of_nhds hρ' hΩ v u
  have e : ∀ v u, covR Ω (covR Ω ρ v) u x =
      fderiv ℝ (covR Ω ρ v) x u + Ω x u * covR Ω ρ v x + covR Ω ρ v x * (Ω x u)ᴴ := fun _ _ => rfl
  rw [e, e, key, key, hs]
  simp only [covR, curv, conjTranspose_add, conjTranspose_sub, conjTranspose_mul]
  noncomm_ring

/-- Proposition `prop:connection`, the third statement: for `det J ≠ 0`, `D ρ = 0` at a point exactly when `D J = J N` with an anti-Hermitian
one-form `N`. -/
theorem connection_zero_iff (Ω : E → E →L[ℝ] M) {J : E → M} {x : E} (hJ : DifferentiableAt ℝ J x) (hd : (J x).det ≠ 0) :
    (∀ u, covR Ω (fun y => rho (J y)) u x = 0) ↔
      ∃ N : E →L[ℝ] M, (∀ u, (N u)ᴴ = -N u) ∧ ∀ u, covJ Ω J u x = J x * N u := by
  have hu : IsUnit (J x).det := hd.isUnit
  have e : ∀ (u : E) (N : M), covJ Ω J u x = J x * N →
      covR Ω (fun y => rho (J y)) u x = J x * (N + Nᴴ) * (J x)ᴴ := fun u N h => by
    rw [connection_product Ω hJ, h, conjTranspose_mul, Matrix.mul_add, Matrix.add_mul]
    simp only [Matrix.mul_assoc]
  constructor
  · intro h
    obtain ⟨N, hN⟩ : ∃ N : E →L[ℝ] M, ∀ u, N u = (J x)⁻¹ * covJ Ω J u x := by
      open scoped Matrix.Norms.Operator in exact gen_form (𝔸 := M) (J x)⁻¹ (J x) (fderiv ℝ J x) (Ω x)
    have h1 : ∀ u, covJ Ω J u x = J x * N u := fun u => by
      rw [hN, ← Matrix.mul_assoc, mul_nonsing_inv _ hu, Matrix.one_mul]
    refine ⟨N, fun u => ?_, h1⟩
    have h2 := (e u _ (h1 u)).symm.trans (h u)
    generalize N u = N at h2
    have h3 : J x * (N + Nᴴ) = 0 := by
      have := congrArg (· * ((J x)ᴴ)⁻¹) h2
      simpa only [Matrix.mul_assoc _ (J x)ᴴ, mul_nonsing_inv _ (isUnit_star hu), Matrix.mul_one, Matrix.zero_mul] using this
    have h4 : N + Nᴴ = 0 := (mul_left_cancel_iff hu).1 (h3.trans (Matrix.mul_zero _).symm)
    exact eq_neg_of_add_eq_zero_right h4
  · rintro ⟨N, hN, hJN⟩ u
    rw [e u _ (hJN u), hN, add_neg_cancel, Matrix.mul_zero, Matrix.zero_mul]

/-- Proposition `prop:connection`, the last statement: with one connection for both factors `(D J) Jᴴ + J (D J)ᴴ` is Hermitian; with two
different ones, `(D₁ J) Jᴴ + J (D₂ J)ᴴ` need not be. The example has constant one-forms of trace 0 on the line and `J = 1`. -/
theorem connection_two :
    (∀ (Ω : E → E →L[ℝ] M) (J : E → M) (u x : E),
      (covJ Ω J u x * (J x)ᴴ + J x * (covJ Ω J u x)ᴴ).IsHermitian) ∧
    ∃ (Ω₁ Ω₂ : ℝ → ℝ →L[ℝ] M) (J : ℝ → M) (u x : ℝ), (∀ y w, (Ω₁ y w).trace = 0 ∧ (Ω₂ y w).trace = 0) ∧
      ¬(covJ Ω₁ J u x * (J x)ᴴ + J x * (covJ Ω₂ J u x)ᴴ).IsHermitian := by
  constructor
  · intro Ω J u x
    rw [IsHermitian, conjTranspose_add, conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose,
      conjTranspose_conjTranspose, add_comm]
  · refine ⟨fun _ => (ContinuousLinearMap.id ℝ ℝ).smulRight qk, 0, fun _ => 1, 1, 0, fun y w => ?_, fun h => ?_⟩
    · simp [qk, trace_fin_two]
    · have h1 : covJ (fun _ : ℝ => (ContinuousLinearMap.id ℝ ℝ).smulRight qk) (fun _ => (1 : M)) 1 0 = qk := by
        simp [covJ]
      have h2 : covJ (0 : ℝ → ℝ →L[ℝ] M) (fun _ => (1 : M)) 1 0 = 0 := by simp [covJ]
      rw [h1, h2] at h
      have := congrArg Complex.im (h.apply 0 0)
      simp [qk] at this
      norm_num at this

end Connection

end CausalDynamics.Relations
