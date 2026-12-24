import CausalDynamics.Core
import Mathlib.Analysis.SpecialFunctions.Complex.Arg

/-! # The closure relation `2J = J Jᴴ` and the source form

All solutions of the relation, the bounds of the source form and their converse, the condition in channel 0, and the proof that
every closed source has the source form (Section "The closure relation" of the draft). A cost is a real number `H`; the source
form of one channel is `Channel τE hb ε H Z` from `CausalDynamics.Core`. -/

open Matrix Complex Custodes.BoostFlow

namespace CausalDynamics

/-! ## The solutions -/

theorem two_smul_P (n : Fin 3 → ℝ) : (2 : ℂ) • P n = herm 1 n := by
  rw [P, smul_smul]; norm_num

/-- `P n` is Hermitian. -/
theorem P_isHermitian (n : Fin 3 → ℝ) : (P n).IsHermitian := by
  have h : P n = pos (1 / 2) (n 0 / 2) (n 1 / 2) (n 2 / 2) := by
    rw [P, herm_eq, pos_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;> ring
  exact (isHermitian_iff _).2 ⟨_, _, _, _, h⟩

/-- `P n` is a projector if `n` is a unit vector. -/
theorem P_mul_self {n : Fin 3 → ℝ} (hn : IsUnitVec n) : P n * P n = P n := by
  have h : ((n 0 : ℂ)) ^ 2 + (n 1 : ℂ) ^ 2 + (n 2 : ℂ) ^ 2 = 1 := by exact_mod_cast hn
  rw [P, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  · linear_combination (1 / 4 : ℂ) * h - (1 / 4 : ℂ) * (n 1 : ℂ) ^ 2 * I_sq
  · ring
  · ring
  · linear_combination (1 / 4 : ℂ) * h - (1 / 4 : ℂ) * (n 1 : ℂ) ^ 2 * I_sq

/-- A solution of the closure relation is Hermitian. -/
theorem isHermitian_of_solution {J : M} (h : (2 : ℂ) • J = rho J) : J.IsHermitian := by
  have h1 : J = (1 / 2 : ℂ) • rho J := by rw [← h, smul_smul]; norm_num
  have h2 := (rho_isHermitian J).eq
  rw [Matrix.IsHermitian, h1, conjTranspose_smul, h2]
  simp

/-- `2 P(n)` with a unit vector `n` solves the closure relation. -/
theorem two_P_solution {n : Fin 3 → ℝ} (hn : IsUnitVec n) :
    (2 : ℂ) • ((2 : ℂ) • P n) = rho ((2 : ℂ) • P n) := by
  rw [rho, conjTranspose_smul, (P_isHermitian n).eq, smul_mul_smul_comm, P_mul_self hn, smul_smul]
  simp

/-- Proposition `prop:solutions`, the solutions: the matrices with `2J = J Jᴴ` are exactly `J = 0`, `J = 2` and `J = 2 P(n)`
with a real unit vector `n`. No source form is assumed here. -/
theorem solutions (J : M) :
    (2 : ℂ) • J = rho J ↔ J = 0 ∨ J = (2 : ℂ) • (1 : M) ∨ ∃ n, IsUnitVec n ∧ J = (2 : ℂ) • P n := by
  constructor
  · intro h
    obtain ⟨t, x, y, z, rfl⟩ := (isHermitian_iff J).1 (isHermitian_of_solution h)
    have hH := (isHermitian_iff (pos t x y z)).2 ⟨t, x, y, z, rfl⟩
    rw [rho, hH.eq, pos_eq] at h
    have h00 := congrFun (congrFun h 0) 0
    have h11 := congrFun (congrFun h 1) 1
    have h01 := congrFun (congrFun h 0) 1
    simp [Matrix.mul_apply, Fin.sum_univ_two, Complex.ext_iff] at h00 h11 h01
    have e0 : 2 * t = t ^ 2 + x ^ 2 + y ^ 2 + z ^ 2 := by nlinarith [h00.1, h11.1]
    have ez : z * (t - 1) = 0 := by nlinarith [h00.1, h11.1]
    have ex : x * (t - 1) = 0 := by nlinarith [h01.1]
    have ey : y * (t - 1) = 0 := by nlinarith [h01.2]
    by_cases ht : t = 1
    · subst ht
      refine Or.inr (Or.inr ⟨![x, y, z], ?_, ?_⟩)
      · simp [IsUnitVec]; linarith
      · rw [two_smul_P]; simp [herm]
    · have ht' : t - 1 ≠ 0 := sub_ne_zero.2 ht
      have hx := (mul_eq_zero.1 ex).resolve_right ht'
      have hy := (mul_eq_zero.1 ey).resolve_right ht'
      have hz := (mul_eq_zero.1 ez).resolve_right ht'
      subst hx hy hz
      have : t * (t - 2) = 0 := by nlinarith
      rcases mul_eq_zero.1 this with h0 | h2
      · left; subst h0; simp [pos]
      · right; left
        obtain rfl : t = 2 := by linarith
        simp [pos]
  · rintro (rfl | rfl | ⟨n, hn, rfl⟩)
    · simp [rho]
    · simp [rho, conjTranspose_smul, smul_smul]
    · exact two_P_solution hn

/-! ## The channels are coordinates -/

/-- The channels of a source are determined by the source. -/
theorem src_injective : Function.Injective src := by
  intro Z W h
  rw [src_eq, src_eq] at h
  have h00 := congrFun (congrFun h 0) 0
  have h01 := congrFun (congrFun h 0) 1
  have h10 := congrFun (congrFun h 1) 0
  have h11 := congrFun (congrFun h 1) 1
  simp at h00 h01 h10 h11
  funext a
  fin_cases a
  · show Z 0 = W 0
    linear_combination (h00 + h11) / 2
  · show Z 1 = W 1
    linear_combination (I / 2) * (h01 + h10) + (Z 1 - W 1) * I_sq
  · show Z 2 = W 2
    linear_combination (h10 - h01) / 2
  · show Z 3 = W 3
    linear_combination (I / 2) * (h00 - h11) + (Z 3 - W 3) * I_sq

theorem two_eq_src : (2 : ℂ) • (1 : M) = src ![2, 0, 0, 0] := by
  rw [src_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp

/-! ## The source form of one channel -/

theorem norm_exp_I_mul (x : ℝ) : ‖Complex.exp (I * (x : ℝ))‖ = 1 := by
  rw [mul_comm]; exact Complex.norm_exp_ofReal_mul_I x

/-- Every number of modulus 1 is `ε e^{h S/ħ}` for some action `S`. -/
theorem exists_action {hb ε : ℝ} (hhb : hb ≠ 0) (hε : ε = 1 ∨ ε = -1) {u : ℂ} (hu : ‖u‖ = 1) :
    ∃ S : ℝ, (ε : ℂ) * Complex.exp (I * (S / hb : ℝ)) = u := by
  have hv : ‖(ε : ℂ) * u‖ = 1 := by rcases hε with rfl | rfl <;> simp [hu]
  refine ⟨hb * arg ((ε : ℂ) * u), ?_⟩
  have h := Complex.norm_mul_exp_arg_mul_I ((ε : ℂ) * u)
  rw [hv, ofReal_one, one_mul] at h
  rw [mul_div_cancel_left₀ _ hhb, mul_comm I, h, ← mul_assoc]
  rcases hε with rfl | rfl <;> simp

/-- The bound `eq:bound`, first part: in the source form `|Im Z| ≤ 1`, for costs of either sign. -/
theorem Channel.abs_im_le {τE hb ε H : ℝ} {Z : ℂ} (hε : ε = 1 ∨ ε = -1) (h : Channel τE hb ε H Z) :
    |Z.im| ≤ 1 := by
  obtain ⟨A, B, S, hA, hB, hAB, rfl⟩ := h
  have h1 := abs_im_le_norm (((ε * B : ℝ) : ℂ) * Complex.exp (I * (S / hb : ℝ)))
  rw [norm_mul, norm_exp_I_mul, mul_one, norm_real, Real.norm_eq_abs, abs_mul, abs_of_nonneg hB] at h1
  have h2 : |ε| = 1 := by rcases hε with rfl | rfl <;> simp
  rw [add_im, ofReal_im, zero_add]
  rw [h2] at h1
  linarith

/-- In the source form `-1 ≤ Re Z`, for costs of either sign. -/
theorem Channel.neg_one_le_re {τE hb ε H : ℝ} {Z : ℂ} (hε : ε = 1 ∨ ε = -1) (h : Channel τE hb ε H Z) :
    -1 ≤ Z.re := by
  obtain ⟨A, B, S, hA, hB, hAB, rfl⟩ := h
  have h1 := abs_re_le_norm (((ε * B : ℝ) : ℂ) * Complex.exp (I * (S / hb : ℝ)))
  rw [norm_mul, norm_exp_I_mul, mul_one, norm_real, Real.norm_eq_abs, abs_mul, abs_of_nonneg hB] at h1
  have h2 : |ε| = 1 := by rcases hε with rfl | rfl <;> simp
  rw [h2] at h1
  have h3 := (abs_le.1 h1).1
  have h4 : 0 ≤ A * Real.exp (-H / τE) := mul_nonneg hA (Real.exp_pos _).le
  rw [add_re, ofReal_re]
  linarith

theorem exp_cost_le_one {τE H : ℝ} (hτ : 0 < τE) (hH : 0 ≤ H) : Real.exp (-H / τE) ≤ 1 := by
  rw [Real.exp_le_one_iff, neg_div]
  exact neg_nonpos.2 (div_nonneg hH hτ.le)

/-- The bound `eq:bound`, second part: with a cost that is not negative, `|Z| ≤ 1`. -/
theorem Channel.norm_le_one {τE hb ε H : ℝ} {Z : ℂ} (hτ : 0 < τE) (hε : ε = 1 ∨ ε = -1) (hH : 0 ≤ H)
    (h : Channel τE hb ε H Z) : ‖Z‖ ≤ 1 := by
  obtain ⟨A, B, S, hA, hB, hAB, rfl⟩ := h
  have h2 : |ε| = 1 := by rcases hε with rfl | rfl <;> simp
  calc _ ≤ ‖((A * Real.exp (-H / τE) : ℝ) : ℂ)‖ + ‖((ε * B : ℝ) : ℂ) * Complex.exp (I * (S / hb : ℝ))‖ := norm_add_le _ _
    _ = A * Real.exp (-H / τE) + B := by
        rw [norm_mul, norm_exp_I_mul, mul_one, norm_real, norm_real, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul ε, h2,
          one_mul, abs_of_nonneg hB, abs_of_nonneg (mul_nonneg hA (Real.exp_pos _).le)]
    _ ≤ A * 1 + B := by gcongr; exact exp_cost_le_one hτ hH
    _ = 1 := by linarith

/-- The converse of the bound (text after `eq:bound`): every number of modulus at most 1 has the source form with cost 0. -/
theorem channel_of_norm_le_one {τE hb ε : ℝ} (hhb : hb ≠ 0) (hε : ε = 1 ∨ ε = -1) {Z : ℂ} (hZ : ‖Z‖ ≤ 1) :
    Channel τE hb ε 0 Z := by
  have hsq : Z.re ^ 2 + Z.im ^ 2 ≤ 1 := by
    have h := Complex.sq_norm Z
    rw [normSq_apply] at h
    nlinarith [norm_nonneg Z]
  by_cases h1 : Z.re = 1
  · have h0 : Z.im = 0 := by nlinarith [sq_nonneg Z.im]
    refine ⟨1, 0, 0, zero_le_one, le_rfl, by norm_num, ?_⟩
    apply Complex.ext <;> simp [h1, h0]
  · have hr : 0 < 1 - Z.re := by
      have : Z.re ≤ 1 := by nlinarith [sq_nonneg Z.im]
      exact sub_pos.2 (lt_of_le_of_ne this h1)
    set B : ℝ := ((1 - Z.re) ^ 2 + Z.im ^ 2) / (2 * (1 - Z.re)) with hBdef
    have hB : 0 < B := by positivity
    have hB2 : B * (2 * (1 - Z.re)) = (1 - Z.re) ^ 2 + Z.im ^ 2 := div_mul_cancel₀ _ (by positivity)
    have hB1 : B ≤ 1 := by rw [hBdef, div_le_one (by positivity)]; nlinarith
    have hu : ‖(Z - ((1 - B : ℝ) : ℂ)) / (B : ℂ)‖ = 1 := by
      rw [norm_div, norm_real, Real.norm_eq_abs, abs_of_pos hB, div_eq_one_iff_eq hB.ne',
        ← abs_of_nonneg (norm_nonneg _), ← abs_of_pos hB, ← sq_eq_sq_iff_abs_eq_abs, Complex.sq_norm, normSq_apply]
      simp only [sub_re, sub_im, ofReal_re, ofReal_im, abs_of_pos hB]
      nlinarith
    obtain ⟨S, hS⟩ := exists_action hhb hε hu
    refine ⟨1 - B, B, S, by linarith, hB.le, by ring, ?_⟩
    have hBc : (B : ℂ) ≠ 0 := by exact_mod_cast hB.ne'
    have h3 : ((ε * B : ℝ) : ℂ) * Complex.exp (I * (S / hb : ℝ)) = Z - ((1 - B : ℝ) : ℂ) := by
      rw [ofReal_mul, mul_right_comm, hS, div_mul_cancel₀ _ hBc]
    rw [h3]
    simp

/-- For costs that are not negative the source form says exactly `|Z| ≤ 1` (text after `eq:bound`). -/
theorem exists_channel_iff {τE hb ε : ℝ} (hτ : 0 < τE) (hhb : 0 < hb) (hε : ε = 1 ∨ ε = -1) (Z : ℂ) :
    (∃ H, 0 ≤ H ∧ Channel τE hb ε H Z) ↔ ‖Z‖ ≤ 1 :=
  ⟨fun ⟨_, hH, h⟩ => h.norm_le_one hτ hε hH, fun h => ⟨0, le_rfl, channel_of_norm_le_one hhb.ne' hε h⟩⟩

/-! ## Closed sources in the source form -/

/-- Proposition `prop:solutions`, the solution `J = 2`: it is impossible in the source form if the cost of channel 0 is not
negative. (The source form of channel 0 alone is used.) -/
theorem two_not_source {τE hb ε H : ℝ} (hτ : 0 < τE) (hε : ε = 1 ∨ ε = -1) (hH : 0 ≤ H) {Z : Fin 4 → ℂ}
    (hZ : Channel τE hb ε H (Z 0)) : src Z ≠ (2 : ℂ) • (1 : M) := by
  intro h
  rw [two_eq_src] at h
  have h0 : Z 0 = 2 := by rw [src_injective h]; rfl
  have := hZ.norm_le_one hτ hε hH
  rw [h0] at this
  norm_num at this

/-- With a negative cost `J = 2` is possible (text after `prop:solutions`): it has the source form with the cost
`H₀ = -τ_E ln 2` in channel 0 and cost 0 in all other channels. -/
theorem two_source_neg_cost {τE hb ε : ℝ} (hτ : 0 < τE) (hhb : 0 < hb) (hε : ε = 1 ∨ ε = -1) :
    ∃ Z : Fin 4 → ℂ, src Z = (2 : ℂ) • (1 : M) ∧ Channel τE hb ε (-τE * Real.log 2) (Z 0) ∧
      ∀ k, k ≠ 0 → Channel τE hb ε 0 (Z k) := by
  refine ⟨![2, 0, 0, 0], two_eq_src.symm, ⟨1, 0, 0, zero_le_one, le_rfl, by norm_num, ?_⟩, ?_⟩
  · have : -(-τE * Real.log 2) / τE = Real.log 2 := by field_simp
    rw [this, Real.exp_log two_pos]; simp
  · intro k hk
    apply channel_of_norm_le_one hhb.ne' hε
    fin_cases k <;> simp at hk ⊢

/-- The value 1 in the source form with a cost that is not negative: `Z = 1` exactly if (`A = 0` or `H = 0`) and
(`B = 0` or `ε e^{h S/ħ} = 1`). -/
theorem channel_eq_one_iff {τE hb ε H A B S : ℝ} (hτ : 0 < τE) (hε : ε = 1 ∨ ε = -1) (hH : 0 ≤ H)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hAB : A + B = 1) :
    ((A * Real.exp (-H / τE) : ℝ) + (ε * B : ℝ) * Complex.exp (I * (S / hb : ℝ)) : ℂ) = 1 ↔
      (A = 0 ∨ H = 0) ∧ (B = 0 ∨ (ε : ℂ) * Complex.exp (I * (S / hb : ℝ)) = 1) := by
  set w : ℂ := (ε : ℂ) * Complex.exp (I * (S / hb : ℝ)) with hw
  have hwn : ‖w‖ = 1 := by
    rw [hw, norm_mul, norm_exp_I_mul, mul_one, norm_real]; rcases hε with rfl | rfl <;> simp
  have hform : ((ε * B : ℝ) : ℂ) * Complex.exp (I * (S / hb : ℝ)) = (B : ℂ) * w := by
    rw [hw]; push_cast; ring
  rw [hform]
  constructor
  · intro h
    have hre := congrArg re h
    simp only [add_re, ofReal_re, re_ofReal_mul, one_re] at hre
    have hw1 : w.re ≤ 1 := hwn ▸ re_le_norm w
    have ha := exp_cost_le_one hτ hH
    have p1 : 0 ≤ A * (1 - Real.exp (-H / τE)) := mul_nonneg hA (by linarith)
    have p2 : 0 ≤ B * (1 - w.re) := mul_nonneg hB (by linarith)
    have q1 : A * (1 - Real.exp (-H / τE)) = 0 := by nlinarith
    have q2 : B * (1 - w.re) = 0 := by nlinarith
    constructor
    · rcases mul_eq_zero.1 q1 with h0 | h0
      · exact Or.inl h0
      · right
        have : -H / τE = 0 := Real.exp_eq_one_iff _ |>.1 (by linarith)
        rcases div_eq_zero_iff.1 this with h3 | h3
        · linarith
        · exact absurd h3 hτ.ne'
    · rcases mul_eq_zero.1 q2 with h0 | h0
      · exact Or.inl h0
      · right
        have hre1 : w.re = 1 := by linarith
        have hs := Complex.sq_norm w
        rw [normSq_apply, hwn, hre1] at hs
        have him : w.im = 0 := by nlinarith [sq_nonneg w.im]
        exact Complex.ext hre1 him
  · rintro ⟨h1, h2⟩
    have e1 : A * Real.exp (-H / τE) = A := by
      rcases h1 with rfl | rfl <;> simp
    have e2 : (B : ℂ) * w = B := by
      rcases h2 with h2 | h2
      · simp [h2]
      · rw [h2, mul_one]
    rw [e1, e2]
    exact_mod_cast hAB

/-- Proposition `prop:solutions`, the condition in channel 0: if `J = 2 P(n)` has channels `Z`, and channel 0 has the source form
with a cost `H₀ ≥ 0`, weights `A₀, B₀` and action `S₀`, then (`A₀ = 0` or `H₀ = 0`) and (`B₀ = 0` or `ε e^{h S₀/ħ} = 1`). -/
theorem channel_zero_condition {τE hb ε H A B S : ℝ} (hτ : 0 < τE) (hε : ε = 1 ∨ ε = -1) (hH : 0 ≤ H)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hAB : A + B = 1) {Z : Fin 4 → ℂ} {n : Fin 3 → ℝ} (hJ : src Z = (2 : ℂ) • P n)
    (hZ : Z 0 = (A * Real.exp (-H / τE) : ℝ) + (ε * B : ℝ) * Complex.exp (I * (S / hb : ℝ))) :
    (A = 0 ∨ H = 0) ∧ (B = 0 ∨ (ε : ℂ) * Complex.exp (I * (S / hb : ℝ)) = 1) := by
  rw [two_P_eq_src] at hJ
  have h0 : Z 0 = 1 := by rw [src_injective hJ]; rfl
  exact (channel_eq_one_iff hτ hε hH hA hB hAB).1 (hZ ▸ h0)

theorem IsUnitVec.abs_le_one {n : Fin 3 → ℝ} (hn : IsUnitVec n) (k : Fin 3) : |n k| ≤ 1 := by
  rw [← sq_le_one_iff_abs_le_one]
  unfold IsUnitVec at hn
  have h0 := sq_nonneg (n 0)
  have h1 := sq_nonneg (n 1)
  have h2 := sq_nonneg (n 2)
  fin_cases k
  · show n 0 ^ 2 ≤ 1
    linarith
  · show n 1 ^ 2 ≤ 1
    linarith
  · show n 2 ^ 2 ≤ 1
    linarith

/-- Proposition `prop:solutions`, every `n` is attained: for each unit vector `n` there are channels, all in the source form with
cost 0, whose source is the solution `2 P(n)`. -/
theorem every_n_attained {τE hb ε : ℝ} (hhb : 0 < hb) (hε : ε = 1 ∨ ε = -1) {n : Fin 3 → ℝ} (hn : IsUnitVec n) :
    ∃ Z : Fin 4 → ℂ, (∀ a, Channel τE hb ε 0 (Z a)) ∧ src Z = (2 : ℂ) • P n ∧ (2 : ℂ) • src Z = rho (src Z) := by
  refine ⟨![1, I * n 0, I * n 1, I * n 2], fun a => channel_of_norm_le_one hhb.ne' hε ?_, (two_P_eq_src n).symm, ?_⟩
  · have h0 := hn.abs_le_one 0
    have h1 := hn.abs_le_one 1
    have h2 := hn.abs_le_one 2
    fin_cases a <;> simp [h0, h1, h2]
  · rw [← two_P_eq_src]; exact two_P_solution hn

/-- Text after `prop:solutions`: with costs that are not negative, a nonzero source that solves the closure relation is
`2 P(n)`, and so its determinant is 0. -/
theorem closed_source {τE hb ε H : ℝ} (hτ : 0 < τE) (hε : ε = 1 ∨ ε = -1) (hH : 0 ≤ H) {Z : Fin 4 → ℂ}
    (hZ : Channel τE hb ε H (Z 0)) (h0 : src Z ≠ 0) (h : (2 : ℂ) • src Z = rho (src Z)) :
    (∃ n, IsUnitVec n ∧ src Z = (2 : ℂ) • P n) ∧ (src Z).det = 0 := by
  rcases (solutions _).1 h with h1 | h1 | ⟨n, hn, h1⟩
  · exact absurd h1 h0
  · exact absurd h1 (two_not_source hτ hε hH hZ)
  · refine ⟨⟨n, hn, h1⟩, ?_⟩
    rw [h1, two_smul_P, herm, det_pos]
    unfold IsUnitVec at hn
    rw [ofReal_eq_zero]
    linarith

/-! ## The weights of the channels 1, 2, 3 -/

/-- The equation `B² - (1 - B)² a² = n²` for the weight has at most one root `B` in `[0, 1]`. -/
theorem weight_unique {a n B B' : ℝ} (hB : 0 ≤ B) (hB1 : B ≤ 1) (hB' : 0 ≤ B') (hB1' : B' ≤ 1)
    (h : B ^ 2 - (1 - B) ^ 2 * a ^ 2 = n ^ 2) (h' : B' ^ 2 - (1 - B') ^ 2 * a ^ 2 = n ^ 2) : B = B' := by
  have hf : (B - B') * ((B + B') + (2 - B - B') * a ^ 2) = 0 := by linear_combination h - h'
  rcases mul_eq_zero.1 hf with h1 | h1
  · linarith
  · have h2 : 0 ≤ (2 - B - B') * a ^ 2 := mul_nonneg (by linarith) (sq_nonneg a)
    have h3 : B = 0 := by linarith
    have h4 : B' = 0 := by linarith
    rw [h3, h4]

/-- Text after `prop:solutions`: for a given cost `H` of either sign, a channel with the value `h n`, `|n| ≤ 1`, has the source
form with exactly one weight `B`. This weight is positive, it is the stated function of `n` and `H`, and the phase factor
`ε e^{h S/ħ}` is `(h n - (1 - B) e^{-H/τ_E}) / B`. -/
theorem weight_of_closed {τE hb ε H n : ℝ} (hτ : 0 < τE) (hhb : 0 < hb) (hε : ε = 1 ∨ ε = -1) (hn : |n| ≤ 1) :
    ∃ B : ℝ, 0 < B ∧ B ≤ 1 ∧
      (H ≠ 0 → B = (√(Real.exp (-H / τE) ^ 2 + n ^ 2 * (1 - Real.exp (-H / τE) ^ 2)) - Real.exp (-H / τE) ^ 2) /
        (1 - Real.exp (-H / τE) ^ 2)) ∧
      (H = 0 → B = (1 + n ^ 2) / 2) ∧
      (∃ S : ℝ, I * n = ((1 - B) * Real.exp (-H / τE) : ℝ) + (ε * B : ℝ) * Complex.exp (I * (S / hb : ℝ))) ∧
      ∀ A' B' S' : ℝ, 0 ≤ A' → 0 ≤ B' → A' + B' = 1 →
        I * n = (A' * Real.exp (-H / τE) : ℝ) + (ε * B' : ℝ) * Complex.exp (I * (S' / hb : ℝ)) →
        B' = B ∧ (ε : ℂ) * Complex.exp (I * (S' / hb : ℝ)) = (I * n - ((1 - B) * Real.exp (-H / τE) : ℝ)) / B := by
  set a : ℝ := Real.exp (-H / τE) with hadef
  have ha : 0 < a := Real.exp_pos _
  have hn2 : n ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one n).2 hn
  -- a representation satisfies the equation for the weight
  have key : ∀ A' B' S' : ℝ, 0 ≤ B' → A' + B' = 1 →
      I * n = (A' * a : ℝ) + (ε * B' : ℝ) * Complex.exp (I * (S' / hb : ℝ)) →
      B' ^ 2 - (1 - B') ^ 2 * a ^ 2 = n ^ 2 := by
    intro A' B' S' hB' hAB' h
    have h1 : ((ε * B' : ℝ) : ℂ) * Complex.exp (I * (S' / hb : ℝ)) = I * n - (A' * a : ℝ) := by rw [h]; ring
    have h2 := congrArg (fun z : ℂ => ‖z‖ ^ 2) h1
    simp only [norm_mul, norm_exp_I_mul, mul_one, norm_real, Real.norm_eq_abs, ← abs_mul, sq_abs] at h2
    rw [Complex.sq_norm, normSq_apply] at h2
    simp [-abs_mul] at h2
    have hε2 : ε ^ 2 = 1 := by rcases hε with rfl | rfl <;> norm_num
    have hA' : A' = 1 - B' := by linarith
    subst hA'
    have h3 : (ε * B') ^ 2 = B' ^ 2 := by rw [mul_pow, hε2, one_mul]
    nlinarith
  -- the root
  obtain ⟨B, hB0, hB1, hBeq, hBf, hBz⟩ : ∃ B : ℝ, 0 < B ∧ B ≤ 1 ∧ B ^ 2 - (1 - B) ^ 2 * a ^ 2 = n ^ 2 ∧
      (H ≠ 0 → B = (√(a ^ 2 + n ^ 2 * (1 - a ^ 2)) - a ^ 2) / (1 - a ^ 2)) ∧ (H = 0 → B = (1 + n ^ 2) / 2) := by
    by_cases hH : H = 0
    · have ha1 : a = 1 := by rw [hadef, hH]; simp
      exact ⟨(1 + n ^ 2) / 2, by positivity, by linarith, by rw [ha1]; ring, fun h => absurd hH h, fun _ => rfl⟩
    · have ha1 : a ≠ 1 := by
        intro h
        rcases div_eq_zero_iff.1 ((Real.exp_eq_one_iff _).1 h) with h3 | h3
        · exact hH (by linarith)
        · exact hτ.ne' h3
      have hd : 1 - a ^ 2 ≠ 0 := by
        intro h
        have : (a - 1) * (a + 1) = 0 := by linarith
        rcases mul_eq_zero.1 this with h | h
        · exact ha1 (by linarith)
        · linarith
      have hD : 0 ≤ a ^ 2 + n ^ 2 * (1 - a ^ 2) := by nlinarith [sq_nonneg n, sq_nonneg a]
      set r := √(a ^ 2 + n ^ 2 * (1 - a ^ 2)) with hr
      have hr0 : 0 ≤ r := Real.sqrt_nonneg _
      have hr2 : r ^ 2 = a ^ 2 + n ^ 2 * (1 - a ^ 2) := Real.sq_sqrt hD
      have hBd : (r - a ^ 2) / (1 - a ^ 2) * (1 - a ^ 2) = r - a ^ 2 := div_mul_cancel₀ _ hd
      set B := (r - a ^ 2) / (1 - a ^ 2) with hB
      have heq : B ^ 2 - (1 - B) ^ 2 * a ^ 2 = n ^ 2 := by
        have : (B ^ 2 - (1 - B) ^ 2 * a ^ 2 - n ^ 2) * (1 - a ^ 2) = 0 := by
          have e1 : r = B * (1 - a ^ 2) + a ^ 2 := by linarith
          rw [e1] at hr2
          linear_combination hr2
        have := (mul_eq_zero.1 this).resolve_right hd
        linarith
      have hsign : 0 < B ∧ B ≤ 1 := by
        rcases lt_or_gt_of_ne hd with hneg | hpos
        · have ha2 : 1 < a ^ 2 := by linarith
          have h1 : r < a ^ 2 := by nlinarith [mul_nonneg (sq_nonneg n) (by linarith : (0:ℝ) ≤ a ^ 2 - 1)]
          have h2 : 1 ≤ r := by nlinarith
          constructor
          · exact div_pos_of_neg_of_neg (by linarith) hneg
          · rw [hB, div_le_one_of_neg hneg]; linarith
        · have ha2 : a ^ 2 < 1 := by linarith
          have ha3 : 0 < a ^ 2 := by positivity
          have h1 : a ^ 2 < r := by nlinarith [mul_nonneg (sq_nonneg n) hpos.le]
          have h2 : r ≤ 1 := by nlinarith
          constructor
          · exact div_pos (by linarith) hpos
          · rw [hB, div_le_one hpos]; linarith
      exact ⟨B, hsign.1, hsign.2, heq, fun _ => rfl, fun h => absurd h hH⟩
  have hBc : (B : ℂ) ≠ 0 := by exact_mod_cast hB0.ne'
  refine ⟨B, hB0, hB1, hBf, hBz, ?_, ?_⟩
  · have hu : ‖(I * n - ((1 - B) * a : ℝ)) / (B : ℂ)‖ = 1 := by
      rw [norm_div, norm_real, Real.norm_eq_abs, abs_of_pos hB0, div_eq_one_iff_eq hB0.ne',
        ← abs_of_nonneg (norm_nonneg _), ← abs_of_pos hB0, ← sq_eq_sq_iff_abs_eq_abs, Complex.sq_norm, normSq_apply]
      simp [abs_of_pos hB0]
      nlinarith
    obtain ⟨S, hS⟩ := exists_action hhb.ne' hε hu
    refine ⟨S, ?_⟩
    rw [ofReal_mul ε B, mul_right_comm, hS, div_mul_cancel₀ _ hBc]
    ring
  · intro A' B' S' hA' hB' hAB' h
    have e := weight_unique hB' (by linarith) hB0.le hB1 (key A' B' S' hB' hAB' h) hBeq
    refine ⟨e, ?_⟩
    subst e
    have hA'' : A' = 1 - B' := by linarith
    subst hA''
    rw [eq_div_iff hBc, h]
    push_cast
    ring

end CausalDynamics
