/-
Toy-model propositions for docs/papers/gaza_information_asymmetry: the ranking-round proposition
(LaTeX label prop:feedback) and the lemons proposition (LaTeX label prop:lemons).  The propositions
are cited here by label, because their numbers change when the paper is reorganised.  Tags A0-A3
are clauses (i)-(iv) of prop:feedback; tags B1-B4 are clauses (i)-(iv) of prop:lemons.

Ranking round (prop:feedback).  Engagement weights wA, wB > 0, ρ = wA / wB.
  Share update   S(p) = p wA / (p wA + (1 - p) wB)      (`step`)
  Odds           o(p) = p / (1 - p)                     (written out in every statement)
  Sequence       p_0 ∈ (0,1), p_{t+1} = S(p_t)          (`iter`)

Lemons model (prop:lemons).  Parameters a, m > 0.
  Credibility map       F(c) = a c / (a c + m)          (`lemonsF`)
  Sequence              c_0 > 0, c_{n+1} = F(c_n)       (`lemonsIter`)
  Interior fixed point  c* = 1 - m / a                  (written out in every statement)

Clause index (clause: theorems; auxiliary lemmas in brackets).
prop:feedback
  A0  S maps (0,1) into (0,1); every p_t ∈ (0,1):   step_mapsTo, iter_mem_Ioo
  A1  o(S(p)) = ρ o(p) on (0,1):                    odds_step
  A2  o(p_t) = ρ^t o(p_0); closed form of p_t:      iter_odds, iter_closed  [odds_closed]
  A3  ρ > 1 (iff wB < wA): odds and share rise
      strictly at every round; p_t → 1:             one_lt_rho_iff, iter_odds_lt, iter_lt,
                                                    iter_tendsto_one  [odds_strict_mono, lt_step]
prop:lemons
  B1  F(0) = 0:                                     lemonsF_zero
  B2  for c > 0, F(c) = c iff c = c*; a fixed
      point c > 0 exists iff m < a; 0 < c* < 1:     lemonsF_fixed_iff, lemonsF_exists_fixed_iff,
                                                    lemonsF_cstar  [lemons_fixed]
  B3  a ≤ m: F(c) < c for c > 0; c_n → 0:           lemons_collapse, lemonsF_lt_self_of_le,
                                                    lemonsIter_tendsto_zero  [lemonsIter_inv_ge]
  B4  m < a: F(c) > c on (0,c*), F(c) < c above c*; lemonsF_gt_self, lemonsF_lt_self,
      F'(c) = a m / (a c + m)^2 for c ≥ 0;          lemonsF_hasDerivAt, lemonsF_deriv,
      F'(0) = a/m > 1, F'(c*) = m/a < 1;            lemonsF_hasDerivAt_zero, lemonsF_deriv_zero,
                                                    lemonsF_hasDerivAt_cstar, lemonsF_deriv_cstar,
      c_n → c*:                                     lemonsIter_tendsto_cstar
                                                    [lemonsIter_inv_closed]
-/
import Mathlib

namespace FeedbackLoop

/-! ## The ranking round (prop:feedback) -/

/-- One ranking step: the share of a content type after reweighting by engagement weights. -/
noncomputable def step (wA wB p : ℝ) : ℝ := p * wA / (p * wA + (1 - p) * wB)

/-- The share sequence: `p_0 = p0` and `p_{t+1} = S(p_t)`. -/
noncomputable def iter (wA wB p0 : ℝ) : ℕ → ℝ
  | 0 => p0
  | t + 1 => step wA wB (iter wA wB p0 t)

/-- `p_0 = p0`. -/
@[simp] theorem iter_zero (wA wB p0 : ℝ) : iter wA wB p0 0 = p0 := rfl

/-- `p_{t+1} = S(p_t)`. -/
@[simp] theorem iter_succ (wA wB p0 : ℝ) (t : ℕ) :
    iter wA wB p0 (t + 1) = step wA wB (iter wA wB p0 t) := rfl

/-- The recursive sequence is the `t`-fold iterate of `S` applied to `p0`. -/
theorem iter_eq_iterate (wA wB p0 : ℝ) (t : ℕ) : iter wA wB p0 t = (step wA wB)^[t] p0 := by
  induction t with
  | zero => rfl
  | succ n ih => rw [iter_succ, ih, Function.iterate_succ_apply']

/-- (A0) `S` maps the open interval `(0,1)` into itself. -/
theorem step_mapsTo (wA wB : ℝ) (hA : 0 < wA) (hB : 0 < wB) :
    Set.MapsTo (step wA wB) (Set.Ioo 0 1) (Set.Ioo 0 1) := by
  rintro p ⟨hp0, hp1⟩
  have h1 : 0 < 1 - p := by linarith
  have hN : 0 < p * wA := mul_pos hp0 hA
  have hM : 0 < (1 - p) * wB := mul_pos h1 hB
  have hD : 0 < p * wA + (1 - p) * wB := add_pos hN hM
  refine ⟨div_pos hN hD, ?_⟩
  show p * wA / (p * wA + (1 - p) * wB) < 1
  rw [div_lt_one hD]
  linarith

/-- (A0) Hence every term of the share sequence lies in `(0,1)`. -/
theorem iter_mem_Ioo (wA wB p0 : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p0) (hp1 : p0 < 1)
    (t : ℕ) : iter wA wB p0 t ∈ Set.Ioo (0 : ℝ) 1 := by
  induction t with
  | zero => exact ⟨hp0, hp1⟩
  | succ n ih => exact step_mapsTo wA wB hA hB ih

/-- (A1) Odds of the engagement-favoured type multiply by ρ = wA/wB at each step. -/
theorem odds_step (wA wB p : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p) (hp1 : p < 1) :
    step wA wB p / (1 - step wA wB p) = (wA / wB) * (p / (1 - p)) := by
  unfold step
  have h1 : 0 < 1 - p := by linarith
  have hD : 0 < p * wA + (1 - p) * wB := by positivity
  have hne : p * wA + (1 - p) * wB - p * wA ≠ 0 := by
    have : p * wA + (1 - p) * wB - p * wA = (1 - p) * wB := by ring
    rw [this]; positivity
  rw [one_sub_div hD.ne', div_div_div_cancel_right₀ hD.ne']
  have : p * wA + (1 - p) * wB - p * wA = (1 - p) * wB := by ring
  rw [this]
  field_simp

/-- Closed form of the odds: o_t = ρ^t o_0. -/
theorem odds_closed (ρ : ℝ) (o : ℕ → ℝ) (h : ∀ t, o (t + 1) = ρ * o t) :
    ∀ t, o t = ρ ^ t * o 0 := by
  intro t
  induction t with
  | zero => simp
  | succ n ih => rw [h n, ih, pow_succ]; ring

/-- With ρ > 1 and positive initial odds, the odds rise strictly at every step. -/
theorem odds_strict_mono (ρ o0 : ℝ) (hρ : 1 < ρ) (ho : 0 < o0) (t : ℕ) :
    ρ ^ t * o0 < ρ ^ (t + 1) * o0 := by
  have hpos : 0 < ρ ^ t := pow_pos (by linarith) t
  rw [pow_succ]
  nlinarith [mul_pos hpos ho]

/-- (A2) Odds along the share sequence: `o(p_t) = ρ^t · o(p_0)`. -/
theorem iter_odds (wA wB p0 : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p0) (hp1 : p0 < 1)
    (t : ℕ) :
    iter wA wB p0 t / (1 - iter wA wB p0 t) = (wA / wB) ^ t * (p0 / (1 - p0)) := by
  have h := odds_closed (wA / wB) (fun s => iter wA wB p0 s / (1 - iter wA wB p0 s))
    (fun s => by
      have hs := iter_mem_Ioo wA wB p0 hA hB hp0 hp1 s
      exact odds_step wA wB (iter wA wB p0 s) hA hB hs.1 hs.2) t
  simpa using h

/-- (A2) Closed form of the share sequence: `p_t = p_0 ρ^t / (p_0 ρ^t + 1 - p_0)`. -/
theorem iter_closed (wA wB p0 : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p0) (hp1 : p0 < 1)
    (t : ℕ) :
    iter wA wB p0 t = p0 * (wA / wB) ^ t / (p0 * (wA / wB) ^ t + 1 - p0) := by
  have hodds := iter_odds wA wB p0 hA hB hp0 hp1 t
  obtain ⟨hq0, hq1⟩ := iter_mem_Ioo wA wB p0 hA hB hp0 hp1 t
  have hρ : 0 < (wA / wB) ^ t := pow_pos (div_pos hA hB) t
  have h1 : 0 < 1 - p0 := by linarith
  have h2 : 0 < 1 - iter wA wB p0 t := by linarith
  have hD : 0 < p0 * (wA / wB) ^ t + 1 - p0 := by nlinarith [mul_pos hp0 hρ]
  have hk : p0 / (1 - p0) * (1 - p0) = p0 := div_mul_cancel₀ p0 h1.ne'
  rw [div_eq_iff h2.ne'] at hodds
  rw [eq_div_iff hD.ne']
  linear_combination (1 - p0) * hodds
    + (wA / wB) ^ t * (1 - iter wA wB p0 t) * hk

/-- (A3) `ρ > 1` says exactly that `wB < wA`. -/
theorem one_lt_rho_iff (wA wB : ℝ) (hB : 0 < wB) : 1 < wA / wB ↔ wB < wA :=
  one_lt_div hB

/-- (A3) If ρ > 1 the odds rise strictly at every round: `o(p_t) < o(p_{t+1})`. -/
theorem iter_odds_lt (wA wB p0 : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p0) (hp1 : p0 < 1)
    (hρ : 1 < wA / wB) (t : ℕ) :
    iter wA wB p0 t / (1 - iter wA wB p0 t)
      < iter wA wB p0 (t + 1) / (1 - iter wA wB p0 (t + 1)) := by
  rw [iter_odds wA wB p0 hA hB hp0 hp1 t, iter_odds wA wB p0 hA hB hp0 hp1 (t + 1)]
  exact odds_strict_mono (wA / wB) (p0 / (1 - p0)) hρ (div_pos hp0 (by linarith)) t

/-- If ρ > 1, one ranking round strictly raises every share in `(0,1)`: `p < S(p)`. -/
theorem lt_step (wA wB p : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p) (hp1 : p < 1)
    (hρ : 1 < wA / wB) : p < step wA wB p := by
  have hAB : wB < wA := (one_lt_div hB).mp hρ
  have h1 : 0 < 1 - p := by linarith
  have hD : 0 < p * wA + (1 - p) * wB := by positivity
  unfold step
  rw [lt_div_iff₀ hD]
  nlinarith [mul_pos (mul_pos hp0 h1) (sub_pos.mpr hAB)]

/-- (A3) If ρ > 1 the share rises strictly at every round: `p_t < p_{t+1}`. -/
theorem iter_lt (wA wB p0 : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p0) (hp1 : p0 < 1)
    (hρ : 1 < wA / wB) (t : ℕ) : iter wA wB p0 t < iter wA wB p0 (t + 1) := by
  obtain ⟨hq0, hq1⟩ := iter_mem_Ioo wA wB p0 hA hB hp0 hp1 t
  exact lt_step wA wB (iter wA wB p0 t) hA hB hq0 hq1 hρ

/-- (A3) If ρ > 1 the share tends to 1: `p_t → 1` as `t → ∞`. -/
theorem iter_tendsto_one (wA wB p0 : ℝ) (hA : 0 < wA) (hB : 0 < wB) (hp0 : 0 < p0)
    (hp1 : p0 < 1) (hρ : 1 < wA / wB) :
    Filter.Tendsto (iter wA wB p0) Filter.atTop (nhds 1) := by
  have hpow : Filter.Tendsto (fun t : ℕ => (wA / wB) ^ t) Filter.atTop Filter.atTop :=
    tendsto_pow_atTop_atTop_of_one_lt hρ
  have hden : Filter.Tendsto (fun t : ℕ => p0 * (wA / wB) ^ t + (1 - p0))
      Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_add_const_right _ (1 - p0) (hpow.const_mul_atTop hp0)
  have hfrac : Filter.Tendsto (fun t : ℕ => (1 - p0) / (p0 * (wA / wB) ^ t + (1 - p0)))
      Filter.atTop (nhds 0) :=
    hden.const_div_atTop (1 - p0)
  have hlim : Filter.Tendsto
      (fun t : ℕ => 1 - (1 - p0) / (p0 * (wA / wB) ^ t + (1 - p0)))
      Filter.atTop (nhds (1 - 0)) :=
    tendsto_const_nhds.sub hfrac
  rw [sub_zero] at hlim
  refine hlim.congr (fun t => ?_)
  have hD : 0 < p0 * (wA / wB) ^ t + (1 - p0) := by
    have := mul_pos hp0 (pow_pos (div_pos hA hB) t)
    linarith
  have hD' : p0 * (wA / wB) ^ t + 1 - p0 = p0 * (wA / wB) ^ t + (1 - p0) := by ring
  rw [iter_closed wA wB p0 hA hB hp0 hp1 t, hD', eq_div_iff hD.ne', sub_mul, one_mul,
    div_mul_cancel₀ _ hD.ne']
  ring

/-! ## The lemons model (prop:lemons) -/

/-- Credibility map of the lemons model: `F(c) = a c / (a c + m)`. -/
noncomputable def lemonsF (a m c : ℝ) : ℝ := a * c / (a * c + m)

/-- The credibility sequence: `c_0 = c0` and `c_{n+1} = F(c_n)`. -/
noncomputable def lemonsIter (a m c0 : ℝ) : ℕ → ℝ
  | 0 => c0
  | n + 1 => lemonsF a m (lemonsIter a m c0 n)

/-- `c_0 = c0`. -/
@[simp] theorem lemonsIter_zero (a m c0 : ℝ) : lemonsIter a m c0 0 = c0 := rfl

/-- `c_{n+1} = F(c_n)`. -/
@[simp] theorem lemonsIter_succ (a m c0 : ℝ) (n : ℕ) :
    lemonsIter a m c0 (n + 1) = lemonsF a m (lemonsIter a m c0 n) := rfl

/-- The recursive sequence is the `n`-fold iterate of `F` applied to `c0`. -/
theorem lemonsIter_eq_iterate (a m c0 : ℝ) (n : ℕ) :
    lemonsIter a m c0 n = (lemonsF a m)^[n] c0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [lemonsIter_succ, ih, Function.iterate_succ_apply']

/-- (B1) `F(0) = 0`: zero credibility is always a fixed point. -/
theorem lemonsF_zero (a m : ℝ) : lemonsF a m 0 = 0 := by
  simp [lemonsF]

/-- Lemons model: an interior fixed point of F(c) = a c / (a c + m) equals 1 - m/a. -/
theorem lemons_fixed (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hc : 0 < c)
    (h : c = a * c / (a * c + m)) : c = 1 - m / a := by
  have hD : 0 < a * c + m := by positivity
  have h1 : c * (a * c + m) = a * c := by
    rw [eq_div_iff hD.ne'] at h; linarith
  have h2 : a * c + m = a := by
    have := mul_left_cancel₀ hc.ne' (h1.trans (mul_comm a c))
    linarith
  field_simp
  linarith

/-- (B2) For `c > 0`: `F(c) = c` if and only if `c = 1 - m/a`. -/
theorem lemonsF_fixed_iff (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hc : 0 < c) :
    lemonsF a m c = c ↔ c = 1 - m / a := by
  constructor
  · intro h
    exact lemons_fixed a m c ha hm hc h.symm
  · intro h
    have hma : a * (m / a) = m := mul_div_cancel₀ m ha.ne'
    have h2 : a * c + m = a := by linear_combination a * h - hma
    unfold lemonsF
    rw [h2, mul_div_cancel_left₀ c ha.ne']

/-- (B2) A fixed point `c > 0` exists if and only if `m < a`. -/
theorem lemonsF_exists_fixed_iff (a m : ℝ) (ha : 0 < a) (hm : 0 < m) :
    (∃ c, 0 < c ∧ lemonsF a m c = c) ↔ m < a := by
  constructor
  · rintro ⟨c, hc, h⟩
    have hc' : c = 1 - m / a := (lemonsF_fixed_iff a m c ha hm hc).mp h
    have hlt : m / a < 1 := by linarith
    exact (div_lt_one ha).mp hlt
  · intro hma
    have hpos : 0 < 1 - m / a := sub_pos.mpr ((div_lt_one ha).mpr hma)
    exact ⟨1 - m / a, hpos, (lemonsF_fixed_iff a m _ ha hm hpos).mpr rfl⟩

/-- (B2) When `m < a`, the number `c* = 1 - m/a` satisfies `0 < c* < 1` and `F(c*) = c*`. -/
theorem lemonsF_cstar (a m : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a) :
    0 < 1 - m / a ∧ 1 - m / a < 1 ∧ lemonsF a m (1 - m / a) = 1 - m / a := by
  have hpos : 0 < 1 - m / a := sub_pos.mpr ((div_lt_one ha).mpr hma)
  have hr : 0 < m / a := div_pos hm ha
  exact ⟨hpos, by linarith, (lemonsF_fixed_iff a m _ ha hm hpos).mpr rfl⟩

/-- Lemons model: when planted volume m is at least a = G V / K, F(c) < c on c > 0 (collapse). -/
theorem lemons_collapse (a m c : ℝ) (ha : 0 < a) (hm : a ≤ m) (hc : 0 < c) :
    a * c / (a * c + m) < c := by
  have hD : 0 < a * c + m := by nlinarith [mul_pos ha hc]
  rw [div_lt_iff₀ hD]
  nlinarith [mul_pos ha hc, mul_pos (mul_pos ha hc) hc]

/-- (B3) If `a ≤ m` then `F(c) < c` for every `c > 0`: `lemons_collapse` stated with `lemonsF`. -/
theorem lemonsF_lt_self_of_le (a m c : ℝ) (ha : 0 < a) (ham : a ≤ m) (hc : 0 < c) :
    lemonsF a m c < c :=
  lemons_collapse a m c ha ham hc

/-- `F` maps positive credibility to positive credibility. -/
theorem lemonsF_pos (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hc : 0 < c) : 0 < lemonsF a m c := by
  unfold lemonsF
  positivity

/-- Every term of the credibility sequence is positive. -/
theorem lemonsIter_pos (a m c0 : ℝ) (ha : 0 < a) (hm : 0 < m) (hc0 : 0 < c0) (n : ℕ) :
    0 < lemonsIter a m c0 n := by
  induction n with
  | zero => exact hc0
  | succ n ih => exact lemonsF_pos a m _ ha hm ih

/-- Reciprocal form of one step: `1 / F(c) = 1 + (m/a) · (1/c)`. -/
theorem lemonsF_inv (a m c : ℝ) (ha : a ≠ 0) (hc : c ≠ 0) :
    (lemonsF a m c)⁻¹ = 1 + m / a * c⁻¹ := by
  unfold lemonsF
  rw [inv_div]
  field_simp

/-- If `a ≤ m` the reciprocals grow at least linearly: `1/c_0 + n ≤ 1/c_n`. -/
theorem lemonsIter_inv_ge (a m c0 : ℝ) (ha : 0 < a) (ham : a ≤ m) (hc0 : 0 < c0) (n : ℕ) :
    c0⁻¹ + n ≤ (lemonsIter a m c0 n)⁻¹ := by
  have hm : 0 < m := lt_of_lt_of_le ha ham
  have hr : 1 ≤ m / a := (one_le_div ha).mpr ham
  induction n with
  | zero => simp
  | succ n ih =>
    have hpos := lemonsIter_pos a m c0 ha hm hc0 n
    have hu : 0 < (lemonsIter a m c0 n)⁻¹ := inv_pos.mpr hpos
    have hmul := mul_le_mul_of_nonneg_right hr hu.le
    rw [lemonsIter_succ, lemonsF_inv a m _ ha.ne' hpos.ne']
    push_cast
    linarith

/-- (B3) If `a ≤ m`, credibility tends to `0` from every starting point `c_0 > 0`. -/
theorem lemonsIter_tendsto_zero (a m c0 : ℝ) (ha : 0 < a) (ham : a ≤ m) (hc0 : 0 < c0) :
    Filter.Tendsto (lemonsIter a m c0) Filter.atTop (nhds 0) := by
  have h1 : Filter.Tendsto (fun n : ℕ => c0⁻¹ + (n : ℝ)) Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_add_const_left _ c0⁻¹ tendsto_natCast_atTop_atTop
  have h2 : Filter.Tendsto (fun n : ℕ => (lemonsIter a m c0 n)⁻¹) Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_mono (lemonsIter_inv_ge a m c0 ha ham hc0) h1
  have h3 := tendsto_inv_atTop_zero.comp h2
  refine h3.congr (fun n => ?_)
  simp

/-- (B4) `F(c) > c` for `0 < c < c* = 1 - m/a`.
The case hypothesis `m < a` is not listed because `0 < c < 1 - m/a` already forces it. -/
theorem lemonsF_gt_self (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hc : 0 < c)
    (hc' : c < 1 - m / a) : c < lemonsF a m c := by
  have hD : 0 < a * c + m := by positivity
  have hmul : a * (m / a) = m := mul_div_cancel₀ m ha.ne'
  have h : a * c + m < a := by
    have := mul_lt_mul_of_pos_left hc' ha
    linarith
  unfold lemonsF
  rw [lt_div_iff₀ hD]
  nlinarith [mul_pos hc (sub_pos.mpr h)]

/-- (B4) If `m < a` then `F(c) < c` for `c > c* = 1 - m/a`. -/
theorem lemonsF_lt_self (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a)
    (hc : 1 - m / a < c) : lemonsF a m c < c := by
  have hcs : 0 < 1 - m / a := sub_pos.mpr ((div_lt_one ha).mpr hma)
  have hc0 : 0 < c := hcs.trans hc
  have hD : 0 < a * c + m := by positivity
  have hmul : a * (m / a) = m := mul_div_cancel₀ m ha.ne'
  have h : a < a * c + m := by
    have := mul_lt_mul_of_pos_left hc ha
    linarith
  unfold lemonsF
  rw [div_lt_iff₀ hD]
  nlinarith [mul_pos hc0 (sub_pos.mpr h)]

/-- (B4) `F` has derivative `a m / (a c + m)^2` at every `c ≥ 0`. -/
theorem lemonsF_hasDerivAt (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hc : 0 ≤ c) :
    HasDerivAt (lemonsF a m) (a * m / (a * c + m) ^ 2) c := by
  have hD : 0 < a * c + m := by positivity
  have h1 : HasDerivAt (fun x : ℝ => a * x) a c := by
    simpa using (hasDerivAt_id' c).const_mul a
  have h2 : HasDerivAt (fun x : ℝ => a * x + m) a c := h1.add_const m
  have h3 := h1.fun_div h2 hD.ne'
  have hval : (a * (a * c + m) - a * c * a) / (a * c + m) ^ 2 = a * m / (a * c + m) ^ 2 := by
    congr 1
    ring
  rw [hval] at h3
  exact h3

/-- (B4) In `deriv` form: `F'(c) = a m / (a c + m)^2` for `c ≥ 0`. -/
theorem lemonsF_deriv (a m c : ℝ) (ha : 0 < a) (hm : 0 < m) (hc : 0 ≤ c) :
    deriv (lemonsF a m) c = a * m / (a * c + m) ^ 2 :=
  (lemonsF_hasDerivAt a m c ha hm hc).deriv

/-- (B4) If `m < a`: `F` has derivative `a/m` at `0`, and `a/m > 1`. -/
theorem lemonsF_hasDerivAt_zero (a m : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a) :
    HasDerivAt (lemonsF a m) (a / m) 0 ∧ 1 < a / m := by
  refine ⟨?_, (one_lt_div hm).mpr hma⟩
  have h := lemonsF_hasDerivAt a m 0 ha hm le_rfl
  have hden : a * 0 + m = m := by ring
  have hval : a * m / (a * 0 + m) ^ 2 = a / m := by
    rw [hden]
    field_simp
  rwa [hval] at h

/-- (B4) If `m < a`: `F` has derivative `m/a` at `c* = 1 - m/a`, and `m/a < 1`. -/
theorem lemonsF_hasDerivAt_cstar (a m : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a) :
    HasDerivAt (lemonsF a m) (m / a) (1 - m / a) ∧ m / a < 1 := by
  have hlt : m / a < 1 := (div_lt_one ha).mpr hma
  refine ⟨?_, hlt⟩
  have h := lemonsF_hasDerivAt a m (1 - m / a) ha hm (by linarith)
  have hmul : a * (m / a) = m := mul_div_cancel₀ m ha.ne'
  have hden : a * (1 - m / a) + m = a := by linear_combination -hmul
  have hval : a * m / (a * (1 - m / a) + m) ^ 2 = m / a := by
    rw [hden]
    field_simp
  rwa [hval] at h

/-- (B4) If `m < a`: `F'(0) = a/m > 1`. -/
theorem lemonsF_deriv_zero (a m : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a) :
    deriv (lemonsF a m) 0 = a / m ∧ 1 < a / m :=
  ⟨(lemonsF_hasDerivAt_zero a m ha hm hma).1.deriv, (lemonsF_hasDerivAt_zero a m ha hm hma).2⟩

/-- (B4) If `m < a`: `F'(c*) = m/a < 1` at `c* = 1 - m/a`. -/
theorem lemonsF_deriv_cstar (a m : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a) :
    deriv (lemonsF a m) (1 - m / a) = m / a ∧ m / a < 1 :=
  ⟨(lemonsF_hasDerivAt_cstar a m ha hm hma).1.deriv,
    (lemonsF_hasDerivAt_cstar a m ha hm hma).2⟩

/-- If `m < a`, closed form of the reciprocals: with `r = m/a`,
`1/c_n = 1/(1-r) + r^n (1/c_0 - 1/(1-r))`. -/
theorem lemonsIter_inv_closed (a m c0 : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a)
    (hc0 : 0 < c0) (n : ℕ) :
    (lemonsIter a m c0 n)⁻¹
      = (1 - m / a)⁻¹ + (m / a) ^ n * (c0⁻¹ - (1 - m / a)⁻¹) := by
  have hs : 0 < 1 - m / a := sub_pos.mpr ((div_lt_one ha).mpr hma)
  have hK : (1 - m / a)⁻¹ * (1 - m / a) = 1 := inv_mul_cancel₀ hs.ne'
  induction n with
  | zero => simp
  | succ n ih =>
    have hpos := lemonsIter_pos a m c0 ha hm hc0 n
    rw [lemonsIter_succ, lemonsF_inv a m _ ha.ne' hpos.ne', ih, pow_succ]
    linear_combination (-1 : ℝ) * hK

/-- (B4) If `m < a`, credibility tends to `c* = 1 - m/a` from every starting point `c_0 > 0`. -/
theorem lemonsIter_tendsto_cstar (a m c0 : ℝ) (ha : 0 < a) (hm : 0 < m) (hma : m < a)
    (hc0 : 0 < c0) :
    Filter.Tendsto (lemonsIter a m c0) Filter.atTop (nhds (1 - m / a)) := by
  have hr0 : 0 ≤ m / a := (div_pos hm ha).le
  have hr1 : m / a < 1 := (div_lt_one ha).mpr hma
  have hs : 0 < 1 - m / a := sub_pos.mpr hr1
  have hpow : Filter.Tendsto (fun n : ℕ => (m / a) ^ n) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1
  have hu : Filter.Tendsto
      (fun n : ℕ => (1 - m / a)⁻¹ + (m / a) ^ n * (c0⁻¹ - (1 - m / a)⁻¹))
      Filter.atTop (nhds ((1 - m / a)⁻¹ + 0 * (c0⁻¹ - (1 - m / a)⁻¹))) :=
    tendsto_const_nhds.add (hpow.mul_const _)
  rw [zero_mul, add_zero] at hu
  have hu' : Filter.Tendsto (fun n : ℕ => (lemonsIter a m c0 n)⁻¹) Filter.atTop
      (nhds (1 - m / a)⁻¹) :=
    hu.congr (fun n => (lemonsIter_inv_closed a m c0 ha hm hma hc0 n).symm)
  have hinv := hu'.inv₀ (inv_ne_zero hs.ne')
  simp only [inv_inv] at hinv
  exact hinv

end FeedbackLoop

#print axioms FeedbackLoop.iter_zero
#print axioms FeedbackLoop.iter_succ
#print axioms FeedbackLoop.iter_eq_iterate
#print axioms FeedbackLoop.step_mapsTo
#print axioms FeedbackLoop.iter_mem_Ioo
#print axioms FeedbackLoop.odds_step
#print axioms FeedbackLoop.odds_closed
#print axioms FeedbackLoop.odds_strict_mono
#print axioms FeedbackLoop.iter_odds
#print axioms FeedbackLoop.iter_closed
#print axioms FeedbackLoop.one_lt_rho_iff
#print axioms FeedbackLoop.iter_odds_lt
#print axioms FeedbackLoop.lt_step
#print axioms FeedbackLoop.iter_lt
#print axioms FeedbackLoop.iter_tendsto_one
#print axioms FeedbackLoop.lemonsIter_zero
#print axioms FeedbackLoop.lemonsIter_succ
#print axioms FeedbackLoop.lemonsIter_eq_iterate
#print axioms FeedbackLoop.lemonsF_zero
#print axioms FeedbackLoop.lemons_fixed
#print axioms FeedbackLoop.lemonsF_fixed_iff
#print axioms FeedbackLoop.lemonsF_exists_fixed_iff
#print axioms FeedbackLoop.lemonsF_cstar
#print axioms FeedbackLoop.lemons_collapse
#print axioms FeedbackLoop.lemonsF_lt_self_of_le
#print axioms FeedbackLoop.lemonsF_pos
#print axioms FeedbackLoop.lemonsIter_pos
#print axioms FeedbackLoop.lemonsF_inv
#print axioms FeedbackLoop.lemonsIter_inv_ge
#print axioms FeedbackLoop.lemonsIter_tendsto_zero
#print axioms FeedbackLoop.lemonsF_gt_self
#print axioms FeedbackLoop.lemonsF_lt_self
#print axioms FeedbackLoop.lemonsF_hasDerivAt
#print axioms FeedbackLoop.lemonsF_deriv
#print axioms FeedbackLoop.lemonsF_hasDerivAt_zero
#print axioms FeedbackLoop.lemonsF_hasDerivAt_cstar
#print axioms FeedbackLoop.lemonsF_deriv_zero
#print axioms FeedbackLoop.lemonsF_deriv_cstar
#print axioms FeedbackLoop.lemonsIter_inv_closed
#print axioms FeedbackLoop.lemonsIter_tendsto_cstar
