/-
Feedback-loop proposition for docs/papers/gaza_information_asymmetry (Prop. 3.2).
Share update p' = p wA / (p wA + (1-p) wB); odds o = p/(1-p).
-/
import Mathlib

namespace FeedbackLoop

/-- One ranking step: the share of a content type after reweighting by engagement weights. -/
noncomputable def step (wA wB p : ℝ) : ℝ := p * wA / (p * wA + (1 - p) * wB)

/-- Odds of the engagement-favoured type multiply by ρ = wA/wB at each step. -/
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

/-- Lemons model: when planted volume m is at least a = G V / K, F(c) < c on c > 0 (collapse). -/
theorem lemons_collapse (a m c : ℝ) (ha : 0 < a) (hm : a ≤ m) (hc : 0 < c) :
    a * c / (a * c + m) < c := by
  have hD : 0 < a * c + m := by nlinarith [mul_pos ha hc]
  rw [div_lt_iff₀ hD]
  nlinarith [mul_pos ha hc, mul_pos (mul_pos ha hc) hc]

end FeedbackLoop

#print axioms FeedbackLoop.odds_step
#print axioms FeedbackLoop.odds_closed
#print axioms FeedbackLoop.odds_strict_mono
#print axioms FeedbackLoop.lemons_fixed
#print axioms FeedbackLoop.lemons_collapse
