import Mathlib

/-
Difference in differences as a mixed difference, and its relation to the mixed partial derivative.

Clause index:
* CD1 `mixed_paste_left`, `mixed_paste_right`, `diff_comp`   differences compose; rectangles paste
* CD2 `mixed_zero_iff_separable`        zero mixed difference on every rectangle iff a sum of two functions
* CD3 `did_decomposition`, `did_eq_effect_iff`   observed double difference = effect on the treated + mixed
                                        difference of the untreated surface
* CD4 `interaction_coefficient`         the double difference is the product coefficient of the saturated model
* CD5 `mixed_eq_integral`               the double difference is the double integral of the mixed partial
* CD6 `bilinear_extends`, `bilinear_mixed_partial`   four numbers always have a smooth extension
* CD7 `rectangle_probability`           the same operator turns a distribution function into probabilities
* CD8 `scale_matters`                   a zero mixed difference is not preserved by a change of scale
* CD9  `mean_value`, `mixed_mean_value`, `mixed_limit`   the double difference is the mixed partial at a point
                                        of the rectangle times the area; divided by the area it tends to it
* CD10 `jump_eq_effect`                  the jump at a threshold, as a difference of one-sided limits
* CD11 `wage_printed`, `wage_rounding`  the minimum-wage table of 1994: printed cells and their rounding
-/

namespace CausalDifferences

open Set Filter Topology

/-- The mixed (double) difference of `f` over the rectangle with corners `(a, c)` and `(b, d)`. -/
def mixed {X Y : Type*} (f : X → Y → ℝ) (a b : X) (c d : Y) : ℝ := f b d - f b c - f a d + f a c

/-- Differences along `a → b → c` add. -/
theorem diff_comp {X : Type*} (f : X → ℝ) (a b c : X) : f c - f a = (f b - f a) + (f c - f b) := by ring

/-- Two rectangles that share a vertical side paste into one. -/
theorem mixed_paste_left {X Y : Type*} (f : X → Y → ℝ) (a b b' : X) (c d : Y) :
    mixed f a b' c d = mixed f a b c d + mixed f b b' c d := by unfold mixed; ring

/-- Two rectangles that share a horizontal side paste into one. -/
theorem mixed_paste_right {X Y : Type*} (f : X → Y → ℝ) (a b : X) (c d d' : Y) :
    mixed f a b c d' = mixed f a b c d + mixed f a b d d' := by unfold mixed; ring

/-- The mixed difference vanishes on every rectangle iff `f` is a function of `x` plus a function of `y`. -/
theorem mixed_zero_iff_separable {X Y : Type*} [Nonempty X] [Nonempty Y] (f : X → Y → ℝ) :
    (∀ a b c d, mixed f a b c d = 0) ↔ ∃ (u : X → ℝ) (v : Y → ℝ), ∀ x y, f x y = u x + v y := by
  constructor
  · intro h
    obtain ⟨x₀⟩ := ‹Nonempty X›
    obtain ⟨y₀⟩ := ‹Nonempty Y›
    refine ⟨fun x => f x y₀, fun y => f x₀ y - f x₀ y₀, fun x y => ?_⟩
    have := h x₀ x y₀ y
    unfold mixed at this
    linarith
  · rintro ⟨u, v, h⟩ a b c d
    simp only [mixed, h]
    ring

/-- Mean outcomes that are observed: treated outcomes only for the treated group in the second period. -/
def observed (y₀ y₁ : Bool → Bool → ℝ) (g t : Bool) : ℝ := if g && t then y₁ g t else y₀ g t

/-- The observed double difference is the effect on the treated plus the mixed difference of the untreated
surface. -/
theorem did_decomposition (y₀ y₁ : Bool → Bool → ℝ) :
    mixed (observed y₀ y₁) false true false true =
      (y₁ true true - y₀ true true) + mixed y₀ false true false true := by
  simp [mixed, observed]
  ring

/-- It equals the effect on the treated iff the untreated groups have parallel trends. -/
theorem did_eq_effect_iff (y₀ y₁ : Bool → Bool → ℝ) :
    mixed (observed y₀ y₁) false true false true = y₁ true true - y₀ true true ↔
      y₀ true true - y₀ true false = y₀ false true - y₀ false false := by
  rw [did_decomposition]
  unfold mixed
  constructor <;> intro h <;> linarith

/-- In the saturated model the coefficient of the product is the double difference. -/
theorem interaction_coefficient (f : Bool → Bool → ℝ) (β₀ β₁ β₂ β₃ : ℝ) :
    (∀ g t, f g t = β₀ + β₁ * (if g then 1 else 0) + β₂ * (if t then 1 else 0) +
        β₃ * ((if g then 1 else 0) * (if t then 1 else 0))) ↔
      β₀ = f false false ∧ β₁ = f true false - f false false ∧ β₂ = f false true - f false false ∧
        β₃ = mixed f false true false true := by
  constructor
  · intro h
    have h1 := h false false
    have h2 := h true false
    have h3 := h false true
    have h4 := h true true
    simp at h1 h2 h3 h4
    unfold mixed
    refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith
  · rintro ⟨rfl, rfl, rfl, rfl⟩ g t
    cases g <;> cases t <;> first | (simp [mixed]; done) | (simp [mixed]; ring)

/-- The double difference is the double integral of the mixed partial derivative.  Here `fx` is the partial
derivative of `f` in `x`, and `fxy` the partial derivative of `fx` in `y`. -/
theorem mixed_eq_integral (f fx fxy : ℝ → ℝ → ℝ) (a b c d : ℝ)
    (hfx : ∀ x y, HasDerivAt (fun x => f x y) (fx x y) x)
    (hfxy : ∀ x y, HasDerivAt (fun y => fx x y) (fxy x y) y)
    (hcx : ∀ y, Continuous fun x => fx x y) (hcxy : ∀ x, Continuous fun y => fxy x y) :
    ∫ x in a..b, ∫ y in c..d, fxy x y = mixed f a b c d := by
  have inner : ∀ x, ∫ y in c..d, fxy x y = fx x d - fx x c := fun x =>
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => hfxy x y) ((hcxy x).intervalIntegrable c d)
  have outer : ∀ y, ∫ x in a..b, fx x y = f b y - f a y := fun y =>
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hfx x y) ((hcx y).intervalIntegrable a b)
  simp_rw [inner]
  rw [intervalIntegral.integral_sub ((hcx d).intervalIntegrable a b) ((hcx c).intervalIntegrable a b),
    outer, outer]
  unfold mixed
  ring

/-- Mean value theorem for distinct endpoints in either order. -/
theorem mean_value {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) {a b : ℝ} (hab : a ≠ b) :
    ∃ ξ ∈ uIcc a b, g b - g a = g' ξ * (b - a) := by
  have hc : Continuous g := continuous_iff_continuousAt.mpr fun x => (hg x).continuousAt
  rcases lt_or_gt_of_ne hab with h | h
  · obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope g g' h hc.continuousOn fun x _ => hg x
    refine ⟨ξ, by rw [uIcc_of_le h.le]; exact Ioo_subset_Icc_self hξ, ?_⟩
    rw [e, div_mul_cancel₀ _ (sub_ne_zero.mpr h.ne')]
  · obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope g g' h hc.continuousOn fun x _ => hg x
    refine ⟨ξ, by rw [uIcc_of_ge h.le]; exact Ioo_subset_Icc_self hξ, ?_⟩
    have : g a - g b = g' ξ * (a - b) := by rw [e, div_mul_cancel₀ _ (sub_ne_zero.mpr h.ne')]
    linarith

/-- The double difference is the mixed partial derivative at some point of the rectangle, times its signed area.
No continuity of the mixed partial is needed. -/
theorem mixed_mean_value (f fx fxy : ℝ → ℝ → ℝ)
    (hfx : ∀ x y, HasDerivAt (fun x => f x y) (fx x y) x)
    (hfxy : ∀ x y, HasDerivAt (fun y => fx x y) (fxy x y) y) {a b c d : ℝ} (hab : a ≠ b) (hcd : c ≠ d) :
    ∃ ξ ∈ uIcc a b, ∃ η ∈ uIcc c d, mixed f a b c d = fxy ξ η * ((b - a) * (d - c)) := by
  obtain ⟨ξ, hξ, e1⟩ := mean_value (g := fun x => f x d - f x c) (g' := fun x => fx x d - fx x c)
    (fun x => (hfx x d).sub (hfx x c)) hab
  obtain ⟨η, hη, e2⟩ := mean_value (hfxy ξ) hcd
  refine ⟨ξ, hξ, η, hη, ?_⟩
  rw [e2] at e1
  unfold mixed
  linarith

/-- Divided by the product of the increments, the double difference tends to the mixed partial derivative,
if that derivative is continuous at the point. -/
theorem mixed_limit (f fx fxy : ℝ → ℝ → ℝ)
    (hfx : ∀ x y, HasDerivAt (fun x => f x y) (fx x y) x)
    (hfxy : ∀ x y, HasDerivAt (fun y => fx x y) (fxy x y) y) (x y : ℝ)
    (hc : ContinuousAt (fun p : ℝ × ℝ => fxy p.1 p.2) (x, y)) :
    Tendsto (fun p : ℝ × ℝ => mixed f x (x + p.1) y (y + p.2) / (p.1 * p.2))
      (𝓝[{p | p.1 ≠ 0 ∧ p.2 ≠ 0}] (0, 0)) (𝓝 (fxy x y)) := by
  rw [Metric.tendsto_nhdsWithin_nhds]
  intro ε hε
  obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.mp hc ε hε
  refine ⟨δ, hδ, fun {p} hp hd => ?_⟩
  obtain ⟨hp1, hp2⟩ := hp
  obtain ⟨ξ, hξ, η, hη, e⟩ := mixed_mean_value f fx fxy hfx hfxy (a := x) (b := x + p.1) (c := y)
    (d := y + p.2) (by simpa using hp1) (by simpa using hp2)
  rw [e, add_sub_cancel_left, add_sub_cancel_left, mul_div_cancel_right₀ _ (mul_ne_zero hp1 hp2)]
  apply h (x := (ξ, η))
  have k1 : |ξ - x| ≤ |p.1| := by simpa using abs_sub_left_of_mem_uIcc hξ
  have k2 : |η - y| ≤ |p.2| := by simpa using abs_sub_left_of_mem_uIcc hη
  rw [Prod.dist_eq, max_lt_iff] at hd ⊢
  simp only [Real.dist_eq, sub_zero] at hd ⊢
  exact ⟨k1.trans_lt hd.1, k2.trans_lt hd.2⟩

/-- The bilinear surface through four given corner values. -/
def bilinear (p₀₀ p₀₁ p₁₀ p₁₁ x y : ℝ) : ℝ :=
  p₀₀ + (p₁₀ - p₀₀) * x + (p₀₁ - p₀₀) * y + (p₁₁ - p₁₀ - p₀₁ + p₀₀) * (x * y)

/-- It passes through the four values. -/
theorem bilinear_extends (p₀₀ p₀₁ p₁₀ p₁₁ : ℝ) :
    bilinear p₀₀ p₀₁ p₁₀ p₁₁ 0 0 = p₀₀ ∧ bilinear p₀₀ p₀₁ p₁₀ p₁₁ 0 1 = p₀₁ ∧
      bilinear p₀₀ p₀₁ p₁₀ p₁₁ 1 0 = p₁₀ ∧ bilinear p₀₀ p₀₁ p₁₀ p₁₁ 1 1 = p₁₁ := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> unfold bilinear <;> ring

/-- Its mixed partial derivative is constant and equal to the double difference of the four values. -/
theorem bilinear_mixed_partial (p₀₀ p₀₁ p₁₀ p₁₁ : ℝ) :
    (∀ x y, HasDerivAt (fun x => bilinear p₀₀ p₀₁ p₁₀ p₁₁ x y)
      ((p₁₀ - p₀₀) + (p₁₁ - p₁₀ - p₀₁ + p₀₀) * y) x) ∧
    ∀ y, HasDerivAt (fun y => (p₁₀ - p₀₀) + (p₁₁ - p₁₀ - p₀₁ + p₀₀) * y) (p₁₁ - p₁₀ - p₀₁ + p₀₀) y := by
  constructor
  · intro x y
    have h := ((((hasDerivAt_id x).const_mul (p₁₀ - p₀₀)).const_add p₀₀).add_const ((p₀₁ - p₀₀) * y)).add
      (((hasDerivAt_id x).mul_const y).const_mul (p₁₁ - p₁₀ - p₀₁ + p₀₀))
    simp only [mul_one, one_mul, id] at h
    exact h
  · intro y
    simpa using ((hasDerivAt_id y).const_mul (p₁₁ - p₁₀ - p₀₁ + p₀₀)).const_add (p₁₀ - p₀₀)

/-- The mixed difference of a distribution function is the probability of a rectangle. -/
theorem rectangle_probability {X Y : Type*} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (p : X → Y → ℝ) {a b : X} {c d : Y} (hab : a ≤ b) (hcd : c ≤ d) :
    mixed (fun s t => ∑ x, ∑ y, if x ≤ s ∧ y ≤ t then p x y else 0) a b c d =
      ∑ x, ∑ y, if (a < x ∧ x ≤ b) ∧ (c < y ∧ y ≤ d) then p x y else 0 := by
  unfold mixed
  simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
  by_cases h1 : x ≤ a <;> by_cases h2 : x ≤ b <;> by_cases h3 : y ≤ c <;> by_cases h4 : y ≤ d <;>
    first
      | exact absurd (h1.trans hab) h2
      | exact absurd (h3.trans hcd) h4
      | simp [h1, h2, h3, h4]

/-- Parallel in ratios but not in levels: a zero mixed difference depends on the scale of the outcome. -/
theorem scale_matters :
    let y : Bool → Bool → ℝ := fun g t => (if g then 2 else 1) * if t then 3 else 1
    mixed (fun g t => Real.log (y g t)) false true false true = 0 ∧ mixed y false true false true = 2 := by
  constructor
  · simp only [mixed]
    norm_num
    rw [show (6 : ℝ) = 2 * 3 by norm_num, Real.log_mul (by norm_num) (by norm_num)]
    ring
  · norm_num [mixed]

/-- At a threshold `r₀`, if both mean outcomes are continuous there, the observed mean has one-sided limits
whose difference is the effect at the threshold. -/
theorem jump_eq_effect (μ₀ μ₁ : ℝ → ℝ) (r₀ : ℝ) (h0 : ContinuousAt μ₀ r₀) (h1 : ContinuousAt μ₁ r₀) :
    Tendsto (fun r => if r₀ ≤ r then μ₁ r else μ₀ r) (𝓝[>] r₀) (𝓝 (μ₁ r₀)) ∧
      Tendsto (fun r => if r₀ ≤ r then μ₁ r else μ₀ r) (𝓝[<] r₀) (𝓝 (μ₀ r₀)) := by
  constructor
  · refine (h1.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with r hr
    rw [ite_eq_left (le_of_lt hr)]
  · refine (h0.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with r hr
    rw [ite_eq_right (not_le.mpr hr)]

/-- The four printed means of the 1994 minimum-wage table give `11/4`, not the printed `2.76`. -/
theorem wage_printed :
    let m : Bool → Bool → ℝ := fun g t =>
      if g then (if t then 2103 / 100 else 2044 / 100) else (if t then 2117 / 100 else 2333 / 100)
    mixed m false true false true = 11 / 4 := by
  norm_num [mixed]

/-- Rounding alone could produce it: some four means round to the printed means, and their differences and double difference
round to the printed ones (`0.59`, `-2.16`, `-2.89`, `-0.14`, `2.76`). -/
theorem wage_rounding : ∃ m : Bool → Bool → ℝ,
    |m true false - 20.44| < 0.005 ∧ |m true true - 21.03| < 0.005 ∧ |m false false - 23.33| < 0.005 ∧
      |m false true - 21.17| < 0.005 ∧ |m true true - m true false - 0.59| < 0.005 ∧
      |m false true - m false false + 2.16| < 0.005 ∧ |m true false - m false false + 2.89| < 0.005 ∧
      |m true true - m false true + 0.14| < 0.005 ∧ |mixed m false true false true - 2.76| < 0.005 := by
  refine ⟨fun g t => if g then (if t then 21.032 else 20.438) else (if t then 21.168 else 23.332), ?_⟩
  norm_num [mixed, abs_lt]

end CausalDifferences

#print axioms CausalDifferences.diff_comp
#print axioms CausalDifferences.mixed_paste_left
#print axioms CausalDifferences.mixed_paste_right
#print axioms CausalDifferences.mixed_zero_iff_separable
#print axioms CausalDifferences.did_decomposition
#print axioms CausalDifferences.did_eq_effect_iff
#print axioms CausalDifferences.interaction_coefficient
#print axioms CausalDifferences.mixed_eq_integral
#print axioms CausalDifferences.bilinear_extends
#print axioms CausalDifferences.bilinear_mixed_partial
#print axioms CausalDifferences.rectangle_probability
#print axioms CausalDifferences.scale_matters
#print axioms CausalDifferences.jump_eq_effect
#print axioms CausalDifferences.mean_value
#print axioms CausalDifferences.mixed_mean_value
#print axioms CausalDifferences.mixed_limit
#print axioms CausalDifferences.wage_printed
#print axioms CausalDifferences.wage_rounding
