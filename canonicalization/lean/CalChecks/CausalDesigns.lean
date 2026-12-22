import Mathlib

/-
Other designs in the same language: mediation, Sobel's statistic, moderation, instruments, thresholds, kinks, interrupted
series and time series.

Clause index:
* DE1  One operator, one assumption                 `design_principle`
* DE2  Mediation: total = direct + product          `ols_product`; no split from a randomized treatment `split_not_identified`;
       the effects under interaction                `mediated_interaction`, `indirect_linear`
* DE3  Variance of a product                        `variance_product`; Sobel's statistic `sobel_harmonic`, `sobel_lt`,
       `sobel_misses`, `sobel_scale`, `sobel_polar`; its missing covariance `estimates_uncorrelated`
* DE4  Moderation                                   `centering`, `moderated_mediation`
* DE5  Instruments                                  `late`, `defiers`
* DE6  Thresholds                                   `fuzzy_rdd`, `fuzzy_rdd_ratio`, `rdd_decomposition`, `rdd_only_local`
* DE7  Kinks                                        `rkd`, `rkd_ratio`, `fuzzy_rkd`, `kink_no_jump`, `step_ramp`, `weak_derivatives`
* DE8  Interrupted series                           `its`, `its_three`
* DE9  Linear time series                           `run_eq`, `impulse`, `long_run`, `variance_settles`
* DE10 Prediction and causation                     `granger_not_causal`, `thermostat`
-/

namespace CausalDesigns

open MeasureTheory ProbabilityTheory Filter Topology Finset

/-! ### One operator, one assumption -/

/-- If the observed outcome is the untreated outcome plus a treatment part, an additive operator returns the operator of
the treatment part exactly when it sends the untreated outcome to zero. -/
theorem design_principle {V W : Type*} [AddCommGroup V] [AddCommGroup W] (L : V →+ W) (y₀ t : V) :
    L (y₀ + t) = L t + L y₀ ∧ (L (y₀ + t) = L t ↔ L y₀ = 0) := by
  constructor
  · rw [map_add, add_comm]
  · rw [map_add]
    exact add_eq_right

/-! ### Mediation -/

/-- Least squares with an intercept on one sample: the total coefficient is the direct coefficient plus the product of the
two mediated ones, exactly.  Residuals are orthogonal to the constant and to the regressors. -/
theorem ols_product {n : ℕ} (x m y e u w : Fin n → ℝ) (i₁ i₂ i₃ a b c c' : ℝ)
    (hm : ∀ i, m i = i₁ + a * x i + e i) (he : ∑ i, e i = 0) (hex : ∑ i, e i * x i = 0)
    (hy : ∀ i, y i = i₂ + c' * x i + b * m i + u i) (hu : ∑ i, u i = 0) (hux : ∑ i, u i * x i = 0)
    (ht : ∀ i, y i = i₃ + c * x i + w i) (hw : ∑ i, w i = 0) (hwx : ∑ i, w i * x i = 0)
    (hx : ∃ i j, x i ≠ x j) : c = c' + a * b := by
  set α := i₃ - i₂ - b * i₁ with hα
  set β := c - c' - a * b with hβ
  have hD : ∀ i, α + β * x i = u i + b * e i - w i := by
    intro i
    have h1 := hy i
    rw [ht i, hm i] at h1
    rw [hα, hβ]
    linear_combination h1
  have s0 : ∑ i, (α + β * x i) = 0 := by
    simp_rw [hD]
    rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, hu, he, hw]
    ring
  have s1 : ∑ i, (α + β * x i) * x i = 0 := by
    simp_rw [hD]
    have : ∀ i, (u i + b * e i - w i) * x i = u i * x i + b * (e i * x i) - w i * x i := fun i => by ring
    simp_rw [this]
    rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, hux, hex, hwx]
    ring
  have s2 : ∑ i, (α + β * x i) ^ 2 = 0 := by
    have : ∀ i, (α + β * x i) ^ 2 = α * (α + β * x i) + β * ((α + β * x i) * x i) := fun i => by ring
    simp_rw [this]
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, s0, s1]
    ring
  have z : ∀ i, α + β * x i = 0 := by
    intro i
    have := (sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (α + β * x i)).1 s2 i (mem_univ i)
    exact pow_eq_zero_iff (two_ne_zero) |>.1 this
  obtain ⟨i, j, hij⟩ := hx
  have : β * (x i - x j) = 0 := by linear_combination z i - z j
  have hβ0 : β = 0 := (mul_eq_zero.1 this).resolve_right (sub_ne_zero.2 hij)
  rw [hβ] at hβ0
  linarith

/-- A randomized treatment does not identify the split.  In the linear model `M = aX + e`, `Y = c'X + bM + u` with `X`
independent of `(e, u)` and `a ≠ 0`, every real number `q` is the indirect effect of a model with the same `X`, `M`, `Y`,
in which `X` is still independent of the disturbances; the total effect is unchanged. -/
theorem split_not_identified {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} (X e u : Ω → ℝ)
    (hX : IndepFun X (fun ω => (e ω, u ω)) P) (a b c' : ℝ) (ha : a ≠ 0) (q : ℝ) :
    ∃ (b₂ c₂ : ℝ) (u₂ : Ω → ℝ), IndepFun X (fun ω => (e ω, u₂ ω)) P ∧
      (∀ ω, c' * X ω + b * (a * X ω + e ω) + u ω = c₂ * X ω + b₂ * (a * X ω + e ω) + u₂ ω) ∧
      a * b₂ = q ∧ c₂ + a * b₂ = c' + a * b := by
  refine ⟨q / a, c' + a * b - q, fun ω => u ω - (q / a - b) * e ω, ?_, ?_, ?_, ?_⟩
  · exact hX.comp (φ := id) (ψ := fun p : ℝ × ℝ => (p.1, p.2 - (q / a - b) * p.1)) measurable_id (by fun_prop)
  · intro ω
    field_simp
    ring
  · field_simp
  · field_simp
    try ring

/-- The mean outcome when the direct route carries `x` and the mediated route carries `x'`. -/
def E {M : Type*} [Fintype M] (g f : Bool → M → ℝ) (x x' : Bool) : ℝ := ∑ m, g x m * f x' m

/-- The two indirect effects differ by a mixed difference, and so do the two direct effects. -/
theorem mediated_interaction {M : Type*} [Fintype M] (g f : Bool → M → ℝ) :
    (E g f true true - E g f true false) - (E g f false true - E g f false false) =
      ∑ m, (g true m - g false m) * (f true m - f false m) ∧
    (E g f true true - E g f false true) - (E g f true false - E g f false false) =
      ∑ m, (g true m - g false m) * (f true m - f false m) := by
  have h : ∑ m, (g true m - g false m) * (f true m - f false m) =
      E g f true true - E g f true false - E g f false true + E g f false false := by
    simp only [E]
    rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun m _ => by ring
  rw [h]
  constructor <;> ring

/-- With a treatment-by-mediator term `h x m`, the indirect effect is `a (b + h x)`: the product `ab` only at `x = 0`. -/
theorem indirect_linear {M : Type*} [Fintype M] (v : M → ℝ) (f : Bool → M → ℝ) (hf : ∀ x, ∑ m, f x m = 1)
    (i c' b h : ℝ) (x : Bool) :
    let s : Bool → ℝ := fun x => if x then 1 else 0
    let g : Bool → M → ℝ := fun x m => i + c' * s x + b * v m + h * s x * v m
    E g f x true - E g f x false = (∑ m, v m * f true m - ∑ m, v m * f false m) * (b + h * s x) := by
  intro s g
  have : ∀ x', E g f x x' = (i + c' * s x) + (b + h * s x) * ∑ m, v m * f x' m := by
    intro x'
    have k : ∀ m, g x m * f x' m = (i + c' * s x) * f x' m + (b + h * s x) * (v m * f x' m) := fun m => by
      simp only [g]; ring
    simp only [E, k]
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hf, mul_one]
  rw [this, this]
  ring

/-! ### Sobel's statistic -/

/-- The exact variance of a product of independent square-integrable variables. -/
theorem variance_product {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {A B : Ω → ℝ}
    (hA : MemLp A 2 P) (hB : MemLp B 2 P) (h : IndepFun A B P) :
    Var[fun ω => A ω * B ω; P] = (∫ ω, A ω ∂P) ^ 2 * Var[B; P] + (∫ ω, B ω ∂P) ^ 2 * Var[A; P] + Var[A; P] * Var[B; P] := by
  have hsq : IndepFun (fun ω => A ω ^ 2) (fun ω => B ω ^ 2) P :=
    h.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop) (by fun_prop)
  have hAB : MemLp (fun ω => A ω * B ω) 2 P := by
    refine (memLp_two_iff_integrable_sq (hA.aestronglyMeasurable.mul hB.aestronglyMeasurable)).2 ?_
    have k := hsq.integrable_mul hA.integrable_sq hB.integrable_sq
    refine k.congr (Eventually.of_forall fun ω => ?_)
    simp only [Pi.mul_apply]
    ring
  have e1 : ∫ ω, A ω * B ω ∂P = (∫ ω, A ω ∂P) * ∫ ω, B ω ∂P := h.integral_fun_mul_eq_mul_integral hA.aestronglyMeasurable hB.aestronglyMeasurable
  have e2 : ∫ ω, (A ω * B ω) ^ 2 ∂P = (∫ ω, A ω ^ 2 ∂P) * ∫ ω, B ω ^ 2 ∂P := by
    rw [← hsq.integral_fun_mul_eq_mul_integral hA.integrable_sq.aestronglyMeasurable hB.integrable_sq.aestronglyMeasurable]
    exact integral_congr_ae (Eventually.of_forall fun ω => by ring)
  rw [variance_eq_sub hAB, variance_eq_sub hA, variance_eq_sub hB]
  simp only [Pi.pow_apply]
  rw [e1, e2]
  ring

/-- If the second estimate `β` has mean `b` whatever the first stage `s` was, it is uncorrelated with every function `α` of
the first stage. -/
theorem estimates_uncorrelated {S R : Type*} [Fintype S] [Fintype R] (p : S → ℝ) (k : S → R → ℝ) (α : S → ℝ) (β : S → R → ℝ)
    (a b : ℝ) (hk : ∀ s, ∑ r, k s r = 1) (hb : ∀ s, ∑ r, k s r * β s r = b) :
    ∑ s, ∑ r, p s * k s r * ((α s - a) * (β s r - b)) = 0 := by
  refine sum_eq_zero fun s _ => ?_
  have : ∀ r, p s * k s r * ((α s - a) * (β s r - b)) = p s * (α s - a) * (k s r * β s r - b * k s r) := fun r => by ring
  simp_rw [this]
  rw [← mul_sum, sum_sub_distrib, hb, ← mul_sum, hk]
  ring

/-- Sobel's statistic for estimates `a`, `b` with standard errors `s`, `r`. -/
noncomputable def sobel (a b s r : ℝ) : ℝ := a * b / √(a ^ 2 * r ^ 2 + b ^ 2 * s ^ 2)

/-- Sobel's statistic depends only on the two ratios of estimate to standard error. -/
theorem sobel_scale (a b : ℝ) {s r : ℝ} (hs : 0 < s) (hr : 0 < r) : sobel a b s r = sobel (a / s) (b / r) 1 1 := by
  have h : (a / s) ^ 2 * 1 ^ 2 + (b / r) ^ 2 * 1 ^ 2 = (a ^ 2 * r ^ 2 + b ^ 2 * s ^ 2) / (s * r) ^ 2 := by
    field_simp
  rw [sobel, sobel, h, Real.sqrt_div' _ (sq_nonneg _), Real.sqrt_sq (mul_pos hs hr).le]
  field_simp

/-- `1/z² = 1/z_a² + 1/z_b²`. -/
theorem sobel_harmonic {a b s r : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) (hs : 0 < s) (hr : 0 < r) :
    1 / sobel a b s r ^ 2 = 1 / (a / s) ^ 2 + 1 / (b / r) ^ 2 := by
  have h : 0 < a ^ 2 * r ^ 2 + b ^ 2 * s ^ 2 := by positivity
  rw [sobel, div_pow, Real.sq_sqrt h.le]
  field_simp
  ring

/-- Sobel's statistic is smaller in size than either of the two ratios; so if it passes a threshold, both do. -/
theorem sobel_lt {a b s r : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) (hs : 0 < s) (hr : 0 < r) :
    |sobel a b s r| < |a / s| ∧ |sobel a b s r| < |b / r| := by
  have h : 0 < a ^ 2 * r ^ 2 + b ^ 2 * s ^ 2 := by positivity
  constructor <;> rw [← sq_lt_sq, sobel, div_pow, div_pow, Real.sq_sqrt h.le, div_lt_div_iff₀ h (by positivity)]
  · have : 0 < a ^ 2 * (a ^ 2 * r ^ 2) := by positivity
    nlinarith
  · have : 0 < b ^ 2 * (b ^ 2 * s ^ 2) := by positivity
    nlinarith

/-- The converse fails: both ratios can pass a threshold that Sobel's statistic does not. -/
theorem sobel_misses : 2 < |(9 / 4 : ℝ) / 1| ∧ |sobel (9 / 4) (9 / 4) 1 1| < 2 := by
  refine ⟨by norm_num, ?_⟩
  rw [← abs_of_pos (show (0 : ℝ) < 2 by norm_num), ← sq_lt_sq, sobel, div_pow, Real.sq_sqrt (by positivity)]
  norm_num

/-- In polar coordinates the statistic of two unit-variance ratios is `(R/2) sin 2θ`. -/
theorem sobel_polar {R θ : ℝ} (hR : 0 < R) :
    sobel (R * Real.cos θ) (R * Real.sin θ) 1 1 = R / 2 * Real.sin (2 * θ) := by
  have h : (R * Real.cos θ) ^ 2 * 1 ^ 2 + (R * Real.sin θ) ^ 2 * 1 ^ 2 = R ^ 2 := by
    linear_combination R ^ 2 * Real.sin_sq_add_cos_sq θ
  rw [sobel, h, Real.sqrt_sq hR.le, Real.sin_two_mul]
  field_simp

/-! ### Moderation -/

/-- Moving the zero of the moderator changes the coefficient of `x` and not the coefficient of the product. -/
theorem centering (β₀ β₁ β₂ β₃ w₀ x w : ℝ) :
    β₀ + β₁ * x + β₂ * w + β₃ * x * w =
      (β₀ + β₂ * w₀) + (β₁ + β₃ * w₀) * x + β₂ * (w - w₀) + β₃ * x * (w - w₀) := by ring

/-- Moderated mediation in a linear model: the indirect effect at `w` is `(a₁ + a₃ w) b`, with slope `a₃ b` in `w`. -/
theorem moderated_mediation (a₁ a₃ b w w' : ℝ) :
    (a₁ + a₃ * w) * b - (a₁ + a₃ * w') * b = a₃ * b * (w - w') := by ring

/-! ### Instruments -/

/-- A finite population with weights `p`; `D i z` is the treatment taken when offered `z`, `Y i d` the outcome under `d`. -/
def itt {I : Type*} [Fintype I] (p : I → ℝ) (q : I → Bool → ℝ) : ℝ := ∑ i, p i * (q i true - q i false)

/-- With no defiers, the effect of the offer on the outcome divided by its effect on the treatment is the mean effect of
the treatment on the compliers.  If the compliers have weight zero, both sides are `0/0`, which is `0` in Lean. -/
theorem late {I : Type*} [Fintype I] (p : I → ℝ) (D : I → Bool → Bool) (Y : I → Bool → ℝ)
    (hmon : ∀ i, D i false = true → D i true = true) :
    itt p (fun i z => Y i (D i z)) / itt p (fun i z => if D i z then 1 else 0) =
      (∑ i with (D i true = true ∧ D i false = false), p i * (Y i true - Y i false)) /
        ∑ i with (D i true = true ∧ D i false = false), p i := by
  have h1 : itt p (fun i z => Y i (D i z)) =
      ∑ i with (D i true = true ∧ D i false = false), p i * (Y i true - Y i false) := by
    rw [itt, sum_filter]
    refine sum_congr rfl fun i _ => ?_
    have := hmon i
    cases h : D i true <;> cases h' : D i false <;> simp_all
  have h2 : itt p (fun i z => if D i z then 1 else 0) = ∑ i with (D i true = true ∧ D i false = false), p i := by
    rw [itt, sum_filter]
    refine sum_congr rfl fun i _ => ?_
    have := hmon i
    cases h : D i true <;> cases h' : D i false <;> simp_all
  rw [h1, h2]

/-- With defiers the ratio can be negative although every effect is positive. -/
theorem defiers : ∃ (p : Bool → ℝ) (D : Bool → Bool → Bool) (Y : Bool → Bool → ℝ), (∀ i, 0 < p i) ∧ ∑ i, p i = 1 ∧
    (∀ i, 0 < Y i true - Y i false) ∧
    itt p (fun i z => Y i (D i z)) / itt p (fun i z => if D i z then 1 else 0) = -1 := by
  refine ⟨fun i => if i then 3 / 5 else 2 / 5, fun i z => i == z, fun i d => if d then (if i then 1 else 2) else 0, ?_, ?_, ?_, ?_⟩
  · intro i; cases i <;> norm_num
  · norm_num
  · intro i; cases i <;> norm_num
  · norm_num [itt]

/-! ### Thresholds: a jump in the value, a jump in the slope -/

/-- `f` jumps by `j` at `c`: it has one-sided limits there, and they differ by `j`. -/
def Jump (f : ℝ → ℝ) (c j : ℝ) : Prop :=
  ∃ l r, Tendsto f (𝓝[<] c) (𝓝 l) ∧ Tendsto f (𝓝[>] c) (𝓝 r) ∧ j = r - l

/-- `f` is continuous at `c` with one-sided slopes that differ by `j`. -/
def Kink (f : ℝ → ℝ) (c j : ℝ) : Prop :=
  ∃ l r, HasDerivWithinAt f l (Set.Iic c) c ∧ HasDerivWithinAt f r (Set.Ici c) c ∧ j = r - l

/-- The size of a jump is determined by the function. -/
theorem jump_unique {f : ℝ → ℝ} {c j j' : ℝ} (h : Jump f c j) (h' : Jump f c j') : j = j' := by
  obtain ⟨l, r, hl, hr, rfl⟩ := h
  obtain ⟨l', r', hl', hr', rfl⟩ := h'
  rw [tendsto_nhds_unique hl hl', tendsto_nhds_unique hr hr']

/-- The size of a kink is determined by the function. -/
theorem kink_unique {f : ℝ → ℝ} {c j j' : ℝ} (h : Kink f c j) (h' : Kink f c j') : j = j' := by
  obtain ⟨l, r, hl, hr, rfl⟩ := h
  obtain ⟨l', r', hl', hr', rfl⟩ := h'
  rw [(uniqueDiffWithinAt_Iic c).eq_deriv _ hl hl', (uniqueDiffWithinAt_Ici c).eq_deriv _ hr hr']

/-- A function that is continuous at `c` has jump zero there. -/
theorem jump_zero {f : ℝ → ℝ} {c : ℝ} (h : ContinuousAt f c) : Jump f c 0 :=
  ⟨f c, f c, h.tendsto.mono_left nhdsWithin_le_nhds, h.tendsto.mono_left nhdsWithin_le_nhds, by ring⟩

/-- A kink is invisible to the jump: a function with a kink is continuous, so its jump is zero. -/
theorem kink_no_jump {f : ℝ → ℝ} {c j : ℝ} (h : Kink f c j) : Jump f c 0 := by
  obtain ⟨l, r, hl, hr, -⟩ := h
  refine jump_zero ?_
  rw [continuousAt_iff_continuous_left_right]
  exact ⟨hl.continuousWithinAt, hr.continuousWithinAt⟩

/-- Threshold design with partial take-up.  The observed mean is `y = m + τ d`, with `d` the share treated; if `m` and `τ`
are continuous at `c` and `d` jumps there by `j`, then `y` jumps by `τ(c) j`. -/
theorem fuzzy_rdd {m τ d : ℝ → ℝ} {c j : ℝ} (hm : ContinuousAt m c) (hτ : ContinuousAt τ c) (hd : Jump d c j) :
    Jump (fun r => m r + τ r * d r) c (τ c * j) := by
  obtain ⟨l, r, hl, hr, rfl⟩ := hd
  exact ⟨m c + τ c * l, m c + τ c * r,
    (hm.tendsto.mono_left nhdsWithin_le_nhds).add ((hτ.tendsto.mono_left nhdsWithin_le_nhds).mul hl),
    (hm.tendsto.mono_left nhdsWithin_le_nhds).add ((hτ.tendsto.mono_left nhdsWithin_le_nhds).mul hr), by ring⟩

/-- The ratio of the two jumps is the effect at the threshold. -/
theorem fuzzy_rdd_ratio {m τ d : ℝ → ℝ} {c j k : ℝ} (hm : ContinuousAt m c) (hτ : ContinuousAt τ c) (hd : Jump d c j)
    (hj : j ≠ 0) (hy : Jump (fun r => m r + τ r * d r) c k) : k / j = τ c := by
  rw [jump_unique hy (fuzzy_rdd hm hτ hd)]
  field_simp

/-- In general the jump of the observed mean is the treatment part plus the jump of the untreated mean. -/
theorem rdd_decomposition {m τ d : ℝ → ℝ} {c j s : ℝ} (hm : Jump m c s) (hτ : ContinuousAt τ c) (hd : Jump d c j) :
    Jump (fun r => m r + τ r * d r) c (τ c * j + s) := by
  obtain ⟨l, r, hl, hr, rfl⟩ := hd
  obtain ⟨l', r', hl', hr', rfl⟩ := hm
  exact ⟨l' + τ c * l, r' + τ c * r, hl'.add ((hτ.tendsto.mono_left nhdsWithin_le_nhds).mul hl),
    hr'.add ((hτ.tendsto.mono_left nhdsWithin_le_nhds).mul hr), by ring⟩

/-- A threshold design says nothing about units away from the threshold: for every `r₁ > c` and every real `q` there is a
pair of mean outcomes, as continuous as the given one, with the same observed means, the same effect at `c`, and effect `q`
at `r₁`. -/
theorem rdd_only_local {m₀ m₁ : ℝ → ℝ} (h0 : Continuous m₀) (c r₁ q : ℝ) (hr : c < r₁) :
    ∃ n₀ : ℝ → ℝ, Continuous n₀ ∧ (∀ r, (if c ≤ r then m₁ r else n₀ r) = if c ≤ r then m₁ r else m₀ r) ∧
      m₁ c - n₀ c = m₁ c - m₀ c ∧ m₁ r₁ - n₀ r₁ = q := by
  refine ⟨fun r => m₀ r + (m₁ r₁ - m₀ r₁ - q) / (r₁ - c) * max 0 (r - c), by fun_prop, ?_, ?_, ?_⟩
  · intro r
    split_ifs with h
    · rfl
    · simp [max_eq_left (by linarith : r - c ≤ 0)]
  · simp
  · have : r₁ - c ≠ 0 := (sub_pos.2 hr).ne'
    simp only [max_eq_right (sub_pos.2 hr).le]
    field_simp
    ring

/-- Kink design.  The outcome `y(b, v)` depends on a policy `b(v)` with a kink of size `j` at `c` and on `v` itself; if `y`
is differentiable at `(b(c), c)`, the outcome has a kink of size `(∂y/∂b) j`. -/
theorem rkd {y : ℝ × ℝ → ℝ} {y' : ℝ × ℝ →L[ℝ] ℝ} {b : ℝ → ℝ} {c j : ℝ} (hy : HasFDerivAt y y' (b c, c)) (hb : Kink b c j) :
    Kink (fun v => y (b v, v)) c (y' (1, 0) * j) := by
  obtain ⟨l, r, hl, hr, rfl⟩ := hb
  have key : ∀ s : ℝ, y' (s, 1) = y' (1, 0) * s + y' (0, 1) := by
    intro s
    have : ((s, 1) : ℝ × ℝ) = s • (1, 0) + (0, 1) := by simp
    rw [this, map_add, map_smul, smul_eq_mul, mul_comm]
  exact ⟨y' (l, 1), y' (r, 1), HasFDerivAt.comp_hasDerivWithinAt (f := fun v => (b v, v)) c hy (hl.prodMk (hasDerivWithinAt_id c _)),
    HasFDerivAt.comp_hasDerivWithinAt (f := fun v => (b v, v)) c hy (hr.prodMk (hasDerivWithinAt_id c _)), by rw [key l, key r]; ring⟩

/-- The ratio of the two kinks is the partial derivative of the outcome in the policy. -/
theorem rkd_ratio {y : ℝ × ℝ → ℝ} {y' : ℝ × ℝ →L[ℝ] ℝ} {b : ℝ → ℝ} {c j k : ℝ} (hy : HasFDerivAt y y' (b c, c))
    (hb : Kink b c j) (hj : j ≠ 0) (hk : Kink (fun v => y (b v, v)) c k) : k / j = y' (1, 0) := by
  rw [kink_unique hk (rkd hy hb)]
  field_simp

/-- Kink design with partial take-up: if `m` and `τ` are differentiable at `c` and `d` has a kink of size `j` there, then
`y = m + τ d` has a kink of size `τ(c) j`. -/
theorem fuzzy_rkd {m τ d : ℝ → ℝ} {m' τ' c j : ℝ} (hm : HasDerivAt m m' c) (hτ : HasDerivAt τ τ' c) (hd : Kink d c j) :
    Kink (fun r => m r + τ r * d r) c (τ c * j) := by
  obtain ⟨l, r, hl, hr, rfl⟩ := hd
  exact ⟨m' + (τ' * d c + τ c * l), m' + (τ' * d c + τ c * r), hm.hasDerivWithinAt.add (hτ.hasDerivWithinAt.mul hl),
    hm.hasDerivWithinAt.add (hτ.hasDerivWithinAt.mul hr), by ring⟩

/-- The unit step. -/
noncomputable def step (c t : ℝ) : ℝ := if c < t then 1 else 0

/-- The unit ramp `(t - c)₊`. -/
noncomputable def ramp (c t : ℝ) : ℝ := max 0 (t - c)

/-- The step jumps by one and the ramp has a kink of one. -/
theorem step_ramp (c : ℝ) : Jump (step c) c 1 ∧ Kink (ramp c) c 1 := by
  constructor
  · refine ⟨0, 1, ?_, ?_, by ring⟩
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      simp [step, le_of_lt (show t < c from ht)]
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      simp [step, show c < t from ht]
  · refine ⟨0, 1, ?_, ?_, by ring⟩
    · refine (hasDerivWithinAt_const c _ (0 : ℝ)).congr ?_ ?_
      · intro t ht
        simp [ramp, show t ≤ c from ht]
      · simp [ramp]
    · refine ((hasDerivWithinAt_id c _).sub_const c).congr ?_ ?_
      · intro t ht
        simp [ramp, show c ≤ t from ht]
      · simp [ramp]

/-- In the weak sense the derivative of the step is a unit point mass and the derivative of the ramp is the step: against
a continuously differentiable test function with compact support. -/
theorem weak_derivatives {φ : ℝ → ℝ} (hφ : ContDiff ℝ 1 φ) (hs : HasCompactSupport φ) (c : ℝ) :
    -∫ t, step c t * deriv φ t = φ c ∧ -∫ t, ramp c t * deriv φ t = ∫ t, step c t * φ t := by
  have hd : ∀ t, HasDerivAt φ (deriv φ t) t := fun t => (hφ.differentiable (by norm_num) t).hasDerivAt
  have hc' : Continuous (deriv φ) := hφ.continuous_deriv (by norm_num)
  have hs' : HasCompactSupport (deriv φ) := hs.deriv
  have e : ∀ ψ : ℝ → ℝ, ∫ t, step c t * ψ t = ∫ t in Set.Ioi c, ψ t := by
    intro ψ
    rw [← integral_indicator measurableSet_Ioi]
    congr 1
    funext t
    by_cases h : c < t <;> simp [step, Set.indicator, h]
  constructor
  · rw [e, integral_Ioi_of_hasDerivAt_of_tendsto' (fun t _ => hd t) (hc'.integrable_of_hasCompactSupport hs').integrableOn
      (hs.is_zero_at_infty.mono_left atTop_le_cocompact)]
    ring
  · have k : ∫ t, ramp c t * deriv φ t = ∫ t in Set.Ioi c, (t - c) * deriv φ t := by
      rw [← integral_indicator measurableSet_Ioi]
      congr 1
      funext t
      by_cases h : c < t
      · simp [ramp, Set.indicator, h, h.le]
      · simp [ramp, Set.indicator, h, not_lt.1 h]
    have hp : ∀ t, HasDerivAt (fun t => (t - c) * φ t) (φ t + (t - c) * deriv φ t) t := by
      intro t
      convert ((hasDerivAt_id' t).sub_const c).mul (hd t) using 1
      ring
    have i1 : Integrable φ := hφ.continuous.integrable_of_hasCompactSupport hs
    have i2 : Integrable fun t => (t - c) * deriv φ t :=
      ((continuous_id.sub continuous_const).mul hc').integrable_of_hasCompactSupport hs'.mul_left
    have z : HasCompactSupport fun t => (t - c) * φ t := hs.mul_left
    have := integral_Ioi_of_hasDerivAt_of_tendsto' (a := c) (fun t _ => hp t) (i1.add i2).integrableOn
      (z.is_zero_at_infty.mono_left atTop_le_cocompact)
    rw [integral_add i1.integrableOn i2.integrableOn] at this
    rw [e, k]
    linarith

/-! ### Interrupted time series -/

/-- The segmented line: level change `β₂` and slope change `β₃` at `c`, added to an untreated path. -/
noncomputable def segmented (y₀ : ℝ → ℝ) (c β₂ β₃ t : ℝ) : ℝ := y₀ t + β₂ * step c t + β₃ * ramp c t

/-- If the untreated path is continuous, the level change is the jump; after removing it, if the untreated path is
differentiable, the slope change is the kink. -/
theorem its {y₀ : ℝ → ℝ} {c s : ℝ} (h : HasDerivAt y₀ s c) (β₂ β₃ : ℝ) :
    Jump (segmented y₀ c β₂ β₃) c β₂ ∧ Kink (fun t => segmented y₀ c β₂ β₃ t - β₂ * step c t) c β₃ := by
  obtain ⟨⟨l, r, hl, hr, e⟩, ⟨l', r', hl', hr', e'⟩⟩ := step_ramp c
  have hz := kink_no_jump (step_ramp c).2
  obtain ⟨p, q, hp, hq, e''⟩ := hz
  have hy := h.continuousAt.tendsto
  constructor
  · refine ⟨y₀ c + β₂ * l + β₃ * p, y₀ c + β₂ * r + β₃ * q,
      ((hy.mono_left nhdsWithin_le_nhds).add (hl.const_mul _)).add (hp.const_mul _),
      ((hy.mono_left nhdsWithin_le_nhds).add (hr.const_mul _)).add (hq.const_mul _), ?_⟩
    linear_combination β₂ * e + β₃ * e''
  · have k : (fun t => segmented y₀ c β₂ β₃ t - β₂ * step c t) = fun t => y₀ t + β₃ * ramp c t := by
      funext t
      simp only [segmented]
      ring
    rw [k]
    exact ⟨s + β₃ * l', s + β₃ * r', h.hasDerivWithinAt.add (hl'.const_mul _), h.hasDerivWithinAt.add (hr'.const_mul _), by
      linear_combination β₃ * e'⟩

/-- Three equally spaced times, treatment before the last: extrapolating the line through the first two gives the effect
plus the second difference of the untreated path. -/
theorem its_three (y₀ : Fin 3 → ℝ) (τ : ℝ) :
    let y : Fin 3 → ℝ := fun t => if t = 2 then y₀ t + τ else y₀ t
    y 2 - (2 * y 1 - y 0) = τ + (y₀ 2 - 2 * y₀ 1 + y₀ 0) := by
  simp
  ring

/-! ### Time series -/

section VAR

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- A linear system `x(t+1) = A x(t) + u(t)` started at `x₀`. -/
def run (A : Matrix n n ℝ) (x₀ : n → ℝ) (u : ℕ → n → ℝ) : ℕ → n → ℝ
  | 0 => x₀
  | t + 1 => A.mulVec (run A x₀ u t) + u t

/-- The state is the start and all past shocks, each carried forward by a power of `A`. -/
theorem run_eq (A : Matrix n n ℝ) (x₀ : n → ℝ) (u : ℕ → n → ℝ) (t : ℕ) :
    run A x₀ u t = (A ^ t).mulVec x₀ + ∑ s ∈ range t, (A ^ (t - 1 - s)).mulVec (u s) := by
  induction t with
  | zero => simp [run]
  | succ t ih =>
    rw [run, ih, Matrix.mulVec_add, Matrix.mulVec_mulVec, ← pow_succ', sum_range_succ, Matrix.mulVec_sum, ← add_assoc]
    congr 1
    · congr 1
      refine sum_congr rfl fun s hs => ?_
      have : t + 1 - 1 - s = t - 1 - s + 1 := by have := mem_range.1 hs; omega
      rw [Matrix.mulVec_mulVec, ← pow_succ', this]
    · simp

/-- Impulse response: adding `δ` to the shock at time `s` changes the state `h + 1` steps later by `A^h δ`. -/
theorem impulse (A : Matrix n n ℝ) (x₀ δ : n → ℝ) (u : ℕ → n → ℝ) (s h : ℕ) :
    run A x₀ (Function.update u s (u s + δ)) (s + 1 + h) - run A x₀ u (s + 1 + h) = (A ^ h).mulVec δ := by
  rw [run_eq, run_eq, add_sub_add_left_eq_sub, ← sum_sub_distrib, sum_eq_single_of_mem s (by simp; omega)]
  · rw [Function.update_self, Matrix.mulVec_add, add_sub_cancel_left]
    congr 2
    omega
  · intro r _ hr
    rw [Function.update_of_ne hr, sub_self]

/-- Long-run response: if the powers of `A` tend to zero, `1 - A` is invertible and the responses add up to its inverse. -/
theorem long_run (A : Matrix n n ℝ) (hA : Tendsto (fun k => A ^ k) atTop (𝓝 0)) :
    IsUnit (1 - A).det ∧ Tendsto (fun k => ∑ i ∈ range k, A ^ i) atTop (𝓝 (1 - A)⁻¹) := by
  have hu : IsUnit (1 - A).det := by
    rw [isUnit_iff_ne_zero]
    intro h0
    obtain ⟨v, hv, h⟩ := Matrix.exists_mulVec_eq_zero_iff.2 h0
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_zero] at h
    have hk : ∀ k, (A ^ k).mulVec v = v := by
      intro k
      induction k with
      | zero => simp
      | succ k ih => rw [pow_succ, ← Matrix.mulVec_mulVec, ← h, ih]
    have hc : Continuous fun B : Matrix n n ℝ => B.mulVec v := by fun_prop
    have := (hc.tendsto 0).comp hA
    simp only [Function.comp_def, hk, Matrix.zero_mulVec] at this
    exact hv (tendsto_nhds_unique tendsto_const_nhds this)
  refine ⟨hu, ?_⟩
  have hsum : ∀ k, ∑ i ∈ range k, A ^ i = (1 - A)⁻¹ * (1 - A ^ k) := by
    intro k
    rw [← mul_neg_geom_sum, ← mul_assoc, Matrix.nonsing_inv_mul _ hu, one_mul]
  simp only [hsum]
  have : Tendsto (fun k => (1 - A)⁻¹ * (1 - A ^ k)) atTop (𝓝 ((1 - A)⁻¹ * (1 - 0))) :=
    tendsto_const_nhds.mul (tendsto_const_nhds.sub hA)
  simpa using this

end VAR

/-- One lag, `|a| < 1`: the variance recursion `v(t+1) = a² v(t) + σ²` forgets its start and tends to `σ²/(1 - a²)`. -/
theorem variance_settles {a σ2 : ℝ} (ha : |a| < 1) (v : ℕ → ℝ) (hv : ∀ t, v (t + 1) = a ^ 2 * v t + σ2) :
    Tendsto v atTop (𝓝 (σ2 / (1 - a ^ 2))) := by
  have h1 : a ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg a]
  have h2 : (1 : ℝ) - a ^ 2 ≠ 0 := by linarith
  have e : ∀ t, v t = (a ^ 2) ^ t * (v 0 - σ2 / (1 - a ^ 2)) + σ2 / (1 - a ^ 2) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      rw [hv, ih]
      field_simp
      ring
  have := ((tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg a) h1).mul_const (v 0 - σ2 / (1 - a ^ 2))).add_const
    (σ2 / (1 - a ^ 2))
  rw [zero_mul, zero_add] at this
  exact this.congr fun t => (e t).symm

/-! ### Prediction is not causation -/

/-- Point mass. -/
noncomputable def pt (a b : Bool) : ℝ := if a = b then 1 else 0

/-- A hidden fair coin `z₁` is copied into `x` now and into `y` one step later; `y` now is an older coin `z₀`.  The kernel
for `x` is an argument, so that the same formula gives the observed law and the law after an intervention on `x`. -/
noncomputable def leader (k : Bool → Bool → ℝ) (y x y' : Bool) : ℝ :=
  ∑ z₀, ∑ z₁, 1 / 2 * (1 / 2) * pt y z₀ * k z₁ x * pt y' z₁

/-- `x` predicts the next `y` perfectly, `y` alone predicts nothing, and setting `x` does nothing. -/
theorem granger_not_causal :
    (∀ y y', (∑ x, leader (fun z x => pt x z) y x y') / (∑ x, ∑ w, leader (fun z x => pt x z) y x w) = 1 / 2) ∧
    (∀ y x y', leader (fun z x => pt x z) y x y' / (∑ w, leader (fun z x => pt x z) y x w) = pt y' x) ∧
    ∀ a y', ∑ y, ∑ x, leader (fun _ x => pt x a) y x y' = 1 / 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> intro a b <;> (try intro c) <;> cases a <;> cases b <;> (try cases c) <;> norm_num [leader, pt]

/-- A disturbance `w = ±1` is cancelled by a controller `x = -w`, and `y = x + w`.  Observed, `y` is constant, so `x` and `w`
each predict nothing about it; but setting `x` to `a` gives `y` the mean `a`. -/
theorem thermostat :
    (∀ w : Bool, (let s : Bool → ℝ := fun b => if b then 1 else -1; (-s w) + s w = 0)) ∧
    ∀ a : ℝ, ∑ w : Bool, 1 / 2 * (a + (if w then 1 else -1)) = a := by
  constructor
  · intro w; simp
  · intro a
    simp
    ring

end CausalDesigns

#print axioms CausalDesigns.design_principle
#print axioms CausalDesigns.ols_product
#print axioms CausalDesigns.split_not_identified
#print axioms CausalDesigns.mediated_interaction
#print axioms CausalDesigns.indirect_linear
#print axioms CausalDesigns.variance_product
#print axioms CausalDesigns.estimates_uncorrelated
#print axioms CausalDesigns.sobel_scale
#print axioms CausalDesigns.sobel_harmonic
#print axioms CausalDesigns.sobel_lt
#print axioms CausalDesigns.sobel_misses
#print axioms CausalDesigns.sobel_polar
#print axioms CausalDesigns.centering
#print axioms CausalDesigns.moderated_mediation
#print axioms CausalDesigns.late
#print axioms CausalDesigns.defiers
#print axioms CausalDesigns.jump_unique
#print axioms CausalDesigns.kink_unique
#print axioms CausalDesigns.jump_zero
#print axioms CausalDesigns.kink_no_jump
#print axioms CausalDesigns.fuzzy_rdd
#print axioms CausalDesigns.fuzzy_rdd_ratio
#print axioms CausalDesigns.rdd_decomposition
#print axioms CausalDesigns.rdd_only_local
#print axioms CausalDesigns.rkd
#print axioms CausalDesigns.rkd_ratio
#print axioms CausalDesigns.fuzzy_rkd
#print axioms CausalDesigns.step_ramp
#print axioms CausalDesigns.weak_derivatives
#print axioms CausalDesigns.its
#print axioms CausalDesigns.its_three
#print axioms CausalDesigns.run_eq
#print axioms CausalDesigns.impulse
#print axioms CausalDesigns.long_run
#print axioms CausalDesigns.variance_settles
#print axioms CausalDesigns.granger_not_causal
#print axioms CausalDesigns.thermostat
