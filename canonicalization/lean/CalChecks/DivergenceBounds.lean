import Mathlib

/-!
# Binary Jensen–Shannon divergence: bounds over a box

Used for the projection interval of the mean binary Jensen–Shannon divergence in
`docs/papers/gaza_information_asymmetry`.  "Proposition C" below is the proposition with LaTeX label
`prop:jsdbounds`; clauses (C1)-(C5) are its clauses (i)-(v).  It is cited by label because its number
changes when the paper is reorganised.

## Abstract lemmas (no reference to JS)

* `corner_bound`: a function convex in each argument attains its sup over a box at a corner.
* `antitone_below_min`, `monotone_above_min`, `facing_lower`: the original statements, for functions
  convex on **all of `ℝ`**.  They are kept unchanged, but they do **not** apply to binary JS: no
  function that agrees with `js` on the unit square has all sections convex on `ℝ`
  (`facing_lower_hrow_false_of_eq_js`; the section at `y = 1` already fails, because its slope at
  `0⁺` is `-∞`, see `not_convexOn_univ_of_eq_js`).
* `antitone_below_min_on`, `monotone_above_min_on` (and the unit-interval specialisations
  `antitone_below_min_Icc`, `monotone_above_min_Icc`): the same statements for a function convex
  on a set `s` whose minimum over `s` is at `q ∈ s`.  These are the ones used for JS.
* `facing_lower_on`, `facing_lower_on'`: facing-endpoint lower bounds for a function separately
  convex on `s` and minimal on the diagonal.

## Binary JS itself

* `js x y`: the Jensen–Shannon divergence of `Bernoulli x` and `Bernoulli y` in bits,
  `(h((x+y)/2) - (h x + h y)/2) / log 2` with `h = Real.binEntropy` (nats).
* `js_eq_klBin`: on the unit square this is `(½ KL(P‖M) + ½ KL(Q‖M)) / log 2`, where `klBin` is
  the two-outcome relative-entropy formula.  (`klBin` is an explicit formula; it is not derived from
  Mathlib's measure-theoretic `InformationTheory.klDiv`.)
* `js_zero_one`: `js 0 1 = 1`, so the normalisation is in bits and the bound in (C1) is sharp.
* `D p q`: the mean of `js (p t) (q t)` over a finite index type (`D_fin`: denominator `K` on
  `Fin K`).
* `jsUpper a b c d`, `jsLower a b c d`: the single-coordinate bounds over `[a,b] × [c,d]`
  (`jsUpper_def`, `jsLower_def`); `jsUpper_eq_max`: the upper bound is `max (js a d) (js b c)`.

## Proposition C

* `propC1`: symmetry, vanishing on the diagonal, range `[0,1]` on the unit square.
* `propC2`: separate convexity on `[0,1]` in each argument.
* `propC3`: single-coordinate upper bound, attained at a corner.
* `propC4`: single-coordinate lower bound, attained in the box.
* `propC5`: bounds for the mean `D`, both attained in the box (`propC5_fin`: the same statement on
  `Fin K` with the mean written out as a sum divided by `K`).

## Strengthenings that Proposition C does not need

* `js_pos`, `js_eq_zero_iff`: on the unit square `js` vanishes exactly on the diagonal.
* `deriv2_js_left`, `deriv2_js_left_pos`, `js_strictConvexOn_left`, `js_strictConvexOn_right`:
  the second derivative formula, its strict positivity on `(0,1)`, and strict convexity of each
  section on `[0,1]`.
* `D_upper_attained_vertex`: the maximiser of the mean can be taken at a vertex of the box.
-/

namespace DivergenceBounds

open Set

/-! ## Abstract lemmas -/

theorem corner_bound (f : ℝ → ℝ → ℝ) {a b c d x y : ℝ}
    (hx : x ∈ Icc a b) (hy : y ∈ Icc c d)
    (hrow : ∀ y' ∈ Icc c d, ConvexOn ℝ (Icc a b) (fun t => f t y'))
    (hcol : ∀ x' ∈ Icc a b, ConvexOn ℝ (Icc c d) (fun t => f x' t)) :
    f x y ≤ max (max (f a c) (f a d)) (max (f b c) (f b d)) := by
  have hab : a ≤ b := hx.1.trans hx.2
  have hcd : c ≤ d := hy.1.trans hy.2
  have ha : a ∈ Icc a b := ⟨le_rfl, hab⟩
  have hb : b ∈ Icc a b := ⟨hab, le_rfl⟩
  have hc : c ∈ Icc c d := ⟨le_rfl, hcd⟩
  have hd : d ∈ Icc c d := ⟨hcd, le_rfl⟩
  have h1 : f x y ≤ max (f a y) (f b y) := (hrow y hy).le_max_of_mem_Icc ha hb hx
  have h2 : f a y ≤ max (f a c) (f a d) := (hcol a ha).le_max_of_mem_Icc hc hd hy
  have h3 : f b y ≤ max (f b c) (f b d) := (hcol b hb).le_max_of_mem_Icc hc hd hy
  calc f x y ≤ max (f a y) (f b y) := h1
    _ ≤ max (max (f a c) (f a d)) (max (f b c) (f b d)) := max_le_max h2 h3

theorem antitone_below_min (g : ℝ → ℝ) {q : ℝ} (hg : ConvexOn ℝ univ g)
    (hmin : ∀ z, g q ≤ g z) {x x' : ℝ} (hxx' : x ≤ x') (hx'q : x' ≤ q) : g x' ≤ g x := by
  have h := hg.le_max_of_mem_Icc (mem_univ x) (mem_univ q) ⟨hxx', hx'q⟩
  exact h.trans (max_le le_rfl (hmin x))

theorem monotone_above_min (g : ℝ → ℝ) {q : ℝ} (hg : ConvexOn ℝ univ g)
    (hmin : ∀ z, g q ≤ g z) {y y' : ℝ} (hqy : q ≤ y) (hyy' : y ≤ y') : g y ≤ g y' := by
  have h := hg.le_max_of_mem_Icc (mem_univ q) (mem_univ y') ⟨hqy, hyy'⟩
  exact h.trans (max_le (hmin y') le_rfl)

/-- Facing-endpoint lower bound for a function whose sections are convex on **all of `ℝ`** with
their minimum on the diagonal: if `b ≤ c`, the inf over `[a,b] × [c,d]` is attained at `(b, c)`.

This statement does not apply to binary JS (`js` below): its sections are convex on `[0,1]` only,
and no function equal to `js` on the unit square has sections convex on `ℝ`.  The version that does
apply is `facing_lower_on`. -/
theorem facing_lower (f : ℝ → ℝ → ℝ)
    (hrow : ∀ y, ConvexOn ℝ univ (fun t => f t y)) (hcol : ∀ x, ConvexOn ℝ univ (fun t => f x t))
    (hdiag_row : ∀ y z, f y y ≤ f z y) (hdiag_col : ∀ x z, f x x ≤ f x z)
    {a b c d x y : ℝ} (hx : x ∈ Icc a b) (hy : y ∈ Icc c d) (hbc : b ≤ c) :
    f b c ≤ f x y := by
  -- step 1: move y down to c with first argument fixed at b (b ≤ c ≤ y)
  have h1 : f b c ≤ f b y :=
    monotone_above_min (fun t => f b t) (hcol b) (hdiag_col b) hbc hy.1
  -- step 2: move b down to x with second argument y (x ≤ b ≤ y)
  have h2 : f b y ≤ f x y :=
    antitone_below_min (fun t => f t y) (hrow y) (hdiag_row y) hx.2 (hbc.trans hy.1)
  exact h1.trans h2

/-- A function convex on a set `s`, whose minimum over `s` is at `q ∈ s`, is antitone on the part
of `s` below `q`: for `x ∈ s` and `x ≤ x' ≤ q`, `g x' ≤ g x`. -/
theorem antitone_below_min_on (g : ℝ → ℝ) {s : Set ℝ} {q : ℝ} (hg : ConvexOn ℝ s g)
    (hq : q ∈ s) (hmin : ∀ z ∈ s, g q ≤ g z) {x x' : ℝ} (hx : x ∈ s)
    (hxx' : x ≤ x') (hx'q : x' ≤ q) : g x' ≤ g x := by
  have h := hg.le_max_of_mem_Icc hx hq ⟨hxx', hx'q⟩
  exact h.trans (max_le le_rfl (hmin x hx))

/-- A function convex on a set `s`, whose minimum over `s` is at `q ∈ s`, is monotone on the part
of `s` above `q`: for `y' ∈ s` and `q ≤ y ≤ y'`, `g y ≤ g y'`. -/
theorem monotone_above_min_on (g : ℝ → ℝ) {s : Set ℝ} {q : ℝ} (hg : ConvexOn ℝ s g)
    (hq : q ∈ s) (hmin : ∀ z ∈ s, g q ≤ g z) {y y' : ℝ} (hy' : y' ∈ s)
    (hqy : q ≤ y) (hyy' : y ≤ y') : g y ≤ g y' := by
  have h := hg.le_max_of_mem_Icc hq hy' ⟨hqy, hyy'⟩
  exact h.trans (max_le (hmin y' hy') le_rfl)

/-- `antitone_below_min` for a function convex on the unit interval with its minimum over the unit
interval at `q`. -/
theorem antitone_below_min_Icc (g : ℝ → ℝ) {q : ℝ} (hg : ConvexOn ℝ (Icc (0 : ℝ) 1) g)
    (hq : q ∈ Icc (0 : ℝ) 1) (hmin : ∀ z ∈ Icc (0 : ℝ) 1, g q ≤ g z) {x x' : ℝ}
    (hx : x ∈ Icc (0 : ℝ) 1) (hxx' : x ≤ x') (hx'q : x' ≤ q) : g x' ≤ g x :=
  antitone_below_min_on g hg hq hmin hx hxx' hx'q

/-- `monotone_above_min` for a function convex on the unit interval with its minimum over the unit
interval at `q`. -/
theorem monotone_above_min_Icc (g : ℝ → ℝ) {q : ℝ} (hg : ConvexOn ℝ (Icc (0 : ℝ) 1) g)
    (hq : q ∈ Icc (0 : ℝ) 1) (hmin : ∀ z ∈ Icc (0 : ℝ) 1, g q ≤ g z) {y y' : ℝ}
    (hy' : y' ∈ Icc (0 : ℝ) 1) (hqy : q ≤ y) (hyy' : y ≤ y') : g y ≤ g y' :=
  monotone_above_min_on g hg hq hmin hy' hqy hyy'

/-- Facing-endpoint lower bound on a set: if each section of `f` is convex on `s` with its minimum
over `s` on the diagonal, and `x ≤ b ≤ c ≤ y` with `x, b, y ∈ s`, then `f b c ≤ f x y`. -/
theorem facing_lower_on (f : ℝ → ℝ → ℝ) {s : Set ℝ}
    (hrow : ∀ y ∈ s, ConvexOn ℝ s (fun t => f t y))
    (hcol : ∀ x ∈ s, ConvexOn ℝ s (fun t => f x t))
    (hdiag_row : ∀ y ∈ s, ∀ z ∈ s, f y y ≤ f z y)
    (hdiag_col : ∀ x ∈ s, ∀ z ∈ s, f x x ≤ f x z)
    {b c x y : ℝ} (hxs : x ∈ s) (hbs : b ∈ s) (hys : y ∈ s)
    (hxb : x ≤ b) (hbc : b ≤ c) (hcy : c ≤ y) : f b c ≤ f x y := by
  -- step 1: move y down to c with first argument fixed at b (b ≤ c ≤ y)
  have h1 : f b c ≤ f b y :=
    monotone_above_min_on (fun t => f b t) (hcol b hbs) hbs (hdiag_col b hbs) hys hbc hcy
  -- step 2: move b down to x with second argument y (x ≤ b ≤ y)
  have h2 : f b y ≤ f x y :=
    antitone_below_min_on (fun t => f t y) (hrow y hys) hys (hdiag_row y hys) hxs hxb
      (hbc.trans hcy)
  exact h1.trans h2

/-- Mirror image of `facing_lower_on`: if `y ≤ d ≤ a ≤ x` with `x, a, y ∈ s`, then
`f a d ≤ f x y`. -/
theorem facing_lower_on' (f : ℝ → ℝ → ℝ) {s : Set ℝ}
    (hrow : ∀ y ∈ s, ConvexOn ℝ s (fun t => f t y))
    (hcol : ∀ x ∈ s, ConvexOn ℝ s (fun t => f x t))
    (hdiag_row : ∀ y ∈ s, ∀ z ∈ s, f y y ≤ f z y)
    (hdiag_col : ∀ x ∈ s, ∀ z ∈ s, f x x ≤ f x z)
    {a d x y : ℝ} (hxs : x ∈ s) (has : a ∈ s) (hys : y ∈ s)
    (hyd : y ≤ d) (hda : d ≤ a) (hax : a ≤ x) : f a d ≤ f x y := by
  -- step 1: move y up to d with first argument fixed at a (y ≤ d ≤ a)
  have h1 : f a d ≤ f a y :=
    antitone_below_min_on (fun t => f a t) (hcol a has) has (hdiag_col a has) hys hyd hda
  -- step 2: move a up to x with second argument y (y ≤ a ≤ x)
  have h2 : f a y ≤ f x y :=
    monotone_above_min_on (fun t => f t y) (hrow y hys) hys (hdiag_row y hys) hxs
      (hyd.trans hda) hax
  exact h1.trans h2

/-! ## Binary Jensen–Shannon divergence -/

/-- Binary Jensen–Shannon divergence in bits: for `x, y ∈ [0,1]` this is
`JS(Bernoulli x, Bernoulli y) = (h((x+y)/2) - (h x + h y)/2) / log 2`, where
`h = Real.binEntropy` is the binary entropy in nats. -/
noncomputable def js (x y : ℝ) : ℝ :=
  (Real.binEntropy ((x + y) / 2) - (Real.binEntropy x + Real.binEntropy y) / 2) / Real.log 2

/-- Mean binary JS over a finite index type `ι` with `K = Fintype.card ι` coordinates:
`D p q = (∑ t, js (p t) (q t)) / K`. -/
noncomputable def D {ι : Type*} [Fintype ι] (p q : ι → ℝ) : ℝ :=
  (∑ t, js (p t) (q t)) / (Fintype.card ι : ℝ)

/-- For the index type `Fin K` the denominator of `D` is `K`. -/
theorem D_fin {K : ℕ} (p q : Fin K → ℝ) : D p q = (∑ t, js (p t) (q t)) / (K : ℝ) := by
  simp [D]

/-! ### (C1) symmetry, diagonal, range -/

theorem js_comm (x y : ℝ) : js x y = js y x := by
  unfold js
  rw [add_comm x y, add_comm (Real.binEntropy x) (Real.binEntropy y)]

theorem js_self (x : ℝ) : js x x = 0 := by
  unfold js
  have h1 : (x + x) / 2 = x := by ring
  have h2 : Real.binEntropy x - (Real.binEntropy x + Real.binEntropy x) / 2 = 0 := by ring
  rw [h1, h2, zero_div]

theorem js_nonneg {x y : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) : 0 ≤ js x y := by
  unfold js
  refine div_nonneg ?_ (Real.log_nonneg (by norm_num))
  have hconc : ConcaveOn ℝ (Icc (0 : ℝ) 1) Real.binEntropy :=
    Real.strictConcave_binEntropy.concaveOn
  have h := hconc.2 hx hy (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (by norm_num)
  simp only [smul_eq_mul] at h
  have e : (1 / 2 : ℝ) * x + 1 / 2 * y = (x + y) / 2 := by ring
  rw [e] at h
  linarith

theorem js_le_one {x y : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) : js x y ≤ 1 := by
  unfold js
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  rw [div_le_one hlog]
  have h1 : Real.binEntropy ((x + y) / 2) ≤ Real.log 2 := Real.binEntropy_le_log_two
  have h2 : 0 ≤ Real.binEntropy x := Real.binEntropy_nonneg hx.1 hx.2
  have h3 : 0 ≤ Real.binEntropy y := Real.binEntropy_nonneg hy.1 hy.2
  linarith

/-- Not part of Proposition C: off the diagonal of the unit square `js` is strictly positive. -/
theorem js_pos {x y : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) (hxy : x ≠ y) :
    0 < js x y := by
  unfold js
  refine div_pos ?_ (Real.log_pos (by norm_num))
  have hconc : StrictConcaveOn ℝ (Icc (0 : ℝ) 1) Real.binEntropy := Real.strictConcave_binEntropy
  have h := hconc.2 hx hy hxy (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2)
    (by norm_num)
  simp only [smul_eq_mul] at h
  have e : (1 / 2 : ℝ) * x + 1 / 2 * y = (x + y) / 2 := by ring
  rw [e] at h
  linarith

/-- Not part of Proposition C: on the unit square `js` vanishes exactly on the diagonal. -/
theorem js_eq_zero_iff {x y : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) :
    js x y = 0 ↔ x = y := by
  constructor
  · intro h
    by_contra hne
    exact (js_pos hx hy hne).ne' h
  · rintro rfl
    exact js_self x

/-- The upper bound `1` in (C1) is attained: `JS(Bernoulli 0, Bernoulli 1)` is one bit. -/
theorem js_zero_one : js 0 1 = 1 := by
  unfold js
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  have e : ((0 : ℝ) + 1) / 2 = 2⁻¹ := by norm_num
  rw [e, Real.binEntropy_two_inv, Real.binEntropy_zero, Real.binEntropy_one]
  field_simp
  ring

/-! ### `js` is the Jensen–Shannon divergence of two Bernoulli laws -/

/-- Binary relative entropy in nats, `KL(Bernoulli x ‖ Bernoulli m)`, written out as the
two-outcome sum `∑ᵢ P(i) log (P(i)/Q(i)) = x log (x/m) + (1-x) log ((1-x)/(1-m))`.  Because
`Real.log 0 = 0` and `x / 0 = 0`, the convention `0 · log (0/m) = 0` is automatic.  For
`x, m ∈ [0,1]` the formula gives the textbook (finite) value whenever `m = 0 → x = 0` and
`m = 1 → x = 1` (absolute continuity); otherwise the textbook value is `+∞` and this expression is
a junk real.  Below `klBin` is only ever used at the midpoint `m = (x+y)/2` of `x, y ∈ [0,1]`,
where absolute continuity holds.  This is an explicit formula; it is not derived from Mathlib's
measure-theoretic `InformationTheory.klDiv`. -/
noncomputable def klBin (x m : ℝ) : ℝ :=
  x * Real.log (x / m) + (1 - x) * Real.log ((1 - x) / (1 - m))

/-- On the unit square `js` is the Jensen–Shannon divergence in its relative-entropy form,
`JS(P, Q) = ½ KL(P ‖ M) + ½ KL(Q ‖ M)` with `P = Bernoulli x`, `Q = Bernoulli y`,
`M = ½ (P + Q) = Bernoulli ((x+y)/2)`, converted from nats to bits by dividing by `log 2`. -/
theorem js_eq_klBin {x y : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) :
    js x y = (klBin x ((x + y) / 2) / 2 + klBin y ((x + y) / 2) / 2) / Real.log 2 := by
  have key : ∀ u m : ℝ, (m = 0 → u = 0) →
      u * Real.log (u / m) = u * Real.log u - u * Real.log m := by
    intro u m h
    by_cases hu : u = 0
    · simp [hu]
    · rw [Real.log_div hu (fun hm => hu (h hm))]
      ring
  have hm0x : (x + y) / 2 = 0 → x = 0 := fun h => by linarith [hx.1, hy.1]
  have hm0y : (x + y) / 2 = 0 → y = 0 := fun h => by linarith [hx.1, hy.1]
  have hm1x : 1 - (x + y) / 2 = 0 → 1 - x = 0 := fun h => by linarith [hx.2, hy.2]
  have hm1y : 1 - (x + y) / 2 = 0 → 1 - y = 0 := fun h => by linarith [hx.2, hy.2]
  unfold js klBin
  rw [key x _ hm0x, key y _ hm0y, key (1 - x) _ hm1x, key (1 - y) _ hm1y]
  simp only [Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub, Real.negMulLog]
  ring

/-! ### The whole-line lemmas cannot be applied to `js` -/

/-- No function that agrees with the section `t ↦ js t 1` on `[0,1]` is convex on all of `ℝ`:
convexity on `ℝ` would bound the slope at `0` from below, but
`(js t 1 - js 0 1) / t ≤ -log (1/t) / (2 log 2) → -∞` as `t → 0⁺`. -/
theorem not_convexOn_univ_of_eq_js (g : ℝ → ℝ) (hjs : ∀ t ∈ Icc (0 : ℝ) 1, g t = js t 1) :
    ¬ ConvexOn ℝ univ g := by
  intro hg
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  obtain ⟨M, hM⟩ : ∃ M : ℝ, M = 2 * Real.log 2 * (g (-1) - 1) := ⟨_, rfl⟩
  obtain ⟨t, ht⟩ : ∃ t : ℝ, t = Real.exp (-(|M| + 1)) := ⟨_, rfl⟩
  have ht0 : 0 < t := by
    rw [ht]
    exact Real.exp_pos _
  have ht1 : t < 1 := by
    rw [ht, Real.exp_lt_one_iff]
    linarith [abs_nonneg M]
  have hlogt : Real.log t⁻¹ = |M| + 1 := by
    rw [Real.log_inv, ht, Real.log_exp]
    ring
  have h1t : 0 < 1 + t := by linarith
  -- convexity at `0`, written as a convex combination of `-1` and `t`
  have hsum : t / (1 + t) + 1 / (1 + t) = 1 := by
    field_simp
    ring
  have hconv := hg.2 (mem_univ (-1 : ℝ)) (mem_univ t)
    (div_nonneg ht0.le h1t.le) (div_nonneg zero_le_one h1t.le) hsum
  simp only [smul_eq_mul] at hconv
  have h0 : t / (1 + t) * (-1) + 1 / (1 + t) * t = 0 := by
    field_simp
    ring
  rw [h0, hjs 0 ⟨le_rfl, zero_le_one⟩, js_zero_one, hjs t ⟨ht0.le, ht1.le⟩] at hconv
  have h1 : 1 + t ≤ t * g (-1) + js t 1 := by
    have h := mul_le_mul_of_nonneg_left hconv h1t.le
    have e : (1 + t) * (t / (1 + t) * g (-1) + 1 / (1 + t) * js t 1) = t * g (-1) + js t 1 := by
      field_simp
    rw [e] at h
    linarith
  -- `js t 1 ≤ 1 - h(t) / (2 log 2)` because `h ≤ log 2` and `h 1 = 0`
  have hjs_le : js t 1 ≤ 1 - Real.binEntropy t / (2 * Real.log 2) := by
    unfold js
    rw [Real.binEntropy_one, add_zero, div_le_iff₀ hlog2]
    have h2 : Real.binEntropy ((t + 1) / 2) ≤ Real.log 2 := Real.binEntropy_le_log_two
    have e : (1 - Real.binEntropy t / (2 * Real.log 2)) * Real.log 2
        = Real.log 2 - Real.binEntropy t / 2 := by
      field_simp
    rw [e]
    linarith
  -- `h(t) ≥ t log (1/t)`
  have hent : t * Real.log t⁻¹ ≤ Real.binEntropy t := by
    have h3 : 0 ≤ (1 - t) * Real.log (1 - t)⁻¹ := by
      refine mul_nonneg (by linarith) (Real.log_nonneg ?_)
      rw [one_le_inv₀ (by linarith)]
      linarith
    unfold Real.binEntropy
    linarith
  have h2 : Real.binEntropy t ≤ t * M := by
    have h4 : Real.binEntropy t / (2 * Real.log 2) ≤ t * (g (-1) - 1) := by linarith
    rw [div_le_iff₀ (by positivity)] at h4
    rw [hM]
    linarith
  have h3 : t * (|M| + 1) ≤ t * M := by
    rw [← hlogt]
    exact hent.trans h2
  have h4 : |M| + 1 ≤ M := le_of_mul_le_mul_left h3 ht0
  linarith [le_abs_self M]

/-- Consequently the hypothesis `hrow` of `facing_lower` (every section convex on all of `ℝ`) is
false for every `f` that agrees with `js` on the unit square; `facing_lower_on` is the statement to
use. -/
theorem facing_lower_hrow_false_of_eq_js (f : ℝ → ℝ → ℝ)
    (hf : ∀ x ∈ Icc (0 : ℝ) 1, ∀ y ∈ Icc (0 : ℝ) 1, f x y = js x y) :
    ¬ ∀ y, ConvexOn ℝ univ (fun t => f t y) := fun h =>
  not_convexOn_univ_of_eq_js (fun t => f t 1) (fun t ht => hf t ht 1 ⟨zero_le_one, le_rfl⟩) (h 1)

/-! ### (C2) separate convexity on the unit interval -/

theorem continuous_js_left (y : ℝ) : Continuous (fun x => js x y) := by
  unfold js
  fun_prop

/-- First derivative of `t ↦ js t y` at an interior point `x`. -/
theorem hasDerivAt_js_left {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) :
    HasDerivAt (fun t => js t y)
      (((Real.log (1 - (x + y) / 2) - Real.log ((x + y) / 2)) / 2
        - (Real.log (1 - x) - Real.log x) / 2) / Real.log 2) x := by
  have hm0 : (x + y) / 2 ≠ 0 := by
    have h : 0 < (x + y) / 2 := by linarith [hx.1, hy.1]
    exact h.ne'
  have hm1 : (x + y) / 2 ≠ 1 := by
    have h : (x + y) / 2 < 1 := by linarith [hx.2, hy.2]
    exact h.ne
  have h1 : HasDerivAt (fun t : ℝ => (t + y) / 2) (1 / 2) x :=
    ((hasDerivAt_id' x).add_const y).div_const 2
  have h2 : HasDerivAt (fun t : ℝ => Real.binEntropy ((t + y) / 2))
      ((Real.log (1 - (x + y) / 2) - Real.log ((x + y) / 2)) * (1 / 2)) x := by
    have h := (Real.hasDerivAt_binEntropy hm0 hm1).comp x h1
    exact h
  have h3 : HasDerivAt Real.binEntropy (Real.log (1 - x) - Real.log x) x :=
    Real.hasDerivAt_binEntropy hx.1.ne' hx.2.ne
  have h4 := (h2.fun_sub ((h3.add_const (Real.binEntropy y)).div_const 2)).div_const (Real.log 2)
  unfold js
  exact h4.congr_deriv (by ring)

/-- Derivative of the first derivative of `t ↦ js t y` at an interior point `x`, i.e. the second
derivative `(1/(2x(1-x)) - 1/(4m(1-m))) / log 2` with `m = (x+y)/2`. -/
theorem hasDerivAt_js_left_deriv {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) :
    HasDerivAt
      (fun t => ((Real.log (1 - (t + y) / 2) - Real.log ((t + y) / 2)) / 2
        - (Real.log (1 - t) - Real.log t) / 2) / Real.log 2)
      ((1 / (2 * (x * (1 - x)))
        - 1 / (4 * ((x + y) / 2 * (1 - (x + y) / 2)))) / Real.log 2) x := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  have hx0 : x ≠ 0 := hx.1.ne'
  have hx1 : 1 - x ≠ 0 := (sub_pos.2 hx.2).ne'
  have hm0 : (x + y) / 2 ≠ 0 := by
    have h : 0 < (x + y) / 2 := by linarith [hx.1, hy.1]
    exact h.ne'
  have hm1 : 1 - (x + y) / 2 ≠ 0 := by
    have h : 0 < 1 - (x + y) / 2 := by linarith [hx.2, hy.2]
    exact h.ne'
  have h1 : HasDerivAt (fun t : ℝ => (t + y) / 2) (1 / 2) x :=
    ((hasDerivAt_id' x).add_const y).div_const 2
  have h1' : HasDerivAt (fun t : ℝ => 1 - (t + y) / 2) (-(1 / 2)) x := h1.const_sub 1
  have hA : HasDerivAt (fun t : ℝ => Real.log (1 - (t + y) / 2))
      (-(1 / 2) / (1 - (x + y) / 2)) x := h1'.log hm1
  have hB : HasDerivAt (fun t : ℝ => Real.log ((t + y) / 2)) (1 / 2 / ((x + y) / 2)) x :=
    h1.log hm0
  have hC : HasDerivAt (fun t : ℝ => Real.log (1 - t)) (-1 / (1 - x)) x :=
    ((hasDerivAt_id' x).const_sub 1).log hx1
  have hE : HasDerivAt (fun t : ℝ => Real.log t) x⁻¹ x := Real.hasDerivAt_log hx0
  have h := (((hA.fun_sub hB).div_const 2).fun_sub ((hC.fun_sub hE).div_const 2)).div_const
    (Real.log 2)
  have key : ∀ m : ℝ, m ≠ 0 → 1 - m ≠ 0 →
      ((-(1 / 2) / (1 - m) - 1 / 2 / m) / 2 - (-1 / (1 - x) - x⁻¹) / 2) / Real.log 2
        = (1 / (2 * (x * (1 - x))) - 1 / (4 * (m * (1 - m)))) / Real.log 2 := by
    intro m hm hm'
    field_simp
    ring
  exact h.congr_deriv (key _ hm0 hm1)

/-- **(C2), first argument.** For `y ∈ [0,1]`, `x ↦ js x y` is convex on `[0,1]`. -/
theorem js_convexOn_left {y : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) :
    ConvexOn ℝ (Icc (0 : ℝ) 1) (fun x => js x y) := by
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  refine convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc 0 1)
    (f' := fun t => ((Real.log (1 - (t + y) / 2) - Real.log ((t + y) / 2)) / 2
        - (Real.log (1 - t) - Real.log t) / 2) / Real.log 2)
    (f'' := fun t => (1 / (2 * (t * (1 - t)))
        - 1 / (4 * ((t + y) / 2 * (1 - (t + y) / 2)))) / Real.log 2)
    ?_ ?_ ?_ ?_
  · exact (continuous_js_left y).continuousOn
  · intro x hx
    rw [interior_Icc] at hx
    exact (hasDerivAt_js_left hx hy).hasDerivWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    exact (hasDerivAt_js_left_deriv hx hy).hasDerivWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    refine div_nonneg ?_ hlog.le
    rw [sub_nonneg]
    have h1x : 0 < 1 - x := sub_pos.2 hx.2
    have hpos : 0 < 2 * (x * (1 - x)) := by
      have := hx.1
      positivity
    refine one_div_le_one_div_of_le hpos ?_
    nlinarith [sq_nonneg (x - y), mul_nonneg hy.1 (sub_nonneg.2 hy.2)]

/-- **(C2), second argument.** For `x ∈ [0,1]`, `y ↦ js x y` is convex on `[0,1]`. -/
theorem js_convexOn_right {x : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) :
    ConvexOn ℝ (Icc (0 : ℝ) 1) (fun y => js x y) := by
  have h : (fun y => js x y) = fun y => js y x := funext fun y => js_comm x y
  rw [h]
  exact js_convexOn_left hx

/-! #### Strengthening of (C2), not part of Proposition C: strict convexity -/

/-- The second derivative of `t ↦ js t y` at an interior point `x`:
`(1/(2x(1-x)) - 1/(4m(1-m))) / log 2` with `m = (x+y)/2`. -/
theorem deriv2_js_left {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) :
    deriv^[2] (fun t => js t y) x
      = (1 / (2 * (x * (1 - x)))
        - 1 / (4 * ((x + y) / 2 * (1 - (x + y) / 2)))) / Real.log 2 := by
  have h1 : deriv (fun t => js t y) =ᶠ[nhds x]
      fun t => ((Real.log (1 - (t + y) / 2) - Real.log ((t + y) / 2)) / 2
        - (Real.log (1 - t) - Real.log t) / 2) / Real.log 2 := by
    filter_upwards [isOpen_Ioo.mem_nhds hx] with t ht
    exact (hasDerivAt_js_left ht hy).deriv
  have h2 : deriv^[2] (fun t => js t y) x = deriv (deriv (fun t => js t y)) x := rfl
  rw [h2, h1.deriv_eq]
  exact (hasDerivAt_js_left_deriv hx hy).deriv

/-- The second derivative of `t ↦ js t y` is strictly positive on `(0,1)` for every `y ∈ [0,1]`,
because `4m(1-m) - 2x(1-x) = (x-y)² + 2y(1-y) > 0` there. -/
theorem deriv2_js_left_pos {x y : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) (hy : y ∈ Icc (0 : ℝ) 1) :
    0 < deriv^[2] (fun t => js t y) x := by
  rw [deriv2_js_left hx hy]
  refine div_pos ?_ (Real.log_pos (by norm_num))
  rw [sub_pos]
  have h1x : 0 < 1 - x := sub_pos.2 hx.2
  have hpos : 0 < 2 * (x * (1 - x)) := by
    have := hx.1
    positivity
  refine one_div_lt_one_div_of_lt hpos ?_
  have hid : 4 * ((x + y) / 2 * (1 - (x + y) / 2)) - 2 * (x * (1 - x))
      = (x - y) ^ 2 + 2 * (y * (1 - y)) := by ring
  have hgap : 0 < (x - y) ^ 2 + 2 * (y * (1 - y)) := by
    have hy1 : 0 ≤ y * (1 - y) := mul_nonneg hy.1 (sub_nonneg.2 hy.2)
    by_cases hxy : x = y
    · -- on the diagonal `y = x ∈ (0,1)`, so `y (1 - y) > 0`
      have h3 : 0 < y * (1 - y) := by
        rw [← hxy]
        exact mul_pos hx.1 h1x
      linarith [sq_nonneg (x - y)]
    · have h3 : 0 < (x - y) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.2 hxy)
      linarith
  linarith

/-- For `y ∈ [0,1]`, `x ↦ js x y` is strictly convex on `[0,1]`. -/
theorem js_strictConvexOn_left {y : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) :
    StrictConvexOn ℝ (Icc (0 : ℝ) 1) (fun x => js x y) := by
  refine strictConvexOn_of_deriv2_pos (convex_Icc 0 1) (continuous_js_left y).continuousOn ?_
  intro x hx
  rw [interior_Icc] at hx
  exact deriv2_js_left_pos hx hy

/-- For `x ∈ [0,1]`, `y ↦ js x y` is strictly convex on `[0,1]`. -/
theorem js_strictConvexOn_right {x : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) :
    StrictConvexOn ℝ (Icc (0 : ℝ) 1) (fun y => js x y) := by
  have h : (fun y => js x y) = fun y => js y x := funext fun y => js_comm x y
  rw [h]
  exact js_strictConvexOn_left hx

/-! ### (C3) single coordinate, upper bound -/

/-- The single-coordinate upper bound `u` of (C3): the largest of the four corner values. -/
noncomputable def jsUpper (a b c d : ℝ) : ℝ :=
  max (max (js a c) (js a d)) (max (js b c) (js b d))

theorem jsUpper_def (a b c d : ℝ) :
    jsUpper a b c d = max (max (js a c) (js a d)) (max (js b c) (js b d)) := rfl

theorem js_le_jsUpper {a b c d x y : ℝ} (ha : 0 ≤ a) (hb : b ≤ 1) (hc : 0 ≤ c) (hd : d ≤ 1)
    (hx : x ∈ Icc a b) (hy : y ∈ Icc c d) : js x y ≤ jsUpper a b c d := by
  have hab01 : Icc a b ⊆ Icc (0 : ℝ) 1 := Icc_subset_Icc ha hb
  have hcd01 : Icc c d ⊆ Icc (0 : ℝ) 1 := Icc_subset_Icc hc hd
  exact corner_bound js hx hy
    (fun y' hy' => (js_convexOn_left (hcd01 hy')).subset hab01 (convex_Icc a b))
    (fun x' hx' => (js_convexOn_right (hab01 hx')).subset hcd01 (convex_Icc c d))

theorem jsUpper_attained {a b c d : ℝ} (hab : a ≤ b) (hcd : c ≤ d) :
    ∃ x ∈ Icc a b, ∃ y ∈ Icc c d, (x = a ∨ x = b) ∧ (y = c ∨ y = d) ∧
      js x y = jsUpper a b c d := by
  have ha : a ∈ Icc a b := left_mem_Icc.2 hab
  have hb : b ∈ Icc a b := right_mem_Icc.2 hab
  have hc : c ∈ Icc c d := left_mem_Icc.2 hcd
  have hd : d ∈ Icc c d := right_mem_Icc.2 hcd
  unfold jsUpper
  rcases max_choice (max (js a c) (js a d)) (max (js b c) (js b d)) with h | h
  · rcases max_choice (js a c) (js a d) with h' | h'
    · exact ⟨a, ha, c, hc, Or.inl rfl, Or.inl rfl, by rw [h, h']⟩
    · exact ⟨a, ha, d, hd, Or.inl rfl, Or.inr rfl, by rw [h, h']⟩
  · rcases max_choice (js b c) (js b d) with h' | h'
    · exact ⟨b, hb, c, hc, Or.inr rfl, Or.inl rfl, by rw [h, h']⟩
    · exact ⟨b, hb, d, hd, Or.inr rfl, Or.inr rfl, by rw [h, h']⟩

/-- Sharpening of (C3): inside the unit square the four-corner maximum is always the maximum of
the two far corners `(a,d)` and `(b,c)`; the corners `(a,c)` and `(b,d)` never exceed it.  (So a
bound computed from those two corners alone is the same number.) -/
theorem jsUpper_eq_max {a b c d : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1)
    (hc : 0 ≤ c) (hcd : c ≤ d) (hd : d ≤ 1) :
    jsUpper a b c d = max (js a d) (js b c) := by
  have ha01 : a ∈ Icc (0 : ℝ) 1 := ⟨ha, hab.trans hb⟩
  have hb01 : b ∈ Icc (0 : ℝ) 1 := ⟨ha.trans hab, hb⟩
  have hc01 : c ∈ Icc (0 : ℝ) 1 := ⟨hc, hcd.trans hd⟩
  have hd01 : d ∈ Icc (0 : ℝ) 1 := ⟨hc.trans hcd, hd⟩
  -- each section has its minimum over `[0,1]` on the diagonal
  have hminL : ∀ y ∈ Icc (0 : ℝ) 1, ∀ z ∈ Icc (0 : ℝ) 1, js y y ≤ js z y := by
    intro y hy z hz
    rw [js_self]
    exact js_nonneg hz hy
  have hminR : ∀ x ∈ Icc (0 : ℝ) 1, ∀ z ∈ Icc (0 : ℝ) 1, js x x ≤ js x z := by
    intro x hx z hz
    rw [js_self]
    exact js_nonneg hx hz
  have hac : js a c ≤ max (js a d) (js b c) := by
    rcases le_total c a with h | h
    · -- c ≤ a ≤ b: move the first argument up from a to b
      exact le_max_of_le_right
        (monotone_above_min_Icc (fun t => js t c) (js_convexOn_left hc01) hc01 (hminL c hc01)
          hb01 h hab)
    · -- a ≤ c ≤ d: move the second argument up from c to d
      exact le_max_of_le_left
        (monotone_above_min_Icc (fun t => js a t) (js_convexOn_right ha01) ha01 (hminR a ha01)
          hd01 h hcd)
  have hbd : js b d ≤ max (js a d) (js b c) := by
    rcases le_total b d with h | h
    · -- a ≤ b ≤ d: move the first argument down from b to a
      exact le_max_of_le_left
        (antitone_below_min_Icc (fun t => js t d) (js_convexOn_left hd01) hd01 (hminL d hd01)
          ha01 hab h)
    · -- c ≤ d ≤ b: move the second argument down from d to c
      exact le_max_of_le_right
        (antitone_below_min_Icc (fun t => js b t) (js_convexOn_right hb01) hb01 (hminR b hb01)
          hc01 hcd h)
  unfold jsUpper
  exact le_antisymm
    (max_le (max_le hac (le_max_left _ _)) (max_le (le_max_right _ _) hbd))
    (max_le (le_max_of_le_left (le_max_right _ _)) (le_max_of_le_right (le_max_left _ _)))

/-! ### (C4) single coordinate, lower bound -/

/-- The single-coordinate lower bound `l` of (C4): the facing-endpoint value when the intervals
`[a,b]` and `[c,d]` are disjoint, and `0` when they overlap. -/
noncomputable def jsLower (a b c d : ℝ) : ℝ :=
  if b < c then js b c else if d < a then js a d else 0

theorem jsLower_def (a b c d : ℝ) :
    jsLower a b c d = if b < c then js b c else if d < a then js a d else 0 := rfl

theorem jsLower_le_js {a b c d x y : ℝ} (ha : 0 ≤ a) (hb : b ≤ 1) (hc : 0 ≤ c) (hd : d ≤ 1)
    (hx : x ∈ Icc a b) (hy : y ∈ Icc c d) : jsLower a b c d ≤ js x y := by
  have hx01 : x ∈ Icc (0 : ℝ) 1 := ⟨ha.trans hx.1, hx.2.trans hb⟩
  have hy01 : y ∈ Icc (0 : ℝ) 1 := ⟨hc.trans hy.1, hy.2.trans hd⟩
  have ha01 : a ∈ Icc (0 : ℝ) 1 := ⟨ha, (hx.1.trans hx.2).trans hb⟩
  have hb01 : b ∈ Icc (0 : ℝ) 1 := ⟨ha.trans (hx.1.trans hx.2), hb⟩
  have hrow : ∀ y ∈ Icc (0 : ℝ) 1, ConvexOn ℝ (Icc (0 : ℝ) 1) (fun t => js t y) :=
    fun _ h => js_convexOn_left h
  have hcol : ∀ x ∈ Icc (0 : ℝ) 1, ConvexOn ℝ (Icc (0 : ℝ) 1) (fun t => js x t) :=
    fun _ h => js_convexOn_right h
  have hdr : ∀ y ∈ Icc (0 : ℝ) 1, ∀ z ∈ Icc (0 : ℝ) 1, js y y ≤ js z y := by
    intro y hy z hz
    rw [js_self]
    exact js_nonneg hz hy
  have hdc : ∀ x ∈ Icc (0 : ℝ) 1, ∀ z ∈ Icc (0 : ℝ) 1, js x x ≤ js x z := by
    intro x hx z hz
    rw [js_self]
    exact js_nonneg hx hz
  unfold jsLower
  split_ifs with h1 h2
  · exact facing_lower_on js hrow hcol hdr hdc hx01 hb01 hy01 hx.2 h1.le hy.1
  · exact facing_lower_on' js hrow hcol hdr hdc hx01 ha01 hy01 hy.2 h2.le hx.1
  · exact js_nonneg hx01 hy01

theorem jsLower_attained {a b c d : ℝ} (hab : a ≤ b) (hcd : c ≤ d) :
    ∃ x ∈ Icc a b, ∃ y ∈ Icc c d, js x y = jsLower a b c d := by
  unfold jsLower
  split_ifs with h1 h2
  · exact ⟨b, right_mem_Icc.2 hab, c, left_mem_Icc.2 hcd, rfl⟩
  · exact ⟨a, left_mem_Icc.2 hab, d, right_mem_Icc.2 hcd, rfl⟩
  · rw [not_lt] at h1 h2
    exact ⟨max a c, ⟨le_max_left a c, max_le hab h1⟩, max a c,
      ⟨le_max_right a c, max_le h2 hcd⟩, js_self _⟩

/-! ### (C5) the mean -/

section Mean

variable {ι : Type*} [Fintype ι]

theorem D_lower {a b c d p q : ι → ℝ}
    (ha : ∀ t, 0 ≤ a t) (hb : ∀ t, b t ≤ 1) (hc : ∀ t, 0 ≤ c t) (hd : ∀ t, d t ≤ 1)
    (hp : ∀ t, p t ∈ Icc (a t) (b t)) (hq : ∀ t, q t ∈ Icc (c t) (d t)) :
    (∑ t, jsLower (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ) ≤ D p q := by
  unfold D
  exact div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun t _ => jsLower_le_js (ha t) (hb t) (hc t) (hd t) (hp t) (hq t))
    (Nat.cast_nonneg _)

theorem D_upper {a b c d p q : ι → ℝ}
    (ha : ∀ t, 0 ≤ a t) (hb : ∀ t, b t ≤ 1) (hc : ∀ t, 0 ≤ c t) (hd : ∀ t, d t ≤ 1)
    (hp : ∀ t, p t ∈ Icc (a t) (b t)) (hq : ∀ t, q t ∈ Icc (c t) (d t)) :
    D p q ≤ (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ) := by
  unfold D
  exact div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun t _ => js_le_jsUpper (ha t) (hb t) (hc t) (hd t) (hp t) (hq t))
    (Nat.cast_nonneg _)

theorem D_lower_attained {a b c d : ι → ℝ} (hab : ∀ t, a t ≤ b t) (hcd : ∀ t, c t ≤ d t) :
    ∃ p q : ι → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      D p q = (∑ t, jsLower (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ) := by
  choose p hp q hq hpq using fun t => jsLower_attained (hab t) (hcd t)
  refine ⟨p, q, hp, hq, ?_⟩
  unfold D
  rw [Finset.sum_congr rfl fun t _ => hpq t]

/-- The upper bound for the mean is attained at a vertex of the box: every coordinate of the
maximiser is an endpoint of its interval. -/
theorem D_upper_attained_vertex {a b c d : ι → ℝ} (hab : ∀ t, a t ≤ b t)
    (hcd : ∀ t, c t ≤ d t) :
    ∃ p q : ι → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      (∀ t, p t = a t ∨ p t = b t) ∧ (∀ t, q t = c t ∨ q t = d t) ∧
      D p q = (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ) := by
  choose p hp q hq hpv hqv hpq using fun t => jsUpper_attained (hab t) (hcd t)
  refine ⟨p, q, hp, hq, hpv, hqv, ?_⟩
  unfold D
  rw [Finset.sum_congr rfl fun t _ => hpq t]

theorem D_upper_attained {a b c d : ι → ℝ} (hab : ∀ t, a t ≤ b t) (hcd : ∀ t, c t ≤ d t) :
    ∃ p q : ι → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      D p q = (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ) := by
  obtain ⟨p, q, hp, hq, -, -, h⟩ := D_upper_attained_vertex hab hcd
  exact ⟨p, q, hp, hq, h⟩

end Mean

/-! ## Proposition C, clause by clause -/

/-- **Proposition C (C1).** `js` is symmetric, vanishes on the diagonal, and takes values in
`[0,1]` on the unit square. -/
theorem propC1 :
    (∀ x y : ℝ, js x y = js y x) ∧ (∀ x : ℝ, js x x = 0) ∧
    (∀ x ∈ Icc (0 : ℝ) 1, ∀ y ∈ Icc (0 : ℝ) 1, 0 ≤ js x y ∧ js x y ≤ 1) :=
  ⟨js_comm, js_self, fun _ hx _ hy => ⟨js_nonneg hx hy, js_le_one hx hy⟩⟩

/-- **Proposition C (C2).** For every `y ∈ [0,1]` the map `x ↦ js x y` is convex on `[0,1]`, and
for every `x ∈ [0,1]` the map `y ↦ js x y` is convex on `[0,1]`. -/
theorem propC2 :
    (∀ y ∈ Icc (0 : ℝ) 1, ConvexOn ℝ (Icc (0 : ℝ) 1) (fun x => js x y)) ∧
    (∀ x ∈ Icc (0 : ℝ) 1, ConvexOn ℝ (Icc (0 : ℝ) 1) (fun y => js x y)) :=
  ⟨fun _ hy => js_convexOn_left hy, fun _ hx => js_convexOn_right hx⟩

/-- **Proposition C (C3).** Single coordinate, upper bound: over a box `[a,b] × [c,d]` inside the
unit square, `js` is at most the largest of its four corner values, and that value is attained at
one of the four corners. -/
theorem propC3 {a b c d : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1)
    (hc : 0 ≤ c) (hcd : c ≤ d) (hd : d ≤ 1) :
    (∀ x ∈ Icc a b, ∀ y ∈ Icc c d,
      js x y ≤ max (max (js a c) (js a d)) (max (js b c) (js b d))) ∧
    (∃ x ∈ Icc a b, ∃ y ∈ Icc c d, (x = a ∨ x = b) ∧ (y = c ∨ y = d) ∧
      js x y = max (max (js a c) (js a d)) (max (js b c) (js b d))) :=
  ⟨fun _ hx _ hy => js_le_jsUpper ha hb hc hd hx hy, jsUpper_attained hab hcd⟩

/-- **Proposition C (C4).** Single coordinate, lower bound: with `l = js b c` if `b < c`,
`l = js a d` if `d < a`, and `l = 0` otherwise, `l ≤ js x y` on the box `[a,b] × [c,d]` inside the
unit square, and `l` is attained in the box. -/
theorem propC4 {a b c d : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1)
    (hc : 0 ≤ c) (hcd : c ≤ d) (hd : d ≤ 1) :
    (∀ x ∈ Icc a b, ∀ y ∈ Icc c d,
      (if b < c then js b c else if d < a then js a d else 0) ≤ js x y) ∧
    (∃ x ∈ Icc a b, ∃ y ∈ Icc c d,
      js x y = if b < c then js b c else if d < a then js a d else 0) :=
  ⟨fun _ hx _ hy => jsLower_le_js ha hb hc hd hx hy, jsLower_attained hab hcd⟩

/-- **Proposition C (C5).** The mean: for coordinatewise boxes inside the unit square, the mean
`D p q` lies between the means of the single-coordinate bounds `jsLower` and `jsUpper`, and both
bounds are attained by some `p, q` in the box. -/
theorem propC5 {ι : Type*} [Fintype ι] {a b c d : ι → ℝ}
    (ha : ∀ t, 0 ≤ a t) (hab : ∀ t, a t ≤ b t) (hb : ∀ t, b t ≤ 1)
    (hc : ∀ t, 0 ≤ c t) (hcd : ∀ t, c t ≤ d t) (hd : ∀ t, d t ≤ 1) :
    (∀ p q : ι → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) → (∀ t, q t ∈ Icc (c t) (d t)) →
      (∑ t, jsLower (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ) ≤ D p q ∧
      D p q ≤ (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ)) ∧
    (∃ p q : ι → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      D p q = (∑ t, jsLower (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ)) ∧
    (∃ p q : ι → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      D p q = (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (Fintype.card ι : ℝ)) :=
  ⟨fun _ _ hp hq => ⟨D_lower ha hb hc hd hp hq, D_upper ha hb hc hd hp hq⟩,
    D_lower_attained hab hcd, D_upper_attained hab hcd⟩

/-- **Proposition C (C5) on `K` coordinates, written out.** The same statement for the index type
`Fin K`, with the mean spelled out as a sum divided by the literal `K`. -/
theorem propC5_fin {K : ℕ} {a b c d : Fin K → ℝ}
    (ha : ∀ t, 0 ≤ a t) (hab : ∀ t, a t ≤ b t) (hb : ∀ t, b t ≤ 1)
    (hc : ∀ t, 0 ≤ c t) (hcd : ∀ t, c t ≤ d t) (hd : ∀ t, d t ≤ 1) :
    (∀ p q : Fin K → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) → (∀ t, q t ∈ Icc (c t) (d t)) →
      (∑ t, jsLower (a t) (b t) (c t) (d t)) / (K : ℝ) ≤ (∑ t, js (p t) (q t)) / (K : ℝ) ∧
      (∑ t, js (p t) (q t)) / (K : ℝ) ≤ (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (K : ℝ)) ∧
    (∃ p q : Fin K → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      (∑ t, js (p t) (q t)) / (K : ℝ) = (∑ t, jsLower (a t) (b t) (c t) (d t)) / (K : ℝ)) ∧
    (∃ p q : Fin K → ℝ, (∀ t, p t ∈ Icc (a t) (b t)) ∧ (∀ t, q t ∈ Icc (c t) (d t)) ∧
      (∑ t, js (p t) (q t)) / (K : ℝ) = (∑ t, jsUpper (a t) (b t) (c t) (d t)) / (K : ℝ)) := by
  have h := propC5 ha hab hb hc hcd hd
  simp only [D_fin, Fintype.card_fin] at h
  exact h

end DivergenceBounds

#print axioms DivergenceBounds.corner_bound
#print axioms DivergenceBounds.antitone_below_min
#print axioms DivergenceBounds.monotone_above_min
#print axioms DivergenceBounds.facing_lower
#print axioms DivergenceBounds.antitone_below_min_on
#print axioms DivergenceBounds.monotone_above_min_on
#print axioms DivergenceBounds.antitone_below_min_Icc
#print axioms DivergenceBounds.monotone_above_min_Icc
#print axioms DivergenceBounds.facing_lower_on
#print axioms DivergenceBounds.facing_lower_on'
#print axioms DivergenceBounds.D_fin
#print axioms DivergenceBounds.js_comm
#print axioms DivergenceBounds.js_self
#print axioms DivergenceBounds.js_nonneg
#print axioms DivergenceBounds.js_le_one
#print axioms DivergenceBounds.js_pos
#print axioms DivergenceBounds.js_eq_zero_iff
#print axioms DivergenceBounds.js_zero_one
#print axioms DivergenceBounds.js_eq_klBin
#print axioms DivergenceBounds.not_convexOn_univ_of_eq_js
#print axioms DivergenceBounds.facing_lower_hrow_false_of_eq_js
#print axioms DivergenceBounds.continuous_js_left
#print axioms DivergenceBounds.hasDerivAt_js_left
#print axioms DivergenceBounds.hasDerivAt_js_left_deriv
#print axioms DivergenceBounds.js_convexOn_left
#print axioms DivergenceBounds.js_convexOn_right
#print axioms DivergenceBounds.deriv2_js_left
#print axioms DivergenceBounds.deriv2_js_left_pos
#print axioms DivergenceBounds.js_strictConvexOn_left
#print axioms DivergenceBounds.js_strictConvexOn_right
#print axioms DivergenceBounds.jsUpper_def
#print axioms DivergenceBounds.js_le_jsUpper
#print axioms DivergenceBounds.jsUpper_attained
#print axioms DivergenceBounds.jsUpper_eq_max
#print axioms DivergenceBounds.jsLower_def
#print axioms DivergenceBounds.jsLower_le_js
#print axioms DivergenceBounds.jsLower_attained
#print axioms DivergenceBounds.D_lower
#print axioms DivergenceBounds.D_upper
#print axioms DivergenceBounds.D_lower_attained
#print axioms DivergenceBounds.D_upper_attained_vertex
#print axioms DivergenceBounds.D_upper_attained
#print axioms DivergenceBounds.propC1
#print axioms DivergenceBounds.propC2
#print axioms DivergenceBounds.propC3
#print axioms DivergenceBounds.propC4
#print axioms DivergenceBounds.propC5
#print axioms DivergenceBounds.propC5_fin
