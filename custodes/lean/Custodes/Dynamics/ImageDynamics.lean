import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

/-! # The image of a process is not its dynamics (v0.1.9 step 0d)

For natural numbers `a`, `b` the curve `t ↦ (cos (a t), sin (b t))` runs through a set of points of the plane, its
image. Two curves can have the same image and still be different motions.

* `image_eq_of_proportional`: proportional frequencies give the same image.
* `image_ne_grid`: for frequencies in `1..5`, frequencies that are not proportional give different images.
* `image_count`: the 25 curves with frequencies in `1..5` have exactly 19 different images.
* `speed_diag`, `accel_diag`: the curve `(cos (n t), sin (n t))` has speed `n` and acceleration `n ^ 2` at every
  time, so the five diagonal curves share one image (`image_eq_of_proportional`) and have five different clocks.
* `curve_ne_diag`, `curve_ne_11_22`: they are different functions of time.

The inequality of images needs one rational point per curve. Every point `(x, y)` of the image of `(a, b)` satisfies
`T_{2b}(x) = T_a(1 - 2 y^2)` (`image_rel`), with `T_n` the Chebyshev polynomial, because both sides are
`cos (2 a b t)`. At the time `t₀` with `cos t₀ = 3/5` and `sin t₀ = 4/5` the point of every curve is rational, and the
kernel decides on rational numbers that it breaks the relation of every other class (`grid_check`).

Nothing here says that two curves with one image are the same process; the scope rule `image-not-dynamics`
(`custodes_cert/scope_rules.py`) refuses a document that cites the image theorems for that.
-/

namespace Custodes.ImageDynamics

open Real

/-! ## Curves and images -/

/-- The curve with frequencies `a` and `b`: position at time `t`. -/
noncomputable def curve (a b : ℕ) (t : ℝ) : ℝ × ℝ := (cos (a * t), sin (b * t))

/-- The image of the curve: the set of points it runs through, with the times forgotten. -/
def image (a b : ℕ) : Set (ℝ × ℝ) := Set.range (curve a b)

lemma image_subset_of_proportional {a b a' b' : ℕ} (ha' : 0 < a') (h : a * b' = a' * b) :
    image a b ⊆ image a' b' := by
  rintro _ ⟨t, rfl⟩
  have h0 : (a' : ℝ) ≠ 0 := by exact_mod_cast ha'.ne'
  have hR : (a : ℝ) * b' = a' * b := by exact_mod_cast h
  refine ⟨a * t / a', ?_⟩
  have h1 : (a' : ℝ) * (a * t / a') = a * t := by field_simp
  have h2 : (b' : ℝ) * (a * t / a') = b * t := by
    rw [mul_div_assoc', div_eq_iff h0]
    linear_combination t * hR
  simp only [curve, h1, h2]

/-- Proportional frequencies give the same image. -/
theorem image_eq_of_proportional {a b a' b' : ℕ} (ha : 0 < a) (ha' : 0 < a') (h : a * b' = a' * b) :
    image a b = image a' b' :=
  (image_subset_of_proportional ha' h).antisymm (image_subset_of_proportional ha h.symm)

/-! ## The relation every point of an image satisfies -/

/-- The Chebyshev polynomial `T_n` as a function, by its recursion. -/
def cheb {R : Type*} [CommRing R] : ℕ → R → R
  | 0, _ => 1
  | 1, x => x
  | n + 2, x => 2 * x * cheb (n + 1) x - cheb n x

/-- `sin (n t)` from `c = cos t` and `s = sin t`, by its recursion. -/
def sinMul {R : Type*} [CommRing R] : ℕ → R → R → R
  | 0, _, _ => 0
  | 1, _, s => s
  | n + 2, c, s => 2 * c * sinMul (n + 1) c s - sinMul n c s

lemma cheb_cos (t : ℝ) : ∀ n : ℕ, cheb n (cos t) = cos (n * t)
  | 0 => by simp [cheb]
  | 1 => by simp [cheb]
  | n + 2 => by
    rw [cheb, cheb_cos t (n + 1), cheb_cos t n]
    have h1 : ((n + 2 : ℕ) : ℝ) * t = ((n + 1 : ℕ) : ℝ) * t + t := by push_cast; ring
    have h2 : (n : ℝ) * t = ((n + 1 : ℕ) : ℝ) * t - t := by push_cast; ring
    rw [h1, h2, cos_add, cos_sub]
    ring

lemma sinMul_sin (t : ℝ) : ∀ n : ℕ, sinMul n (cos t) (sin t) = sin (n * t)
  | 0 => by simp [sinMul]
  | 1 => by simp [sinMul]
  | n + 2 => by
    rw [sinMul, sinMul_sin t (n + 1), sinMul_sin t n]
    have h1 : ((n + 2 : ℕ) : ℝ) * t = ((n + 1 : ℕ) : ℝ) * t + t := by push_cast; ring
    have h2 : (n : ℝ) * t = ((n + 1 : ℕ) : ℝ) * t - t := by push_cast; ring
    rw [h1, h2, sin_add, sin_sub]
    ring

lemma cheb_cast (q : ℚ) : ∀ n : ℕ, ((cheb n q : ℚ) : ℝ) = cheb n (q : ℝ)
  | 0 => by simp [cheb]
  | 1 => by simp [cheb]
  | n + 2 => by simp only [cheb]; push_cast; rw [cheb_cast q (n + 1), cheb_cast q n]

lemma sinMul_cast (c s : ℚ) : ∀ n : ℕ, ((sinMul n c s : ℚ) : ℝ) = sinMul n (c : ℝ) (s : ℝ)
  | 0 => by simp [sinMul]
  | 1 => by simp [sinMul]
  | n + 2 => by simp only [sinMul]; push_cast; rw [sinMul_cast c s (n + 1), sinMul_cast c s n]

/-- Every point `(x, y)` of the image of `(a, b)` satisfies `T_{2b}(x) = T_a(1 - 2 y^2)`. -/
theorem image_rel {a b : ℕ} {p : ℝ × ℝ} (hp : p ∈ image a b) :
    cheb (2 * b) p.1 = cheb a (1 - 2 * p.2 ^ 2) := by
  obtain ⟨t, rfl⟩ := hp
  have h : 1 - 2 * sin (b * t) ^ 2 = cos (2 * (b * t)) := by
    rw [cos_two_mul, cos_sq']; ring
  simp only [curve]
  rw [h, cheb_cos, cheb_cos]
  congr 1
  push_cast
  ring

/-! ## One rational point per curve -/

/-- The point of the curve `(a, b)` at the time `t₀` with `cos t₀ = 3/5` and `sin t₀ = 4/5`. -/
def ratPoint (a b : ℕ) : ℚ × ℚ := (cheb a (3 / 5), sinMul b (3 / 5) (4 / 5))

lemma ratPoint_mem (a b : ℕ) : (((ratPoint a b).1 : ℝ), ((ratPoint a b).2 : ℝ)) ∈ image a b := by
  have hc : cos (arccos (3 / 5)) = 3 / 5 := cos_arccos (by norm_num) (by norm_num)
  have hs : sin (arccos (3 / 5)) = 4 / 5 := by
    rw [sin_arccos, show (1 : ℝ) - (3 / 5) ^ 2 = (4 / 5) ^ 2 by norm_num]
    exact sqrt_sq (by norm_num)
  refine ⟨arccos (3 / 5), ?_⟩
  have h1 := cheb_cos (arccos (3 / 5)) a
  have h2 := sinMul_sin (arccos (3 / 5)) b
  rw [hc] at h1
  rw [hc, hs] at h2
  simp only [curve, ratPoint, cheb_cast, sinMul_cast]
  push_cast
  rw [h1, h2]

/-- The finite check on rational numbers: the point of `(a, b)` breaks the relation of every `(a', b')` that is not
proportional to it. -/
lemma grid_check : ∀ a ∈ Finset.Icc 1 5, ∀ b ∈ Finset.Icc 1 5, ∀ a' ∈ Finset.Icc 1 5, ∀ b' ∈ Finset.Icc 1 5,
    a * b' ≠ a' * b →
      cheb (2 * b') (ratPoint a b).1 ≠ cheb a' (1 - 2 * (ratPoint a b).2 ^ 2) := by
  decide +kernel

/-- For frequencies in `1..5`, frequencies that are not proportional give different images. -/
theorem image_ne_grid : ∀ a ∈ Finset.Icc 1 5, ∀ b ∈ Finset.Icc 1 5, ∀ a' ∈ Finset.Icc 1 5,
    ∀ b' ∈ Finset.Icc 1 5, a * b' ≠ a' * b → image a b ≠ image a' b' := by
  intro a ha b hb a' ha' b' hb' h he
  have hm := ratPoint_mem a b
  rw [he] at hm
  have hr := image_rel hm
  refine grid_check a ha b hb a' ha' b' hb' h ?_
  have hq : ((cheb (2 * b') (ratPoint a b).1 : ℚ) : ℝ)
      = ((cheb a' (1 - 2 * (ratPoint a b).2 ^ 2) : ℚ) : ℝ) := by
    rw [cheb_cast, cheb_cast]
    push_cast
    exact hr
  exact_mod_cast hq

/-- For frequencies in `1..5`, two images are equal exactly when the frequencies are proportional. -/
theorem image_eq_iff_grid {a b a' b' : ℕ} (ha : a ∈ Finset.Icc 1 5) (hb : b ∈ Finset.Icc 1 5)
    (ha' : a' ∈ Finset.Icc 1 5) (hb' : b' ∈ Finset.Icc 1 5) :
    image a b = image a' b' ↔ a * b' = a' * b := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · by_contra hne
    exact image_ne_grid a ha b hb a' ha' b' hb' hne h
  · exact image_eq_of_proportional (Finset.mem_Icc.mp ha).1 (Finset.mem_Icc.mp ha').1 h

/-! ## The number of images -/

/-- The 25 pairs of frequencies in `1..5`. -/
def grid : Finset (ℕ × ℕ) := Finset.Icc 1 5 ×ˢ Finset.Icc 1 5

/-- The pairs of the grid in lowest terms, one for each image. -/
def reps : Finset (ℕ × ℕ) := grid.filter fun p => Nat.gcd p.1 p.2 = 1

lemma exists_rep : ∀ p ∈ grid, ∃ q ∈ reps, p.1 * q.2 = q.1 * p.2 := by decide +kernel

lemma reps_inj : ∀ p ∈ reps, ∀ q ∈ reps, p.1 * q.2 = q.1 * p.2 → p = q := by decide +kernel

open Classical in
/-- The 25 curves with frequencies in `1..5` have exactly 19 different images. -/
theorem image_count : (grid.image fun p => image p.1 p.2).card = 19 := by
  have hsub : ∀ p ∈ reps, p ∈ grid := fun p hp => (Finset.mem_filter.mp hp).1
  have hiff : ∀ p ∈ grid, ∀ q ∈ grid, (image p.1 p.2 = image q.1 q.2 ↔ p.1 * q.2 = q.1 * p.2) := by
    intro p hp q hq
    obtain ⟨h1, h2⟩ := Finset.mem_product.mp hp
    obtain ⟨h3, h4⟩ := Finset.mem_product.mp hq
    exact image_eq_iff_grid h1 h2 h3 h4
  have himg : (grid.image fun p => image p.1 p.2) = reps.image fun p => image p.1 p.2 := by
    refine Finset.Subset.antisymm ?_ (Finset.image_subset_image hsub)
    intro s hs
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hs
    obtain ⟨q, hq, h⟩ := exists_rep p hp
    exact Finset.mem_image.mpr ⟨q, hq, ((hiff p hp q (hsub q hq)).mpr h).symm⟩
  rw [himg, Finset.card_image_of_injOn]
  · decide +kernel
  · intro p hp q hq h
    exact reps_inj p hp q hq ((hiff p (hsub p hp) q (hsub q hq)).mp h)

/-! ## Dynamics: the clock of a curve -/

/-- The velocity of the curve `(a, b)` at time `t`. -/
theorem hasDerivAt_curve (a b : ℕ) (t : ℝ) :
    HasDerivAt (curve a b) (-(a * sin (a * t)), b * cos (b * t)) t := by
  have hl : ∀ c : ℕ, HasDerivAt (fun s : ℝ => (c : ℝ) * s) c t := fun c => by
    simpa using (hasDerivAt_id t).const_mul (c : ℝ)
  have h := HasDerivAt.prodMk (hl a).cos (hl b).sin
  exact h.congr_deriv (by rw [Prod.mk.injEq]; constructor <;> ring)

/-- The acceleration of the curve `(a, b)` at time `t`. -/
theorem hasDerivAt_deriv_curve (a b : ℕ) (t : ℝ) :
    HasDerivAt (deriv (curve a b)) (-(a ^ 2 * cos (a * t)), -(b ^ 2 * sin (b * t))) t := by
  have hd : deriv (curve a b) = fun s => (-(a * sin (a * s)), b * cos (b * s)) :=
    funext fun s => (hasDerivAt_curve a b s).deriv
  rw [hd]
  have hl : ∀ c : ℕ, HasDerivAt (fun s : ℝ => (c : ℝ) * s) c t := fun c => by
    simpa using (hasDerivAt_id t).const_mul (c : ℝ)
  have h := HasDerivAt.prodMk ((hl a).sin.const_mul (a : ℝ)).neg ((hl b).cos.const_mul (b : ℝ))
  exact h.congr_deriv (by rw [Prod.mk.injEq]; constructor <;> ring)

/-- The Euclidean length of a vector of the plane (the norm of `ℝ × ℝ` in Mathlib is the maximum norm). -/
noncomputable def len (v : ℝ × ℝ) : ℝ := √(v.1 ^ 2 + v.2 ^ 2)

/-- The speed of the curve `(a, b)` at time `t`: the length of its velocity. -/
noncomputable def speed (a b : ℕ) (t : ℝ) : ℝ := len (deriv (curve a b) t)

/-- The size of the acceleration of the curve `(a, b)` at time `t`. -/
noncomputable def accel (a b : ℕ) (t : ℝ) : ℝ := len (deriv (deriv (curve a b)) t)

/-- The curve `(cos (n t), sin (n t))` has speed `n` at every time. -/
theorem speed_diag (n : ℕ) (t : ℝ) : speed n n t = n := by
  rw [speed, (hasDerivAt_curve n n t).deriv, len]
  have h : (-(n * sin (n * t))) ^ 2 + (n * cos (n * t)) ^ 2 = (n : ℝ) ^ 2 := by
    linear_combination (n : ℝ) ^ 2 * sin_sq_add_cos_sq (n * t)
  rw [h]
  exact sqrt_sq (Nat.cast_nonneg n)

/-- The curve `(cos (n t), sin (n t))` has acceleration `n ^ 2` at every time, directed at the center. -/
theorem accel_diag (n : ℕ) (t : ℝ) :
    deriv (deriv (curve n n)) t = -(n ^ 2 : ℝ) • curve n n t ∧ accel n n t = n ^ 2 := by
  have hd := (hasDerivAt_deriv_curve n n t).deriv
  refine ⟨?_, ?_⟩
  · rw [hd]
    simp [curve]
  · rw [accel, hd, len]
    have h : (-(n ^ 2 * cos (n * t))) ^ 2 + (-(n ^ 2 * sin (n * t))) ^ 2 = ((n : ℝ) ^ 2) ^ 2 := by
      linear_combination (n : ℝ) ^ 4 * sin_sq_add_cos_sq (n * t)
    rw [h]
    exact sqrt_sq (by positivity)

/-- Diagonal curves with different frequencies are different functions of time (for positive frequencies they
share their image, by `image_eq_of_proportional`). -/
theorem curve_ne_diag {m n : ℕ} (h : m ≠ n) : curve m m ≠ curve n n := by
  intro he
  have hs : speed m m 0 = speed n n 0 := by simp only [speed, he]
  rw [speed_diag, speed_diag] at hs
  exact h (by exact_mod_cast hs)

/-- `(cos t, sin t)` and `(cos (2 t), sin (2 t))` are different functions of time. -/
theorem curve_ne_11_22 : curve 1 1 ≠ curve 2 2 := curve_ne_diag (by norm_num)

/-! ## The planted false claims, refuted (`python/check_image_dynamics.py`, `PLANTED`) -/

/-- Swapping the two frequencies changes the image. -/
theorem image_12_ne_21 : image 1 2 ≠ image 2 1 :=
  image_ne_grid 1 (by decide) 2 (by decide) 2 (by decide) 1 (by decide) (by decide)

open Classical in
/-- The 25 curves do not have 25 different images. -/
theorem image_count_ne_25 : (grid.image fun p => image p.1 p.2).card ≠ 25 := by
  rw [image_count]; decide

open Classical in
/-- The 25 curves do not have only 5 different images. -/
theorem image_count_ne_5 : (grid.image fun p => image p.1 p.2).card ≠ 5 := by
  rw [image_count]; decide

/-- The speed at frequency 2 is not 4 (4 is the size of the acceleration there). -/
theorem speed_22_ne_4 (t : ℝ) : speed 2 2 t ≠ 4 := by
  rw [speed_diag]; norm_num

end Custodes.ImageDynamics
