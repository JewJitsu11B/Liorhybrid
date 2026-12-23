import Custodes.Imaging.Stack
import Mathlib.Algebra.Order.BigOperators.Group.LocallyFinite
import Mathlib.Algebra.Order.Floor.Semiring

/-! # The error bound of a composed chain (v0.1.9 step 9)

A chain of `n` stages as in `Custodes.Imaging.Stack`: `f i` is the ideal stage, `g i` the actual one, `x` the ideal run,
`y` the actual run, `e i` the own error of stage `i`. Here `T i` is the ideal rest of the chain, from the input of stage
`i` to its end, and `K i` a factor of `T i` for the one pair of points that occurs. Then the final outputs lie at most
`d₀ * K 0 + ∑ e i * K (i + 1)` apart.

* `composed_bound`: the bound. The spaces may differ, so stages that change the size are covered.
* `tail_dist_le`, `composed_le_stacked`: the products of the single factors are allowed `K`, and a smaller `K` gives a
  bound that is no worse.
* `affine_comp`, `stencil_eq_affine`, `stencil_ring_comp`: linear stages in a row are one linear stage. On a ring its
  kernel is the convolution of the two kernels.
* `composed_instance`, `composed_instance_attained`: an example with bound 5/2 where the product of the factors gives 4.
* `clamp_breaks_composition`: with a clamp between two stages the factor of the two together is false.
* `interp_dist_le`, `checkTable_sound`: the largest step between neighbors is a factor of a lookup table.
* `drift_of_repeated_rounding`: rounding after each of `n` shifts by 1/2 ends `n / 2` away.

Not said here: how to find `K` (a `K` that is too small is a false hypothesis), that the norm of the convolution is a
factor for another border than the ring (there it can be too small: the row sums of the product count), or anything about a
true gamma curve in place of its table. Distances of samples are measured in the maximum norm.
-/

namespace Custodes.Imaging
open Finset
open scoped Matrix

/-! ## The bound -/

/-- The own error of each stage counts with the factor of all later stages together. -/
theorem composed_bound {X : ℕ → Type*} {Z : Type*} [∀ i, PseudoMetricSpace (X i)] [PseudoMetricSpace Z]
    (n : ℕ) (f g : ∀ i, X i → X (i + 1)) (T : ∀ i, X i → Z) (x y : ∀ i, X i) (e K : ℕ → ℝ) (d₀ : ℝ)
    (hT : ∀ i < n, ∀ v, T i v = T (i + 1) (f i v))
    (hx : ∀ i < n, x (i + 1) = f i (x i)) (hy : ∀ i < n, y (i + 1) = g i (y i))
    (h0 : dist (y 0) (x 0) ≤ d₀) (hK0 : ∀ i ≤ n, 0 ≤ K i)
    (hKstart : dist (T 0 (y 0)) (T 0 (x 0)) ≤ K 0 * dist (y 0) (x 0))
    (hK : ∀ i < n, dist (T (i + 1) (g i (y i))) (T (i + 1) (f i (y i))) ≤ K (i + 1) * dist (g i (y i)) (f i (y i)))
    (he : ∀ i < n, dist (g i (y i)) (f i (y i)) ≤ e i) :
    dist (T n (y n)) (T n (x n)) ≤ d₀ * K 0 + ∑ i ∈ range n, e i * K (i + 1) := by
  have key : ∀ k ≤ n, dist (T k (y k)) (T k (x k)) ≤ d₀ * K 0 + ∑ i ∈ range k, e i * K (i + 1) := by
    intro k
    induction k with
    | zero =>
      intro _
      rw [range_zero, sum_empty, add_zero, mul_comm]
      exact hKstart.trans (mul_le_mul_of_nonneg_left h0 (hK0 0 (Nat.zero_le _)))
    | succ k ih =>
      intro hk
      have hk' : k < n := hk
      have a : T (k + 1) (x (k + 1)) = T k (x k) := by rw [hx k hk', ← hT k hk']
      have b : T (k + 1) (f k (y k)) = T k (y k) := (hT k hk' _).symm
      have c := hK k hk'
      rw [b] at c
      have d := mul_le_mul_of_nonneg_left (he k hk') (hK0 (k + 1) hk)
      have t := dist_triangle (T (k + 1) (g k (y k))) (T k (y k)) (T k (x k))
      have i1 := ih hk'.le
      rw [sum_range_succ, hy k hk', a]
      linarith [mul_comm (K (k + 1)) (e k)]
  exact key n le_rfl

/-- The product of the later factors is always an allowed `K`. -/
theorem tail_dist_le {X : ℕ → Type*} {Z : Type*} [∀ i, PseudoMetricSpace (X i)] [PseudoMetricSpace Z]
    (n : ℕ) (f : ∀ i, X i → X (i + 1)) (T : ∀ i, X i → Z) (L : ℕ → ℝ)
    (hT : ∀ i < n, ∀ v, T i v = T (i + 1) (f i v)) (hTn : ∀ u v, dist (T n u) (T n v) ≤ dist u v)
    (hL0 : ∀ i < n, 0 ≤ L i) (hL : ∀ i < n, ∀ u v, dist (f i u) (f i v) ≤ L i * dist u v) :
    ∀ i ≤ n, ∀ u v, dist (T i u) (T i v) ≤ (∏ j ∈ Ico i n, L j) * dist u v := by
  intro i hi
  induction hi using Nat.decreasingInduction with
  | self => simpa using hTn
  | of_succ k hk ih =>
    intro u v
    rw [hT k hk u, hT k hk v, prod_eq_prod_Ico_succ_bot hk]
    have h1 := ih (f k u) (f k v)
    have h2 := mul_le_mul_of_nonneg_left (hL k hk u v) (prod_nonneg (s := Ico (k + 1) n) fun j hj => hL0 j (mem_Ico.1 hj).2)
    refine h1.trans (h2.trans (le_of_eq ?_))
    ring

/-- With factors no larger than these products the composed bound is at most the bound of `stack_bound`. -/
theorem composed_le_stacked (n : ℕ) (e L K : ℕ → ℝ) (d₀ : ℝ) (hd : 0 ≤ d₀) (he : ∀ i < n, 0 ≤ e i)
    (hK : ∀ i ≤ n, K i ≤ ∏ j ∈ Ico i n, L j) :
    d₀ * K 0 + ∑ i ∈ range n, e i * K (i + 1) ≤
      d₀ * ∏ j ∈ range n, L j + ∑ i ∈ range n, e i * ∏ j ∈ Ico (i + 1) n, L j := by
  refine add_le_add (mul_le_mul_of_nonneg_left ?_ hd) (sum_le_sum fun i hi =>
    mul_le_mul_of_nonneg_left (hK (i + 1) (mem_range.1 hi)) (he i (mem_range.1 hi)))
  rw [range_eq_Ico]; exact hK 0 (Nat.zero_le n)

/-! ## Linear stages in a row are one stage -/

/-- Two affine stages are one, for any sizes and any border rule. -/
theorem affine_comp {m k l : ℕ} (A : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin k) (Fin l) ℝ)
    (c : Fin m → ℝ) (d : Fin k → ℝ) (u : Fin l → ℝ) : A *ᵥ (B *ᵥ u + d) + c = (A * B) *ᵥ u + (A *ᵥ d + c) := by
  rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]

/-- The matrix of a stencil: border rule and change of size are in `σ`. -/
def stencilMat {a b w : ℕ} (k : Fin w → ℝ) (σ : Fin b → Fin w → Fin a) : Matrix (Fin b) (Fin a) ℝ :=
  fun p q => ∑ j, if σ p j = q then k j else 0

theorem stencil_eq_affine {a b w : ℕ} (k : Fin w → ℝ) (σ : Fin b → Fin w → Fin a) (c : Fin b → ℝ) (v : Fin a → ℝ) :
    stencil k σ c v = stencilMat k σ *ᵥ v + c := by
  funext p
  simp only [stencil, stencilMat, Pi.add_apply, Matrix.mulVec, dotProduct, Finset.sum_mul, ite_mul, zero_mul]
  rw [sum_comm]
  simp

/-- Sample `p + j - r` on a ring of `a` samples. -/
def ringIx (a r : ℕ) [NeZero a] {w : ℕ} (p : Fin a) (j : Fin w) : Fin a :=
  Fin.ofNat a (p.val + j.val + r * (a - 1))

/-- The kernel of first `k₁`, then `k₂`. -/
def convK {w₂ w₁ : ℕ} (k₂ : Fin w₂ → ℝ) (k₁ : Fin w₁ → ℝ) (s : Fin (w₂ + w₁ - 1)) : ℝ :=
  ∑ i, ∑ j, if i.val + j.val = s.val then k₂ i * k₁ j else 0

theorem stencil_ring_comp {a w₂ w₁ : ℕ} [NeZero a] (k₂ : Fin w₂ → ℝ) (k₁ : Fin w₁ → ℝ) (r₂ r₁ : ℕ)
    (c₂ c₁ v : Fin a → ℝ) :
    stencil k₂ (ringIx a r₂) c₂ (stencil k₁ (ringIx a r₁) c₁ v) =
      stencil (convK k₂ k₁) (ringIx a (r₂ + r₁)) (stencil k₂ (ringIx a r₂) c₂ c₁) v := by
  have hix : ∀ (p : Fin a) (i : Fin w₂) (j : Fin w₁) (s : Fin (w₂ + w₁ - 1)), i.val + j.val = s.val →
      ringIx a r₁ (ringIx a r₂ p i) j = ringIx a (r₂ + r₁) p s := by
    intro p i j s h
    apply Fin.ext
    simp only [ringIx, Fin.ofNat]
    rw [← h, add_assoc, Nat.mod_add_mod]
    congr 1; ring
  funext p
  have hs : ∑ s, convK k₂ k₁ s * v (ringIx a (r₂ + r₁) p s) =
      ∑ i, ∑ j, k₂ i * k₁ j * v (ringIx a r₁ (ringIx a r₂ p i) j) := by
    simp only [convK, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    have hij : i.val + j.val < w₂ + w₁ - 1 := by have := i.isLt; have := j.isLt; omega
    rw [sum_eq_single (⟨i.val + j.val, hij⟩ : Fin (w₂ + w₁ - 1))]
    · rw [ite_eq_left rfl, hix p i j ⟨i.val + j.val, hij⟩ rfl]
    · intro s _ hne
      rw [ite_eq_right (fun h => hne (Fin.ext h.symm)), zero_mul]
    · intro h; exact absurd (mem_univ _) h
  simp only [stencil]
  rw [hs]
  simp only [mul_add, sum_add_distrib, mul_sum, mul_assoc, add_assoc]

/-! ## The example: sharpen, then blur, on a ring -/

noncomputable def sharpenR (a : ℕ) [NeZero a] : (Fin a → ℝ) → Fin a → ℝ := stencil ![-1/2, 2, -1/2] (ringIx a 1) 0

noncomputable def blurR (a : ℕ) [NeZero a] : (Fin a → ℝ) → Fin a → ℝ := stencil ![1/4, 1/2, 1/4] (ringIx a 1) 0

/-- The five weights of the composed kernel are -1/8, 1/4, 3/4, 1/4, -1/8, in both orders. -/
theorem norm_blur_sharpen : ∑ s, |convK (![1/4, 1/2, 1/4] : Fin 3 → ℝ) ![-1/2, 2, -1/2] s| = 3 / 2 := by
  show ∑ s : Fin 5, |convK (![1/4, 1/2, 1/4] : Fin 3 → ℝ) ![-1/2, 2, -1/2] s| = 3 / 2
  simp only [Fin.sum_univ_five, convK, Fin.sum_univ_three]
  norm_num [abs_of_pos, abs_of_neg]

theorem norm_sharpen_blur : ∑ s, |convK (![-1/2, 2, -1/2] : Fin 3 → ℝ) ![1/4, 1/2, 1/4] s| = 3 / 2 := by
  show ∑ s : Fin 5, |convK (![-1/2, 2, -1/2] : Fin 3 → ℝ) ![1/4, 1/2, 1/4] s| = 3 / 2
  simp only [Fin.sum_univ_five, convK, Fin.sum_univ_three]
  norm_num [abs_of_pos, abs_of_neg]

theorem blur_dist_le (a : ℕ) [NeZero a] (u v : Fin a → ℝ) : dist (blurR a u) (blurR a v) ≤ dist u v := by
  have h := stencil_dist_le (![1/4, 1/2, 1/4] : Fin 3 → ℝ) (ringIx a 1) 0 u v
  have e : ∑ j, |(![1/4, 1/2, 1/4] : Fin 3 → ℝ) j| = 1 := by
    simp only [Fin.sum_univ_three]; norm_num [abs_of_pos]
  rw [e, one_mul] at h; exact h

/-- Factor 3/2 for both together, on every ring; the product of the factors is 3. -/
theorem blur_sharpen_dist_le (a : ℕ) [NeZero a] (u v : Fin a → ℝ) :
    dist (blurR a (sharpenR a u)) (blurR a (sharpenR a v)) ≤ 3 / 2 * dist u v := by
  have e : ∀ w : Fin a → ℝ, blurR a (sharpenR a w) = stencil (convK ![1/4, 1/2, 1/4] ![-1/2, 2, -1/2]) (ringIx a (1 + 1))
      (stencil ![1/4, 1/2, 1/4] (ringIx a 1) 0 0) w := fun w => stencil_ring_comp _ _ _ _ _ _ _
  rw [e, e, ← norm_blur_sharpen]
  exact stencil_dist_le _ _ _ _ _

theorem sharpen_blur_dist_le (a : ℕ) [NeZero a] (u v : Fin a → ℝ) :
    dist (sharpenR a (blurR a u)) (sharpenR a (blurR a v)) ≤ 3 / 2 * dist u v := by
  have e : ∀ w : Fin a → ℝ, sharpenR a (blurR a w) = stencil (convK ![-1/2, 2, -1/2] ![1/4, 1/2, 1/4]) (ringIx a (1 + 1))
      (stencil ![-1/2, 2, -1/2] (ringIx a 1) 0 0) w := fun w => stencil_ring_comp _ _ _ _ _ _ _
  rw [e, e, ← norm_sharpen_blur]
  exact stencil_dist_le _ _ _ _ _

/-- Decode with error 1, sharpen and blur with error 1/2 each: 5/2, where `stack_instance` gives 4. -/
theorem composed_instance (a : ℕ) [NeZero a] (x y₁ y₂ y₃ : Fin a → ℝ) (h₁ : dist y₁ x ≤ 1)
    (h₂ : dist y₂ (sharpenR a y₁) ≤ 1 / 2) (h₃ : dist y₃ (blurR a y₂) ≤ 1 / 2) :
    dist y₃ (blurR a (sharpenR a x)) ≤ 5 / 2 := by
  have t := dist_triangle4 y₃ (blurR a y₂) (blurR a (sharpenR a y₁)) (blurR a (sharpenR a x))
  have b := blur_dist_le a y₂ (sharpenR a y₁)
  have c := blur_sharpen_dist_le a y₁ x
  linarith

theorem ringIx_neighbors : ∀ p : Fin 8, ringIx 8 1 p (0 : Fin 3) = p + 7 ∧ ringIx 8 1 p (1 : Fin 3) = p ∧ ringIx 8 1 p (2 : Fin 3) = p + 1 := by
  decide

theorem sharpenR_apply (y : Fin 8 → ℝ) (p : Fin 8) : sharpenR 8 y p = -1/2 * y (p + 7) + 2 * y p + -1/2 * y (p + 1) := by
  simp [sharpenR, stencil, Fin.sum_univ_three, ringIx_neighbors p]

theorem blurR_apply (y : Fin 8 → ℝ) (p : Fin 8) : blurR 8 y p = 1/4 * y (p + 7) + 1/2 * y p + 1/4 * y (p + 1) := by
  simp [blurR, stencil, Fin.sum_univ_three, ringIx_neighbors p]

theorem sharpenR_vec (a b c d e f g h : ℝ) : sharpenR 8 ![a, b, c, d, e, f, g, h] =
    ![-1/2 * h + 2 * a + -1/2 * b, -1/2 * a + 2 * b + -1/2 * c, -1/2 * b + 2 * c + -1/2 * d, -1/2 * c + 2 * d + -1/2 * e,
      -1/2 * d + 2 * e + -1/2 * f, -1/2 * e + 2 * f + -1/2 * g, -1/2 * f + 2 * g + -1/2 * h, -1/2 * g + 2 * h + -1/2 * a] := by
  funext p; rw [sharpenR_apply]; fin_cases p <;> rfl

theorem blurR_vec (a b c d e f g h : ℝ) : blurR 8 ![a, b, c, d, e, f, g, h] =
    ![1/4 * h + 1/2 * a + 1/4 * b, 1/4 * a + 1/2 * b + 1/4 * c, 1/4 * b + 1/2 * c + 1/4 * d, 1/4 * c + 1/2 * d + 1/4 * e,
      1/4 * d + 1/2 * e + 1/4 * f, 1/4 * e + 1/2 * f + 1/4 * g, 1/4 * f + 1/2 * g + 1/4 * h, 1/4 * g + 1/2 * h + 1/4 * a] := by
  funext p; rw [blurR_apply]; fin_cases p <;> rfl

theorem zero_vec : (0 : Fin 8 → ℝ) = ![0, 0, 0, 0, 0, 0, 0, 0] := by
  funext p; fin_cases p <;> rfl

theorem composed_instance_attained : ∃ y₁ y₂ y₃ : Fin 8 → ℝ, dist y₁ 0 = 1 ∧ dist y₂ (sharpenR 8 y₁) = 1 / 2 ∧
    dist y₃ (blurR 8 y₂) = 1 / 2 ∧ dist y₃ (blurR 8 (sharpenR 8 0)) = 5 / 2 := by
  refine ⟨![0, 0, -1, 1, 1, 1, -1, 0], ![1/2, 1, -2, 5/2, 3/2, 5/2, -2, 1],
    ![5/4, 5/8, 3/8, 13/8, 5/2, 13/8, 3/8, 5/8], ?_, ?_, ?_, ?_⟩
  · rw [zero_vec]
    exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num) 2 (by norm_num)
  · rw [sharpenR_vec]
    exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num [abs_of_pos]) 2 (by norm_num [abs_of_pos])
  · rw [blurR_vec]
    exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num [abs_of_pos]) 2 (by norm_num [abs_of_pos])
  · rw [zero_vec, sharpenR_vec, blurR_vec]
    exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num [abs_of_pos]) 4 (by norm_num [abs_of_pos])

/-! ## A clamp between two stages -/

/-- Blur, add 65, clamp to 0..255, sharpen. -/
noncomputable def clampedRun (v : Fin 8 → ℝ) : Fin 8 → ℝ :=
  sharpenR 8 fun p => max 0 (min 255 (blurR 8 v p + 65))

theorem clampedRun_first : clampedRun ![255, 255, 255, 255, 1, 255, 255, 255] = sharpenR 8 ![255, 255, 255, 255, 193, 255, 255, 255] := by
  unfold clampedRun; congr 1; rw [blurR_vec]; funext p; fin_cases p <;> norm_num

theorem clampedRun_second : clampedRun ![255, 255, 255, 254, 0, 254, 255, 255] = sharpenR 8 ![255, 255, 255, 255, 192, 255, 255, 255] := by
  unfold clampedRun; congr 1; rw [blurR_vec]; funext p; fin_cases p <;> norm_num

/-- With the clamp between them the factor 3/2 of the two stages is false. -/
theorem clamp_breaks_composition :
    dist (![255, 255, 255, 255, 1, 255, 255, 255] : Fin 8 → ℝ) ![255, 255, 255, 254, 0, 254, 255, 255] = 1 ∧
    dist (clampedRun ![255, 255, 255, 255, 1, 255, 255, 255]) (clampedRun ![255, 255, 255, 254, 0, 254, 255, 255]) = 2 := by
  constructor
  · exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num) 4 (by norm_num)
  · rw [clampedRun_first, clampedRun_second, sharpenR_vec, sharpenR_vec]
    exact dist_eq_of_attained _ _ _ (by norm_num) (fun p => by fin_cases p <;> norm_num [abs_of_pos, abs_of_neg]) 4 (by norm_num [abs_of_pos, abs_of_neg])

/-! ## Lookup tables -/

/-- Straight lines between the entries `t 0, t 1, ...` of a lookup table. -/
noncomputable def interp (t : ℕ → ℝ) (r : ℝ) : ℝ := t ⌊r⌋₊ + (r - ⌊r⌋₊) * (t (⌊r⌋₊ + 1) - t ⌊r⌋₊)

theorem interp_natCast (t : ℕ → ℝ) (k : ℕ) : interp t k = t k := by
  simp [interp]

theorem interp_dist_le (t : ℕ → ℝ) (L : ℝ) (h : ∀ k, |t (k + 1) - t k| ≤ L) (r q : ℝ) :
    |interp t r - interp t q| ≤ L * |r - q| := by
  have tel : ∀ m d : ℕ, |t (m + d) - t m| ≤ L * d := by
    intro m d
    induction d with
    | zero => simp
    | succ d ih =>
      have h1 := abs_sub_le (t (m + d + 1)) (t (m + d)) (t m)
      have h2 := h (m + d)
      push_cast
      rw [show m + (d + 1) = m + d + 1 from rfl]
      linarith
  have main : ∀ q r : ℝ, q ≤ r → |interp t r - interp t q| ≤ L * (r - q) := by
    intro q r hqr
    have hmn : ⌊q⌋₊ ≤ ⌊r⌋₊ := Nat.floor_mono hqr
    rcases hmn.eq_or_lt with he | hl
    · have e1 : interp t r - interp t q = (r - q) * (t (⌊r⌋₊ + 1) - t ⌊r⌋₊) := by unfold interp; rw [he]; ring
      rw [e1, abs_mul, abs_of_nonneg (sub_nonneg.2 hqr), mul_comm]
      exact mul_le_mul_of_nonneg_right (h _) (sub_nonneg.2 hqr)
    · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_lt hl
      have hr0 : (0 : ℝ) ≤ r := by
        by_contra hneg
        have := Nat.floor_of_nonpos (not_le.1 hneg).le; omega
      have hr := Nat.floor_le hr0
      have hq := (Nat.lt_floor_add_one q).le
      have a := h ⌊r⌋₊
      have b := h ⌊q⌋₊
      have c := tel (⌊q⌋₊ + 1) d
      have hrd : (⌊r⌋₊ : ℝ) = ⌊q⌋₊ + d + 1 := by rw [hd]; push_cast; ring
      have hc : t ⌊r⌋₊ = t (⌊q⌋₊ + 1 + d) := by rw [hd]; congr 1; ring
      have e1 : interp t r - interp t q = (r - ⌊r⌋₊) * (t (⌊r⌋₊ + 1) - t ⌊r⌋₊) + (t (⌊q⌋₊ + 1 + d) - t (⌊q⌋₊ + 1)) +
          (⌊q⌋₊ + 1 - q) * (t (⌊q⌋₊ + 1) - t ⌊q⌋₊) := by rw [← hc]; unfold interp; ring
      have a' : |(r - ⌊r⌋₊) * (t (⌊r⌋₊ + 1) - t ⌊r⌋₊)| ≤ (r - ⌊r⌋₊) * L := by
        rw [abs_mul, abs_of_nonneg (by linarith)]; exact mul_le_mul_of_nonneg_left a (by linarith)
      have b' : |(⌊q⌋₊ + 1 - q) * (t (⌊q⌋₊ + 1) - t ⌊q⌋₊)| ≤ (⌊q⌋₊ + 1 - q) * L := by
        rw [abs_mul, abs_of_nonneg (by linarith)]; exact mul_le_mul_of_nonneg_left b (by linarith)
      have e2 : L * (r - q) = (r - ⌊r⌋₊) * L + L * d + (⌊q⌋₊ + 1 - q) * L := by rw [hrd]; ring
      rw [e1, e2]
      exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add a' c)) b')
  rcases le_total q r with h1 | h1
  · rw [abs_of_nonneg (sub_nonneg.2 h1)]; exact main q r h1
  · rw [abs_sub_comm, abs_sub_comm r q, abs_of_nonneg (sub_nonneg.2 h1)]; exact main r q h1

theorem interp_image_dist_le {m : ℕ} (t : ℕ → ℝ) (L : ℝ) (h : ∀ k, |t (k + 1) - t k| ≤ L) (u v : Fin m → ℝ) :
    dist (fun p => interp t (u p)) (fun p => interp t (v p)) ≤ L * dist u v := by
  have hL : 0 ≤ L := (abs_nonneg _).trans (h 0)
  refine (dist_pi_le_iff (mul_nonneg hL dist_nonneg)).2 fun p => ?_
  rw [Real.dist_eq]
  refine (interp_dist_le t L h _ _).trans (mul_le_mul_of_nonneg_left ?_ hL)
  have := dist_le_pi_dist u v p
  rwa [Real.dist_eq] at this

/-- A finite table, constant after its last entry. -/
def tableFn (T : List ℚ) (k : ℕ) : ℝ := ((T.getD (min k (T.length - 1)) 0 : ℚ) : ℝ)

def checkTable (T : List ℚ) (L : ℚ) : Bool :=
  decide (0 ≤ L) && (List.range (T.length - 1)).all fun k => decide (|T.getD (k + 1) 0 - T.getD k 0| ≤ L)

theorem checkTable_sound {T : List ℚ} {L : ℚ} (h : checkTable T L = true) (r q : ℝ) :
    |interp (tableFn T) r - interp (tableFn T) q| ≤ (L : ℝ) * |r - q| := by
  simp only [checkTable, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  refine interp_dist_le _ _ (fun k => ?_) r q
  unfold tableFn
  rcases lt_or_ge k (T.length - 1) with hk | hk
  · rw [min_eq_left hk, min_eq_left hk.le]; exact_mod_cast h.2 k hk
  · rw [min_eq_right hk, min_eq_right (hk.trans (Nat.le_succ k)), sub_self, abs_zero]; exact_mod_cast h.1

theorem table_instance : checkTable [0, 2, 5, 9] 4 = true := by decide +kernel

theorem table_factor_refused : checkTable [0, 2, 5, 9] 3 = false := by decide +kernel

/-! ## Rounding after every stage -/

/-- A shift by half a sample value, rounded at once. -/
noncomputable def halfShift (s : ℤ) : ℤ := round ((s : ℝ) + 1 / 2)

theorem drift_of_repeated_rounding (n : ℕ) :
    halfShift^[n] 0 = n ∧ |((halfShift^[n] 0 : ℤ) : ℝ) - n * (1 / 2)| = n / 2 := by
  have h : ∀ s : ℤ, halfShift s = s + 1 := by
    intro s
    unfold halfShift
    rw [round_eq, show ((s : ℝ) + 1 / 2 + 1 / 2) = ((s + 1 : ℤ) : ℝ) by push_cast; ring, Int.floor_intCast]
  have k : ∀ n : ℕ, halfShift^[n] 0 = (n : ℤ) := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => rw [Function.iterate_succ_apply', ih, h]; push_cast; rfl
  refine ⟨k n, ?_⟩
  rw [k n, show (((n : ℤ) : ℝ) - n * (1 / 2)) = n / 2 by push_cast; ring, abs_of_nonneg (by positivity)]
end Custodes.Imaging
