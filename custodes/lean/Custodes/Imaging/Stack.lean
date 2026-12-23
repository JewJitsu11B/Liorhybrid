import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Algebra.Order.Round
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Rat.BigOperators
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Topology.MetricSpace.Pseudo.Pi
import Mathlib.Topology.MetricSpace.Pseudo.Real
import Mathlib.Analysis.Normed.Group.Real
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! # The error bound of a chain of stages (v0.1.9 step 6)

A chain of `n` stages, numbered `0` to `n - 1`: `f i` is the ideal stage, `g i` the actual one, `x` the ideal run, `y`
the actual run. Stage `i` adds an error of its own of at most `e i`, measured on the input that really arrives, and its
ideal version stretches distances by a factor of at most `L i`. Then the final outputs lie at most
`d₀ * ∏ L j + ∑ e i * ∏_{j > i} L j` apart, where `d₀` bounds the distance of the two inputs.

* `stack_bound`, `stack_bound_on`: the bound, with facts about the two runs, or with facts on sets that hold them.
* `stack_bound_attained`: from `d₀`, `e` and `L` alone no smaller bound can be given.
* `checkBound`, `checkBound_sound`: the bound on fractions, decided by the kernel.
* `stencil_dist_le`, `checkFactor_sound`, `affine_dist_le`: the factor of a weighted sum is the sum of the absolute weights.
* `round_dist_le`, `round_jump`: rounding belongs in the own error (at most 1/2). It has no factor 1.
* `postcomp_dist_le`, `clamp_nonexpansive`: clamping enlarges no distance.
* `sharpen_attains`: the sharpening stage of the instance really reaches its factor 3.

Not said here: that given numbers `e` and `L` fit a real program, that the factor of a stage is the smallest one, or
that a particular chain reaches the bound. Distances of samples are measured in the maximum norm.
-/

namespace Custodes.Imaging
open Finset
open scoped Matrix

/-! ## The bound -/

/-- One more stage: the closed form satisfies the recurrence `d ↦ L k * d + e k`. -/
theorem closed_form_succ {R : Type*} [CommRing R] (d₀ : R) (e L : ℕ → R) (k : ℕ) :
    d₀ * ∏ j ∈ range (k + 1), L j + ∑ i ∈ range (k + 1), e i * ∏ j ∈ Ico (i + 1) (k + 1), L j =
      L k * (d₀ * ∏ j ∈ range k, L j + ∑ i ∈ range k, e i * ∏ j ∈ Ico (i + 1) k, L j) + e k := by
  have h : ∑ i ∈ range (k + 1), e i * ∏ j ∈ Ico (i + 1) (k + 1), L j =
      L k * (∑ i ∈ range k, e i * ∏ j ∈ Ico (i + 1) k, L j) + e k := by
    rw [sum_range_succ, Finset.mul_sum]
    simp only [Ico_self, prod_empty, mul_one]
    congr 1
    refine sum_congr rfl fun i hi => ?_
    rw [prod_Ico_succ_top (by have := mem_range.1 hi; omega)]
    ring
  rw [h, prod_range_succ]
  ring

/-- The final error is at most the start error times all factors, plus the own error of each stage times the factors
of the later stages. -/
theorem stack_bound {X : ℕ → Type*} [∀ i, PseudoMetricSpace (X i)]
    (n : ℕ) (f g : ∀ i, X i → X (i + 1)) (x y : ∀ i, X i) (e L : ℕ → ℝ) (d₀ : ℝ)
    (hx : ∀ i < n, x (i + 1) = f i (x i)) (hy : ∀ i < n, y (i + 1) = g i (y i))
    (h0 : dist (y 0) (x 0) ≤ d₀) (hL0 : ∀ i < n, 0 ≤ L i)
    (hL : ∀ i < n, dist (f i (y i)) (f i (x i)) ≤ L i * dist (y i) (x i))
    (he : ∀ i < n, dist (g i (y i)) (f i (y i)) ≤ e i) :
    dist (y n) (x n) ≤ d₀ * ∏ j ∈ range n, L j + ∑ i ∈ range n, e i * ∏ j ∈ Ico (i + 1) n, L j := by
  have key : ∀ k ≤ n, dist (y k) (x k) ≤
      d₀ * ∏ j ∈ range k, L j + ∑ i ∈ range k, e i * ∏ j ∈ Ico (i + 1) k, L j := by
    intro k
    induction k with
    | zero => intro _; simpa using h0
    | succ k ih =>
      intro hk
      have hk' : k < n := hk
      have h2 : dist (y (k + 1)) (x (k + 1)) ≤ e k + L k * dist (y k) (x k) := by
        rw [hx k hk', hy k hk']
        exact (dist_triangle _ (f k (y k)) _).trans (add_le_add (he k hk') (hL k hk'))
      have h3 := mul_le_mul_of_nonneg_left (ih hk'.le) (hL0 k hk')
      rw [closed_form_succ]
      linarith
  exact key n le_rfl

/-- The same bound when each stage is known on a set `S i` that holds both runs (`S i = Set.univ`: everywhere). -/
theorem stack_bound_on {X : ℕ → Type*} [∀ i, PseudoMetricSpace (X i)]
    (n : ℕ) (f g : ∀ i, X i → X (i + 1)) (x y : ∀ i, X i) (e L : ℕ → ℝ) (d₀ : ℝ) (S : ∀ i, Set (X i))
    (hx : ∀ i < n, x (i + 1) = f i (x i)) (hy : ∀ i < n, y (i + 1) = g i (y i))
    (h0 : dist (y 0) (x 0) ≤ d₀) (hL0 : ∀ i < n, 0 ≤ L i)
    (hxS : ∀ i < n, x i ∈ S i) (hyS : ∀ i < n, y i ∈ S i)
    (hL : ∀ i < n, ∀ u ∈ S i, ∀ v ∈ S i, dist (f i u) (f i v) ≤ L i * dist u v)
    (he : ∀ i < n, ∀ v ∈ S i, dist (g i v) (f i v) ≤ e i) :
    dist (y n) (x n) ≤ d₀ * ∏ j ∈ range n, L j + ∑ i ∈ range n, e i * ∏ j ∈ Ico (i + 1) n, L j :=
  stack_bound n f g x y e L d₀ hx hy h0 hL0 (fun i hi => hL i hi _ (hyS i hi) _ (hxS i hi))
    (fun i hi => he i hi _ (hyS i hi))

/-- The numbers alone allow no smaller bound: one-dimensional stages reach it. -/
theorem stack_bound_attained (n : ℕ) (e L : ℕ → ℝ) (d₀ : ℝ)
    (hd : 0 ≤ d₀) (he : ∀ i, 0 ≤ e i) (hL : ∀ i, 0 ≤ L i) :
    ∃ (f g : ℕ → ℝ → ℝ) (x y : ℕ → ℝ),
      (∀ i, x (i + 1) = f i (x i)) ∧ (∀ i, y (i + 1) = g i (y i)) ∧ dist (y 0) (x 0) = d₀ ∧
      (∀ i u v, dist (f i u) (f i v) = L i * dist u v) ∧ (∀ i v, dist (g i v) (f i v) = e i) ∧
      dist (y n) (x n) = d₀ * ∏ j ∈ range n, L j + ∑ i ∈ range n, e i * ∏ j ∈ Ico (i + 1) n, L j := by
  have h : 0 ≤ d₀ * ∏ j ∈ range n, L j + ∑ i ∈ range n, e i * ∏ j ∈ Ico (i + 1) n, L j :=
    add_nonneg (mul_nonneg hd (prod_nonneg fun j _ => hL j))
      (sum_nonneg fun i _ => mul_nonneg (he i) (prod_nonneg fun j _ => hL j))
  refine ⟨fun i v => L i * v, fun i v => L i * v + e i, fun _ => 0,
    fun k => d₀ * ∏ j ∈ range k, L j + ∑ i ∈ range k, e i * ∏ j ∈ Ico (i + 1) k, L j,
    fun i => by simp, closed_form_succ d₀ e L, by simp [abs_of_nonneg hd], fun i u v => ?_, fun i v => ?_, ?_⟩
  · rw [Real.dist_eq, Real.dist_eq, ← mul_sub, abs_mul, abs_of_nonneg (hL i)]
  · simp [Real.dist_eq, abs_of_nonneg (he i)]
  · rw [Real.dist_eq, sub_zero, abs_of_nonneg h]

/-! ## The bound on fractions, for the kernel -/

/-- The bound by the recurrence `d ↦ L k * d + e k`, on fractions. -/
def boundQ (d₀ : ℚ) (e L : ℕ → ℚ) : ℕ → ℚ
  | 0 => d₀
  | k + 1 => L k * boundQ d₀ e L k + e k

theorem boundQ_cast (d₀ : ℚ) (e L : ℕ → ℚ) (n : ℕ) :
    ((boundQ d₀ e L n : ℚ) : ℝ) = (d₀ : ℝ) * ∏ j ∈ range n, (L j : ℝ) +
      ∑ i ∈ range n, (e i : ℝ) * ∏ j ∈ Ico (i + 1) n, (L j : ℝ) := by
  induction n with
  | zero => simp [boundQ]
  | succ k ih =>
    have h := closed_form_succ (d₀ : ℝ) (fun i => (e i : ℝ)) (fun i => (L i : ℝ)) k
    beta_reduce at h
    rw [h, ← ih]
    simp [boundQ]

/-- `U` is the bound of the chain with own errors `es` and factors `Ls`, all of them nonnegative. -/
def checkBound (d₀ : ℚ) (es Ls : List ℚ) (U : ℚ) : Bool :=
  decide (es.length = Ls.length) && decide (0 ≤ d₀) && es.all (fun a => decide (0 ≤ a)) &&
    Ls.all (fun a => decide (0 ≤ a)) &&
    decide (boundQ d₀ (fun i => es.getD i 0) (fun i => Ls.getD i 0) es.length = U)

theorem checkBound_sound {d₀ U : ℚ} {es Ls : List ℚ} (h : checkBound d₀ es Ls U = true)
    {X : ℕ → Type*} [∀ i, PseudoMetricSpace (X i)] (f g : ∀ i, X i → X (i + 1)) (x y : ∀ i, X i)
    (hx : ∀ i < es.length, x (i + 1) = f i (x i)) (hy : ∀ i < es.length, y (i + 1) = g i (y i))
    (h0 : dist (y 0) (x 0) ≤ (d₀ : ℝ))
    (hL : ∀ i < es.length, dist (f i (y i)) (f i (x i)) ≤ ((Ls.getD i 0 : ℚ) : ℝ) * dist (y i) (x i))
    (he : ∀ i < es.length, dist (g i (y i)) (f i (y i)) ≤ ((es.getD i 0 : ℚ) : ℝ)) :
    dist (y es.length) (x es.length) ≤ (U : ℝ) := by
  simp only [checkBound, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨hl, _hd⟩, _⟩, hLs⟩, hU⟩ := h
  have hL0 : ∀ i < es.length, (0 : ℝ) ≤ ((Ls.getD i 0 : ℚ) : ℝ) := fun i hi => by
    have hi' : i < Ls.length := hl ▸ hi
    rw [show Ls.getD i 0 = Ls[i] by simp [hi']]
    exact Rat.cast_nonneg.2 (hLs _ (List.getElem_mem hi'))
  have hq := stack_bound es.length f g x y (fun i => ((es.getD i 0 : ℚ) : ℝ))
    (fun i => ((Ls.getD i 0 : ℚ) : ℝ)) d₀ hx hy h0 hL0 hL he
  have hb := boundQ_cast d₀ (fun i => es.getD i 0) (fun i => Ls.getD i 0) es.length
  exact hq.trans (hb.symm.trans (by rw [hU])).le

/-! ## The factor of a stage -/

/-- A stencil stage: output sample `p` is a weighted sum of the input samples `σ p j`, plus an offset. The index
map `σ` holds the border rule (periodic, repeated edge, mirrored) and any change of size. -/
def stencil {a b w : ℕ} (k : Fin w → ℝ) (σ : Fin b → Fin w → Fin a) (c : Fin b → ℝ) (v : Fin a → ℝ) :
    Fin b → ℝ := fun p => ∑ j, k j * v (σ p j) + c p

theorem stencil_dist_le {a b w : ℕ} (k : Fin w → ℝ) (σ : Fin b → Fin w → Fin a) (c : Fin b → ℝ)
    (u v : Fin a → ℝ) : dist (stencil k σ c u) (stencil k σ c v) ≤ (∑ j, |k j|) * dist u v := by
  refine (dist_pi_le_iff (mul_nonneg (sum_nonneg fun _ _ => abs_nonneg _) dist_nonneg)).2 fun p => ?_
  have h1 : stencil k σ c u p - stencil k σ c v p = ∑ j, k j * (u (σ p j) - v (σ p j)) := by
    simp only [stencil, mul_sub, sum_sub_distrib]; ring
  rw [Real.dist_eq, h1, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (dist_le_pi_dist u v (σ p j)) (abs_nonneg _)

/-- The factor `L` covers the weights `k`. -/
def checkFactor (k : List ℚ) (L : ℚ) : Bool := decide ((k.map (fun a => |a|)).sum ≤ L)

theorem checkFactor_sound {k : List ℚ} {L : ℚ} (h : checkFactor k L = true) {a b : ℕ}
    (σ : Fin b → Fin k.length → Fin a) (c : Fin b → ℝ) (u v : Fin a → ℝ) :
    dist (stencil (fun j => ((k.get j : ℚ) : ℝ)) σ c u) (stencil (fun j => ((k.get j : ℚ) : ℝ)) σ c v)
      ≤ (L : ℝ) * dist u v := by
  refine (stencil_dist_le _ σ c u v).trans (mul_le_mul_of_nonneg_right ?_ dist_nonneg)
  have h' : (k.map (fun a => |a|)).sum ≤ L := of_decide_eq_true h
  have e1 : ∑ j : Fin k.length, |((k.get j : ℚ) : ℝ)| = (((k.map (fun a => |a|)).sum : ℚ) : ℝ) := by
    rw [← Fin.sum_univ_fun_getElem]
    push_cast
    rfl
  rw [e1]
  exact_mod_cast h'

/-- The factor of an affine stage is any bound of the absolute row sums (used by step 9). -/
theorem affine_dist_le {m k : ℕ} (A : Matrix (Fin m) (Fin k) ℝ) (c : Fin m → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hA : ∀ i, ∑ j, |A i j| ≤ L) (u v : Fin k → ℝ) : dist (A *ᵥ u + c) (A *ᵥ v + c) ≤ L * dist u v := by
  refine (dist_pi_le_iff (mul_nonneg hL dist_nonneg)).2 fun i => ?_
  have h1 : (A *ᵥ u + c) i - (A *ᵥ v + c) i = ∑ j, A i j * (u j - v j) := by
    simp only [Pi.add_apply, Matrix.mulVec, dotProduct, mul_sub, sum_sub_distrib]; ring
  rw [Real.dist_eq, h1]
  refine (abs_sum_le_sum_abs _ _).trans (le_trans ?_ (mul_le_mul_of_nonneg_right (hA i) dist_nonneg))
  rw [sum_mul]
  refine sum_le_sum fun j _ => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (dist_le_pi_dist u v j) (abs_nonneg _)

/-! ## Rounding and clamping -/

theorem round_dist_le {m : ℕ} (v : Fin m → ℝ) : dist (fun p => ((round (v p) : ℤ) : ℝ)) v ≤ 1 / 2 := by
  refine (dist_pi_le_iff (by norm_num)).2 fun p => ?_
  rw [Real.dist_eq, abs_sub_comm]
  exact abs_sub_round (v p)

theorem round_jump : dist ((round (51 / 100 : ℝ) : ℤ) : ℝ) ((round (49 / 100 : ℝ) : ℤ) : ℝ) = 1 ∧
    dist (51 / 100 : ℝ) (49 / 100) = 1 / 50 := by
  have a : round (51 / 100 : ℝ) = 1 := by
    rw [round_eq, Int.floor_eq_iff]; constructor <;> norm_num
  have b : round (49 / 100 : ℝ) = 0 := by
    rw [round_eq, Int.floor_eq_iff]; constructor <;> norm_num
  rw [a, b]
  constructor
  · norm_num [Real.dist_eq]
  · rw [Real.dist_eq, show (51 / 100 : ℝ) - 49 / 100 = 1 / 50 by norm_num, abs_of_pos (by norm_num)]

theorem postcomp_dist_le {m : ℕ} (φ : ℝ → ℝ) (hφ : ∀ r q, |φ r - φ q| ≤ |r - q|) (u v : Fin m → ℝ) :
    dist (fun p => φ (u p)) (fun p => φ (v p)) ≤ dist u v :=
  (dist_pi_le_iff dist_nonneg).2 fun p => (hφ _ _).trans (dist_le_pi_dist u v p)

theorem clamp_nonexpansive (lo hi r q : ℝ) : |max lo (min hi r) - max lo (min hi q)| ≤ |r - q| := by
  have h1 := abs_max_sub_max_le_max lo (min hi r) lo (min hi q)
  have h2 := abs_min_sub_min_le_max hi r hi q
  rw [sub_self, abs_zero, max_eq_right (abs_nonneg (min hi r - min hi q))] at h1
  rw [sub_self, abs_zero, max_eq_right (abs_nonneg (r - q))] at h2
  exact h1.trans h2

/-! ## The instance: decode, sharpen (-1/2, 2, -1/2), blur (1/4, 1/2, 1/4) -/

theorem stack_instance : checkBound 0 [1, 1/2, 1/2] [1, 3, 1] 4 = true := by decide +kernel
theorem stack_swapped_refused : checkBound 0 [1, 1/2, 1/2] [1, 1, 3] 4 = false := by decide +kernel
theorem stack_dropped_refused : checkBound 0 [1, 1/2] [1, 3] 4 = false := by decide +kernel
theorem sharpen_factor : checkFactor [-1/2, 2, -1/2] 3 = true := by decide +kernel
theorem sharpen_factor_refused : checkFactor [-1/2, 2, -1/2] 1 = false := by decide +kernel

/-- Three neighbors `p - 1, p, p + 1` on a ring of eight samples. -/
def ring8 (p : Fin 8) (j : Fin 3) : Fin 8 := ⟨(p.val + j.val + 7) % 8, Nat.mod_lt _ (by decide)⟩

/-- A distance in the maximum norm: no sample is further off than `r`, and the sample `p₀` is. -/
theorem dist_eq_of_attained {m : ℕ} (u v : Fin m → ℝ) (r : ℝ) (hr : 0 ≤ r) (h : ∀ p, |u p - v p| ≤ r)
    (p₀ : Fin m) (h0 : |u p₀ - v p₀| = r) : dist u v = r :=
  le_antisymm ((dist_pi_le_iff hr).2 h) (h0.symm.trans_le (dist_le_pi_dist u v p₀))

/-- The factor 1 for the sharpening stage is false, not only unproved: this pattern grows by 3. -/
theorem sharpen_attains :
    dist (![1, -1, 1, -1, 1, -1, 1, -1] : Fin 8 → ℝ) 0 = 1 ∧
    dist (stencil ![-1/2, 2, -1/2] ring8 0 (![1, -1, 1, -1, 1, -1, 1, -1] : Fin 8 → ℝ))
      (stencil ![-1/2, 2, -1/2] ring8 0 0) = 3 := by
  constructor
  · refine dist_eq_of_attained _ _ _ (by norm_num) (fun p => ?_) 0 (by norm_num)
    fin_cases p <;> norm_num
  · refine dist_eq_of_attained _ _ _ (by norm_num) (fun p => ?_) 0 ?_
    · fin_cases p <;> simp [stencil, Fin.sum_univ_three, ring8] <;> norm_num [abs_of_pos, abs_of_neg]
    · simp [stencil, Fin.sum_univ_three, ring8]; norm_num [abs_of_pos, abs_of_neg]
end Custodes.Imaging
