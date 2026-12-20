import Mathlib

/-!
# Bounds of a separately convex divergence over a box

Used for the projection interval of the mean binary Jensen–Shannon divergence in
`docs/papers/gaza_information_asymmetry` (Prop. on JSD bounds). Binary JS is jointly convex and
vanishes on the diagonal; the facts below need only separate convexity and the zero minimum.

* `corner_bound`: a function convex in each argument attains its sup over a box at a corner.
* `antitone_below_min`: a convex function whose global minimum is at `q` is antitone on `(-∞, q]`.
* `monotone_above_min`: and monotone on `[q, ∞)`.
* `facing_lower`: so for disjoint intervals `b ≤ c` the inf over the box is at `(b, c)`.
-/

namespace DivergenceBounds

open Set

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

/-- Facing-endpoint lower bound: if each section is convex with its minimum on the diagonal
(as for binary JS, which is `≥ 0` and `= 0` iff the arguments agree), and the intervals are
disjoint with `b ≤ c`, the inf over `[a,b] × [c,d]` is attained at `(b, c)`. -/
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

end DivergenceBounds

#print axioms DivergenceBounds.corner_bound
#print axioms DivergenceBounds.antitone_below_min
#print axioms DivergenceBounds.monotone_above_min
#print axioms DivergenceBounds.facing_lower
