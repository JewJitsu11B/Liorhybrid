import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.List.Basic
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! # The cut of an image into tiles, and its pyramid levels (v0.1.9 step 8)

A certificate lists the cells `[s, t)` of the columns and of the rows of an image, and the size of each pyramid level with
the exact factor from its columns and rows to those of the full image.

* `chainOK`, `chainOK_sound`, `chainOK_complete`: a list of cells passes exactly when ordered, nonempty cells hold every
  pixel once.
* `checkGrid`, `checkGrid_sound`: every pixel lies in exactly one tile, and each factor is size over size (`GridClaim`).
* `level_comp`: factors of levels multiply. `level_drift`: what a rounded factor costs on an image of 100,001 columns.

Not said here: anything about pixel contents, about tiles that overlap on purpose, or about how a viewer rounds. The
factor is for left edges of columns; a pixel center needs a shift.
-/

namespace Custodes.Imaging

/-- The cells `[s, t)`, in the order listed, run from `a` to `w` without a gap or an overlap; none is empty. -/
def chainOK : ℕ → ℕ → List (ℕ × ℕ) → Bool
  | a, w, [] => decide (a = w)
  | a, w, (s, t) :: r => decide (s = a) && decide (s < t) && chainOK t w r

theorem chainOK_sound {a w : ℕ} {cs : List (ℕ × ℕ)} (h : chainOK a w cs = true) :
    a ≤ w ∧ (∀ z ∈ cs, a ≤ z.1 ∧ z.1 < z.2 ∧ z.2 ≤ w) ∧
    ∀ p, a ≤ p → p < w → ∃! k : Fin cs.length, (cs.get k).1 ≤ p ∧ p < (cs.get k).2 := by
  induction cs generalizing a with
  | nil =>
    have h1 : a = w := by simpa [chainOK] using h
    subst h1
    exact ⟨le_rfl, by simp, fun p h1 h2 => absurd h1 (by omega)⟩
  | cons z r ih =>
    obtain ⟨s, t⟩ := z
    simp only [chainOK, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, hst⟩, hr⟩ := h
    obtain ⟨h1, h2, h3⟩ := ih hr
    refine ⟨by omega, ?_, ?_⟩
    · intro z hz
      rcases List.mem_cons.1 hz with rfl | hz
      · exact ⟨le_rfl, hst, h1⟩
      · have := h2 z hz; omega
    · intro p hp hpw
      by_cases hpt : p < t
      · refine ⟨⟨0, by simp⟩, ⟨hp, hpt⟩, ?_⟩
        rintro ⟨k, hk⟩ ⟨hk1, hk2⟩
        cases k with
        | zero => rfl
        | succ k =>
          exfalso
          have hk' : k < r.length := by simpa using hk
          have h5 := h2 (r.get ⟨k, hk'⟩) (List.get_mem _ _)
          have h6 : (r.get ⟨k, hk'⟩).1 ≤ p := hk1
          omega
      · obtain ⟨⟨k, hk⟩, ⟨hk1, hk2⟩, hu⟩ := h3 p (by omega) hpw
        refine ⟨⟨k + 1, by simpa using hk⟩, ⟨hk1, hk2⟩, ?_⟩
        rintro ⟨j, hj⟩ ⟨hj1, hj2⟩
        cases j with
        | zero => exfalso; exact hpt hj2
        | succ j =>
          have h7 := hu ⟨j, by simpa using hj⟩ ⟨hj1, hj2⟩
          have h8 : j = k := congrArg Fin.val h7
          subst h8; rfl

/-- Nothing true is refused: ordered, nonempty cells inside the range that reach every pixel pass. -/
theorem chainOK_complete {a w : ℕ} {cs : List (ℕ × ℕ)} (haw : a ≤ w)
    (ho : cs.Pairwise (fun z z' => z.2 ≤ z'.1)) (hc : ∀ z ∈ cs, a ≤ z.1 ∧ z.1 < z.2 ∧ z.2 ≤ w)
    (hp : ∀ p, a ≤ p → p < w → ∃ z ∈ cs, z.1 ≤ p ∧ p < z.2) : chainOK a w cs = true := by
  induction cs generalizing a with
  | nil =>
    have : a = w := by
      by_contra hne
      obtain ⟨z, hz, _⟩ := hp a le_rfl (by omega)
      simp at hz
    simp [chainOK, this]
  | cons z r ih =>
    obtain ⟨s, t⟩ := z
    obtain ⟨h1, h2, h3⟩ := hc (s, t) (by simp)
    have hr := List.pairwise_cons.1 ho
    simp only at h1 h2 h3
    have hsa : s = a := by
      by_contra hne
      obtain ⟨z, hz, hz1, hz2⟩ := hp a le_rfl (by omega)
      rcases List.mem_cons.1 hz with rfl | hz
      · simp only at hz1; omega
      · have h9 := hr.1 z hz
        simp only at h9; omega
    subst hsa
    simp only [chainOK, decide_true, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨h2, ih h3 hr.2 (fun z hz => ⟨hr.1 z hz, (hc z (by simp [hz])).2⟩) fun p h4 h5 => ?_⟩
    obtain ⟨z, hz, hz1, hz2⟩ := hp p (by omega) h5
    rcases List.mem_cons.1 hz with rfl | hz
    · simp only at hz2; omega
    · exact ⟨z, hz, hz1, hz2⟩

/-- A pyramid level: its size and the factors from its columns and rows to those of the full image. -/
structure Level where
  w : ℕ
  h : ℕ
  fx : ℚ
  fy : ℚ

structure GridCert where
  W : ℕ
  H : ℕ
  xs : List (ℕ × ℕ)
  ys : List (ℕ × ℕ)
  levels : List Level

def checkGrid (c : GridCert) : Bool :=
  decide (0 < c.W ∧ 0 < c.H) && chainOK 0 c.W c.xs && chainOK 0 c.H c.ys &&
    c.levels.all (fun l => decide (0 < l.w ∧ 0 < l.h ∧ l.fx * (l.w : ℚ) = (c.W : ℚ) ∧ l.fy * (l.h : ℚ) = (c.H : ℚ)))

/-- What an accepted certificate states. -/
def GridClaim (c : GridCert) : Prop :=
  (∀ p q : ℕ, p < c.W → q < c.H → ∃! ij : Fin c.xs.length × Fin c.ys.length,
    ((c.xs.get ij.1).1 ≤ p ∧ p < (c.xs.get ij.1).2) ∧ ((c.ys.get ij.2).1 ≤ q ∧ q < (c.ys.get ij.2).2)) ∧
  (∀ z ∈ c.xs, z.1 < z.2 ∧ z.2 ≤ c.W) ∧ (∀ z ∈ c.ys, z.1 < z.2 ∧ z.2 ≤ c.H) ∧
  ∀ l ∈ c.levels, 0 < l.w ∧ 0 < l.h ∧ l.fx = (c.W : ℚ) / (l.w : ℚ) ∧ l.fy = (c.H : ℚ) / (l.h : ℚ) ∧
    (∀ s : ℕ, s < l.w → 0 ≤ l.fx * (s : ℚ) ∧ l.fx * ((s : ℚ) + 1) ≤ (c.W : ℚ)) ∧
    (∀ s : ℕ, s < l.h → 0 ≤ l.fy * (s : ℚ) ∧ l.fy * ((s : ℚ) + 1) ≤ (c.H : ℚ))

theorem checkGrid_sound {c : GridCert} (h : checkGrid c = true) : GridClaim c := by
  simp only [checkGrid, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨hWH, hx⟩, hy⟩, hl⟩ := h
  obtain ⟨_, hx2, hx3⟩ := chainOK_sound hx
  obtain ⟨_, hy2, hy3⟩ := chainOK_sound hy
  refine ⟨fun p q hp hq => ?_, fun z hz => (hx2 z hz).2, fun z hz => (hy2 z hz).2, fun l hlm => ?_⟩
  · obtain ⟨i, hi, hiu⟩ := hx3 p (Nat.zero_le _) hp
    obtain ⟨j, hj, hju⟩ := hy3 q (Nat.zero_le _) hq
    exact ⟨(i, j), ⟨hi, hj⟩, fun ij h => Prod.ext (hiu _ h.1) (hju _ h.2)⟩
  · obtain ⟨h1, h2, h3, h4⟩ := hl l hlm
    have w0 : (0 : ℚ) < l.w := by exact_mod_cast h1
    have h0 : (0 : ℚ) < l.h := by exact_mod_cast h2
    have fx0 : 0 ≤ l.fx := by
      by_contra hn
      have h6 := not_le.1 hn
      have h7 : (0 : ℚ) ≤ c.W := by positivity
      nlinarith
    have fy0 : 0 ≤ l.fy := by
      by_contra hn
      have h6 := not_le.1 hn
      have h7 : (0 : ℚ) ≤ c.H := by positivity
      nlinarith
    refine ⟨h1, h2, eq_div_of_mul_eq w0.ne' h3, eq_div_of_mul_eq h0.ne' h4,
      fun s hs => ⟨by positivity, ?_⟩, fun s hs => ⟨by positivity, ?_⟩⟩
    · rw [← h3]; exact mul_le_mul_of_nonneg_left (by exact_mod_cast hs) fx0
    · rw [← h4]; exact mul_le_mul_of_nonneg_left (by exact_mod_cast hs) fy0

/-- Factors compose: from level `b` to level `a`, then to the full image. -/
theorem level_comp {W a b : ℕ} (ha : 0 < a) (hb : 0 < b) :
    ((W : ℚ) / (a : ℚ)) * ((a : ℚ) / (b : ℚ)) = (W : ℚ) / (b : ℚ) := by
  have h1 : (a : ℚ) ≠ 0 := by positivity
  have h2 : (b : ℚ) ≠ 0 := by positivity
  field_simp

/-- With the rounded factor 4 the last column of a level of 25,000 columns lands almost one pixel off. -/
theorem level_drift : ((100001 : ℚ) / 25000 - 4) * 24999 = 24999 / 25000 := by norm_num

/-- An image of 10 columns and 7 rows in tiles of at most 4 by 4, with one level of 5 columns and 4 rows. -/
def demoGrid : GridCert := ⟨10, 7, [(0, 4), (4, 8), (8, 10)], [(0, 4), (4, 7)], [⟨5, 4, 2, 7/4⟩]⟩
theorem demoGrid_accepted : checkGrid demoGrid = true := by decide +kernel
/-- Column 4 lies in no tile. -/
theorem demoGrid_gap_refused : checkGrid { demoGrid with xs := [(0, 4), (5, 8), (8, 10)] } = false := by decide +kernel

end Custodes.Imaging
