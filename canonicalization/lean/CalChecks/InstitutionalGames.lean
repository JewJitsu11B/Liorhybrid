/-
Checks for "Cost incidence, observation asymmetry and masking in institutional stag hunts".
Every statement is over ℝ. Names match the paper's Appendix A index map.
-/
import Mathlib

namespace InstitutionalGames

open Filter Topology

/-! ## Section 3: cost incidence in the stag hunt -/

/-- Proposition 3.1 (prop:uniform): subtracting the same `κ` from both payoffs being compared
does not change which is larger, so every best-response comparison is unchanged. -/
theorem uniform_cost_preserves_comparison (x y κ : ℝ) : x - κ ≤ y - κ ↔ x ≤ y :=
  sub_le_sub_iff_right κ

/-- Proposition 3.5 (prop:tax): with `S < P` and `κ ≥ 0`, defection is strictly dominant in the
taxed game (i.e. `R - κ < T` and `S - κ < P`) iff `κ > R - T`. -/
theorem coopTax_D_strictly_dominant_iff (R S T P κ : ℝ) (hSP : S < P) (hκ : 0 ≤ κ) :
    (R - κ < T ∧ S - κ < P) ↔ R - T < κ := by
  constructor
  · rintro ⟨h, -⟩; linarith
  · intro h; exact ⟨by linarith, by linarith⟩

/-- Proposition 3.6(a) (prop:burden): the player who carries an extra cost `δ` on cooperation has `D` strictly
dominant iff `δ > R - T` (given `S < P` and `δ ≥ 0`). -/
theorem asym_D_strictly_dominant_iff (R S T P δ : ℝ) (hSP : S < P) (hδ : 0 ≤ δ) :
    (R - δ < T ∧ S - δ < P) ↔ R - T < δ :=
  coopTax_D_strictly_dominant_iff R S T P δ hSP hδ

/-- Proposition 3.6(b) (prop:burden): with `D = R - S - T + P > 0`, cooperating is a (weak) best response for the
burdened player against an opponent who cooperates with probability `q` iff
`q ≥ (P - S + δ) / D`. -/
theorem asym_coop_best_response_iff (R S T P δ q : ℝ) (hD : 0 < R - S - T + P) :
    q * T + (1 - q) * P ≤ q * (R - δ) + (1 - q) * (S - δ) ↔
      (P - S + δ) / (R - S - T + P) ≤ q := by
  rw [div_le_iff₀ hD]
  constructor <;> intro h <;> nlinarith

/-- Proposition 3.6(c) (prop:burden): the threshold is below `1` iff `δ < R - T`. -/
theorem asym_threshold_lt_one_iff (R S T P δ : ℝ) (hD : 0 < R - S - T + P) :
    (P - S + δ) / (R - S - T + P) < 1 ↔ δ < R - T := by
  rw [div_lt_one hD]
  constructor <;> intro h <;> linarith

/-- The threshold is increasing in the extra cost `δ`. -/
theorem asym_threshold_mono (R S T P δ δ' : ℝ) (hD : 0 < R - S - T + P) (h : δ < δ') :
    (P - S + δ) / (R - S - T + P) < (P - S + δ') / (R - S - T + P) :=
  div_lt_div_of_pos_right (by linarith) hD

/-! ## Section 4: Markovian receivers and the expected-legibility recursion -/

/-- Lemma 4.3 (lem:step): the polynomial identity behind the conditional expectation of the linear-operator update; equals
`(1 - η (1 - r)) x`. Acceptance has probability `r x`; on acceptance `x ↦ x + η (1 - x)`,
on rejection `x ↦ (1 - η) x`. -/
theorem legibility_one_step (x η r : ℝ) :
    (r * x) * (x + η * (1 - x)) + (1 - r * x) * ((1 - η) * x) = (1 - η * (1 - r)) * x := by
  ring

/-- The contraction factor lies in `[0, 1)` when `0 < η ≤ 1` and `0 ≤ r < 1`. -/
theorem legibility_factor_mem (η r : ℝ) (hη0 : 0 < η) (hη1 : η ≤ 1) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    0 ≤ 1 - η * (1 - r) ∧ 1 - η * (1 - r) < 1 := by
  constructor <;> nlinarith

/-- The factor is strictly increasing in the acceptance rate `r` when `η > 0`. -/
theorem legibility_factor_strictMono (η r r' : ℝ) (hη : 0 < η) (h : r < r') :
    1 - η * (1 - r) < 1 - η * (1 - r') := by nlinarith

/-- Proposition 4.4 (prop:decay, closed form): a sequence with `e (n+1) = λ e n` is `λ^n e 0`. -/
theorem geometric_closed_form (lam : ℝ) (e : ℕ → ℝ) (h : ∀ n, e (n + 1) = lam * e n) :
    ∀ n, e n = lam ^ n * e 0 := by
  intro n
  induction n with
  | zero => simp
  | succ n ih => rw [h n, ih, pow_succ]; ring

/-- Proposition 4.4 (prop:decay, limit): if `0 ≤ λ < 1` then `λ^n e 0 → 0`. -/
theorem geometric_tendsto_zero (lam e0 : ℝ) (h0 : 0 ≤ lam) (h1 : lam < 1) :
    Tendsto (fun n : ℕ => lam ^ n * e0) atTop (𝓝 0) := by
  simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const e0

/-- Corollary 4.5 (cor:gap): for `0 ≤ λ₁ < λ₂`, the ratio `(λ₁ / λ₂)^n → 0`. -/
theorem ratio_tendsto_zero (l1 l2 : ℝ) (h0 : 0 ≤ l1) (h12 : l1 < l2) :
    Tendsto (fun n : ℕ => (l1 / l2) ^ n) atTop (𝓝 0) := by
  have hl2 : 0 < l2 := lt_of_le_of_lt h0 h12
  exact tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg h0 hl2.le)
    ((div_lt_one hl2).2 h12)

/-! ## Section 5: masking under a scalar projection -/

/-- Lemma 5.2 (lem:shift): a rule that depends only on `s = a - d` cannot separate `(a, d)` from `(a + k, d + k)`. -/
theorem projection_shift_invariant {β : Type*} (π : ℝ → β) (a d k : ℝ) :
    π ((a + k) - (d + k)) = π (a - d) := by
  congr 1; ring

/-- Proposition 5.3(a) (prop:forced): an `s`-measurable gifted-service rule that is correct on every type with
`d = 0` and on every type with `a = 0` is forced to be `s ↦ (θG ≤ s)`. -/
theorem gifted_rule_forced (θG : ℝ) (hθ : 0 < θG) (πG : ℝ → Prop)
    (hax : ∀ a, 0 ≤ a → (πG (a - 0) ↔ θG ≤ a))
    (hdx : ∀ d, 0 ≤ d → (πG (0 - d) ↔ θG ≤ 0)) :
    ∀ s, πG s ↔ θG ≤ s := by
  intro s
  rcases le_or_gt 0 s with hs | hs
  · simpa using hax s hs
  · have := hdx (-s) (by linarith)
    simp only [zero_sub, neg_neg] at this
    rw [this]
    constructor <;> intro h <;> linarith

/-- Proposition 5.3(b) (prop:forced): an `s`-measurable accommodation rule that is correct on every type with
`a = 0` and on every type with `d = 0` is forced to be `s ↦ (s ≤ -θD)`. -/
theorem accommodation_rule_forced (θD : ℝ) (hθ : 0 < θD) (πD : ℝ → Prop)
    (hdx : ∀ d, 0 ≤ d → (πD (0 - d) ↔ θD ≤ d))
    (hax : ∀ a, 0 ≤ a → (πD (a - 0) ↔ θD ≤ 0)) :
    ∀ s, πD s ↔ s ≤ -θD := by
  intro s
  rcases le_or_gt 0 s with hs | hs
  · have := hax s hs
    simp only [sub_zero] at this
    rw [this]
    constructor <;> intro h <;> linarith
  · have := hdx (-s) (by linarith)
    simp only [zero_sub, neg_neg] at this
    rw [this]
    constructor <;> intro h <;> linarith

/-- Theorem 5.4 (thm:masking): under the forced rules, every type in the strip
`-θD < a - d < θG` (the set 𝓑) receives neither service. -/
theorem masking_strip_denied (θG θD : ℝ) (hG : 0 < θG) (hD : 0 < θD)
    (πG πD : ℝ → Prop)
    (hGa : ∀ a, 0 ≤ a → (πG (a - 0) ↔ θG ≤ a)) (hGd : ∀ d, 0 ≤ d → (πG (0 - d) ↔ θG ≤ 0))
    (hDd : ∀ d, 0 ≤ d → (πD (0 - d) ↔ θD ≤ d)) (hDa : ∀ a, 0 ≤ a → (πD (a - 0) ↔ θD ≤ 0))
    (a d : ℝ) (h1 : a - d < θG) (h2 : -θD < a - d) :
    ¬ πG (a - d) ∧ ¬ πD (a - d) := by
  rw [gifted_rule_forced θG hG πG hGa hGd, accommodation_rule_forced θD hD πD hDd hDa]
  exact ⟨by linarith, by linarith⟩

/-- Corollary 5.5 (cor:diag): every diagonal type `(a, a)` is in the strip (so with `a ≥ max θG θD` it is
eligible for both services by the intended rules, and receives neither). -/
theorem diagonal_in_strip (θG θD a : ℝ) (hG : 0 < θG) (hD : 0 < θD) :
    a - a < θG ∧ -θD < a - a := by
  constructor <;> simp <;> linarith

/-! ## Section 7: exclusion as a collective action problem -/

/-- Proposition 7.2(a) (prop:classify): for `δ < -(P - S)` cooperation is strictly dominant for the
burdened player. -/
theorem burden_C_dominant (R S T P δ : ℝ) (hRT : T < R) (hSP : S < P) (h : δ < -(P - S)) :
    T < R - δ ∧ P < S - δ := ⟨by linarith, by linarith⟩

/-- Proposition 7.2(b) (prop:classify): for `-(P - S) < δ < R - T` the burdened player's inequalities of a
coordination problem hold: `(C,C)` and `(D,D)` are strict for player 1, and player 1 strictly prefers
`(C,C)` to `(D,D)`. -/
theorem burden_coordination (R S T P δ : ℝ) (hTP : P ≤ T) (hlo : -(P - S) < δ) (hhi : δ < R - T) :
    T < R - δ ∧ S - δ < P ∧ P < R - δ := ⟨by linarith, by linarith, by linarith⟩

/-- Proposition 7.2(c) (prop:classify): for `R - T < δ < R - P`, `D` is strictly dominant for the burdened
player and the burdened player strictly prefers `(C,C)` to `(D,D)`. -/
theorem burden_dilemma (R S T P δ : ℝ) (hRT : T < R) (hSP : S < P) (hlo : R - T < δ) (hhi : δ < R - P) :
    R - δ < T ∧ S - δ < P ∧ P < R - δ := ⟨by linarith, by linarith, by linarith⟩

/-- Proposition 7.2(d) (prop:classify): the joint payoff of `(C,C)` exceeds that of `(D,D)` iff
`δ < 2 (R - P)`. -/
theorem burden_joint_surplus (R P δ : ℝ) : 2 * P < (R - δ) + R ↔ δ < 2 * (R - P) := by
  constructor <;> intro h <;> linarith

/-- Proposition 7.2(e) (prop:classify): the dilemma window `(R - T, R - P)` is nonempty iff `P < T`. -/
theorem dilemma_window_nonempty_iff (R T P : ℝ) :
    (∃ δ : ℝ, R - T < δ ∧ δ < R - P) ↔ P < T := by
  constructor
  · rintro ⟨δ, h1, h2⟩; linarith
  · intro h; exact ⟨(R - T + (R - P)) / 2, by linarith, by linarith⟩

/-- Theorem 7.5(a) (thm:collective). Names: `a` is the paper's provision point `h`, `b` the member gain `g`,
`x` a contribution `c_j`, `s` the others' total. With `a > 0`, no member gains by
contributing `y ≥ 0` alone (payoff relative to `P`: `b·[a ≤ y] - y`) iff `b ≤ a`. -/
theorem zero_profile_ne_iff (a b : ℝ) (ha : 0 < a) :
    (∀ y : ℝ, 0 ≤ y → (if a ≤ y then b else 0) - y ≤ 0) ↔ b ≤ a := by
  constructor
  · intro h
    have := h a ha.le
    simpa using this
  · intro hb y hy
    split_ifs with hay
    · linarith
    · linarith

/-- Theorem 7.5(b) (thm:collective): a member contributing `x ≥ 0` when the others contribute `s`, with
`s + x = a`, has no profitable deviation `y ≥ 0` iff `x ≤ b` (for `b > 0`; `x ≥ 0` is not needed). -/
theorem exact_profile_ne_iff (a b x s : ℝ) (hb : 0 < b) (hsum : s + x = a) :
    (∀ y : ℝ, 0 ≤ y → (if a ≤ s + y then b else 0) - y ≤ b - x) ↔ x ≤ b := by
  constructor
  · intro h
    have h0 := h 0 le_rfl
    by_cases hs : a ≤ s
    · linarith
    · simp only [add_zero, hs, ite_false] at h0; linarith
  · intro hxb y hy
    split_ifs with hay
    · linarith
    · linarith

/-- Theorem 7.5(c) (thm:collective): below the provision point, a member with `x > 0` gains by
contributing `0`. -/
theorem undershoot_not_ne (a b x s : ℝ) (hx : 0 < x) (h : s + x < a) :
    (if a ≤ s + x then b else 0) - x < (if a ≤ s + 0 then b else 0) - 0 := by
  have h1 : ¬ a ≤ s + x := not_le.mpr h
  have h2 : ¬ a ≤ s + 0 := by intro h'; linarith
  simp only [h1, h2, ite_false]; linarith

/-- Theorem 7.5(c) (thm:collective): above the provision point, a member with `x > 0` has a profitable
deviation `y ≥ 0`. -/
theorem overshoot_not_ne (a b x s : ℝ) (hx : 0 < x) (h : a < s + x) :
    ∃ y : ℝ, 0 ≤ y ∧ (if a ≤ s + x then b else 0) - x < (if a ≤ s + y then b else 0) - y := by
  refine ⟨max 0 (a - s), le_max_left _ _, ?_⟩
  have h1 : a ≤ s + x := h.le
  have h2 : a ≤ s + max 0 (a - s) := by
    have := le_max_right 0 (a - s); linarith
  simp only [h1, h2, ite_true]
  have : max 0 (a - s) < x := max_lt hx (by linarith)
  linarith

/-- Theorem 7.5(d) (thm:collective): the equal split `a / n` leaves each member strictly above `P` iff
`a < n (R - P)`. -/
theorem equal_split_improves_iff (R P a : ℝ) (n : ℕ) (hn : 0 < n) :
    P < R - a / n ↔ a < n * (R - P) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [lt_sub_iff_add_lt, ← lt_sub_iff_add_lt', div_lt_iff₀ hn']
  constructor <;> intro h <;> linarith


end InstitutionalGames

#print axioms InstitutionalGames.uniform_cost_preserves_comparison
#print axioms InstitutionalGames.coopTax_D_strictly_dominant_iff
#print axioms InstitutionalGames.asym_D_strictly_dominant_iff
#print axioms InstitutionalGames.asym_coop_best_response_iff
#print axioms InstitutionalGames.asym_threshold_lt_one_iff
#print axioms InstitutionalGames.asym_threshold_mono
#print axioms InstitutionalGames.legibility_one_step
#print axioms InstitutionalGames.legibility_factor_mem
#print axioms InstitutionalGames.legibility_factor_strictMono
#print axioms InstitutionalGames.geometric_closed_form
#print axioms InstitutionalGames.geometric_tendsto_zero
#print axioms InstitutionalGames.ratio_tendsto_zero
#print axioms InstitutionalGames.projection_shift_invariant
#print axioms InstitutionalGames.gifted_rule_forced
#print axioms InstitutionalGames.accommodation_rule_forced
#print axioms InstitutionalGames.masking_strip_denied
#print axioms InstitutionalGames.diagonal_in_strip
#print axioms InstitutionalGames.burden_C_dominant
#print axioms InstitutionalGames.burden_coordination
#print axioms InstitutionalGames.burden_dilemma
#print axioms InstitutionalGames.burden_joint_surplus
#print axioms InstitutionalGames.dilemma_window_nonempty_iff
#print axioms InstitutionalGames.zero_profile_ne_iff
#print axioms InstitutionalGames.exact_profile_ne_iff
#print axioms InstitutionalGames.undershoot_not_ne
#print axioms InstitutionalGames.overshoot_not_ne
#print axioms InstitutionalGames.equal_split_improves_iff
