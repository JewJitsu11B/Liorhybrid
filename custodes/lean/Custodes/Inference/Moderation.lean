import Custodes.Inference.KanBounds
import Mathlib.Data.Fin.VecNotation

/-! # Certified inference: moderation (family F4)

A *moderator* splits the observations into strata. Each stratum `m` carries its own Lawvere data
`(M_m, i_m, f_m)` on a common space `X` of exposures, and with them the Kan bounds `L_m x` and `U_m x` of
`KanBounds`. Two kinds of claim are certified.

* **Conditional effect** (`Q.mod_conditional`): the verdict of one stratum against a threshold `τ`, which is
  `diagnose` of `KanBounds` with its `diagnose_accept_iff`, `diagnose_reject_iff` and
  `diagnose_ambiguous_iff` reused unchanged. Equality at `τ` abstains.
* **Interaction contrast** (`Q.mod_contrast`): "the effect at `x` in stratum 1 exceeds the effect in
  stratum 2 by more than `τ`". Values are in `ℝ≥0∞`, so the contrast is written without truncated
  subtraction: accept iff `U₂ x + τ < L₁ x`, reject iff `U₁ x < L₂ x + τ`, abstain otherwise. Strict
  inequalities only, so a bound exactly at the threshold abstains (the tie rule of `KanBounds`).

Proved, for arbitrary Lawvere spaces and data:

* `contrast_accept_sound`, `contrast_reject_sound`: an accept (reject) holds for every pair of admissible
  extensions, one per stratum.
* `contrast_accept_iff`, `contrast_reject_iff`, `contrast_abstain_iff`, `contrast_inconsistent_iff`: on each
  side the verdict is exactly what holds across all pairs; abstention means both answers are realised by
  admissible pairs; a verdict is never vacuous (it requires an admissible extension in each stratum).
* `contrast_persists`: a certified contrast survives further observations in either stratum.

Scope. The two strata are independent extension problems: the pair `(g₁, g₂)` ranges over the product of
the two sets of admissible extensions, so the contrast band is the product of the two bands and is sharp
only under that independence. A contrast certificate is not a causal claim about the moderator; it bounds
effect differences under the stated data only.

The second half (namespace `Custodes.Moderation`) is the certificate layer: finite spaces `Fin n` with
rational distances (or `∞`), rational observations and threshold, and Boolean checkers the kernel evaluates
(`decide +kernel`). Their soundness theorems state the exact values of the four bounds and the verdict for
every Lawvere metric whose distances are the stated ones, and that such a metric exists.
-/

namespace Custodes.Inference

open ENNReal

/-- The interaction-contrast verdict for "the effect at `x` in stratum 1 exceeds the effect in stratum 2
by more than `τ`". Inconsistent data in either stratum get no verdict. -/
noncomputable def contrast {X A B : Type*} (M₁ : Lawvere X) (i₁ : A → X) (f₁ : A → ℝ≥0∞)
    (M₂ : Lawvere X) (i₂ : B → X) (f₂ : B → ℝ≥0∞) (x : X) (τ : ℝ≥0∞) : Diagnosis := by
  classical
  exact if Consistent M₁ i₁ f₁ ∧ Consistent M₂ i₂ f₂ then
      (if U M₂ i₂ f₂ x + τ < L M₁ i₁ f₁ x then .accept
       else if U M₁ i₁ f₁ x < L M₂ i₂ f₂ x + τ then .reject else .ambiguous)
    else .inconsistent

section Contrast

variable {X A B : Type*} {M₁ M₂ : Lawvere X} {i₁ : A → X} {i₂ : B → X} {f₁ : A → ℝ≥0∞}
  {f₂ : B → ℝ≥0∞} {x : X} {τ : ℝ≥0∞}

/-- **Contrast, accept is sound.** Every pair of admissible extensions has `g₂ x + τ < g₁ x`. -/
theorem contrast_accept_sound (h : contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ = .accept) :
    ∀ g₁ g₂, Admissible M₁ i₁ f₁ g₁ → Admissible M₂ i₂ f₂ g₂ → g₂ x + τ < g₁ x := by
  classical
  intro g₁ g₂ hg₁ hg₂
  unfold contrast at h
  split_ifs at h with hc h1
  calc g₂ x + τ ≤ U M₂ i₂ f₂ x + τ := by gcongr; exact upper_bound hg₂ x
    _ < L M₁ i₁ f₁ x := h1
    _ ≤ g₁ x := lower_bound hg₁ x

/-- **Contrast, reject is sound.** Every pair of admissible extensions has `g₁ x < g₂ x + τ`. -/
theorem contrast_reject_sound (h : contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ = .reject) :
    ∀ g₁ g₂, Admissible M₁ i₁ f₁ g₁ → Admissible M₂ i₂ f₂ g₂ → g₁ x < g₂ x + τ := by
  classical
  intro g₁ g₂ hg₁ hg₂
  unfold contrast at h
  split_ifs at h with hc h1 h2
  calc g₁ x ≤ U M₁ i₁ f₁ x := upper_bound hg₁ x
    _ < L M₂ i₂ f₂ x + τ := h2
    _ ≤ g₂ x + τ := by gcongr; exact lower_bound hg₂ x

/-- **No verdict on inconsistent data.** The contrast reports inconsistency exactly when one of the strata
has no admissible extension. -/
theorem contrast_inconsistent_iff :
    contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ = .inconsistent ↔
      ¬ ((∃ g, Admissible M₁ i₁ f₁ g) ∧ ∃ g, Admissible M₂ i₂ f₂ g) := by
  classical
  rw [exists_admissible_iff f₁, exists_admissible_iff f₂]
  unfold contrast
  by_cases hc : Consistent M₁ i₁ f₁ ∧ Consistent M₂ i₂ f₂
  · rw [if_pos hc]
    simp only [hc, and_self, not_true_eq_false, iff_false]
    split_ifs <;> simp
  · rw [if_neg hc]
    simp only [hc, not_false_eq_true]

lemma consistent_of_ne_inconsistent (h : contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ ≠ .inconsistent) :
    (∃ g, Admissible M₁ i₁ f₁ g) ∧ ∃ g, Admissible M₂ i₂ f₂ g := by
  by_contra hn
  exact h (contrast_inconsistent_iff.2 hn)

/-- **Accept means invariant, and never vacuous.** -/
theorem contrast_accept_iff :
    contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ = .accept ↔
      ((∃ g, Admissible M₁ i₁ f₁ g) ∧ ∃ g, Admissible M₂ i₂ f₂ g) ∧
        ∀ g₁ g₂, Admissible M₁ i₁ f₁ g₁ → Admissible M₂ i₂ f₂ g₂ → g₂ x + τ < g₁ x := by
  classical
  constructor
  · intro h
    exact ⟨consistent_of_ne_inconsistent (by rw [h]; decide), contrast_accept_sound h⟩
  · rintro ⟨⟨⟨g₁, h₁⟩, ⟨g₂, h₂⟩⟩, h⟩
    have hc : Consistent M₁ i₁ f₁ ∧ Consistent M₂ i₂ f₂ :=
      ⟨(exists_admissible_iff f₁).1 ⟨g₁, h₁⟩, (exists_admissible_iff f₂).1 ⟨g₂, h₂⟩⟩
    have hlt := h _ _ (lower_admissible hc.1) (upper_admissible hc.2)
    unfold contrast
    rw [if_pos hc, if_pos hlt]

/-- **Reject means invariant, and never vacuous.** -/
theorem contrast_reject_iff :
    contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ = .reject ↔
      ((∃ g, Admissible M₁ i₁ f₁ g) ∧ ∃ g, Admissible M₂ i₂ f₂ g) ∧
        ∀ g₁ g₂, Admissible M₁ i₁ f₁ g₁ → Admissible M₂ i₂ f₂ g₂ → g₁ x < g₂ x + τ := by
  classical
  constructor
  · intro h
    exact ⟨consistent_of_ne_inconsistent (by rw [h]; decide), contrast_reject_sound h⟩
  · rintro ⟨⟨⟨g₁, h₁⟩, ⟨g₂, h₂⟩⟩, h⟩
    have hc : Consistent M₁ i₁ f₁ ∧ Consistent M₂ i₂ f₂ :=
      ⟨(exists_admissible_iff f₁).1 ⟨g₁, h₁⟩, (exists_admissible_iff f₂).1 ⟨g₂, h₂⟩⟩
    have hlt := h _ _ (upper_admissible hc.1) (lower_admissible hc.2)
    -- the accept branch is impossible: it would give `U₁ < L₂ + τ ≤ U₂ + τ < L₁ ≤ U₁`
    have hna : ¬ U M₂ i₂ f₂ x + τ < L M₁ i₁ f₁ x := fun ha => by
      have e1 : L M₁ i₁ f₁ x ≤ U M₁ i₁ f₁ x := lower_bound (upper_admissible hc.1) x
      have e2 : L M₂ i₂ f₂ x + τ ≤ U M₂ i₂ f₂ x + τ := by
        gcongr; exact lower_bound (upper_admissible hc.2) x
      exact lt_irrefl _ (((hlt.trans_le e2).trans ha).trans_le e1)
    unfold contrast
    rw [if_pos hc, if_neg hna, if_pos hlt]

/-- **Abstain means not invariant.** On consistent data the contrast abstains exactly when some admissible
pair has `g₁ x ≤ g₂ x + τ` and some admissible pair has `g₂ x + τ ≤ g₁ x`. -/
theorem contrast_abstain_iff :
    contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ = .ambiguous ↔
      (∃ g₁ g₂, Admissible M₁ i₁ f₁ g₁ ∧ Admissible M₂ i₂ f₂ g₂ ∧ g₁ x ≤ g₂ x + τ) ∧
        (∃ g₁ g₂, Admissible M₁ i₁ f₁ g₁ ∧ Admissible M₂ i₂ f₂ g₂ ∧ g₂ x + τ ≤ g₁ x) := by
  classical
  constructor
  · intro h
    unfold contrast at h
    split_ifs at h with hc h1 h2
    exact ⟨⟨_, _, lower_admissible hc.1, upper_admissible hc.2, not_lt.1 h1⟩,
      ⟨_, _, upper_admissible hc.1, lower_admissible hc.2, not_lt.1 h2⟩⟩
  · rintro ⟨⟨g₁, g₂, a₁, a₂, e₁⟩, ⟨g₁', g₂', b₁, b₂, e₂⟩⟩
    cases hd : contrast M₁ i₁ f₁ M₂ i₂ f₂ x τ with
    | accept => exact absurd e₁ (not_le.2 (contrast_accept_sound hd g₁ g₂ a₁ a₂))
    | reject => exact absurd e₂ (not_le.2 (contrast_reject_sound hd g₁' g₂' b₁ b₂))
    | ambiguous => rfl
    | inconsistent => exact absurd ⟨⟨g₁, a₁⟩, ⟨g₂, a₂⟩⟩ (contrast_inconsistent_iff.1 hd)

/-- **A certified contrast persists.** Further observations in either stratum (through `j₁`, `j₂`) keep a
strict contrast `U₂ x + τ < L₁ x`, because they can only narrow both bands. -/
theorem contrast_persists {A' B' : Type*} {i₁' : A' → X} {i₂' : B' → X} {f₁' : A' → ℝ≥0∞}
    {f₂' : B' → ℝ≥0∞} (j₁ : A → A') (j₂ : B → B') (hi₁ : ∀ a, i₁' (j₁ a) = i₁ a)
    (hf₁ : ∀ a, f₁' (j₁ a) = f₁ a) (hi₂ : ∀ b, i₂' (j₂ b) = i₂ b) (hf₂ : ∀ b, f₂' (j₂ b) = f₂ b)
    (h : U M₂ i₂ f₂ x + τ < L M₁ i₁ f₁ x) : U M₂ i₂' f₂' x + τ < L M₁ i₁' f₁' x :=
  calc U M₂ i₂' f₂' x + τ ≤ U M₂ i₂ f₂ x + τ := by gcongr; exact (narrow j₂ hi₂ hf₂ x).2
    _ < L M₁ i₁ f₁ x := h
    _ ≤ L M₁ i₁' f₁' x := (narrow j₁ hi₁ hf₁ x).1

end Contrast

end Custodes.Inference

/-! ## Certificate layer: finite spaces with rational data -/

namespace Custodes.Moderation

open ENNReal
open Custodes.Inference (Lawvere Admissible Consistent U L Diagnosis Verdict diagnose contrast
  lower_bound upper_bound lower_admissible upper_admissible)

/-! ### `[0, ∞]` with rational finite part: `none` is `∞` -/

/-- The value in `[0, ∞]` of an extended rational. -/
noncomputable def xtoE : Option ℚ → ℝ≥0∞
  | none => ⊤
  | some q => ENNReal.ofReal (q : ℝ)

/-- Nonnegative (or `∞`). -/
def xnn : Option ℚ → Bool
  | none => true
  | some q => decide (0 ≤ q)

/-- Addition, `∞` absorbing. -/
def xadd : Option ℚ → Option ℚ → Option ℚ
  | some a, some b => some (a + b)
  | _, _ => none

def xlt : Option ℚ → Option ℚ → Bool
  | some a, some b => decide (a < b)
  | some _, none => true
  | none, _ => false

def xle : Option ℚ → Option ℚ → Bool
  | some a, some b => decide (a ≤ b)
  | _, none => true
  | none, some _ => false

/-- Truncated subtraction of an extended distance from a rational value: `f ⊖ ∞ = 0`. -/
def xsub (f : ℚ) : Option ℚ → ℚ
  | none => 0
  | some d => max (f - d) 0

lemma xsub_nonneg (f : ℚ) (d : Option ℚ) : 0 ≤ xsub f d := by
  cases d with
  | none => exact le_rfl
  | some d => exact le_max_right _ _

lemma xnn_some {q : ℚ} (h : 0 ≤ q) : xnn (some q) = true := by simp [xnn, h]

lemma of_xnn_some {q : ℚ} (h : xnn (some q) = true) : 0 ≤ q := by simpa [xnn] using h

lemma xadd_nn {a b : Option ℚ} (ha : xnn a = true) (hb : xnn b = true) : xnn (xadd a b) = true := by
  cases a <;> cases b <;> simp_all [xadd, xnn]
  exact add_nonneg ha hb

lemma xtoE_add {a b : Option ℚ} (ha : xnn a = true) (hb : xnn b = true) :
    xtoE (xadd a b) = xtoE a + xtoE b := by
  cases a with
  | none => cases b <;> simp [xadd, xtoE]
  | some a =>
    cases b with
    | none => simp [xadd, xtoE]
    | some b =>
      have ha' : (0 : ℝ) ≤ a := by exact_mod_cast of_xnn_some ha
      have hb' : (0 : ℝ) ≤ b := by exact_mod_cast of_xnn_some hb
      simp only [xadd, xtoE, Rat.cast_add]
      exact ENNReal.ofReal_add ha' hb'

lemma xlt_iff {a b : Option ℚ} (ha : xnn a = true) : xlt a b = true ↔ xtoE a < xtoE b := by
  cases a with
  | none => cases b <;> simp [xlt, xtoE]
  | some a =>
    cases b with
    | none => simp [xlt, xtoE]
    | some b =>
      have ha' : (0 : ℝ) ≤ a := by exact_mod_cast of_xnn_some ha
      simp only [xlt, xtoE, decide_eq_true_eq, ENNReal.ofReal_lt_ofReal_iff_of_nonneg ha', Rat.cast_lt]

lemma xle_iff {a b : Option ℚ} (hb : xnn b = true) : xle a b = true ↔ xtoE a ≤ xtoE b := by
  cases b with
  | none => cases a <;> simp [xle, xtoE]
  | some b =>
    have hb' : (0 : ℝ) ≤ b := by exact_mod_cast of_xnn_some hb
    cases a with
    | none => simp [xle, xtoE]
    | some a => simp only [xle, xtoE, decide_eq_true_eq, ENNReal.ofReal_le_ofReal_iff hb', Rat.cast_le]

lemma ofReal_max_zero (r : ℝ) : ENNReal.ofReal (max r 0) = ENNReal.ofReal r := by
  rcases le_total r 0 with h | h
  · rw [max_eq_right h, ENNReal.ofReal_zero, ENNReal.ofReal_of_nonpos h]
  · rw [max_eq_left h]

lemma xtoE_sub {f : ℚ} {d : Option ℚ} (hd : xnn d = true) :
    ENNReal.ofReal (f : ℝ) - xtoE d = ENNReal.ofReal (xsub f d : ℝ) := by
  cases d with
  | none => simp [xtoE, xsub]
  | some d =>
    have hd' : (0 : ℝ) ≤ d := by exact_mod_cast of_xnn_some hd
    simp only [xtoE, xsub, Rat.cast_max, Rat.cast_sub, Rat.cast_zero]
    rw [ofReal_max_zero, ENNReal.ofReal_sub _ hd']

/-! ### One stratum -/

/-- One stratum of certificate data: `n` points with distances `d` (`none` is `∞`), and `k` observations,
the value `val a` observed at the point `pt a`. -/
structure Stratum (n : ℕ) where
  d : Fin n → Fin n → Option ℚ
  k : ℕ
  pt : Fin k → Fin n
  val : Fin k → ℚ

namespace Stratum

variable {n : ℕ} (S : Stratum n)

/-- The distances form a Lawvere metric (zero diagonal, nonnegative, triangle in `[0, ∞]`) and the
observed values are nonnegative. -/
def ok : Bool :=
  decide (∀ x : Fin n, S.d x x = some 0) && decide (∀ x y : Fin n, xnn (S.d x y) = true) &&
    decide (∀ x y z : Fin n, xle (S.d x z) (xadd (S.d x y) (S.d y z)) = true) &&
    decide (∀ a : Fin S.k, 0 ≤ S.val a)

/-- The observed data are consistent: `val a ≤ val b + d (pt b) (pt a)` for every pair. -/
def consistentQ : Bool :=
  decide (∀ a b : Fin S.k, xle (some (S.val a)) (xadd (some (S.val b)) (S.d (S.pt b) (S.pt a))) = true)

/-- The term of the lower bound at `x` contributed by observation `a`. -/
def low (x : Fin n) (a : Fin S.k) : ℚ := xsub (S.val a) (S.d x (S.pt a))

/-- The term of the upper bound at `x` contributed by observation `a`. -/
def up (x : Fin n) (a : Fin S.k) : Option ℚ := xadd (some (S.val a)) (S.d (S.pt a) x)

/-- `l` is the lower bound at `x`: attained by some observation and above every term. -/
def lowerIs (x : Fin n) (l : ℚ) : Bool :=
  decide (∃ a : Fin S.k, S.low x a = l) && decide (∀ a : Fin S.k, S.low x a ≤ l)

/-- `u` is the upper bound at `x`: attained by some observation and below every term. -/
def upperIs (x : Fin n) (u : Option ℚ) : Bool :=
  decide (∃ a : Fin S.k, S.up x a = u) && decide (∀ a : Fin S.k, xle u (S.up x a) = true)

/-- The observed values in `[0, ∞]`. -/
noncomputable def F (a : Fin S.k) : ℝ≥0∞ := ENNReal.ofReal (S.val a : ℝ)

/-- `M` is a Lawvere metric whose distances are the stated ones. -/
def Realizes (M : Lawvere (Fin n)) : Prop := ∀ x y, M.d x y = xtoE (S.d x y)

lemma ok_parts {S : Stratum n} (h : S.ok = true) :
    (∀ x : Fin n, S.d x x = some 0) ∧ (∀ x y : Fin n, xnn (S.d x y) = true) ∧
      (∀ x y z : Fin n, xle (S.d x z) (xadd (S.d x y) (S.d y z)) = true) ∧ ∀ a : Fin S.k, 0 ≤ S.val a := by
  simp only [ok, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

/-- The Lawvere metric of a checked stratum. -/
noncomputable def lawvere {S : Stratum n} (h : S.ok = true) : Lawvere (Fin n) where
  d x y := xtoE (S.d x y)
  refl x := by simp [(ok_parts h).1 x, xtoE]
  tri x y z := by
    have hp := ok_parts h
    rw [← xtoE_add (hp.2.1 x y) (hp.2.1 y z)]
    exact (xle_iff (xadd_nn (hp.2.1 x y) (hp.2.1 y z))).1 (hp.2.2.1 x y z)

theorem exists_realizes {S : Stratum n} (h : S.ok = true) : ∃ M, S.Realizes M :=
  ⟨lawvere h, fun _ _ => rfl⟩

lemma up_nn {S : Stratum n} (h : S.ok = true) (x : Fin n) (a : Fin S.k) : xnn (S.up x a) = true :=
  xadd_nn (xnn_some ((ok_parts h).2.2.2 a)) ((ok_parts h).2.1 _ _)

lemma low_term {S : Stratum n} (h : S.ok = true) {M : Lawvere (Fin n)} (hM : S.Realizes M) (x : Fin n)
    (a : Fin S.k) : S.F a - M.d x (S.pt a) = ENNReal.ofReal (S.low x a : ℝ) := by
  rw [hM, F, low, xtoE_sub ((ok_parts h).2.1 _ _)]

lemma up_term {S : Stratum n} (h : S.ok = true) {M : Lawvere (Fin n)} (hM : S.Realizes M) (x : Fin n)
    (a : Fin S.k) : S.F a + M.d (S.pt a) x = xtoE (S.up x a) := by
  rw [hM, F, up, xtoE_add (xnn_some ((ok_parts h).2.2.2 a)) ((ok_parts h).2.1 _ _)]
  rfl

theorem consistent_sound {S : Stratum n} (h : S.ok = true) (hc : S.consistentQ = true)
    {M : Lawvere (Fin n)} (hM : S.Realizes M) : Consistent M S.pt S.F := by
  intro a b
  simp only [consistentQ, decide_eq_true_eq] at hc
  have := (xle_iff (up_nn h (S.pt a) b)).1 (hc a b)
  rw [up_term h hM (S.pt a) b]
  exact this

theorem lowerIs_sound {S : Stratum n} (h : S.ok = true) {x : Fin n} {l : ℚ} (hl : S.lowerIs x l = true)
    {M : Lawvere (Fin n)} (hM : S.Realizes M) : L M S.pt S.F x = ENNReal.ofReal (l : ℝ) := by
  simp only [lowerIs, Bool.and_eq_true, decide_eq_true_eq] at hl
  obtain ⟨⟨a, ha⟩, hle⟩ := hl
  apply le_antisymm
  · refine iSup_le fun b => ?_
    rw [low_term h hM]
    exact ENNReal.ofReal_le_ofReal (by exact_mod_cast hle b)
  · refine le_iSup_of_le a ?_
    rw [low_term h hM, ha]

theorem upperIs_sound {S : Stratum n} (h : S.ok = true) {x : Fin n} {u : Option ℚ}
    (hu : S.upperIs x u = true) {M : Lawvere (Fin n)} (hM : S.Realizes M) :
    U M S.pt S.F x = xtoE u := by
  simp only [upperIs, Bool.and_eq_true, decide_eq_true_eq] at hu
  obtain ⟨⟨a, ha⟩, hle⟩ := hu
  apply le_antisymm
  · refine iInf_le_of_le a ?_
    rw [up_term h hM, ha]
  · refine le_iInf fun b => ?_
    rw [up_term h hM]
    exact (xle_iff (up_nn h x b)).1 (hle b)

lemma lowerIs_nonneg {S : Stratum n} {x : Fin n} {l : ℚ} (hl : S.lowerIs x l = true) : 0 ≤ l := by
  simp only [lowerIs, Bool.and_eq_true, decide_eq_true_eq] at hl
  obtain ⟨⟨a, ha⟩, -⟩ := hl
  rw [← ha]
  exact xsub_nonneg _ _

lemma upperIs_nn {S : Stratum n} (h : S.ok = true) {x : Fin n} {u : Option ℚ}
    (hu : S.upperIs x u = true) : xnn u = true := by
  simp only [upperIs, Bool.and_eq_true, decide_eq_true_eq] at hu
  obtain ⟨⟨a, ha⟩, -⟩ := hu
  rw [← ha]
  exact up_nn h x a

end Stratum

/-! ### Verdicts computed from exact bounds -/

/-- The diagnosis of a verdict, as `KanBounds.diagnose` reports it. -/
def toDiag : Verdict → Diagnosis
  | .accept => .accept
  | .reject => .reject
  | .abstain => .ambiguous

/-- The conditional-effect verdict from exact bounds `l`, `u`: accept iff `τ < l`, reject iff `u < τ`. -/
def condQ (l : ℚ) (u : Option ℚ) (τ : ℚ) : Verdict :=
  if τ < l then .accept else if xlt u (some τ) = true then .reject else .abstain

/-- The contrast verdict from exact bounds: accept iff `u₂ + τ < l₁`, reject iff `u₁ < l₂ + τ`. -/
def contrastQ (l₁ : ℚ) (u₁ : Option ℚ) (l₂ : ℚ) (u₂ : Option ℚ) (τ : ℚ) : Diagnosis :=
  if xlt (xadd u₂ (some τ)) (some l₁) = true then .accept
  else if xlt u₁ (some (l₂ + τ)) = true then .reject else .ambiguous

lemma decide_condQ {l τ : ℚ} {u : Option ℚ} (hτ : 0 ≤ τ) (hu : xnn u = true) :
    Inference.decide (ENNReal.ofReal (l : ℝ)) (xtoE u) (ENNReal.ofReal (τ : ℝ)) = condQ l u τ := by
  have e1 : ENNReal.ofReal (τ : ℝ) < ENNReal.ofReal (l : ℝ) ↔ τ < l :=
    (xlt_iff (a := some τ) (b := some l) (xnn_some hτ)).symm.trans (by simp [xlt])
  have e2 : xtoE u < ENNReal.ofReal (τ : ℝ) ↔ xlt u (some τ) = true :=
    (xlt_iff (b := some τ) hu).symm
  unfold Inference.decide condQ
  by_cases h1 : τ < l
  · rw [if_pos (e1.2 h1), if_pos h1]
  · rw [if_neg (mt e1.1 h1), if_neg h1]
    by_cases h2 : xlt u (some τ) = true
    · rw [if_pos (e2.2 h2), if_pos h2]
    · rw [if_neg (mt e2.1 h2), if_neg h2]

/-! ### Conditional effect: one stratum -/

/-- Checker for `Q.mod_conditional`: the stratum is well formed and consistent, `l` and `u` are its exact
bounds at `x`, and the verdict against `τ ≥ 0` is `v`. -/
def checkCond {n : ℕ} (S : Stratum n) (x : Fin n) (τ l : ℚ) (u : Option ℚ) (v : Diagnosis) : Bool :=
  S.ok && decide (0 ≤ τ) && S.consistentQ && S.lowerIs x l && S.upperIs x u &&
    decide (toDiag (condQ l u τ) = v)

/-- **Conditional effect, certified.** A Lawvere metric with the stated distances exists, and for every
such metric the bounds at `x` are exactly `l` and `u`, and `KanBounds.diagnose` returns `v`
(`diagnose_accept_iff`, `diagnose_reject_iff`, `diagnose_ambiguous_iff` then give its meaning). -/
theorem checkCond_sound {n : ℕ} {S : Stratum n} {x : Fin n} {τ l : ℚ} {u : Option ℚ} {v : Diagnosis}
    (h : checkCond S x τ l u v = true) :
    (∃ M, S.Realizes M) ∧ ∀ M, S.Realizes M →
      L M S.pt S.F x = ENNReal.ofReal (l : ℝ) ∧ U M S.pt S.F x = xtoE u ∧
        diagnose M S.pt S.F x (ENNReal.ofReal (τ : ℝ)) = v := by
  classical
  simp only [checkCond, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hok, hτ⟩, hc⟩, hl⟩, hu⟩, hv⟩ := h
  refine ⟨Stratum.exists_realizes hok, fun M hM => ?_⟩
  have hL := Stratum.lowerIs_sound hok hl hM
  have hU := Stratum.upperIs_sound hok hu hM
  refine ⟨hL, hU, ?_⟩
  unfold Inference.diagnose
  rw [if_pos (Stratum.consistent_sound hok hc hM), hL, hU, decide_condQ hτ (Stratum.upperIs_nn hok hu)]
  rw [← hv]
  cases condQ l u τ <;> rfl

/-! ### Interaction contrast: two strata -/

/-- Checker for `Q.mod_contrast`: both strata are well formed and consistent, `l₁ u₁ l₂ u₂` are their exact
bounds at `x`, and the contrast verdict against `τ ≥ 0` is `v`. -/
def checkContrast {n : ℕ} (S₁ S₂ : Stratum n) (x : Fin n) (τ l₁ : ℚ) (u₁ : Option ℚ) (l₂ : ℚ)
    (u₂ : Option ℚ) (v : Diagnosis) : Bool :=
  S₁.ok && S₂.ok && decide (0 ≤ τ) && S₁.consistentQ && S₂.consistentQ && S₁.lowerIs x l₁ &&
    S₁.upperIs x u₁ && S₂.lowerIs x l₂ && S₂.upperIs x u₂ && decide (contrastQ l₁ u₁ l₂ u₂ τ = v)

/-- **Interaction contrast, certified.** Lawvere metrics with the stated distances exist for both strata,
and for every such pair the four bounds at `x` are exactly `l₁ u₁ l₂ u₂` and `contrast` returns `v`
(`contrast_accept_iff`, `contrast_reject_iff`, `contrast_abstain_iff` then give its meaning). -/
theorem checkContrast_sound {n : ℕ} {S₁ S₂ : Stratum n} {x : Fin n} {τ l₁ l₂ : ℚ} {u₁ u₂ : Option ℚ}
    {v : Diagnosis} (h : checkContrast S₁ S₂ x τ l₁ u₁ l₂ u₂ v = true) :
    (∃ M, S₁.Realizes M) ∧ (∃ M, S₂.Realizes M) ∧ ∀ M₁ M₂, S₁.Realizes M₁ → S₂.Realizes M₂ →
      L M₁ S₁.pt S₁.F x = ENNReal.ofReal (l₁ : ℝ) ∧ U M₁ S₁.pt S₁.F x = xtoE u₁ ∧
        L M₂ S₂.pt S₂.F x = ENNReal.ofReal (l₂ : ℝ) ∧ U M₂ S₂.pt S₂.F x = xtoE u₂ ∧
          contrast M₁ S₁.pt S₁.F M₂ S₂.pt S₂.F x (ENNReal.ofReal (τ : ℝ)) = v := by
  classical
  simp only [checkContrast, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hok₁, hok₂⟩, hτ⟩, hc₁⟩, hc₂⟩, hl₁⟩, hu₁⟩, hl₂⟩, hu₂⟩, hv⟩ := h
  refine ⟨Stratum.exists_realizes hok₁, Stratum.exists_realizes hok₂, fun M₁ M₂ hM₁ hM₂ => ?_⟩
  have hL₁ := Stratum.lowerIs_sound hok₁ hl₁ hM₁
  have hU₁ := Stratum.upperIs_sound hok₁ hu₁ hM₁
  have hL₂ := Stratum.lowerIs_sound hok₂ hl₂ hM₂
  have hU₂ := Stratum.upperIs_sound hok₂ hu₂ hM₂
  refine ⟨hL₁, hU₁, hL₂, hU₂, ?_⟩
  have nu₁ := Stratum.upperIs_nn hok₁ hu₁
  have nu₂ := Stratum.upperIs_nn hok₂ hu₂
  have nl₂ := Stratum.lowerIs_nonneg hl₂
  have e1 : xtoE u₂ + ENNReal.ofReal (τ : ℝ) < ENNReal.ofReal (l₁ : ℝ) ↔
      xlt (xadd u₂ (some τ)) (some l₁) = true := by
    rw [xlt_iff (xadd_nn nu₂ (xnn_some hτ)), xtoE_add nu₂ (xnn_some hτ)]
    rfl
  have e2 : xtoE u₁ < ENNReal.ofReal (l₂ : ℝ) + ENNReal.ofReal (τ : ℝ) ↔
      xlt u₁ (some (l₂ + τ)) = true := by
    have hs : ENNReal.ofReal (l₂ : ℝ) + ENNReal.ofReal (τ : ℝ) = xtoE (some (l₂ + τ)) :=
      (xtoE_add (a := some l₂) (b := some τ) (xnn_some nl₂) (xnn_some hτ)).symm
    rw [hs, xlt_iff nu₁]
  unfold contrast
  rw [if_pos ⟨Stratum.consistent_sound hok₁ hc₁ hM₁, Stratum.consistent_sound hok₂ hc₂ hM₂⟩,
    hL₁, hU₁, hL₂, hU₂, ← hv]
  unfold contrastQ
  by_cases h1 : xlt (xadd u₂ (some τ)) (some l₁) = true
  · rw [if_pos (e1.2 h1), if_pos h1]
  · rw [if_neg (mt e1.1 h1), if_neg h1]
    by_cases h2 : xlt u₁ (some (l₂ + τ)) = true
    · rw [if_pos (e2.2 h2), if_pos h2]
    · rw [if_neg (mt e2.1 h2), if_neg h2]

/-! ### Examples and planted faults

Exposure levels `0, 1, 2` on a line, `d u v = |u - v|`; the response is observed at the two ends and the
query point is the middle, `x = 1`. Stratum 1 observes `4` and `6`, so `g₁ 1 ∈ [5, 5]`; stratum 2 observes `1`
and `2`, so `g₂ 1 ∈ [1, 2]`. -/

section Examples

private def line : Fin 3 → Fin 3 → Option ℚ := ![![some 0, some 1, some 2], ![some 1, some 0, some 1],
  ![some 2, some 1, some 0]]
private def s₁ : Stratum 3 := { d := line, k := 2, pt := ![0, 2], val := ![4, 6] }
private def s₂ : Stratum 3 := { d := line, k := 2, pt := ![0, 2], val := ![1, 2] }

-- conditional effects: accept, reject, abstain, and equality at the threshold abstains
example : checkCond s₁ 1 4 5 (some 5) .accept = true := by decide +kernel
example : checkCond s₂ 1 3 1 (some 2) .reject = true := by decide +kernel
example : checkCond s₂ 1 (3/2) 1 (some 2) .ambiguous = true := by decide +kernel
example : checkCond s₂ 1 2 1 (some 2) .ambiguous = true := by decide +kernel
-- contrast: 2 + 2 < 5 accepts; with τ = 3, 2 + 3 = 5 is a tie and abstains; τ = 5: 5 < 1 + 5 rejects
example : checkContrast s₁ s₂ 1 2 5 (some 5) 1 (some 2) .accept = true := by decide +kernel
example : checkContrast s₁ s₂ 1 3 5 (some 5) 1 (some 2) .ambiguous = true := by decide +kernel
example : checkContrast s₁ s₂ 1 5 5 (some 5) 1 (some 2) .reject = true := by decide +kernel

-- planted faults, each refused
-- verdict flipped from ABSTAIN to ACCEPT at the tie
example : checkContrast s₁ s₂ 1 3 5 (some 5) 1 (some 2) .accept = false := by decide +kernel
-- the conditional tie flipped to ACCEPT
example : checkCond s₂ 1 1 1 (some 2) .accept = false := by decide +kernel
-- a reported bound off by one unit of the denominator
example : checkContrast s₁ s₂ 1 2 5 (some 5) 1 (some 3) .accept = false := by decide +kernel
example : checkCond s₂ 1 3 2 (some 2) .reject = false := by decide +kernel
-- strata swapped (bounds relabelled to match): the claim becomes reject, so accept is refused
example : checkContrast s₂ s₁ 1 2 1 (some 2) 5 (some 5) .accept = false := by decide +kernel
-- inconsistent data: values 1 and 6 two units apart under a 1-Lipschitz metric
private def bad : Stratum 3 := { d := line, k := 2, pt := ![0, 2], val := ![1, 6] }
example : checkCond bad 1 0 4 (some 2) .ambiguous = false := by decide +kernel
-- a distance table breaking the triangle inequality
private def notMetric : Stratum 3 :=
  { d := ![![some 0, some 1, some 5], ![some 1, some 0, some 1], ![some 5, some 1, some 0]], k := 1,
    pt := ![0], val := ![1] }
example : checkCond notMetric 1 0 0 (some 2) .ambiguous = false := by decide +kernel

end Examples

end Custodes.Moderation
