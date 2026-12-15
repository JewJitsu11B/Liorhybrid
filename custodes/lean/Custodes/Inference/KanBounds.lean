import Mathlib.Data.ENNReal.Operations
import Mathlib.Data.ENNReal.Inv
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! # Certified inference: Kan-extension bounds in a Lawvere metric space

A *Lawvere metric space* is a set `X` with `d : X → X → [0, ∞]` such that `d x x = 0` and
`d x z ≤ d x y + d y z`. Symmetry is not assumed, and infinite distances are allowed. Values live in
`ℝ≥0∞ = [0, ∞]`, whose truncated subtraction `a - b = max (a - b) 0` is Lawvere's `⊖`.

Observations are a family `f : A → [0, ∞]` at points `i : A → X`. An *admissible extension* is a
`g : X → [0, ∞]` that is nonexpansive, `g u ≤ g v + d v u`, and agrees with the observations,
`g (i a) = f a`. The enriched Kan extensions of `f` along `i` are

* `U x = ⨅ a, f a + d (i a) x` (left Kan extension: the coend `∫^a X(i a, x) ⊗ f a`),
* `L x = ⨆ a, f a - d x (i a)` (right Kan extension: the end `∫_a [X(x, i a), f a]`).

Proved here, with no finiteness assumptions on `A` or `X`:

* `ext_bounds`: every admissible extension satisfies `L x ≤ g x ≤ U x`.
* `upper_admissible`, `lower_admissible`: if the data are consistent (`f a ≤ f b + d (i b) (i a)`),
  `U` and `L` are themselves admissible. The bounds are therefore attained and cannot be improved.
* `upper_stable`, `lower_stable`: perturbing the data by at most `ε` moves each bound by at most `ε`.
* `noisy_bounds`: for noisy readings `y` with `f a ≤ y a + ε` and `y a ≤ f a + ε`, the widened bounds
  `Lε x = ⨆ a, y a - ε - d x (i a)` and `Uε x = ⨅ a, y a + ε + d (i a) x` contain every admissible
  extension of every `f` that is compatible with the readings.
* `lan_universal`, `ran_universal`: the universal properties `Nat(Lan f, G) ≅ Nat(f, G ∘ i)` and
  `Nat(G, Ran f) ≅ Nat(G ∘ i, f)`, which in `[0, ∞]` are equivalences of inequalities; `lan_nonexp`,
  `ran_nonexp`: both extensions are nonexpansive for any data.
* `accept_iff`, `reject_iff`, `abstain_iff`: on consistent data the verdict is exactly the conclusion
  that holds across *all* admissible extensions; abstention is everything else.
* `expect_bounds`: weighted averages (expectations over a finite distribution) inherit the bounds.
* `decide_sound`, `abstain_complete`: the rule *accept if `τ < L x`, reject if `U x < τ`, otherwise
  abstain* never accepts or rejects wrongly. It abstains only when the data admit an extension with
  `g x ≤ τ` and another with `τ ≤ g x`.

Not claimed: anything about how a hypothesis was found (abduction). Hypotheses come from an
untrusted producer; only the bounds and the decision are checked. Quantitative stability is a
statement about numbers, not about whether the model is the right one.
-/

namespace Custodes.Inference

open ENNReal

/-- A Lawvere metric on `X`: reflexive and transitive, possibly asymmetric, possibly infinite. -/
structure Lawvere (X : Type*) where
  d : X → X → ℝ≥0∞
  refl : ∀ x, d x x = 0
  tri : ∀ x y z, d x z ≤ d x y + d y z

variable {X A : Type*} (M : Lawvere X) (i : A → X)

/-- `g` is nonexpansive (a `[0,∞]`-enriched functor) and agrees with `f` on the observed points. -/
def Admissible (f : A → ℝ≥0∞) (g : X → ℝ≥0∞) : Prop :=
  (∀ u v, g u ≤ g v + M.d v u) ∧ ∀ a, g (i a) = f a

/-- The data are consistent: some nonexpansive function can take these values. -/
def Consistent (f : A → ℝ≥0∞) : Prop := ∀ a b, f a ≤ f b + M.d (i b) (i a)

/-- Upper envelope: the left Kan extension. -/
noncomputable def U (f : A → ℝ≥0∞) (x : X) : ℝ≥0∞ := ⨅ a, f a + M.d (i a) x

/-- Lower envelope: the right Kan extension. -/
noncomputable def L (f : A → ℝ≥0∞) (x : X) : ℝ≥0∞ := ⨆ a, f a - M.d x (i a)

variable {M i}

theorem upper_bound {f g} (hg : Admissible M i f g) (x : X) : g x ≤ U M i f x :=
  le_iInf fun a => hg.2 a ▸ hg.1 x (i a)

theorem lower_bound {f g} (hg : Admissible M i f g) (x : X) : L M i f x ≤ g x :=
  iSup_le fun a => tsub_le_iff_right.2 (hg.2 a ▸ hg.1 (i a) x)

/-- **Extension bounds.** Every admissible extension lies between the two Kan extensions. -/
theorem ext_bounds {f g} (hg : Admissible M i f g) (x : X) :
    L M i f x ≤ g x ∧ g x ≤ U M i f x :=
  ⟨lower_bound hg x, upper_bound hg x⟩

/-- **Tightness, upper.** On consistent data the left Kan extension is itself admissible. -/
theorem upper_admissible {f} (hf : Consistent M i f) : Admissible M i f (U M i f) := by
  refine ⟨fun u v => ?_, fun b => le_antisymm ?_ ?_⟩
  · rw [U, U, ENNReal.iInf_add]
    refine le_iInf fun a => (iInf_le _ a).trans ?_
    rw [add_assoc]
    exact add_le_add le_rfl (M.tri _ _ _)
  · exact (iInf_le _ b).trans (by rw [M.refl, add_zero])
  · exact le_iInf fun a => hf b a

/-- **Tightness, lower.** On consistent data the right Kan extension is itself admissible. -/
theorem lower_admissible {f} (hf : Consistent M i f) : Admissible M i f (L M i f) := by
  refine ⟨fun u v => ?_, fun b => le_antisymm ?_ ?_⟩
  · refine iSup_le fun a => tsub_le_iff_right.2 ?_
    calc f a ≤ (f a - M.d v (i a)) + M.d v (i a) := le_tsub_add
      _ ≤ (f a - M.d v (i a)) + (M.d v u + M.d u (i a)) := add_le_add le_rfl (M.tri _ _ _)
      _ = (f a - M.d v (i a)) + M.d v u + M.d u (i a) := (add_assoc _ _ _).symm
      _ ≤ L M i f v + M.d v u + M.d u (i a) := by
          gcongr; exact le_iSup (fun a => f a - M.d v (i a)) a
  · exact iSup_le fun a => tsub_le_iff_right.2 (hf a b)
  · exact (le_iSup (fun a => f a - M.d (i b) (i a)) b).trans_eq' (by rw [M.refl, tsub_zero])

/-- **Stability, upper.** If every reading moves by at most `ε` (upward), so does `U`. -/
theorem upper_stable {f f' : A → ℝ≥0∞} {ε : ℝ≥0∞} (h : ∀ a, f a ≤ f' a + ε) (x : X) :
    U M i f x ≤ U M i f' x + ε := by
  rw [U, U, ENNReal.iInf_add]
  refine le_iInf fun a => (iInf_le _ a).trans ?_
  calc f a + M.d (i a) x ≤ f' a + ε + M.d (i a) x := add_le_add (h a) le_rfl
    _ = f' a + M.d (i a) x + ε := add_right_comm _ _ _

/-- **Stability, lower.** If every reading moves by at most `ε` (upward), so does `L`. -/
theorem lower_stable {f f' : A → ℝ≥0∞} {ε : ℝ≥0∞} (h : ∀ a, f a ≤ f' a + ε) (x : X) :
    L M i f x ≤ L M i f' x + ε := by
  refine iSup_le fun a => tsub_le_iff_right.2 ?_
  calc f a ≤ f' a + ε := h a
    _ ≤ (f' a - M.d x (i a)) + M.d x (i a) + ε := add_le_add le_tsub_add le_rfl
    _ = (f' a - M.d x (i a)) + ε + M.d x (i a) := add_right_comm _ _ _
    _ ≤ L M i f' x + ε + M.d x (i a) := by
        gcongr; exact le_iSup (fun a => f' a - M.d x (i a)) a

/-- **Noisy observations.** Readings `y` within `ε` of the true values `f`. The widened envelopes
`Lε ≤ g ≤ Uε` hold for every admissible extension `g` of every such `f`. -/
theorem noisy_bounds {f y : A → ℝ≥0∞} {ε : ℝ≥0∞} (h₁ : ∀ a, f a ≤ y a + ε)
    (h₂ : ∀ a, y a ≤ f a + ε) {g} (hg : Admissible M i f g) (x : X) :
    (⨆ a, y a - ε - M.d x (i a)) ≤ g x ∧ g x ≤ ⨅ a, y a + ε + M.d (i a) x := by
  refine ⟨iSup_le fun a => ?_, le_iInf fun a => ?_⟩
  · rw [tsub_tsub, tsub_le_iff_right]
    calc y a ≤ f a + ε := h₂ a
      _ ≤ g x + M.d x (i a) + ε := add_le_add (hg.2 a ▸ hg.1 (i a) x) le_rfl
      _ = g x + (ε + M.d x (i a)) := by rw [add_assoc, add_comm (M.d x (i a))]
  · calc g x ≤ g (i a) + M.d (i a) x := hg.1 x (i a)
      _ = f a + M.d (i a) x := by rw [hg.2 a]
      _ ≤ y a + ε + M.d (i a) x := add_le_add (h₁ a) le_rfl

/-- The three verdicts of a certified decision. -/
inductive Verdict | accept | reject | abstain
  deriving DecidableEq

/-- Accept if the lower bound clears the threshold, reject if the upper bound is below it,
abstain otherwise. -/
noncomputable def decide (lo hi τ : ℝ≥0∞) : Verdict := by
  classical
  exact if τ < lo then .accept else if hi < τ then .reject else .abstain

/-- **Soundness.** An `accept` (`reject`) means every admissible extension exceeds (falls below)
the threshold at `x`. -/
theorem decide_sound {f g} (hg : Admissible M i f g) (x : X) (τ : ℝ≥0∞) :
    (decide (L M i f x) (U M i f x) τ = .accept → τ < g x) ∧
    (decide (L M i f x) (U M i f x) τ = .reject → g x < τ) := by
  classical
  unfold decide
  refine ⟨fun h => ?_, fun h => ?_⟩
  · split_ifs at h with h1
    exact h1.trans_le (lower_bound hg x)
  · split_ifs at h with h1 h2
    exact (upper_bound hg x).trans_lt h2

/-- **Abstention is honest.** On consistent data, an abstention means the data admit an extension
at or below the threshold at `x` and another at or above it, so no verdict is forced. -/
theorem abstain_complete {f} (hf : Consistent M i f) (x : X) (τ : ℝ≥0∞)
    (h : decide (L M i f x) (U M i f x) τ = .abstain) :
    (∃ g, Admissible M i f g ∧ g x ≤ τ) ∧ (∃ g, Admissible M i f g ∧ τ ≤ g x) := by
  classical
  unfold decide at h
  split_ifs at h with h1 h2
  exact ⟨⟨_, lower_admissible hf, not_lt.1 h1⟩, ⟨_, upper_admissible hf, not_lt.1 h2⟩⟩

/-- `G` is nonexpansive: a `[0,∞]`-enriched functor `X → [0,∞]`. -/
def Nonexp (M : Lawvere X) (G : X → ℝ≥0∞) : Prop := ∀ u v, G u ≤ G v + M.d v u

/-- **Universal property of the left Kan extension.** In `[0,∞]` a natural transformation is an
inequality, so `Nat(Lan f, G) ≅ Nat(f, G ∘ i)` reads: for every nonexpansive `G`,
`G ≤ U` everywhere if and only if `G ∘ i ≤ f`. No consistency assumption is needed. -/
theorem lan_universal (f : A → ℝ≥0∞) {G : X → ℝ≥0∞} (hG : Nonexp M G) :
    (∀ x, G x ≤ U M i f x) ↔ ∀ a, G (i a) ≤ f a := by
  constructor
  · intro h a
    exact (h (i a)).trans ((iInf_le _ a).trans (by rw [M.refl, add_zero]))
  · intro h x
    exact le_iInf fun a => (hG x (i a)).trans (add_le_add (h a) le_rfl)

/-- **Universal property of the right Kan extension.** `Nat(G, Ran f) ≅ Nat(G ∘ i, f)` in
Lawvere's order reads: for every nonexpansive `G`, `L ≤ G` everywhere if and only if `f ≤ G ∘ i`. -/
theorem ran_universal (f : A → ℝ≥0∞) {G : X → ℝ≥0∞} (hG : Nonexp M G) :
    (∀ x, L M i f x ≤ G x) ↔ ∀ a, f a ≤ G (i a) := by
  constructor
  · intro h a
    exact ((le_iSup (fun b => f b - M.d (i a) (i b)) a).trans_eq' (by rw [M.refl, tsub_zero])).trans (h (i a))
  · intro h x
    exact iSup_le fun a => tsub_le_iff_right.2 ((h a).trans (hG (i a) x))

/-- Both Kan extensions are nonexpansive, whatever the data. -/
theorem lan_nonexp (f : A → ℝ≥0∞) : Nonexp M (U M i f) := by
  intro u v
  rw [U, U, ENNReal.iInf_add]
  refine le_iInf fun a => (iInf_le _ a).trans ?_
  rw [add_assoc]
  exact add_le_add le_rfl (M.tri _ _ _)

theorem ran_nonexp (f : A → ℝ≥0∞) : Nonexp M (L M i f) := by
  intro u v
  refine iSup_le fun a => tsub_le_iff_right.2 ?_
  calc f a ≤ (f a - M.d v (i a)) + M.d v (i a) := le_tsub_add
    _ ≤ (f a - M.d v (i a)) + (M.d v u + M.d u (i a)) := add_le_add le_rfl (M.tri _ _ _)
    _ = (f a - M.d v (i a)) + M.d v u + M.d u (i a) := (add_assoc _ _ _).symm
    _ ≤ L M i f v + M.d v u + M.d u (i a) := by
        gcongr; exact le_iSup (fun a => f a - M.d v (i a)) a

/-! ### The verdict is exactly what holds across all admissible extensions -/

/-- **Accept means invariant.** On consistent data the rule accepts exactly when every admissible
extension exceeds the threshold at `x`. -/
theorem accept_iff {f} (hf : Consistent M i f) (x : X) (τ : ℝ≥0∞) :
    decide (L M i f x) (U M i f x) τ = .accept ↔ ∀ g, Admissible M i f g → τ < g x := by
  classical
  refine ⟨fun h g hg => (decide_sound hg x τ).1 h, fun h => ?_⟩
  have hL := h _ (lower_admissible hf)
  unfold decide
  rw [if_pos hL]

/-- **Reject means invariant.** On consistent data the rule rejects exactly when every admissible
extension falls below the threshold at `x`. -/
theorem reject_iff {f} (hf : Consistent M i f) (x : X) (τ : ℝ≥0∞) :
    decide (L M i f x) (U M i f x) τ = .reject ↔ ∀ g, Admissible M i f g → g x < τ := by
  classical
  refine ⟨fun h g hg => (decide_sound hg x τ).2 h, fun h => ?_⟩
  have hU := h _ (upper_admissible hf)
  have hL : ¬ τ < L M i f x := fun h' =>
    lt_irrefl _ (h'.trans_le ((lower_bound (upper_admissible hf) x).trans_lt hU).le)
  unfold decide
  rw [if_neg hL, if_pos hU]

/-- **Abstain means not invariant.** On consistent data the rule abstains exactly when some
admissible extension is at or below the threshold and some is at or above it. -/
theorem abstain_iff {f} (hf : Consistent M i f) (x : X) (τ : ℝ≥0∞) :
    decide (L M i f x) (U M i f x) τ = .abstain ↔
      (∃ g, Admissible M i f g ∧ g x ≤ τ) ∧ (∃ g, Admissible M i f g ∧ τ ≤ g x) := by
  refine ⟨abstain_complete hf x τ, fun ⟨⟨g₁, h₁, e₁⟩, ⟨g₂, h₂, e₂⟩⟩ => ?_⟩
  cases hd : decide (L M i f x) (U M i f x) τ with
  | accept => exact absurd e₁ (not_le.2 ((accept_iff hf x τ).1 hd g₁ h₁))
  | reject => exact absurd e₂ (not_le.2 ((reject_iff hf x τ).1 hd g₂ h₂))
  | abstain => rfl

/-! ### Averages: bounds on expectations over a finite distribution -/

/-- **Expectation bounds.** For nonnegative weights on a finite set of points, the weighted average
of any admissible extension lies between the weighted averages of the two Kan extensions. Used for
mediated effects: `E[Y(x, M)] = ∑ₘ P(m) g(m)` with `g` the response to the mediator. -/
theorem expect_bounds {f g} (hg : Admissible M i f g) (s : Finset X) (p : X → ℝ≥0∞) :
    ∑ m ∈ s, p m * L M i f m ≤ ∑ m ∈ s, p m * g m ∧
      ∑ m ∈ s, p m * g m ≤ ∑ m ∈ s, p m * U M i f m :=
  ⟨Finset.sum_le_sum fun m _ => by gcongr; exact lower_bound hg m,
   Finset.sum_le_sum fun m _ => by gcongr; exact upper_bound hg m⟩

/-! ### Why there is no verdict: conditions with certificates

Abstention is a decision; the conditions below are its possible reasons, each with its own remedy.
*Ambiguity* (several admissible worlds) is resolved by more data; *inconsistency* (no admissible
world) needs a revised hypothesis; *dissonance* (sources each coherent, jointly not) needs a revised
representation or a rejected source; a *dilemma* (objectives that rank two actions oppositely in every
admissible world) is not resolved by any amount of further data. -/

/-- **Inconsistency is a checked condition.** Admissible worlds exist iff the data are consistent;
a violating pair `f a > f b + d (i b) (i a)` certifies that none does. -/
theorem exists_admissible_iff (f : A → ℝ≥0∞) : (∃ g, Admissible M i f g) ↔ Consistent M i f := by
  constructor
  · rintro ⟨g, hg⟩ a b
    rw [← hg.2 a, ← hg.2 b]
    exact hg.1 _ _
  · exact fun hf => ⟨_, upper_admissible hf⟩

/-- **More data can only narrow the bounds.** If the observations `(i, f)` are among the observations
`(i', f')` (through `j`), the new interval lies inside the old one. No consistency is assumed. -/
theorem narrow {A' : Type*} {i' : A' → X} {f : A → ℝ≥0∞} {f' : A' → ℝ≥0∞} (j : A → A')
    (hi : ∀ a, i' (j a) = i a) (hf : ∀ a, f' (j a) = f a) (x : X) :
    L M i f x ≤ L M i' f' x ∧ U M i' f' x ≤ U M i f x := by
  constructor
  · refine iSup_le fun a => ?_
    rw [← hf a, ← hi a]
    exact le_iSup (fun b => f' b - M.d x (i' b)) (j a)
  · refine le_iInf fun a => ?_
    rw [← hf a, ← hi a]
    exact iInf_le (fun b => f' b + M.d (i' b) x) (j a)

/-- **Ambiguity at an observed point vanishes.** On consistent data, at an observed point the two
bounds meet at the observed value. -/
theorem determined_at_observed {f} (hf : Consistent M i f) (a : A) :
    L M i f (i a) = f a ∧ U M i f (i a) = f a :=
  ⟨(lower_admissible hf).2 a, (upper_admissible hf).2 a⟩

/-- Verdicts with their reason. -/
inductive Diagnosis | accept | reject | ambiguous | inconsistent
  deriving DecidableEq

/-- Inconsistent data get no verdict; otherwise the decision rule, with abstention reported as
ambiguity. -/
noncomputable def diagnose (M : Lawvere X) (i : A → X) (f : A → ℝ≥0∞) (x : X) (τ : ℝ≥0∞) :
    Diagnosis := by
  classical
  exact if Consistent M i f then
      (match decide (L M i f x) (U M i f x) τ with
        | .accept => .accept | .reject => .reject | .abstain => .ambiguous)
    else .inconsistent

theorem diagnose_inconsistent_iff (f : A → ℝ≥0∞) (x : X) (τ : ℝ≥0∞) :
    diagnose M i f x τ = .inconsistent ↔ ¬ ∃ g, Admissible M i f g := by
  classical
  rw [exists_admissible_iff]
  unfold diagnose
  by_cases hf : Consistent M i f
  · rw [if_pos hf]
    cases decide (L M i f x) (U M i f x) τ <;> simp [hf]
  · rw [if_neg hf]
    simp [hf]

/-- **Accept is never vacuous.** It requires an admissible world and holds in all of them. -/
theorem diagnose_accept_iff (f : A → ℝ≥0∞) (x : X) (τ : ℝ≥0∞) :
    diagnose M i f x τ = .accept ↔
      (∃ g, Admissible M i f g) ∧ ∀ g, Admissible M i f g → τ < g x := by
  classical
  rw [exists_admissible_iff]
  unfold diagnose
  by_cases hf : Consistent M i f
  · rw [if_pos hf, ← accept_iff hf x τ]
    cases decide (L M i f x) (U M i f x) τ <;> simp [hf]
  · rw [if_neg hf]
    simp [hf]

theorem diagnose_reject_iff (f : A → ℝ≥0∞) (x : X) (τ : ℝ≥0∞) :
    diagnose M i f x τ = .reject ↔
      (∃ g, Admissible M i f g) ∧ ∀ g, Admissible M i f g → g x < τ := by
  classical
  rw [exists_admissible_iff]
  unfold diagnose
  by_cases hf : Consistent M i f
  · rw [if_pos hf, ← reject_iff hf x τ]
    cases decide (L M i f x) (U M i f x) τ <;> simp [hf]
  · rw [if_neg hf]
    simp [hf]

/-- **Ambiguity** is exactly two admissible worlds on opposite sides of the threshold. -/
theorem diagnose_ambiguous_iff (f : A → ℝ≥0∞) (x : X) (τ : ℝ≥0∞) :
    diagnose M i f x τ = .ambiguous ↔
      (∃ g, Admissible M i f g ∧ g x ≤ τ) ∧ (∃ g, Admissible M i f g ∧ τ ≤ g x) := by
  classical
  unfold diagnose
  by_cases hf : Consistent M i f
  · rw [if_pos hf, ← abstain_iff hf x τ]
    cases decide (L M i f x) (U M i f x) τ <;> simp
  · rw [if_neg hf]
    simp only [reduceCtorEq, false_iff, not_and]
    rintro ⟨g, hg, -⟩ -
    exact hf ((exists_admissible_iff f).1 ⟨g, hg⟩)

/-- **Dissonance between sources is two-local.** Sources `k` report values `h k` at points `j k`.
A global admissible world exists iff every two sources are jointly consistent. Contrast the
cohomological cases (torus, Specker's triangle), where every pair glues and the whole does not. -/
theorem dissonance_two_local {K : Type*} {B : K → Type*} (j : ∀ k, B k → X) (h : ∀ k, B k → ℝ≥0∞) :
    (∃ g, Admissible M (fun p : (Σ k, B k) => j p.1 p.2) (fun p => h p.1 p.2) g) ↔
      ∀ k l (a : B k) (b : B l), h k a ≤ h l b + M.d (j l b) (j k a) := by
  rw [exists_admissible_iff]
  exact ⟨fun hc k l a b => hc ⟨k, a⟩ ⟨l, b⟩, fun hc p q => hc p.1 q.1 p.2 q.2⟩

/-- Action `p` beats action `q` on an objective (larger is better) in every admissible world. -/
def CertBetter (M : Lawvere X) (i : A → X) (f : A → ℝ≥0∞) (p q : X) : Prop :=
  U M i f q < L M i f p

theorem certBetter_sound {f g} {p q : X} (h : CertBetter M i f p q) (hg : Admissible M i f g) :
    g q < g p :=
  (upper_bound hg q).trans_lt (h.trans_le (lower_bound hg p))

/-- A certified preference survives any further observations. -/
theorem certBetter_persists {A' : Type*} {i' : A' → X} {f : A → ℝ≥0∞} {f' : A' → ℝ≥0∞}
    (j : A → A') (hi : ∀ a, i' (j a) = i a) (hf : ∀ a, f' (j a) = f a) {p q : X}
    (h : CertBetter M i f p q) : CertBetter M i' f' p q :=
  ((narrow j hi hf q).2.trans_lt h).trans_le (narrow j hi hf p).1

/-- **A certified dilemma is sound and is not resolved by more data.** If objective 1 certainly
prefers `p` to `q` and objective 2 certainly prefers `q` to `p`, then in every pair of admissible
worlds neither action is at least as good on both objectives, and this persists when both
objectives receive further observations. -/
theorem dilemma {B : Type*} {N : Lawvere X} {k : B → X} {f : A → ℝ≥0∞} {e : B → ℝ≥0∞} {p q : X}
    (h₁ : CertBetter M i f p q) (h₂ : CertBetter N k e q p) :
    (∀ g₁ g₂, Admissible M i f g₁ → Admissible N k e g₂ → g₁ q < g₁ p ∧ g₂ p < g₂ q) ∧
    (∀ {A' B' : Type*} {i' : A' → X} {k' : B' → X} {f' : A' → ℝ≥0∞} {e' : B' → ℝ≥0∞}
      (j₁ : A → A') (j₂ : B → B'), (∀ a, i' (j₁ a) = i a) → (∀ a, f' (j₁ a) = f a) →
      (∀ b, k' (j₂ b) = k b) → (∀ b, e' (j₂ b) = e b) →
      CertBetter M i' f' p q ∧ CertBetter N k' e' q p) :=
  ⟨fun _ _ hg₁ hg₂ => ⟨certBetter_sound h₁ hg₁, certBetter_sound h₂ hg₂⟩,
   fun j₁ j₂ hi hf hk he => ⟨certBetter_persists j₁ hi hf h₁, certBetter_persists j₂ hk he h₂⟩⟩

end Custodes.Inference
