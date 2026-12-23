import Mathlib

/-
Legal causation over finite sets: the but-for test, several sufficient causes, the later cause, the risk-ratio rule, a
trial read together with records, the scope of liability and the elements of a claim.

A response is a function `r : X → Y`: the outcome that each conduct would bring about in one case.  In the two-valued part
`true` is the conduct (first argument) or the harm (outcome), and `j a b` is the probability that the outcome is `a` with
the conduct and `b` without it.  Division by zero is zero, as in Mathlib.

Clause index:
* LA1  Laws on responses                  `coupling_exists`, `couples_bool`
* LA2  Probability that the harm depended on the conduct
                                          `necessity_iff`, `necessity_ends`, `upper_eq_one_iff`,
                                          `necessity_identified_iff`, `random_assignment`
* LA3  A standard of proof                `shown_iff`, `refuted_iff`, `unprotected`, `unprotected_iff`
* LA4  General causation                  `general_iff`, `general_never_iff`
* LA5  Evidence about the person, and time `evidence_splits`, `evidence_overturns`, `brought_forward`,
                                          `brought_forward_gap`
* LA6  A trial and records together       `records_iff`, `records_unique`, `trial_alone`
* LA7  Several acts                       `exists_minSuff`, `harm_iff_branch`, `butFor_iff`, `ness_iff`, `butFor_ness`,
                                          `exists_ness`, `tests_agree_iff`, `alone_ness`, `two_fires`,
                                          `any_two_of_three`
* LA8  The later cause                    `later_fire`
* LA9  Scope of liability                 `scope_le`, `scope_eq_iff`, `scope_not_determined`, `scope_range`,
                                          `scope_trial`
* LA10 Elements of a claim                `elements_lower`, `elements_upper`, `elements_sharp`, `elements_upper_sharp`,
                                          `claim_iff`, `certainty_only`, `elements_enough`, `elements_borderline`,
                                          `whole_each`
* LA11 Three readings of "each element"   `nested`, `nested_iff`, `stepwise`, `independent_first`,
                                          `stepwise_sharp`
* LA12 One of several                     `at_most_one`, `one_of_two`
* LA13 Nine of twelve on each question    `jurors`, `jurors_few`
-/

namespace CausalLaw

open Finset

/-! ### Laws on responses -/

/-- A probability law on a finite set. -/
def IsLaw {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) : Prop :=
  (∀ ω, 0 ≤ w ω) ∧ ∑ ω, w ω = 1

/-- A kernel between finite sets: nonnegative entries, unit row sums. -/
def IsStoch {X Y : Type*} [Fintype Y] (f : X → Y → ℝ) : Prop :=
  (∀ x y, 0 ≤ f x y) ∧ ∀ x, ∑ y, f x y = 1

/-- A coupling of the kernel `f`: a law on responses under which the outcome at `x` has the law `f x`. -/
def Couples {X Y : Type*} [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] (f : X → Y → ℝ)
    (w : (X → Y) → ℝ) : Prop :=
  IsLaw w ∧ ∀ x y, ∑ r : X → Y, (if r x = y then w r else 0) = f x y

/-- Every kernel has a coupling: draw the outcomes at different conducts independently. -/
theorem coupling_exists {X Y : Type*} [Fintype X] [DecidableEq X] [Fintype Y] [DecidableEq Y] {f : X → Y → ℝ}
    (hf : IsStoch f) : Couples f (fun r => ∏ x, f x (r x)) := by
  refine ⟨⟨fun r => prod_nonneg fun x _ => hf.1 x _, ?_⟩, fun x y => ?_⟩
  · rw [← Fintype.prod_sum]
    exact prod_eq_one fun x _ => hf.2 x
  · have key : ∀ r : X → Y, (if r x = y then ∏ x', f x' (r x') else 0)
        = ∏ x', (if x' = x then (if r x' = y then f x' (r x') else 0) else f x' (r x')) := by
      intro r
      rw [← mul_prod_erase univ _ (mem_univ x), ← mul_prod_erase univ (fun x' => if x' = x then _ else _) (mem_univ x)]
      have : ∏ x' ∈ univ.erase x, (if x' = x then (if r x' = y then f x' (r x') else 0) else f x' (r x'))
          = ∏ x' ∈ univ.erase x, f x' (r x') :=
        prod_congr rfl fun x' hx' => by rw [ite_eq_right (ne_of_mem_erase hx')]
      rw [this, ite_eq_left rfl]
      split_ifs <;> simp
    simp_rw [key]
    rw [← Fintype.prod_sum (fun x' y' => if x' = x then (if y' = y then f x' y' else 0) else f x' y'),
      ← mul_prod_erase univ _ (mem_univ x)]
    have : ∏ x' ∈ univ.erase x, ∑ y', (if x' = x then (if y' = y then f x' y' else 0) else f x' y') = 1 :=
      prod_eq_one fun x' hx' => by simp_rw [ite_eq_right (ne_of_mem_erase hx')]; exact hf.2 x'
    rw [this, mul_one]
    simp

/-- The laws of the pair (outcome with the conduct, outcome without it) that have the two given risks. -/
def IsCoupling (p₁ p₀ : ℝ) (j : Bool → Bool → ℝ) : Prop :=
  (∀ a b, 0 ≤ j a b) ∧ ∑ a, ∑ b, j a b = 1 ∧ ∑ b, j true b = p₁ ∧ ∑ a, j a true = p₀

/-- For two-valued conduct and outcome, couplings of a kernel are the laws of the pair with the two risks as margins. -/
theorem couples_bool {f : Bool → Bool → ℝ} (hf : IsStoch f) (w : (Bool → Bool) → ℝ) :
    Couples f w ↔ IsCoupling (f true true) (f false true) (fun a b => w (fun x => cond x a b)) := by
  let pair : Bool × Bool ≃ (Bool → Bool) :=
    { toFun := fun ab x => cond x ab.1 ab.2
      invFun := fun r => (r true, r false)
      left_inv := fun ab => rfl
      right_inv := fun r => by funext x; cases x <;> rfl }
  have hsum : ∀ g : (Bool → Bool) → ℝ, ∑ r, g r = ∑ a, ∑ b, g (fun x => cond x a b) := fun g => by
    rw [← Fintype.sum_prod_type' (fun a b => g (fun x => cond x a b))]
    exact (Fintype.sum_equiv pair _ _ fun ab => rfl).symm
  have hall : (∀ r, 0 ≤ w r) ↔ ∀ a b, 0 ≤ w (fun x => cond x a b) := by
    refine ⟨fun h a b => h _, fun h r => ?_⟩
    have : r = fun x => cond x (r true) (r false) := by funext x; cases x <;> rfl
    rw [this]
    exact h _ _
  have t1 := hf.2 true
  have t0 := hf.2 false
  simp only [Fintype.sum_bool] at t1 t0
  unfold Couples IsLaw IsCoupling
  rw [hall]
  simp only [hsum, Bool.forall_bool, Fintype.sum_bool, Bool.cond_true, Bool.cond_false, ite_true, reduceCtorEq, ite_false, add_zero,
    zero_add]
  constructor
  · rintro ⟨⟨h, s⟩, ⟨-, e2⟩, -, e4⟩
    exact ⟨h, s, e4, e2⟩
  · rintro ⟨h, s, e4, e2⟩
    exact ⟨⟨h, s⟩, ⟨by linarith, e2⟩, by linarith, e4⟩

/-! ### The probability that the harm depended on the conduct -/

/-- Among the cases with conduct and harm, the share in which there would have been no harm without the conduct. -/
noncomputable def necessity (j : Bool → Bool → ℝ) : ℝ := j true false / (j true true + j true false)

/-- The sharp range of the probability of a but-for cause, given the two risks. -/
theorem necessity_iff {p₁ p₀ c : ℝ} (h₁ : 0 < p₁) :
    (∃ j, IsCoupling p₁ p₀ j ∧ necessity j = c) ↔ max 0 (1 - p₀ / p₁) ≤ c ∧ c ≤ min 1 ((1 - p₀) / p₁) := by
  constructor
  · rintro ⟨j, ⟨h0, h1, hp, hq⟩, rfl⟩
    simp only [Fintype.sum_bool] at h1 hp hq
    have a := h0 true true
    have b := h0 true false
    have c := h0 false true
    have d := h0 false false
    unfold necessity
    rw [hp]
    refine ⟨max_le (by positivity) ?_, le_min ?_ ?_⟩
    · rw [sub_le_iff_le_add, ← add_div, le_div_iff₀ h₁]
      linarith
    · rw [div_le_one h₁]
      linarith
    · gcongr
      linarith
  · rintro ⟨h1, h2⟩
    obtain ⟨a, b⟩ := max_le_iff.1 h1
    obtain ⟨c1, d⟩ := le_min_iff.1 h2
    rw [sub_le_iff_le_add, ← sub_le_iff_le_add', le_div_iff₀ h₁] at b
    rw [le_div_iff₀ h₁] at d
    have e : c * p₁ ≤ p₁ := by nlinarith
    have g : 0 ≤ c * p₁ := by positivity
    refine ⟨fun x y => match x, y with
      | true, true => p₁ - c * p₁
      | true, false => c * p₁
      | false, true => p₀ - p₁ + c * p₁
      | false, false => 1 - p₀ - c * p₁, ⟨?_, ?_, ?_, ?_⟩, ?_⟩
    · rintro (_ | _) (_ | _) <;> dsimp only <;> linarith
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · unfold necessity
      dsimp only
      rw [sub_add_cancel, mul_div_assoc, div_self h₁.ne', mul_one]

/-- The two ends of the range are attained. -/
theorem necessity_ends {p₁ p₀ : ℝ} (h₁ : 0 < p₁) (h₁' : p₁ ≤ 1) (h₀ : 0 ≤ p₀) (h₀' : p₀ ≤ 1) :
    (∃ j, IsCoupling p₁ p₀ j ∧ necessity j = max 0 (1 - p₀ / p₁)) ∧
      ∃ j, IsCoupling p₁ p₀ j ∧ necessity j = min 1 ((1 - p₀) / p₁) := by
  have key : max 0 (1 - p₀ / p₁) ≤ min 1 ((1 - p₀) / p₁) := by
    refine max_le (le_min zero_le_one (div_nonneg (by linarith) h₁.le)) (le_min ?_ ?_)
    · have : 0 ≤ p₀ / p₁ := by positivity
      linarith
    · rw [le_div_iff₀ h₁, sub_mul, div_mul_cancel₀ _ h₁.ne']
      linarith
  exact ⟨(necessity_iff h₁).2 ⟨le_rfl, key⟩, (necessity_iff h₁).2 ⟨key, le_rfl⟩⟩

/-- The upper end is 1 exactly when the two risks add up to at most one.  Then the two risks alone never show that a but-for
cause is improbable. -/
theorem upper_eq_one_iff {p₁ p₀ : ℝ} (h₁ : 0 < p₁) : min 1 ((1 - p₀) / p₁) = 1 ↔ p₁ + p₀ ≤ 1 := by
  rw [min_eq_left_iff, le_div_iff₀ h₁, one_mul, le_sub_iff_add_le]

/-- The two risks fix the probability of a but-for cause only in the degenerate cases. -/
theorem necessity_identified_iff {p₁ p₀ : ℝ} (h₁ : 0 < p₁) (h₁' : p₁ ≤ 1) (h₀ : 0 ≤ p₀) (h₀' : p₀ ≤ 1) :
    (∃ c, ∀ j, IsCoupling p₁ p₀ j → necessity j = c) ↔ p₀ = 0 ∨ p₀ = 1 ∨ p₁ = 1 := by
  constructor
  · rintro ⟨c, hc⟩
    obtain ⟨⟨j, hj, e⟩, k, hk, e'⟩ := necessity_ends h₁ h₁' h₀ h₀'
    have h : max 0 (1 - p₀ / p₁) = min 1 ((1 - p₀) / p₁) := by rw [← e, ← e', hc j hj, hc k hk]
    by_contra hne
    push Not at hne
    obtain ⟨n0, n1, n2⟩ := hne
    have a : 0 < p₀ := lt_of_le_of_ne h₀ (Ne.symm n0)
    have b : p₀ < 1 := lt_of_le_of_ne h₀' n1
    have d : p₁ < 1 := lt_of_le_of_ne h₁' n2
    have : max 0 (1 - p₀ / p₁) < min 1 ((1 - p₀) / p₁) := by
      refine max_lt (lt_min one_pos (div_pos (by linarith) h₁)) (lt_min ?_ ?_)
      · have : 0 < p₀ / p₁ := by positivity
        linarith
      · rw [lt_div_iff₀ h₁, sub_mul, div_mul_cancel₀ _ h₁.ne']
        linarith
    exact this.ne h
  · intro h
    have key : ∀ j, IsCoupling p₁ p₀ j → necessity j = j true false / p₁ := by
      rintro j ⟨-, -, hp, -⟩
      simp only [Fintype.sum_bool] at hp
      unfold necessity
      rw [hp]
    rcases h with rfl | rfl | rfl
    · refine ⟨1, fun j hj => ?_⟩
      rw [key j hj]
      obtain ⟨h0, -, hp, hq⟩ := hj
      simp only [Fintype.sum_bool] at hp hq
      have a := h0 true true
      have b := h0 false true
      rw [div_eq_one_iff_eq h₁.ne']
      linarith
    · refine ⟨0, fun j hj => ?_⟩
      rw [key j hj]
      obtain ⟨h0, h1, hp, hq⟩ := hj
      simp only [Fintype.sum_bool] at h1 hp hq
      have a := h0 true false
      have b := h0 false false
      rw [div_eq_zero_iff]
      left
      linarith
    · refine ⟨1 - p₀, fun j hj => ?_⟩
      rw [key j hj, div_one]
      obtain ⟨h0, h1, hp, hq⟩ := hj
      simp only [Fintype.sum_bool] at h1 hp hq
      have a := h0 false true
      have b := h0 false false
      linarith

/-- If the conduct is assigned independently of the response, the share of but-for cases among those with conduct and harm
is the one computed from the law of responses alone. -/
theorem random_assignment (e : Bool → ℝ) (j : Bool → Bool → ℝ) (w : Bool → Bool → Bool → ℝ) (he : e true ≠ 0)
    (hw : ∀ x a b, w x a b = e x * j a b) : w true true false / ∑ b, w true true b = necessity j := by
  simp only [Fintype.sum_bool, hw]
  rw [← mul_add, mul_div_mul_left _ _ he, necessity]

/-! ### A standard of proof -/

/-- Every law with the two risks puts the probability of a but-for cause above the standard `t` exactly when the risk
without the conduct is below `(1 - t)` times the risk with it.  For `t = 1/2` this is a risk ratio above two. -/
theorem shown_iff {p₁ p₀ t : ℝ} (h₁ : 0 < p₁) (h₁' : p₁ ≤ 1) (h₀ : 0 ≤ p₀) (h₀' : p₀ ≤ 1) (ht : 0 ≤ t) :
    (∀ j, IsCoupling p₁ p₀ j → t < necessity j) ↔ p₀ < (1 - t) * p₁ := by
  have e : t < 1 - p₀ / p₁ ↔ p₀ < (1 - t) * p₁ := by
    rw [lt_sub_comm, div_lt_iff₀ h₁]
  constructor
  · intro h
    obtain ⟨⟨j, hj, hn⟩, -⟩ := necessity_ends h₁ h₁' h₀ h₀'
    have := h j hj
    rw [hn] at this
    exact e.1 ((lt_max_iff.1 this).resolve_left ht.not_gt)
  · intro h j hj
    exact (e.2 h).trans_le ((le_max_right _ _).trans ((necessity_iff h₁).1 ⟨j, hj, rfl⟩).1)

/-- Every law with the two risks keeps the probability of a but-for cause at or below the standard `t < 1` exactly when the
chance of no harm without the conduct is at most `t` times the risk with it. -/
theorem refuted_iff {p₁ p₀ t : ℝ} (h₁ : 0 < p₁) (h₁' : p₁ ≤ 1) (h₀ : 0 ≤ p₀) (h₀' : p₀ ≤ 1) (ht : t < 1) :
    (∀ j, IsCoupling p₁ p₀ j → necessity j ≤ t) ↔ 1 - p₀ ≤ t * p₁ := by
  have e : (1 - p₀) / p₁ ≤ t ↔ 1 - p₀ ≤ t * p₁ := div_le_iff₀ h₁
  constructor
  · intro h
    obtain ⟨-, j, hj, hn⟩ := necessity_ends h₁ h₁' h₀ h₀'
    have := h j hj
    rw [hn] at this
    exact e.1 ((min_le_iff.1 this).resolve_left ht.not_ge)
  · intro h j hj
    exact ((necessity_iff h₁).1 ⟨j, hj, rfl⟩).2.trans ((min_le_right _ _).trans (e.2 h))

/-- If the conduct protects nobody, the two risks fix the probability of a but-for cause. -/
theorem unprotected {p₁ p₀ : ℝ} {j : Bool → Bool → ℝ} (h₁ : 0 < p₁) (hj : IsCoupling p₁ p₀ j) (h : j false true = 0) :
    necessity j = 1 - p₀ / p₁ := by
  obtain ⟨-, -, hp, hq⟩ := hj
  simp only [Fintype.sum_bool] at hp hq
  unfold necessity
  rw [hp, eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq h₁.ne']
  linarith

/-- If the conduct protects nobody, the standard `t` is met exactly when the risk ratio is above `1 / (1 - t)`. -/
theorem unprotected_iff {p₁ p₀ t : ℝ} {j : Bool → Bool → ℝ} (h₁ : 0 < p₁) (hj : IsCoupling p₁ p₀ j)
    (h : j false true = 0) : t < necessity j ↔ p₀ < (1 - t) * p₁ := by
  rw [unprotected h₁ hj h, lt_sub_comm, div_lt_iff₀ h₁]

/-! ### General causation -/

/-- Every law with the two risks contains cases in which the harm depends on the conduct exactly when the conduct raises
the risk. -/
theorem general_iff {p₁ p₀ : ℝ} (h₁ : 0 ≤ p₁) (h₀' : p₀ ≤ 1) :
    (∀ j, IsCoupling p₁ p₀ j → 0 < j true false) ↔ p₀ < p₁ := by
  constructor
  · intro h
    by_contra hle
    push Not at hle
    refine lt_irrefl (0 : ℝ) (h (fun x y => match x, y with
      | true, true => p₁
      | true, false => 0
      | false, true => p₀ - p₁
      | false, false => 1 - p₀) ⟨?_, ?_, ?_, ?_⟩)
    · rintro (_ | _) (_ | _) <;> dsimp only <;> linarith
    all_goals simp only [Fintype.sum_bool]; ring
  · rintro h j ⟨h0, -, hp, hq⟩
    simp only [Fintype.sum_bool] at hp hq
    have := h0 false true
    linarith

/-- No law with the two risks contains such cases exactly when nobody is harmed with the conduct or everybody is harmed
without it. -/
theorem general_never_iff {p₁ p₀ : ℝ} (h₁ : 0 ≤ p₁) (h₁' : p₁ ≤ 1) (h₀ : 0 ≤ p₀) (h₀' : p₀ ≤ 1) :
    (∀ j, IsCoupling p₁ p₀ j → j true false = 0) ↔ p₁ = 0 ∨ p₀ = 1 := by
  constructor
  · intro h
    by_contra hne
    push Not at hne
    have a : 0 < p₁ := lt_of_le_of_ne h₁ (Ne.symm hne.1)
    have b : p₀ < 1 := lt_of_le_of_ne h₀' hne.2
    have := h (fun x y => match x, y with
      | true, true => p₁ * p₀
      | true, false => p₁ * (1 - p₀)
      | false, true => (1 - p₁) * p₀
      | false, false => (1 - p₁) * (1 - p₀)) ⟨?_, ?_, ?_, ?_⟩
    · exact (mul_pos a (by linarith : 0 < 1 - p₀)).ne' this
    · rintro (_ | _) (_ | _) <;> dsimp only <;> apply mul_nonneg <;> linarith
    all_goals simp only [Fintype.sum_bool]; ring
  · rintro h j ⟨h0, h1, hp, hq⟩
    simp only [Fintype.sum_bool] at h1 hp hq
    have a := h0 true true
    have b := h0 true false
    have d := h0 false false
    rcases h with rfl | rfl <;> linarith

/-! ### Evidence about the person, and time -/

/-- If the cases fall into finitely many groups `z`, the share of but-for cases is the average of the shares in the groups,
weighted by how the cases with conduct and harm are spread over the groups. -/
theorem evidence_splits {Z : Type*} [Fintype Z] (v : Z → Bool → Bool → ℝ) (hv : ∀ z a b, 0 ≤ v z a b) :
    necessity (fun a b => ∑ z, v z a b) =
      ∑ z, (v z true true + v z true false) / (∑ z, (v z true true + v z true false)) * necessity (v z) := by
  unfold necessity
  rw [← sum_add_distrib, sum_div]
  refine sum_congr rfl fun z _ => ?_
  rcases (add_nonneg (hv z true true) (hv z true false)).eq_or_lt with h | h
  · have : v z true false = 0 := by linarith [hv z true true, hv z true false]
    rw [this, zero_div, zero_div, mul_zero]
  · rw [div_mul_div_comm, mul_comm (∑ z, _), mul_div_mul_left _ _ h.ne']

/-- A group in which the conduct triples the risk can contain a half in which it does nothing: risks 1/10 and 1/10 in one
half, 5/10 and 1/10 in the other, and nobody protected in either.  Within a half, probabilities are twice those of `v`. -/
theorem evidence_overturns : ∃ v : Bool → Bool → Bool → ℝ,
    (IsCoupling (1 / 10) (1 / 10) (fun a b => 2 * v false a b) ∧ IsCoupling (5 / 10) (1 / 10) (fun a b => 2 * v true a b)) ∧
    (∀ z, v z false true = 0) ∧ IsCoupling (3 / 10) (1 / 10) (fun a b => ∑ z, v z a b) ∧
    necessity (fun a b => ∑ z, v z a b) = 2 / 3 ∧ necessity (v false) = 0 ∧ necessity (v true) = 4 / 5 := by
  refine ⟨fun z a b => match z, a, b with
    | false, true, true => 1 / 20
    | false, true, false => 0
    | false, false, true => 0
    | false, false, false => 9 / 20
    | true, true, true => 1 / 20
    | true, true, false => 4 / 20
    | true, false, true => 0
    | true, false, false => 5 / 20, ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩, ?_, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  case refine_1 => rintro (_ | _) (_ | _) <;> norm_num
  case refine_5 => rintro (_ | _) (_ | _) <;> norm_num
  case refine_9 => rintro (_ | _) <;> rfl
  case refine_10 => rintro (_ | _) (_ | _) <;> norm_num [Fintype.sum_bool]
  all_goals norm_num [Fintype.sum_bool, necessity]

/-- Let `T₁` and `T₀` be the dates of the harm with and without the conduct.  Counting harms up to the date `t` finds at most
the cases in which the conduct changed the date. -/
theorem brought_forward {Ω D : Type*} [Fintype Ω] [LinearOrder D] {w : Ω → ℝ} (hw : ∀ ω, 0 ≤ w ω) (T₁ T₀ : Ω → D) (t : D) :
    ∑ ω, (if T₁ ω ≤ t ∧ t < T₀ ω then w ω else 0) ≤ ∑ ω, if T₁ ω ≤ t ∧ T₁ ω ≠ T₀ ω then w ω else 0 := by
  refine sum_le_sum fun ω _ => ?_
  by_cases h : T₁ ω ≤ t ∧ t < T₀ ω
  · rw [ite_eq_left h, ite_eq_left ⟨h.1, (h.1.trans_lt h.2).ne⟩]
  · rw [ite_eq_right h]
    split_ifs <;> [exact hw ω; exact le_rfl]

/-- It can find none of them: every harm falls on day 1 instead of day 2, and the count is taken at the end of day 2. -/
theorem brought_forward_gap : ∃ (w : Unit → ℝ) (T₁ T₀ : Unit → ℕ), (∀ ω, 0 ≤ w ω) ∧ ∑ ω, w ω = 1 ∧
    ∑ ω, (if T₁ ω ≤ 2 ∧ 2 < T₀ ω then w ω else 0) = 0 ∧ ∑ ω, (if T₁ ω ≤ 2 ∧ T₁ ω ≠ T₀ ω then w ω else 0) = 1 :=
  ⟨fun _ => 1, fun _ => 1, fun _ => 2, by simp, by simp, by simp, by simp⟩

/-! ### A trial and records together -/

/-- `w x a b` is the probability of conduct `x`, outcome `a` with the conduct and `b` without it.  The records show conduct
and actual outcome: `a₁₁` harm with the conduct, `a₁₀` no harm with it, `a₀₁` harm without it, `a₀₀` neither.  The trial
shows the two risks `q₁` and `q₀`. -/
def Consistent (a₁₁ a₁₀ a₀₁ a₀₀ q₁ q₀ : ℝ) (w : Bool → Bool → Bool → ℝ) : Prop :=
  (∀ x a b, 0 ≤ w x a b) ∧ (∑ b, w true true b = a₁₁ ∧ ∑ b, w true false b = a₁₀) ∧
    (∑ a, w false a true = a₀₁ ∧ ∑ a, w false a false = a₀₀) ∧
    ∑ x, ∑ b, w x true b = q₁ ∧ ∑ x, ∑ a, w x a true = q₀

/-- The sharp range when a trial and records are both known.  The trial's risk with the conduct only has to be consistent
with the records; it does not narrow the range. -/
theorem records_iff {a₁₁ a₁₀ a₀₁ a₀₀ q₁ q₀ c : ℝ} (h₁ : 0 < a₁₁) (h₃ : 0 ≤ a₀₁) (h₄ : 0 ≤ a₀₀)
    (hs : a₁₁ + a₁₀ + a₀₁ + a₀₀ = 1) :
    (∃ w, Consistent a₁₁ a₁₀ a₀₁ a₀₀ q₁ q₀ w ∧ w true true false / a₁₁ = c) ↔
      (max 0 ((a₁₁ + a₀₁ - q₀) / a₁₁) ≤ c ∧ c ≤ min 1 ((1 - q₀ - a₀₀) / a₁₁)) ∧ a₁₁ ≤ q₁ ∧ q₁ ≤ 1 - a₁₀ := by
  constructor
  · rintro ⟨w, ⟨h0, ⟨e1, e2⟩, ⟨e3, e4⟩, e5, e6⟩, rfl⟩
    simp only [Fintype.sum_bool] at e1 e2 e3 e4 e5 e6
    have a := h0 true true true
    have b := h0 true true false
    have c := h0 true false true
    have d := h0 true false false
    have a' := h0 false true true
    have b' := h0 false true false
    have c' := h0 false false true
    have d' := h0 false false false
    refine ⟨⟨max_le (by positivity) ?_, le_min ?_ ?_⟩, by linarith, by linarith⟩
    · gcongr
      linarith
    · rw [div_le_one h₁]
      linarith
    · gcongr
      linarith
  · rintro ⟨⟨l, u⟩, k1, k2⟩
    obtain ⟨l1, l2⟩ := max_le_iff.1 l
    obtain ⟨u1, u2⟩ := le_min_iff.1 u
    rw [div_le_iff₀ h₁] at l2
    rw [le_div_iff₀ h₁] at u2
    have g : 0 ≤ c * a₁₁ := by positivity
    have g' : c * a₁₁ ≤ a₁₁ := by nlinarith
    have m1 : min (q₁ - a₁₁) a₀₁ ≤ q₁ - a₁₁ := min_le_left _ _
    have m2 : min (q₁ - a₁₁) a₀₁ ≤ a₀₁ := min_le_right _ _
    have m3 : 0 ≤ min (q₁ - a₁₁) a₀₁ := le_min (by linarith) h₃
    have m4 : q₁ - a₁₁ - a₀₀ ≤ min (q₁ - a₁₁) a₀₁ := le_min (by linarith) (by linarith)
    refine ⟨fun x a b => match x, a, b with
      | true, true, true => a₁₁ - c * a₁₁
      | true, true, false => c * a₁₁
      | true, false, true => a₁₀ - (1 - q₀ - a₀₀) + c * a₁₁
      | true, false, false => 1 - q₀ - a₀₀ - c * a₁₁
      | false, true, true => min (q₁ - a₁₁) a₀₁
      | false, true, false => q₁ - a₁₁ - min (q₁ - a₁₁) a₀₁
      | false, false, true => a₀₁ - min (q₁ - a₁₁) a₀₁
      | false, false, false => a₀₀ - (q₁ - a₁₁) + min (q₁ - a₁₁) a₀₁, ⟨?_, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩, ?_⟩
    · rintro (_ | _) (_ | _) (_ | _) <;> dsimp only <;> linarith
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; linarith
    · dsimp only
      rw [mul_div_assoc, div_self h₁.ne', mul_one]

/-- The published example: 2 and 998 with the conduct, 28 and 972 without it in the records; risks 16 and 14 in a thousand in
the trial.  Such laws exist, and in all of them the harm of everyone harmed with the conduct depended on it. -/
theorem records_unique :
    (∃ w, Consistent (2 / 2000) (998 / 2000) (28 / 2000) (972 / 2000) (16 / 1000) (14 / 1000) w) ∧
      ∀ w, Consistent (2 / 2000) (998 / 2000) (28 / 2000) (972 / 2000) (16 / 1000) (14 / 1000) w →
        w true true false / (2 / 2000) = 1 := by
  have key : ∀ c : ℝ, (∃ w, Consistent (2 / 2000) (998 / 2000) (28 / 2000) (972 / 2000) (16 / 1000) (14 / 1000) w ∧
      w true true false / (2 / 2000) = c) ↔ _ := fun c =>
    records_iff (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  constructor
  · obtain ⟨w, hw, -⟩ := (key 1).2 (by norm_num)
    exact ⟨w, hw⟩
  · intro w hw
    have := (key _).1 ⟨w, hw, rfl⟩
    norm_num at this
    norm_num
    exact le_antisymm this.2 this.1

/-- A trial alone says nothing about those who came to the conduct by themselves and were harmed: unless the risk without
the conduct is 0 or 1, every share of but-for cases among them fits the two risks. -/
theorem trial_alone {p₁ p₀ c : ℝ} (h₁ : 0 < p₁) (h₁' : p₁ ≤ 1) (h₀ : 0 < p₀) (h₀' : p₀ < 1) (hc : 0 ≤ c) (hc' : c ≤ 1) :
    ∃ w : Bool → Bool → Bool → ℝ, (∀ x a b, 0 ≤ w x a b) ∧ IsCoupling p₁ p₀ (fun a b => ∑ x, w x a b) ∧
      0 < ∑ b, w true true b ∧ w true true false / ∑ b, w true true b = c := by
  have g : 0 < 1 - p₀ := by linarith
  have g' : 0 ≤ 1 - p₁ := by linarith
  have m : 0 < p₁ * p₀ * (1 - p₀) := by positivity
  have k : 0 ≤ 1 - c := by linarith
  have a₁ : 0 ≤ p₁ * p₀ * (1 - (1 - c) * (1 - p₀)) := mul_nonneg (by positivity) (by nlinarith)
  have a₂ : 0 ≤ p₁ * (1 - p₀) * (1 - c * p₀) := mul_nonneg (by positivity) (by nlinarith)
  refine ⟨fun x a b => match x, a, b with
    | true, true, true => (1 - c) * (p₁ * p₀ * (1 - p₀))
    | true, true, false => c * (p₁ * p₀ * (1 - p₀))
    | true, false, true => 0
    | true, false, false => 0
    | false, true, true => p₁ * p₀ * (1 - (1 - c) * (1 - p₀))
    | false, true, false => p₁ * (1 - p₀) * (1 - c * p₀)
    | false, false, true => (1 - p₁) * p₀
    | false, false, false => (1 - p₁) * (1 - p₀), ?_, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · rintro (_ | _) (_ | _) (_ | _) <;> dsimp only <;> first | assumption | positivity
  · rintro (_ | _) (_ | _) <;> simp only [Fintype.sum_bool] <;> positivity
  · simp only [Fintype.sum_bool]; ring
  · simp only [Fintype.sum_bool]; ring
  · simp only [Fintype.sum_bool]; ring
  · simp only [Fintype.sum_bool]; linarith
  · simp only [Fintype.sum_bool]
    rw [← add_mul, mul_div_mul_right _ _ m.ne']
    norm_num

/-! ### Several acts -/

section Acts

variable {ι : Type*} [DecidableEq ι] {harm : Finset ι → Prop} {A : Finset ι}

/-- The act `i` is a but-for cause: the harm occurs with all the acts done and not without `i`. -/
def ButFor (harm : Finset ι → Prop) (A : Finset ι) (i : ι) : Prop := i ∈ A ∧ harm A ∧ ¬harm (A.erase i)

/-- The act `i` is a necessary element of a sufficient set of the acts done. -/
def Ness (harm : Finset ι → Prop) (A : Finset ι) (i : ι) : Prop := ∃ T ⊆ A, i ∈ T ∧ harm T ∧ ¬harm (T.erase i)

/-- A sufficient set of the acts done from which no single act can be removed. -/
def MinSuff (harm : Finset ι → Prop) (A M : Finset ι) : Prop := M ⊆ A ∧ harm M ∧ ∀ i ∈ M, ¬harm (M.erase i)

/-- Every sufficient set of acts contains one from which nothing can be removed. -/
theorem exists_minSuff {T : Finset ι} (hT : T ⊆ A) (h : harm T) : ∃ M ⊆ T, MinSuff harm A M := by
  induction T using Finset.strongInduction with
  | H T ih =>
    by_cases hmin : ∀ i ∈ T, ¬harm (T.erase i)
    · exact ⟨T, Subset.rfl, hT, h, hmin⟩
    · push Not at hmin
      obtain ⟨i, hi, hh⟩ := hmin
      obtain ⟨M, hM, hm⟩ := ih _ (erase_ssubset hi) ((erase_subset _ _).trans hT) hh
      exact ⟨M, hM.trans (erase_subset _ _), hm⟩

/-- When no act protects, the harm is an "or" of "and"s: it occurs exactly when all the acts of some minimal sufficient set
are done.  Drawn as a circuit, each minimal sufficient set is a branch with its acts as switches in series. -/
theorem harm_iff_branch (mono : ∀ ⦃S T⦄, S ⊆ T → harm S → harm T) {S : Finset ι} (hS : S ⊆ A) :
    harm S ↔ ∃ M, MinSuff harm A M ∧ M ⊆ S := by
  constructor
  · intro h
    obtain ⟨M, hM, hm⟩ := exists_minSuff hS h
    exact ⟨M, hm, hM⟩
  · rintro ⟨M, hm, hM⟩
    exact mono hM hm.2.1

/-- When no act protects, the but-for causes are the acts in every minimal sufficient set. -/
theorem butFor_iff (mono : ∀ ⦃S T⦄, S ⊆ T → harm S → harm T) (hA : harm A) (i : ι) :
    ButFor harm A i ↔ ∀ M, MinSuff harm A M → i ∈ M := by
  constructor
  · rintro ⟨-, -, h⟩ M ⟨hM, hh, -⟩
    by_contra hi
    exact h (mono (subset_erase.2 ⟨hM, hi⟩) hh)
  · intro h
    obtain ⟨M, -, hM⟩ := exists_minSuff Subset.rfl hA
    refine ⟨hM.1 (h M hM), hA, fun hh => ?_⟩
    obtain ⟨M', hsub, hM'⟩ := exists_minSuff (erase_subset i A) hh
    exact notMem_erase i A (hsub (h M' hM'))

/-- When no act protects, the necessary elements of sufficient sets are the acts in some minimal sufficient set. -/
theorem ness_iff (mono : ∀ ⦃S T⦄, S ⊆ T → harm S → harm T) (i : ι) :
    Ness harm A i ↔ ∃ M, MinSuff harm A M ∧ i ∈ M := by
  constructor
  · rintro ⟨T, hT, -, hh, hn⟩
    obtain ⟨M, hM, hm⟩ := exists_minSuff hT hh
    refine ⟨M, hm, ?_⟩
    by_contra hi
    exact hn (mono (subset_erase.2 ⟨hM, hi⟩) hm.2.1)
  · rintro ⟨M, ⟨hM, hh, hn⟩, hi⟩
    exact ⟨M, hM, hi, hh, hn i hi⟩

omit [DecidableEq ι] in
/-- A but-for cause is a necessary element of a sufficient set. -/
theorem butFor_ness [DecidableEq ι] {i : ι} (h : ButFor harm A i) : Ness harm A i :=
  ⟨A, Subset.rfl, h.1, h.2.1, h.2.2⟩

/-- If the harm needed at least one act, some act is a necessary element of a sufficient set. -/
theorem exists_ness (hA : harm A) (h0 : ¬harm ∅) : ∃ i, Ness harm A i := by
  obtain ⟨M, -, hM, hh, hn⟩ := exists_minSuff Subset.rfl hA
  rcases M.eq_empty_or_nonempty with rfl | ⟨i, hi⟩
  · exact absurd hh h0
  · exact ⟨i, M, hM, hi, hh, hn i hi⟩

/-- The two tests name the same causes exactly when there is one minimal sufficient set. -/
theorem tests_agree_iff (mono : ∀ ⦃S T⦄, S ⊆ T → harm S → harm T) (hA : harm A) :
    (∀ i, ButFor harm A i ↔ Ness harm A i) ↔ ∃! M, MinSuff harm A M := by
  obtain ⟨M, -, hM⟩ := exists_minSuff Subset.rfl hA
  constructor
  · intro h
    have sub : ∀ M M', MinSuff harm A M → MinSuff harm A M' → M' ⊆ M := fun M M' hM hM' i hi =>
      (butFor_iff mono hA i).1 ((h i).2 ((ness_iff mono i).2 ⟨M', hM', hi⟩)) M hM
    exact ⟨M, hM, fun M' hM' => Subset.antisymm (sub M M' hM hM') (sub M' M hM' hM)⟩
  · rintro ⟨N, hN, hu⟩ i
    rw [butFor_iff mono hA, ness_iff mono]
    constructor
    · intro h
      exact ⟨N, hN, h N hN⟩
    · rintro ⟨M', hM', hi⟩ M'' hM''
      rw [hu M'' hM'', ← hu M' hM']
      exact hi

/-- An act that alone would have brought about the harm is a necessary element of a sufficient set. -/
theorem alone_ness {i : ι} (hi : i ∈ A) (h : harm {i}) (h0 : ¬harm ∅) : Ness harm A i :=
  ⟨{i}, singleton_subset_iff.2 hi, mem_singleton_self i, h, by rwa [erase_singleton]⟩

end Acts

/-- Two fires, each enough to burn the house: neither is a but-for cause, each is a necessary element of a sufficient set,
and without both there is no harm. -/
theorem two_fires :
    (∀ i, ¬ButFor (fun S : Finset Bool => S.Nonempty) univ i) ∧
      (∀ i, Ness (fun S : Finset Bool => S.Nonempty) univ i) ∧ ¬(∅ : Finset Bool).Nonempty := by
  refine ⟨?_, fun i => alone_ness (mem_univ i) (singleton_nonempty i) (by simp), by simp⟩
  rintro i ⟨-, -, h⟩
  exact h ⟨!i, by simp⟩

/-- Three acts, any two of which are enough: none is a but-for cause, none is enough alone, and each is a necessary element
of a sufficient set. -/
theorem any_two_of_three :
    (∀ i, ¬ButFor (fun S : Finset (Fin 3) => 2 ≤ S.card) univ i) ∧
      (∀ i : Fin 3, ¬2 ≤ ({i} : Finset (Fin 3)).card) ∧
      ∀ i, Ness (fun S : Finset (Fin 3) => 2 ≤ S.card) univ i := by
  refine ⟨?_, fun i => by simp, fun i => ⟨{i, i + 1}, subset_univ _, by simp, ?_, ?_⟩⟩
  · rintro i ⟨-, -, h⟩
    exact h (by simp)
  · fin_cases i <;> decide
  · fin_cases i <;> decide

/-! ### The later cause -/

/-- Two fires that arrive together: the house burns at time 1 if either is set, and never (0) otherwise. -/
def together (S : Finset Bool) : ℕ := if S.Nonempty then 1 else 0

/-- Two fires of which the second would arrive later: the house burns at time 1 if the first is set, at time 2 if only the
second is, and never (0) otherwise. -/
def race (S : Finset Bool) : ℕ := if true ∈ S then 1 else if false ∈ S then 2 else 0

/-- Whether the house burns is the same function of the fires in both stories.  With the harm "the house burns at time 1",
each fire counts when they arrive together and only the first counts when the second is late. -/
theorem later_fire :
    (∀ S, together S ≠ 0 ↔ race S ≠ 0) ∧ together univ = 1 ∧ race univ = 1 ∧
      (∀ i, Ness (fun S => together S = 1) univ i) ∧ ∀ i, Ness (fun S => race S = 1) univ i ↔ i = true := by
  refine ⟨by decide, by decide, by decide, fun i => ⟨{i}, by simp, by simp, ?_, ?_⟩, fun i => ⟨?_, ?_⟩⟩
  · simp [together]
  · simp [together]
  · rintro ⟨T, -, hi, h, hn⟩
    by_contra hne
    have hf : i = false := by simpa using hne
    subst hf
    have ht : true ∈ T := by
      by_contra ht
      simp only [race, ht, ite_false] at h
      split_ifs at h
      all_goals omega
    exact hn (by simp [race, ht])
  · rintro rfl
    exact ⟨{true}, by simp, by simp, by simp [race], by simp [race]⟩

/-! ### Scope of liability -/

section Scope

variable {R : Type*} [Fintype R] {v : R → ℝ}

/-- The part of the harm that travels by the routes in `S` is at most the whole. -/
theorem scope_le (hv : ∀ r, 0 ≤ v r) (S : Finset R) : ∑ r ∈ S, v r ≤ ∑ r, v r :=
  sum_le_sum_of_subset_of_nonneg (subset_univ S) fun r _ _ => hv r

/-- It is the whole exactly when nothing travels by the other routes. -/
theorem scope_eq_iff [DecidableEq R] (hv : ∀ r, 0 ≤ v r) (S : Finset R) :
    ∑ r ∈ S, v r = ∑ r, v r ↔ ∀ r ∉ S, v r = 0 := by
  rw [← sum_add_sum_compl S v, left_eq_add, sum_eq_zero_iff_of_nonneg fun r _ => hv r]
  simp

/-- The whole does not determine the part. -/
theorem scope_not_determined : ∃ v v' : Bool → ℝ, (∀ r, 0 ≤ v r ∧ 0 ≤ v' r) ∧ ∑ r, v r = ∑ r, v' r ∧
    ∑ r ∈ {true}, v r ≠ ∑ r ∈ {true}, v' r :=
  ⟨fun r => cond r 1 0, fun r => cond r 0 1, by intro r; cases r <;> simp, by simp, by simp⟩

/-- The whole does not determine the part: if some route is inside `S` and some route outside, a whole of `c` leaves every
part from 0 to `c` possible. -/
theorem scope_range {S : Finset R} (hS : S.Nonempty) (hS' : S ≠ univ) (c s : ℝ) :
    (∃ v : R → ℝ, (∀ r, 0 ≤ v r) ∧ ∑ r, v r = c ∧ ∑ r ∈ S, v r = s) ↔ 0 ≤ s ∧ s ≤ c := by
  classical
  constructor
  · rintro ⟨v, hv, rfl, rfl⟩
    exact ⟨sum_nonneg fun r _ => hv r, scope_le hv S⟩
  · rintro ⟨h0, h1⟩
    obtain ⟨a, ha⟩ := hS
    obtain ⟨b, hb⟩ : ∃ b, b ∉ S := by
      by_contra h
      push Not at h
      exact hS' (eq_univ_iff_forall.2 h)
    refine ⟨fun r => (if r = a then s else 0) + (if r = b then c - s else 0), fun r => ?_, ?_, ?_⟩
    · have : 0 ≤ c - s := by linarith
      positivity
    · rw [sum_add_distrib]
      simp
    · rw [sum_add_distrib]
      simp [ha, hb]

/-- What a trial of the whole conduct says about the scope: with the two risks `p₁` and `p₀`, the but-for cases harmed by a
route in `S` can have every probability from 0 to the smaller of `p₁` and `1 - p₀`, and no other. -/
theorem scope_trial {S : Finset R} (hS : S.Nonempty) (hS' : S ≠ univ) {p₁ p₀ : ℝ} (h₁ : p₁ ≤ 1) (h₀ : 0 ≤ p₀)
    (s : ℝ) :
    (∃ (j : Bool → Bool → ℝ) (v : R → ℝ), IsCoupling p₁ p₀ j ∧ (∀ r, 0 ≤ v r) ∧ ∑ r, v r = j true false ∧
      ∑ r ∈ S, v r = s) ↔ 0 ≤ s ∧ s ≤ min p₁ (1 - p₀) := by
  constructor
  · rintro ⟨j, v, ⟨h0, h1, hp, hq⟩, hv, e, e'⟩
    obtain ⟨a, b⟩ := (scope_range hS hS' _ _).1 ⟨v, hv, e, e'⟩
    simp only [Fintype.sum_bool] at h1 hp hq
    have c1 := h0 true true
    have c2 := h0 false true
    have c3 := h0 false false
    exact ⟨a, le_min (by linarith) (by linarith)⟩
  · rintro ⟨a, b⟩
    obtain ⟨v, hv, e, e'⟩ := (scope_range hS hS' (min p₁ (1 - p₀)) s).2 ⟨a, b⟩
    have m1 : min p₁ (1 - p₀) ≤ p₁ := min_le_left _ _
    have m2 : min p₁ (1 - p₀) ≤ 1 - p₀ := min_le_right _ _
    have m3 : p₁ - p₀ ≤ min p₁ (1 - p₀) := le_min (by linarith) (by linarith)
    refine ⟨fun a b => match a, b with
      | true, true => p₁ - min p₁ (1 - p₀)
      | true, false => min p₁ (1 - p₀)
      | false, true => p₀ - p₁ + min p₁ (1 - p₀)
      | false, false => 1 - p₀ - min p₁ (1 - p₀), v, ⟨?_, ?_, ?_, ?_⟩, hv, e, e'⟩
    · rintro (_ | _) (_ | _) <;> dsimp only <;> [linarith; linarith; exact a.trans b; linarith]
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring
    · simp only [Fintype.sum_bool]; ring

end Scope

/-! ### Elements of a claim -/

section Elements

open scoped Classical in
/-- The probability of an event under a weight on a finite set. -/
noncomputable def prob {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (E : Ω → Prop) : ℝ := ∑ ω, if E ω then w ω else 0

variable {Ω ι : Type*} [Fintype Ω] [Fintype ι] {w : Ω → ℝ} {E : ι → Ω → Prop}

/-- All the elements together are at least as probable as one minus the sum of the doubts. -/
theorem elements_lower (hw : IsLaw w) : 1 - ∑ i, (1 - prob w (E i)) ≤ prob w (fun ω => ∀ i, E i ω) := by
  classical
  have e : ∀ i, 1 - prob w (E i) = ∑ ω, if E i ω then 0 else w ω := by
    intro i
    rw [← hw.2, prob, ← sum_sub_distrib]
    exact sum_congr rfl fun ω _ => by split_ifs <;> simp
  have e' : 1 - prob w (fun ω => ∀ i, E i ω) = ∑ ω, if ∀ i, E i ω then 0 else w ω := by
    rw [← hw.2, prob, ← sum_sub_distrib]
    exact sum_congr rfl fun ω _ => by split_ifs <;> simp
  have key : ∑ ω, (if ∀ i, E i ω then 0 else w ω) ≤ ∑ i, ∑ ω, if E i ω then 0 else w ω := by
    rw [sum_comm]
    refine sum_le_sum fun ω _ => ?_
    split_ifs with h
    · exact sum_nonneg fun i _ => by split_ifs <;> [exact le_rfl; exact hw.1 ω]
    · push Not at h
      obtain ⟨i, hi⟩ := h
      calc w ω = if E i ω then 0 else w ω := by rw [ite_eq_right hi]
        _ ≤ _ := single_le_sum (f := fun i => if E i ω then 0 else w ω)
            (fun i _ => by split_ifs <;> [exact le_rfl; exact hw.1 ω]) (mem_univ i)
  simp_rw [e]
  linarith

omit [Fintype ι] in
/-- All the elements together are at most as probable as each of them. -/
theorem elements_upper (hw : IsLaw w) (i : ι) : prob w (fun ω => ∀ i, E i ω) ≤ prob w (E i) := by
  classical
  refine sum_le_sum fun ω _ => ?_
  split_ifs with h h' h'
  · exact le_rfl
  · exact absurd (h i) h'
  · exact hw.1 ω
  · exact le_rfl

omit [Fintype ι] in
/-- If the whole claim is above the standard `t`, so is each element. -/
theorem whole_each (hw : IsLaw w) {t : ℝ} (h : t < prob w (fun ω => ∀ i, E i ω)) (i : ι) : t < prob w (E i) :=
  h.trans_le (elements_upper hw i)

/-- The lower bound is attained whenever the doubts add up to at most one: let no two elements fail together. -/
theorem elements_sharp (q : ι → ℝ) (hq : ∀ i, q i ≤ 1) (h : ∑ i, (1 - q i) ≤ 1) :
    ∃ w : Option ι → ℝ, IsLaw w ∧ (∀ i, prob w (fun ω => ω ≠ some i) = q i) ∧
      prob w (fun ω => ∀ i, ω ≠ some i) = 1 - ∑ i, (1 - q i) := by
  classical
  refine ⟨fun ω => ω.elim (1 - ∑ i, (1 - q i)) fun i => 1 - q i, ⟨?_, ?_⟩, fun i => ?_, ?_⟩
  · rintro (_ | i)
    · simpa using h
    · simpa using hq i
  · rw [Fintype.sum_option]
    simp
  · unfold prob
    rw [Fintype.sum_option]
    refine (congrArg₂ (· + ·) (?_ : _ = 1 - ∑ i, (1 - q i)) (?_ : _ = ∑ k ∈ univ.erase i, (1 - q k))).trans ?_
    · simp
    · rw [← add_sum_erase univ _ (mem_univ i)]
      refine (congrArg₂ (· + ·) (?_ : _ = (0 : ℝ)) (sum_congr rfl fun k hk => ?_)).trans (zero_add _)
      · simp
      · simp [ne_of_mem_erase hk]
    · have := add_sum_erase univ (fun k => 1 - q k) (mem_univ i)
      beta_reduce at this ⊢
      linarith
  · unfold prob
    rw [Fintype.sum_option]
    simp

/-- The upper bound is always attained: let the least probable element hold only when all the others do. -/
theorem elements_upper_sharp [DecidableEq ι] (q : ι → ℝ) (h0 : ∀ i, 0 ≤ q i) (h1 : ∀ i, q i ≤ 1) (i₀ : ι) (hmin : ∀ i, q i₀ ≤ q i) :
    ∃ (w : Option (ι → Bool) → ℝ) (E : ι → Option (ι → Bool) → Prop), IsLaw w ∧ (∀ i, prob w (E i) = q i) ∧
      prob w (fun ω => ∀ i, E i ω) = q i₀ := by
  classical
  set m := q i₀ with hm
  have hm1 : 0 ≤ 1 - m := by linarith [h1 i₀]
  -- outside the common part the elements are independent, with these probabilities
  let s : ι → ℝ := fun i => (q i - m) / (1 - m)
  have s0 : ∀ i, 0 ≤ s i := fun i => div_nonneg (by linarith [hmin i]) hm1
  have s1 : ∀ i, s i ≤ 1 := fun i => div_le_one_of_le₀ (by linarith [h1 i]) hm1
  have sm : ∀ i, m + (1 - m) * s i = q i := by
    intro i
    rcases hm1.eq_or_lt with h | h
    · rw [← h, zero_mul]
      linarith [h1 i, hmin i]
    · have : (1 - m) * s i = q i - m := mul_div_cancel₀ _ h.ne'
      linarith
  let f : ι → Bool → ℝ := fun i b => cond b (s i) (1 - s i)
  have hf : IsStoch f := by
    refine ⟨fun i b => ?_, fun i => by simp [f]⟩
    cases b
    · exact sub_nonneg.2 (s1 i)
    · exact s0 i
  obtain ⟨⟨n0, n1⟩, hmar⟩ := coupling_exists hf
  have part : ∀ (F : (ι → Bool) → Prop), prob (fun ω : Option (ι → Bool) =>
      ω.elim m fun r => (1 - m) * ∏ i, f i (r i)) (fun ω => ∀ r, ω = some r → F r)
      = m + (1 - m) * ∑ r, if F r then ∏ i, f i (r i) else 0 := by
    intro F
    unfold prob
    rw [Fintype.sum_option, mul_sum]
    refine congrArg₂ (· + ·) (by simp) (sum_congr rfl fun r _ => ?_)
    by_cases hr : F r <;> simp [hr]
  have marg : ∀ i, ∑ r : ι → Bool, (if r i = true then ∏ i, f i (r i) else 0) = s i := fun i => by
    rw [← show f i true = s i from rfl, ← hmar i true]
  refine ⟨fun ω => ω.elim m fun r => (1 - m) * ∏ i, f i (r i), fun i ω => ∀ r, ω = some r → r i = true, ⟨?_, ?_⟩,
    fun i => ?_, ?_⟩
  · rintro (_ | r)
    · exact h0 i₀
    · exact mul_nonneg hm1 (n0 r)
  · rw [Fintype.sum_option]
    simp only [Option.elim_none, Option.elim_some]
    rw [← mul_sum, n1]
    ring
  · rw [part fun r => r i = true, ← sm i, ← marg i]
    congr 2
    exact sum_congr rfl fun r _ => by congr
  · have e : (fun ω : Option (ι → Bool) => ∀ i, ∀ r, ω = some r → r i = true) = fun ω => ∀ r, ω = some r → ∀ i, r i = true := by
      funext ω
      exact propext ⟨fun h r hr i => h i r hr, fun h i r hr => h r hr i⟩
    rw [e, part fun r => ∀ i, r i = true]
    have z : s i₀ = 0 := by simp [s, ← hm]
    have : ∑ r : ι → Bool, (if ∀ i, r i = true then ∏ i, f i (r i) else 0) = 0 := by
      have le : ∑ r : ι → Bool, (if ∀ i, r i = true then ∏ i, f i (r i) else 0)
          ≤ ∑ r : ι → Bool, (if r i₀ = true then ∏ i, f i (r i) else 0) := by
        refine sum_le_sum fun r _ => ?_
        by_cases hr : ∀ i, r i = true
        · simp [hr]
        · rw [ite_eq_right hr]
          split_ifs <;> [exact n0 r; exact le_rfl]
      rw [marg i₀, z] at le
      exact le_antisymm le (sum_nonneg fun r _ => by split_ifs <;> [exact n0 r; exact le_rfl])
    have : m + (1 - m) * (∑ r : ι → Bool, if ∀ i, r i = true then ∏ i, f i (r i) else 0) = m := by rw [this]; ring
    convert this using 4 with r
    split_ifs <;> rfl

/-- The claim can have probability `c` when element `i` has probability `q i`: some law on the patterns of which elements hold
has these probabilities. -/
def Possible [DecidableEq ι] (q : ι → ℝ) (c : ℝ) : Prop :=
  ∃ w : (ι → Bool) → ℝ, (∀ r, 0 ≤ w r) ∧ prob w (fun _ => True) = 1 ∧ (∀ i, prob w (fun r => r i = true) = q i) ∧
    prob w (fun r => ∀ i, r i = true) = c

end Elements

section Range

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {q : ι → ℝ}

theorem prob_true {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) : prob w (fun _ => True) = ∑ ω, w ω := by
  simp [prob]

theorem prob_nonneg {Ω : Type*} [Fintype Ω] {w : Ω → ℝ} (hw : ∀ ω, 0 ≤ w ω) (E : Ω → Prop) : 0 ≤ prob w E :=
  sum_nonneg fun ω _ => by split_ifs <;> [exact hw ω; exact le_rfl]

/-- Any law and any events give a possible value: record which elements hold. -/
theorem possible_of_law {Ω : Type*} [Fintype Ω] {w : Ω → ℝ} (hw : IsLaw w) (E : ι → Ω → Prop) :
    Possible (fun i => prob w (E i)) (prob w (fun ω => ∀ i, E i ω)) := by
  classical
  let pat : Ω → ι → Bool := fun ω i => decide (E i ω)
  have push : ∀ F : (ι → Bool) → Prop,
      prob (fun r => ∑ ω, if pat ω = r then w ω else 0) F = prob w (fun ω => F (pat ω)) := by
    intro F
    unfold prob
    have : ∀ r, (if F r then ∑ ω, (if pat ω = r then w ω else 0) else 0)
        = ∑ ω, if pat ω = r then (if F (pat ω) then w ω else 0) else 0 := by
      intro r
      split_ifs with h
      · refine sum_congr rfl fun ω _ => ?_
        by_cases h1 : pat ω = r
        · simp [h1, h]
        · simp [h1]
      · refine (sum_eq_zero fun ω _ => ?_).symm
        split_ifs with h1 h2
        · exact absurd (h1 ▸ h2) h
        · rfl
        · rfl
    simp_rw [this]
    rw [sum_comm]
    exact sum_congr rfl fun ω _ => by simp
  refine ⟨fun r => ∑ ω, if pat ω = r then w ω else 0, fun r => sum_nonneg fun ω _ => ?_, ?_, fun i => ?_, ?_⟩
  · split_ifs <;> [exact hw.1 ω; exact le_rfl]
  · rw [push, prob_true, hw.2]
  · rw [push]
    simp [pat]
  · rw [push]
    simp [pat]

/-- Mixtures of possible values are possible. -/
theorem possible_mix {a b s : ℝ} (ha : Possible q a) (hb : Possible q b) (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    Possible q (s * a + (1 - s) * b) := by
  obtain ⟨w, w0, w1, wq, wc⟩ := ha
  obtain ⟨v, v0, v1, vq, vc⟩ := hb
  have lin : ∀ F : (ι → Bool) → Prop, prob (fun r => s * w r + (1 - s) * v r) F = s * prob w F + (1 - s) * prob v F := by
    intro F
    unfold prob
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun r _ => by split_ifs <;> ring
  refine ⟨fun r => s * w r + (1 - s) * v r, fun r => ?_, ?_, fun i => ?_, ?_⟩
  · exact add_nonneg (mul_nonneg h0 (w0 r)) (mul_nonneg (by linarith) (v0 r))
  · rw [lin, w1, v1]
    ring
  · rw [lin, wq, vq]
    ring
  · rw [lin, wc, vc]

/-- If the doubts add up to at least one, the claim can have probability zero: let some element always fail. -/
theorem possible_zero (h0 : ∀ i, 0 ≤ q i) (h1 : ∀ i, q i ≤ 1) (h : 1 ≤ ∑ i, (1 - q i)) : Possible q 0 := by
  classical
  set D := ∑ i, (1 - q i) with hD
  have hDpos : 0 < D := by linarith
  -- one element `k` is chosen to fail, with probability `e k`; the others fail independently on top of that
  let e : ι → ℝ := fun i => (1 - q i) / D
  have e0 : ∀ i, 0 ≤ e i := fun i => div_nonneg (by linarith [h1 i]) hDpos.le
  have ele : ∀ i, e i ≤ 1 - q i := fun i => div_le_self (by linarith [h1 i]) h
  have es : ∑ i, e i = 1 := by
    rw [← sum_div, ← hD, div_self hDpos.ne']
  have e1 : ∀ i, e i ≤ 1 := fun i => by linarith [ele i, h0 i]
  let s : ι → ℝ := fun i => (1 - q i - e i) / (1 - e i)
  have s0 : ∀ i, 0 ≤ s i := fun i => div_nonneg (by linarith [ele i]) (by linarith [e1 i])
  have s1 : ∀ i, s i ≤ 1 := fun i => div_le_one_of_le₀ (by linarith [h0 i]) (by linarith [e1 i])
  have hs : ∀ i, (1 - e i) * (1 - s i) = q i := by
    intro i
    rcases (e1 i).eq_or_lt with hh | hh
    · rw [hh, sub_self, zero_mul]
      linarith [ele i, h0 i]
    · have : (1 - e i) * s i = 1 - q i - e i := mul_div_cancel₀ _ (by linarith)
      linarith
  let f : ι → Bool → ℝ := fun i b => cond b (1 - s i) (s i)
  have hf : IsStoch f := by
    refine ⟨fun i b => ?_, fun i => by simp [f]⟩
    cases b
    · exact s0 i
    · exact sub_nonneg.2 (s1 i)
  obtain ⟨⟨n0, n1⟩, hmar⟩ := coupling_exists hf
  have hw : IsLaw (fun ω : ι × (ι → Bool) => e ω.1 * ∏ i, f i (ω.2 i)) := by
    refine ⟨fun ω => mul_nonneg (e0 _) (n0 ω.2), ?_⟩
    rw [Fintype.sum_prod_type]
    simp_rw [← mul_sum]
    rw [n1, ← sum_mul, es, one_mul]
  have key := possible_of_law hw (fun i ω => ω.1 ≠ i ∧ ω.2 i = true)
  have hq : (fun i => prob (fun ω : ι × (ι → Bool) => e ω.1 * ∏ i, f i (ω.2 i)) (fun ω => ω.1 ≠ i ∧ ω.2 i = true)) = q := by
    funext i
    unfold prob
    rw [Fintype.sum_prod_type]
    have step : ∀ k, ∑ r : ι → Bool, (if k ≠ i ∧ r i = true then e k * ∏ i, f i (r i) else 0)
        = (if k = i then 0 else e k) * (1 - s i) := by
      intro k
      rw [← show f i true = 1 - s i from rfl, ← hmar i true, mul_sum]
      refine sum_congr rfl fun r _ => ?_
      by_cases hk : k = i <;> by_cases hr : r i = true <;> simp [hk, hr]
    have conv : ∀ k, ∑ r : ι → Bool, (@ite ℝ (k ≠ i ∧ r i = true) (Classical.propDecidable _) (e k * ∏ i, f i (r i)) 0)
        = ∑ r : ι → Bool, (if k ≠ i ∧ r i = true then e k * ∏ i, f i (r i) else 0) :=
      fun k => sum_congr rfl fun r _ => by split_ifs <;> rfl
    refine (sum_congr rfl fun k _ => (conv k).trans (step k)).trans ?_
    rw [← sum_mul]
    have : ∑ k, (if k = i then 0 else e k) = 1 - e i := by
      have h2 := add_sum_erase univ e (mem_univ i)
      have h3 : ∑ k, (if k = i then 0 else e k) = ∑ k ∈ univ.erase i, e k := by
        rw [← add_sum_erase univ _ (mem_univ i)]
        simp only [ite_true, zero_add]
        exact sum_congr rfl fun k hk => by rw [ite_eq_right (ne_of_mem_erase hk)]
      rw [h3]
      linarith
    rw [this, hs]
  have hz : prob (fun ω : ι × (ι → Bool) => e ω.1 * ∏ i, f i (ω.2 i)) (fun ω => ∀ i, ω.1 ≠ i ∧ ω.2 i = true) = 0 :=
    sum_eq_zero fun ω _ => ite_eq_right fun hh => (hh ω.1).1 rfl
  rw [hq, hz] at key
  exact key

/-- The sharp range of a claim: exactly these values are possible. -/
theorem claim_iff [Nonempty ι] (h0 : ∀ i, 0 ≤ q i) (h1 : ∀ i, q i ≤ 1) (c : ℝ) :
    Possible q c ↔ max 0 (1 - ∑ i, (1 - q i)) ≤ c ∧ ∀ i, c ≤ q i := by
  constructor
  · rintro ⟨w, w0, w1, wq, rfl⟩
    have hw : IsLaw w := ⟨w0, by rw [← prob_true, w1]⟩
    have low := elements_lower hw (E := fun i r => r i = true)
    simp_rw [wq] at low
    exact ⟨max_le (prob_nonneg w0 _) low, fun i => by
      rw [← wq i]
      exact elements_upper hw (E := fun i r => r i = true) i⟩
  · rintro ⟨hl, hu⟩
    have lowest : Possible q (max 0 (1 - ∑ i, (1 - q i))) := by
      rcases le_total (∑ i, (1 - q i)) 1 with h | h
      · obtain ⟨w, hw, wq, wc⟩ := elements_sharp q h1 h
        have := possible_of_law hw (fun i ω => ω ≠ some i)
        rw [funext wq, wc] at this
        rwa [max_eq_right (by linarith)]
      · rw [max_eq_left (by linarith)]
        exact possible_zero h0 h1 h
    obtain ⟨i₀, hi₀⟩ := Finite.exists_min q
    have highest : Possible q (q i₀) := by
      obtain ⟨w, E, hw, wq, wc⟩ := elements_upper_sharp q h0 h1 i₀ hi₀
      have := possible_of_law hw E
      rwa [funext wq, wc] at this
    set lo := max 0 (1 - ∑ i, (1 - q i))
    rcases (hl.trans (hu i₀)).eq_or_lt with h | h
    · have : c = q i₀ := le_antisymm (hu i₀) (h ▸ hl)
      rwa [this]
    · have pos : 0 < q i₀ - lo := by linarith
      have := possible_mix lowest highest (s := (q i₀ - c) / (q i₀ - lo)) (div_nonneg (by linarith [hu i₀]) pos.le)
        (div_le_one_of_le₀ (by linarith) pos.le)
      have e : (q i₀ - c) / (q i₀ - lo) * lo + (1 - (q i₀ - c) / (q i₀ - lo)) * q i₀ = c := by
        field_simp
        ring
      rwa [e] at this

/-- Certainty is the only standard `t > 0` that passes from two or more elements to the claim: if each element meets it, so
does the whole. -/
theorem certainty_only [Nontrivial ι] {t : ℝ} (h0 : 0 < t) (h1 : t ≤ 1) :
    (∀ (q : ι → ℝ) (c : ℝ), Possible q c → (∀ i, t ≤ q i) → t ≤ c) ↔ t = 1 := by
  constructor
  · intro h
    have low := (claim_iff (q := fun _ : ι => t) (fun _ => h0.le) (fun _ => h1) (max 0 (1 - ∑ _i : ι, (1 - t)))).2
      ⟨le_rfl, fun i => max_le h0.le (by
        have := single_le_sum (f := fun _ : ι => 1 - t) (fun _ _ => by linarith) (mem_univ i)
        linarith)⟩
    have := h _ _ low fun _ => le_rfl
    rw [sum_const, card_univ, nsmul_eq_mul] at this
    have two : (2 : ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.one_lt_card
    have := (le_max_iff.1 this).resolve_left h0.not_ge
    nlinarith
  · rintro rfl q c hc hq
    obtain ⟨w, w0, w1, wq, rfl⟩ := hc
    have hw : IsLaw w := ⟨w0, by rw [← prob_true, w1]⟩
    have low := elements_lower hw (E := fun i r => r i = true)
    simp_rw [wq] at low
    have : ∑ i, (1 - q i) ≤ 0 := sum_nonpos fun i _ => by linarith [hq i]
    linarith

end Range

section Standards

variable {Ω ι : Type*} [Fintype Ω] [Fintype ι] {w : Ω → ℝ} {E : ι → Ω → Prop}

/-- If each of `n` elements is more probable than `1 - (1 - t) / n`, all together are more probable than `t`. -/
theorem elements_enough [Nonempty ι] (hw : IsLaw w) {t : ℝ}
    (h : ∀ i, 1 - (1 - t) / Fintype.card ι < prob w (E i)) : t < prob w (fun ω => ∀ i, E i ω) := by
  refine lt_of_lt_of_le ?_ (elements_lower hw)
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have : ∑ i, (1 - prob w (E i)) < ∑ _i : ι, (1 - t) / Fintype.card ι :=
    sum_lt_sum_of_nonempty univ_nonempty fun i _ => by linarith [h i]
  rw [sum_const, card_univ, nsmul_eq_mul, mul_div_cancel₀ _ hn.ne'] at this
  linarith

/-- That threshold cannot be lowered: with each element exactly there, all together can have probability exactly `t`.  For
`t = 0` each element can have probability `1 - 1 / n` while the claim has probability zero. -/
theorem elements_borderline [Nonempty ι] {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    ∃ w : Option ι → ℝ, IsLaw w ∧ (∀ i, prob w (fun ω => ω ≠ some i) = 1 - (1 - t) / Fintype.card ι) ∧
      prob w (fun ω => ∀ i, ω ≠ some i) = t := by
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hs : ∑ _i : ι, (1 - (1 - (1 - t) / Fintype.card ι)) = 1 - t := by
    rw [sum_const, card_univ, nsmul_eq_mul, sub_sub_cancel, mul_div_cancel₀ _ hn.ne']
  obtain ⟨w, hw, a, b⟩ := elements_sharp (fun _ : ι => 1 - (1 - t) / Fintype.card ι)
    (fun _ => by have : 0 ≤ (1 - t) / Fintype.card ι := div_nonneg (by linarith) hn.le
                 linarith) (by rw [hs]; linarith)
  exact ⟨w, hw, a, by rw [b, hs]; ring⟩

/-! ### Three readings of "each element" -/

omit [Fintype ι] in
/-- Nested elements: if one element contains all the others, the claim is exactly as probable as that element. -/
theorem nested {i₀ : ι} (h : ∀ ω, E i₀ ω → ∀ i, E i ω) : prob w (fun ω => ∀ i, E i ω) = prob w (E i₀) := by
  classical
  refine sum_congr rfl fun ω _ => ?_
  by_cases hi : E i₀ ω
  · rw [ite_eq_left hi, ite_eq_left (h ω hi)]
  · rw [ite_eq_right hi, ite_eq_right fun hall => hi (hall i₀)]

omit [Fintype ι] in
/-- For nested elements the standard is met by each element if and only if it is met by the claim. -/
theorem nested_iff (hw : IsLaw w) {i₀ : ι} (h : ∀ ω, E i₀ ω → ∀ i, E i ω) (t : ℝ) :
    t < prob w (fun ω => ∀ i, E i ω) ↔ ∀ i, t < prob w (E i) :=
  ⟨fun hc i => whole_each hw hc i, fun hc => by rw [nested h]; exact hc i₀⟩

omit [Fintype ι] in
/-- The first `k` of `n` elements hold. -/
def First {n : ℕ} (E : Fin n → Ω → Prop) (k : ℕ) (ω : Ω) : Prop := ∀ i : Fin n, i.val < k → E i ω

/-- Step by step: if each next element is more probable than `t` given that the earlier ones hold, the claim is more probable
than `t ^ n`. -/
theorem stepwise {n : ℕ} (hn : 0 < n) {E : Fin n → Ω → Prop} (hw : IsLaw w) {t : ℝ} (ht : 0 ≤ t)
    (h : ∀ k < n, t * prob w (First E k) < prob w (First E (k + 1))) : t ^ n < prob w (fun ω => ∀ i, E i ω) := by
  have all : prob w (fun ω => ∀ i, E i ω) = prob w (First E n) := by
    congr 1
    funext ω
    simp [First]
  have zero : prob w (First E 0) = 1 := by simp [prob, First, hw.2]
  rw [all]
  have key : ∀ m, 0 < m → m ≤ n → t ^ m < prob w (First E m) := by
    intro m
    induction m with
    | zero => exact fun h => absurd h (lt_irrefl 0)
    | succ m ih =>
      intro _ hm
      rcases Nat.eq_zero_or_pos m with rfl | hp
      · simpa [zero] using h 0 hn
      · calc t ^ (m + 1) = t * t ^ m := pow_succ' t m
          _ ≤ t * prob w (First E m) := mul_le_mul_of_nonneg_left (ih hp (by omega)).le ht
          _ < prob w (First E (m + 1)) := h m (by omega)
  exact key n hn le_rfl

/-- The law under which `n` elements are independent and each has probability `q`. -/
def independent (n : ℕ) (q : ℝ) (r : Fin n → Bool) : ℝ := ∏ i, cond (r i) q (1 - q)

theorem independent_first {n k : ℕ} (hk : k ≤ n) (q : ℝ) :
    prob (independent n q) (First (fun i r => r i = true) k) = q ^ k := by
  classical
  have e : ∀ r : Fin n → Bool, (if First (fun i r => r i = true) k r then independent n q r else 0) =
      ∏ i : Fin n, if i.val < k then cond (r i) q 0 else cond (r i) q (1 - q) := by
    intro r
    by_cases h : First (fun i r => r i = true) k r
    · rw [ite_eq_left h]
      refine prod_congr rfl fun i _ => ?_
      by_cases hi : i.val < k
      · rw [ite_eq_left hi, h i hi]; rfl
      · rw [ite_eq_right hi]
    · rw [ite_eq_right h]
      simp only [First, not_forall] at h
      obtain ⟨i, hi, hr⟩ := h
      refine (prod_eq_zero (mem_univ i) ?_).symm
      rw [ite_eq_left hi, Bool.eq_false_iff.2 hr]; rfl
  have s : ∏ i : Fin n, ∑ b : Bool, (if i.val < k then cond b q 0 else cond b q (1 - q)) =
      ∑ r : Fin n → Bool, ∏ i : Fin n, if i.val < k then cond (r i) q 0 else cond (r i) q (1 - q) := by
    rw [prod_univ_sum, Fintype.piFinset_univ]
  unfold prob
  rw [sum_congr rfl fun r _ => e r, ← s]
  have f : ∀ i : Fin n, ∑ b : Bool, (if i.val < k then cond b q 0 else cond b q (1 - q)) = if i.val < k then q else 1 := by
    intro i
    split_ifs <;> simp
  rw [prod_congr rfl fun i _ => f i, prod_ite, prod_const, prod_const_one, mul_one]
  congr 1
  rw [Fin.card_filter_val_lt]
  omega

/-- The power cannot be raised: for every `ε > 0` there are independent elements of one probability `q > t` that meet the
condition of `stepwise` and give the claim a probability below `t ^ n + ε`. -/
theorem stepwise_sharp {t ε : ℝ} (h0 : 0 ≤ t) (h1 : t < 1) (hε : 0 < ε) (n : ℕ) :
    ∃ q, t < q ∧ q < 1 ∧ IsLaw (independent n q) ∧
      (∀ k < n, t * prob (independent n q) (First (fun i r => r i = true) k) <
        prob (independent n q) (First (fun i r => r i = true) (k + 1))) ∧
      prob (independent n q) (fun r => ∀ i, r i = true) = q ^ n ∧ q ^ n < t ^ n + ε := by
  have c : Filter.Tendsto (fun q : ℝ => q ^ n) (nhdsWithin t (Set.Ioi t)) (nhds (t ^ n)) :=
    ((continuous_pow n).tendsto t).mono_left nhdsWithin_le_nhds
  have e₁ := c.eventually (gt_mem_nhds (lt_add_of_pos_right (t ^ n) hε))
  have e₂ : ∀ᶠ q in nhdsWithin t (Set.Ioi t), q ∈ Set.Ioo t 1 := Ioo_mem_nhdsGT h1
  obtain ⟨q, hq, hq'⟩ := (e₁.and e₂).exists
  have pos : 0 < q := h0.trans_lt hq'.1
  refine ⟨q, hq'.1, hq'.2, ⟨fun r => prod_nonneg fun i _ => ?_, ?_⟩, fun k hk => ?_, ?_, hq⟩
  · cases r i
    · simpa using hq'.2.le
    · simpa using pos.le
  · have := independent_first (Nat.zero_le n) q
    simpa [prob, First] using this
  · rw [independent_first hk.le, independent_first hk, pow_succ']
    exact mul_lt_mul_of_pos_right hq'.1 (pow_pos pos k)
  · rw [← independent_first le_rfl q]
    congr 1
    funext r
    simp [First]
/-- Of events that exclude one another at most one is more probable than one half. -/
theorem at_most_one (hw : IsLaw w) (hE : ∀ i k, i ≠ k → ∀ ω, ¬(E i ω ∧ E k ω)) {i k : ι}
    (hi : 1 / 2 < prob w (E i)) (hk : 1 / 2 < prob w (E k)) : i = k := by
  classical
  by_contra hne
  have : prob w (E i) + prob w (E k) ≤ 1 := by
    rw [← hw.2, prob, prob, ← sum_add_distrib]
    refine sum_le_sum fun ω _ => ?_
    have := hE i k hne ω
    have := hw.1 ω
    split_ifs <;> first | (exfalso; tauto) | linarith
  linarith

/-- One of two did it, equally probably: together they are certain and neither is more probable than one half. -/
theorem one_of_two : ∃ w : Bool → ℝ, IsLaw w ∧ (∀ i, prob w (fun ω => ω = i) = 1 / 2) ∧
    prob w (fun ω => ω = true ∨ ω = false) = 1 := by
  refine ⟨fun _ => 1 / 2, ⟨fun _ => by norm_num, by norm_num⟩, fun i => ?_, ?_⟩
  · cases i <;> simp [prob]
  · simp [prob]

end Standards

/-- Twelve jurors, and at least nine say yes to each question, not necessarily the same nine: all but three per question say
yes to everything. -/
theorem jurors {ι : Type*} [Fintype ι] [DecidableEq ι] (yes : ι → Finset (Fin 12)) (h : ∀ i, 9 ≤ (yes i).card) :
    12 ≤ (univ.filter fun k => ∀ i, k ∈ yes i).card + 3 * Fintype.card ι := by
  have cover : (univ : Finset (Fin 12)) ⊆ (univ.filter fun k => ∀ i, k ∈ yes i) ∪ univ.biUnion fun i => (yes i)ᶜ := by
    intro k _
    by_cases hk : ∀ i, k ∈ yes i
    · exact mem_union_left _ (by simpa using hk)
    · push Not at hk
      obtain ⟨i, hi⟩ := hk
      exact mem_union_right _ (mem_biUnion.2 ⟨i, mem_univ i, mem_compl.2 hi⟩)
  have no : (univ.biUnion fun i => (yes i)ᶜ).card ≤ ∑ _i : ι, 3 := by
    refine card_biUnion_le.trans (sum_le_sum fun i _ => ?_)
    rw [card_compl, Fintype.card_fin]
    have := h i
    omega
  have := (card_le_card cover).trans (card_union_le _ _)
  rw [card_univ, Fintype.card_fin] at this
  rw [sum_const, card_univ, smul_eq_mul] at no
  omega

/-- With three questions exactly three jurors may be left who say yes to all, and with four questions none. -/
theorem jurors_few : (∃ yes : Fin 3 → Finset (Fin 12), (∀ i, (yes i).card = 9) ∧
      (univ.filter fun k => ∀ i, k ∈ yes i).card = 3) ∧
    ∃ yes : Fin 4 → Finset (Fin 12), (∀ i, (yes i).card = 9) ∧ ∀ k, ∃ i, k ∉ yes i :=
  ⟨⟨fun i => univ.filter fun k => k.val % 4 ≠ i.val, by decide, by decide⟩,
    fun i => univ.filter fun k => k.val % 4 ≠ i.val, by decide, by decide⟩

end CausalLaw

#print axioms CausalLaw.coupling_exists
#print axioms CausalLaw.couples_bool
#print axioms CausalLaw.necessity_iff
#print axioms CausalLaw.necessity_ends
#print axioms CausalLaw.upper_eq_one_iff
#print axioms CausalLaw.necessity_identified_iff
#print axioms CausalLaw.random_assignment
#print axioms CausalLaw.shown_iff
#print axioms CausalLaw.refuted_iff
#print axioms CausalLaw.unprotected
#print axioms CausalLaw.unprotected_iff
#print axioms CausalLaw.general_iff
#print axioms CausalLaw.general_never_iff
#print axioms CausalLaw.evidence_splits
#print axioms CausalLaw.evidence_overturns
#print axioms CausalLaw.brought_forward
#print axioms CausalLaw.brought_forward_gap
#print axioms CausalLaw.records_iff
#print axioms CausalLaw.records_unique
#print axioms CausalLaw.trial_alone
#print axioms CausalLaw.exists_minSuff
#print axioms CausalLaw.harm_iff_branch
#print axioms CausalLaw.butFor_iff
#print axioms CausalLaw.ness_iff
#print axioms CausalLaw.butFor_ness
#print axioms CausalLaw.exists_ness
#print axioms CausalLaw.tests_agree_iff
#print axioms CausalLaw.alone_ness
#print axioms CausalLaw.two_fires
#print axioms CausalLaw.any_two_of_three
#print axioms CausalLaw.later_fire
#print axioms CausalLaw.scope_le
#print axioms CausalLaw.scope_eq_iff
#print axioms CausalLaw.scope_not_determined
#print axioms CausalLaw.scope_range
#print axioms CausalLaw.scope_trial
#print axioms CausalLaw.elements_lower
#print axioms CausalLaw.elements_upper
#print axioms CausalLaw.whole_each
#print axioms CausalLaw.elements_sharp
#print axioms CausalLaw.elements_upper_sharp
#print axioms CausalLaw.prob_true
#print axioms CausalLaw.prob_nonneg
#print axioms CausalLaw.possible_of_law
#print axioms CausalLaw.possible_mix
#print axioms CausalLaw.possible_zero
#print axioms CausalLaw.claim_iff
#print axioms CausalLaw.certainty_only
#print axioms CausalLaw.elements_enough
#print axioms CausalLaw.elements_borderline
#print axioms CausalLaw.nested
#print axioms CausalLaw.nested_iff
#print axioms CausalLaw.stepwise
#print axioms CausalLaw.independent_first
#print axioms CausalLaw.stepwise_sharp
#print axioms CausalLaw.at_most_one
#print axioms CausalLaw.one_of_two
#print axioms CausalLaw.jurors
#print axioms CausalLaw.jurors_few
