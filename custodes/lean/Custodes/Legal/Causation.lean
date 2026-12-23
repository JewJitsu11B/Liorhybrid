import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith.Frontend
import Mathlib.Tactic.Positivity.Basic
import Mathlib.Tactic.Ring.RingNF

/-! # Proximate causation and its counterpart: cause in fact and scope are two questions (v0.1.9 step LG)

The legal idea. To say that one event proximately caused another “is a way of making two separate but related assertions”: that
the one caused the other in fact, and that it has a sufficient connection to the result (Paroline v. United States, 572 U.S.
434, 444 (2014)).

The counterpart. Causal identification can answer the first question and does not answer the second.

* First question, several acts. `ButFor`: the harm occurs, and not without the act. `Ness`: the act is a necessary element of a
  sufficient set. When no act protects and the harm occurs, but-for causes are the acts in every minimal sufficient set
  (`butFor_iff`), necessary elements are the acts in some such set (`ness_iff`), and the two tests agree exactly when there is one
  such set (`tests_agree_iff`). For one of two fires they do not (`two_fires`).
* First question, two risks. When the risk with the conduct is above 0, it and the risk without the conduct fix the range of the
  probability of a but-for cause (`necessity_iff`), and its value only in the cases that `necessity_identified_iff` names.
* `cause_settled`: given the acts that were done, who is a but-for cause is settled by how the harm responds to the acts.
* Second question. For an act that was done, no such knowledge settles it: `legal_cause_not_settled`. If some
  route of the harm is inside the scope and some outside, `scope_range` and `scope_trial` give every amount within the scope
  that such knowledge leaves possible. `two_questions` has a case in each direction.

The proofs about several acts, two risks and scope come from the paper But for the Strings, by the author of this library
(canonicalization/lean/CalChecks/CausalLaw.lean).

In Custodiet. The margins kinds and the interval kinds certify such ranges for given numbers.

Where the comparison ends. `scope` is a rule of law. It enters as data, and no theorem supplies it. `LegalCause` uses the but-for
test alone, and courts do not always: a treatise that Paroline quotes at 451 calls each of several acts a cause in fact when
together they are a but-for cause and the test would clear each of them, as with the two fires. The two risks are taken as those
of the same people with and without the conduct; where they come from is not part of the statement. The module states a
counterpart, not the law, and gives no legal advice.
-/

namespace Custodes.Legal.Causation

open Finset

/-! ### Cause in fact: several acts -/

section Acts

variable {ι : Type*} [DecidableEq ι] {harm : Finset ι → Prop} {A : Finset ι}

/-- The act `i` is a but-for cause: the harm occurs with all the acts done and not without `i`. -/
def ButFor (harm : Finset ι → Prop) (A : Finset ι) (i : ι) : Prop := i ∈ A ∧ harm A ∧ ¬harm (A.erase i)

/-- The act `i` is a necessary element of a sufficient set of the acts done. -/
def Ness (harm : Finset ι → Prop) (A : Finset ι) (i : ι) : Prop := ∃ T ⊆ A, i ∈ T ∧ harm T ∧ ¬harm (T.erase i)

/-- A sufficient set of the acts done from which no single act can be removed. -/
def MinSuff (harm : Finset ι → Prop) (A M : Finset ι) : Prop := M ⊆ A ∧ harm M ∧ ∀ i ∈ M, ¬harm (M.erase i)

/-- Every sufficient set of acts contains one from which no single act can be removed. -/
theorem exists_minSuff {T : Finset ι} (hT : T ⊆ A) (h : harm T) : ∃ M ⊆ T, MinSuff harm A M := by
  induction T using Finset.strongInduction with
  | H T ih =>
    by_cases hmin : ∀ i ∈ T, ¬harm (T.erase i)
    · exact ⟨T, Subset.rfl, hT, h, hmin⟩
    · push Not at hmin
      obtain ⟨i, hi, hh⟩ := hmin
      obtain ⟨M, hM, hm⟩ := ih _ (erase_ssubset hi) ((erase_subset _ _).trans hT) hh
      exact ⟨M, hM.trans (erase_subset _ _), hm⟩

/-- When no act protects, the harm is an `or` of `and`s: it occurs exactly when all the acts of some minimal sufficient set
are done. Drawn as a circuit, each minimal sufficient set is a branch with its acts as switches in series. -/
theorem harm_iff_branch (mono : ∀ ⦃S T⦄, S ⊆ T → harm S → harm T) {S : Finset ι} (hS : S ⊆ A) :
    harm S ↔ ∃ M, MinSuff harm A M ∧ M ⊆ S := by
  constructor
  · intro h
    obtain ⟨M, hM, hm⟩ := exists_minSuff hS h
    exact ⟨M, hm, hM⟩
  · rintro ⟨M, hm, hM⟩
    exact mono hM hm.2.1

/-- When no act protects and the harm occurs, the but-for causes are the acts in every minimal sufficient set. -/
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

/-- If the harm occurs and needed at least one act, some act is a necessary element of a sufficient set. -/
theorem exists_ness (hA : harm A) (h0 : ¬harm ∅) : ∃ i, Ness harm A i := by
  obtain ⟨M, -, hM, hh, hn⟩ := exists_minSuff Subset.rfl hA
  rcases M.eq_empty_or_nonempty with rfl | ⟨i, hi⟩
  · exact absurd hh h0
  · exact ⟨i, M, hM, hi, hh, hn i hi⟩

/-- When no act protects and the harm occurs, the two tests name the same causes exactly when there is one minimal sufficient
set. -/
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

/-- An act done that alone would have brought about the harm is a necessary element of a sufficient set, if the harm needed at
least one act. -/
theorem alone_ness {i : ι} (hi : i ∈ A) (h : harm {i}) (h0 : ¬harm ∅) : Ness harm A i :=
  ⟨{i}, singleton_subset_iff.2 hi, mem_singleton_self i, h, by rwa [erase_singleton]⟩

end Acts

/-- Two fires, each enough to burn the house: neither is a but-for cause, each is a necessary element of a sufficient set,
and with neither of them there is no harm. -/
theorem two_fires :
    (∀ i, ¬ButFor (fun S : Finset Bool => S.Nonempty) univ i) ∧
      (∀ i, Ness (fun S : Finset Bool => S.Nonempty) univ i) ∧ ¬(∅ : Finset Bool).Nonempty := by
  refine ⟨?_, fun i => alone_ness (mem_univ i) (singleton_nonempty i) (by simp), by simp⟩
  rintro i ⟨-, -, h⟩
  exact h ⟨!i, by simp⟩

/-! ### Cause in fact: what two risks say -/

/-- The laws of the pair (harm with the conduct, harm without it) that have the two given risks: `p₁` with the conduct and `p₀`
without it. -/
def IsCoupling (p₁ p₀ : ℝ) (j : Bool → Bool → ℝ) : Prop :=
  (∀ a b, 0 ≤ j a b) ∧ ∑ a, ∑ b, j a b = 1 ∧ ∑ b, j true b = p₁ ∧ ∑ a, j a true = p₀

/-- Among the cases that are harmed with the conduct, the share that would not have been harmed without it. -/
noncomputable def necessity (j : Bool → Bool → ℝ) : ℝ := j true false / (j true true + j true false)

/-- The sharp range of the probability of a but-for cause, given the two risks, when the risk with the conduct is above 0. -/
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

/-- The two ends of the range are attained, for any two risks from 0 to 1 of which that with the conduct is above 0. -/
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

/-- When the risk with the conduct is above 0, the upper end is 1 exactly when the two risks add up to at most one. Then the two
risks alone leave open that the conduct is a but-for cause in all the cases harmed with it. -/
theorem upper_eq_one_iff {p₁ p₀ : ℝ} (h₁ : 0 < p₁) : min 1 ((1 - p₀) / p₁) = 1 ↔ p₁ + p₀ ≤ 1 := by
  rw [min_eq_left_iff, le_div_iff₀ h₁, one_mul, le_sub_iff_add_le]

/-- When the risk with the conduct is above 0, the two risks fix the probability of a but-for cause exactly when the harm never or
always occurs without the conduct, or always with it. -/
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

/-! ### Scope: for which harms the actor answers -/

section Scope

variable {R : Type*} [Fintype R] {v : R → ℝ}

/-- The part of the harm that travels by the routes in `S` is at most the whole, since no route carries less than nothing. -/
theorem scope_le (hv : ∀ r, 0 ≤ v r) (S : Finset R) : ∑ r ∈ S, v r ≤ ∑ r, v r :=
  sum_le_sum_of_subset_of_nonneg (subset_univ S) fun r _ _ => hv r

/-- When no route carries less than nothing, it is the whole exactly when nothing travels by the other routes. -/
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

/-- What a trial of the whole conduct says about the scope: if some route is inside `S` and some route outside, then with the two
risks `p₁` and `p₀` the but-for cases harmed by a route in `S` can have every probability from 0 to the smaller of `p₁` and
`1 - p₀`, and no other. -/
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

/-! ### The two questions together -/

section Both

variable {ι : Type*} [DecidableEq ι] {A : Finset ι} {i : ι}

/-- The counterpart of a legal cause: a cause in fact, by the but-for test, of a harm that is within the scope of liability for
the act. `scope` holds the acts whose risks include this harm; it is a rule of law and enters as data. -/
def LegalCause (harm : Finset ι → Prop) (A : Finset ι) (scope : Set ι) (i : ι) : Prop := ButFor harm A i ∧ i ∈ scope

/-- The observation settles the question: any two models with the same observation give the same answer. -/
def Settled {M O V : Type*} (obs : M → O) (q : M → V) : Prop := ∀ m m', obs m = obs m' → q m = q m'

/-- Given the acts `A` that were done, who is a cause in fact, by the but-for test, is settled by how the harm responds to the
acts. -/
theorem cause_settled : Settled (fun m : (Finset ι → Prop) × Set ι => m.1) fun m => ButFor m.1 A i := by
  rintro ⟨f, s⟩ ⟨f', s'⟩ h
  obtain rfl : f = f' := h
  rfl

/-- Who is a legal cause is not: for every act done there are two cases in which the harm responds alike to the acts, and the act
is a legal cause in one of them and not in the other. -/
theorem legal_cause_not_settled (hi : i ∈ A) :
    ¬Settled (fun m : (Finset ι → Prop) × Set ι => m.1) fun m => LegalCause m.1 A m.2 i := by
  intro h
  have key := h (fun S => i ∈ S, Set.univ) (fun S => i ∈ S, ∅) rfl
  have yes : LegalCause (fun S => i ∈ S) A Set.univ i := ⟨⟨hi, hi, notMem_erase i A⟩, Set.mem_univ i⟩
  exact (key.mp yes).2

/-- Neither question answers the other: an act can be a but-for cause of a harm outside its scope, and a harm can be within the
scope of an act that is no but-for cause of it. (The proof takes one of two fires for the second half. The statement itself does
not say that the harm occurs there.) -/
theorem two_questions :
    (∃ (harm : Finset Bool → Prop) (scope : Set Bool), ButFor harm univ true ∧ ¬LegalCause harm univ scope true) ∧
      ∃ (harm : Finset Bool → Prop) (scope : Set Bool), true ∈ scope ∧ ¬LegalCause harm univ scope true :=
  ⟨⟨fun S => true ∈ S, ∅, ⟨mem_univ _, mem_univ _, notMem_erase _ _⟩, fun h => h.2⟩,
    ⟨fun S => S.Nonempty, Set.univ, Set.mem_univ _, fun h => two_fires.1 true h.1⟩⟩

end Both

end Custodes.Legal.Causation
