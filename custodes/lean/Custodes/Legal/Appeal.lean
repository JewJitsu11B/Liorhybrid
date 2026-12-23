import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators

/-! # Appeals and their counterpart: a claim that every checker accepts (v0.1.9 step LG)

The legal idea. A second court looks at a decision of a judge again. It decides questions of law anew, sets findings of fact
aside only for clear error, and reviews matters of discretion for abuse of discretion (Pierce v. Underwood, 487 U.S. 552, 558
(1988); on law also Salve Regina College v. Russell, 499 U.S. 225, 231 (1991), on facts Fed. R. Civ. P. 52(a)(6)).

The counterpart. A claim is upheld when every checker accepts it.

* `wrongly_upheld_iff`: a false claim is upheld exactly when every checker is wrong about it, so one sound checker is enough
  (`sound_of_one`). `sound_iff`: every upheld claim is true exactly when each false claim is refused by some checker.
* `wrongly_refused_iff`: a true claim is refused exactly when some checker is wrong about it, so a further look can cost true
  claims.
* `deference`: a reviewer who accepts whatever was accepted below adds nothing.
* `separate_sources`: the probabilities of errors from two independent sources multiply. `shared_source`: when the second look
  errs wherever the first one does, as with one shared reason, both err with the probability of the first.

In Custodiet. Gate G3 has proofs checked again by two kernels, that of Lean and nanoda, which is a separate program in another
language. Both read one export of the proofs, so an error of the export would be a shared source of these two looks. For that
reason G3 also compares the export with the files that Lean itself wrote, and has Lean's kernel replay the modules straight from
those files, where an error of the export cannot reach it (gates/g3_replay.py, items 1a and 4). What is certified already
under an unchanged key is taken from the ledger and not checked anew.

Where the comparison ends. A replay decides anew, so it is the counterpart of the review of law, and not of the review of facts
or of matters of discretion. `deference` is the extreme case of a reviewer who never overturns; it does not describe review
for clear error. That the errors of two checkers are independent is a premise of `separate_sources`, and nothing here shows it
for two kernels. The module states a counterpart, not the law, and gives no legal advice.
-/

namespace Custodes.Legal.Appeal

variable {C K : Type*} {acc : K → C → Prop} {τ : Set C} {c : C}

/-- The claim is upheld: every checker accepts it. -/
def Upheld (acc : K → C → Prop) (c : C) : Prop := ∀ k, acc k c

/-- A false claim is upheld exactly when every checker is wrong about it. -/
theorem wrongly_upheld_iff [Nonempty K] : (c ∉ τ ∧ Upheld acc c) ↔ ∀ k, c ∉ τ ∧ acc k c :=
  ⟨fun h k => ⟨h.1, h.2 k⟩, fun h => ⟨(h (Classical.arbitrary K)).1, fun k => (h k).2⟩⟩

/-- A true claim is refused exactly when some checker is wrong about it: every further look can cost true claims. -/
theorem wrongly_refused_iff : (c ∈ τ ∧ ¬Upheld acc c) ↔ ∃ k, c ∈ τ ∧ ¬acc k c := by
  simp [Upheld]

/-- One sound checker is enough. -/
theorem sound_of_one (k : K) (h : ∀ c, acc k c → c ∈ τ) (hc : Upheld acc c) : c ∈ τ := h c (hc k)

/-- Every upheld claim is true exactly when each false claim is refused by at least one checker. -/
theorem sound_iff : (∀ c, Upheld acc c → c ∈ τ) ↔ ∀ c ∉ τ, ∃ k, ¬acc k c := by
  constructor
  · intro h c hc
    by_contra hn
    push Not at hn
    exact hc (h c hn)
  · intro h c hu
    by_contra hc
    obtain ⟨k, hk⟩ := h c hc
    exact hk (hu k)

/-- A reviewer who accepts whatever the first court accepted adds nothing. -/
theorem deference {first second : C → Prop} (h : ∀ c, first c → second c) (c : C) : first c ∧ second c ↔ first c :=
  ⟨And.left, fun f => ⟨f, h c f⟩⟩

/-- When the two looks err from separate sources, that is independently, the probabilities of an error multiply. The weights
`w` and `w'` are those of the two sources, and their product is the weight of a pair. -/
theorem separate_sources {Ω Ω' : Type*} [Fintype Ω] [Fintype Ω'] (w : Ω → ℝ) (w' : Ω' → ℝ) (e : Ω → Prop)
    (e' : Ω' → Prop) [DecidablePred e] [DecidablePred e'] :
    ∑ p : Ω × Ω', (if e p.1 ∧ e' p.2 then w p.1 * w' p.2 else 0) =
      (∑ x, if e x then w x else 0) * ∑ y, if e' y then w' y else 0 := by
  rw [Fintype.sum_prod_type, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
  by_cases h₁ : e x <;> by_cases h₂ : e' y <;> simp [h₁, h₂]

/-- When the second look is wrong whenever the first one is, as with one shared reason, both are wrong with the probability of the
first, and nothing is gained. -/
theorem shared_source {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (e e' : Ω → Prop) [DecidablePred e] [DecidablePred e']
    (h : ∀ x, e x → e' x) : ∑ x, (if e x ∧ e' x then w x else 0) = ∑ x, if e x then w x else 0 := by
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases hx : e x
  · simp [hx, h x hx]
  · simp [hx]

end Custodes.Legal.Appeal
