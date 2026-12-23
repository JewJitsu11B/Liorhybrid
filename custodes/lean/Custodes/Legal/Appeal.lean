import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators

/-! # Appeals and their counterpart: a claim that every checker accepts (v0.1.9 step LG)

The legal idea. A second court looks at a decision again. It decides questions of law anew and sets findings of fact aside only
for clear error (Pierce v. Underwood, 487 U.S. 552, 558 (1988); Salve Regina College v. Russell, 499 U.S. 225, 231 (1991);
Fed. R. Civ. P. 52(a)(6)).

The counterpart. A claim is upheld when every checker accepts it.

* `wrongly_upheld_iff`: a false claim is upheld exactly when every checker is wrong about it, so one sound checker is enough
  (`sound_of_one`). `sound_iff`: every upheld claim is true exactly when each false claim is refused by some checker.
* `wrongly_refused_iff`: a true claim is refused exactly when some checker is wrong about it, so a further look can cost true
  claims.
* `deference`: a reviewer who accepts whatever was accepted below adds nothing.
* `separate_sources`: errors from independent sources multiply. `shared_source`: an error with one shared reason does not shrink.

In Custodiet. Gate G3 has every proof checked again by two kernels, that of Lean and nanoda, which is a separate program in
another language. Both read one export of the proofs, so an error of the export would be a shared source.

Where the comparison ends. A replay always decides anew, so it is the counterpart of the review of law and not of the review of
facts. `deference` is the extreme case of a reviewer who never overturns; it does not describe review for clear error. That
the errors of two checkers are independent is a premise of `separate_sources`, and nothing here shows it for two kernels. The
module states a counterpart, not the law, and gives no legal advice.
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

/-- When both looks err for one reason, the second one is wrong whenever the first one is, and nothing is gained. -/
theorem shared_source {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (e e' : Ω → Prop) [DecidablePred e] [DecidablePred e']
    (h : ∀ x, e x → e' x) : ∑ x, (if e x ∧ e' x then w x else 0) = ∑ x, if e x then w x else 0 := by
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases hx : e x
  · simp [hx, h x hx]
  · simp [hx]

end Custodes.Legal.Appeal
