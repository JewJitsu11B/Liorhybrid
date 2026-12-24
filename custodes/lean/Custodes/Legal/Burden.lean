import Custodes.Policy.Gate
import Mathlib.Algebra.Order.Archimedean.Real.Basic

/-! # Burden of proof and its counterpart: a gate that refuses unless the claim is shown (v0.1.9 step LG)

The legal idea. The burden of persuasion says who loses when the evidence is evenly balanced, the burden of production who has to
come forward with evidence (Director, OWCP v. Greenwich Collieries, 512 U.S. 267, 272 (1994)). By default plaintiffs bear the
risk of failing to prove their claims (Schaffer v. Weast, 546 U.S. 49, 56 to 58 (2005)).

The counterpart. Evidence is the set of the worlds it leaves open. The burden is met (`Met`) when it leaves some world open and
the claim holds in all it leaves open.

* `safe_iff`: on evidence that is not contradictory, refusing in every other case is the most generous rule that never accepts a
  claim that is false in a world left open. Contradictory evidence leaves no world open, and there the statement asks nothing.
* `allocation_matters_iff`: who bears the burden matters exactly when neither side meets it, the counterpart of the burden of
  persuasion. `silence`: without evidence only what holds in every world is accepted, the counterpart of the burden of
  production.
* `both_iff`: contradictory evidence, and no other, speaks for a claim and for its denial. A gate therefore has to check that the
  evidence is consistent; Custodes.Legal.Testimony is about that.
* `MetAt`, `both_at_iff`: with a probability as the standard, one half is the lowest at which a claim and its denial cannot both
  succeed.
* `gate_is_burden`: a cold release run accepts a recorded verdict exactly when the burden is met. A missing, skipped, waived,
  reused or broken check rules out nothing.

In Custodiet. The gate is `isOk` of Policy/Gate.lean, which the release decision and the runner use. A warm run also accepts
REUSED, a verdict from a verified signed receipt (`isOk_warm_iff` there); `gate_is_burden` is not about that mode.

Where the comparison ends. The law knows degrees: the preponderance of the evidence, clear and convincing evidence (Anderson v.
Liberty Lobby, Inc., 477 U.S. 242, 252 to 255 (1986)) and proof beyond a reasonable doubt (In re Winship, 397 U.S. 358, 364
(1970)). It also shifts the burden for some questions (Schaffer at 57). A proof gate knows only shown and not shown. `MetAt` is
a model of a degree and no legal definition of one. The module states a counterpart, not the law, and gives no legal advice.
-/

namespace Custodes.Legal.Burden

variable {W : Type*} {ev ev' claim : Set W}

/-- The burden is met: the evidence leaves some world open, and the claim holds in every world it leaves open. -/
def Met (ev claim : Set W) : Prop := ev.Nonempty ∧ ev ⊆ claim

/-- Only contradictory evidence, which leaves no world open, speaks for a claim and for its denial. This is why a meeting of
the burden asks for a world left open. -/
theorem both_iff : (ev ⊆ claim ∧ ev ⊆ claimᶜ) ↔ ev = ∅ := by
  constructor
  · rintro ⟨h, h'⟩
    exact Set.eq_empty_of_forall_notMem fun w hw => h' hw (h hw)
  · rintro rfl
    exact ⟨Set.empty_subset _, Set.empty_subset _⟩

/-- The two sides cannot both meet the burden. -/
theorem not_both : ¬(Met ev claim ∧ Met ev claimᶜ) := by
  rintro ⟨⟨⟨w, hw⟩, h⟩, -, h'⟩
  exact h' hw (h hw)

/-- A rule never accepts a claim that is false in a world left open exactly when, on evidence that is not contradictory, it
accepts only where the burden is met. So on such evidence refusing in every other case is the most generous safe rule. On
contradictory evidence a rule may do either and stays safe in this sense; `Met` refuses there. -/
theorem safe_iff (rule : Set W → Prop) :
    (∀ ev, rule ev → ∀ w ∈ ev, w ∈ claim) ↔ ∀ ev, ev.Nonempty → rule ev → Met ev claim := by
  constructor
  · intro h ev hn hr
    exact ⟨hn, h ev hr⟩
  · intro h ev hr w hw
    exact (h ev ⟨w, hw⟩ hr).2 hw

/-- Who bears the burden changes the outcome exactly when neither side meets it. (The claim succeeds when the burden is on it and
is met, or on its denial and is not.) -/
theorem allocation_matters_iff : ¬(Met ev claim ↔ ¬Met ev claimᶜ) ↔ ¬Met ev claim ∧ ¬Met ev claimᶜ := by
  have := not_both (ev := ev) (claim := claim)
  tauto

/-- Without evidence only a claim that holds in every world is accepted. -/
theorem silence [Nonempty W] : Met Set.univ claim ↔ claim = Set.univ := by
  simp [Met, Set.univ_subset_iff]

/-- A burden that is met stays met under further evidence that does not contradict the evidence there is. -/
theorem Met.mono (h : Met ev claim) (h' : ev' ⊆ ev) (hn : ev'.Nonempty) : Met ev' claim := ⟨hn, h'.trans h.2⟩

/-- The burden at the standard `t`: the evidence leaves the probabilities in `P` open for the claim, and each is above `t`. -/
def MetAt (P : Set ℝ) (t : ℝ) : Prop := P.Nonempty ∧ ∀ x ∈ P, t < x

/-- What meets a higher standard meets a lower one. -/
theorem MetAt.of_le {P : Set ℝ} {s t : ℝ} (h : MetAt P t) (hst : s ≤ t) : MetAt P s :=
  ⟨h.1, fun x hx => hst.trans_lt (h.2 x hx)⟩

/-- One half is the lowest standard at which a claim and its denial cannot both succeed. -/
theorem both_at_iff (t : ℝ) : (∃ P : Set ℝ, MetAt P t ∧ MetAt ((fun x => 1 - x) '' P) t) ↔ t < 1 / 2 := by
  constructor
  · rintro ⟨P, ⟨⟨x, hx⟩, h⟩, -, h'⟩
    have h1 := h x hx
    have h2 := h' _ ⟨x, hx, rfl⟩
    simp only at h2
    linarith
  · intro ht
    refine ⟨{1 / 2}, ⟨Set.singleton_nonempty _, by simpa using ht⟩, by simp, ?_⟩
    rintro _ ⟨x, rfl, rfl⟩
    norm_num
    linarith

/-! ### The release gate is a burden of proof -/

open Custodes.Policy in
/-- What a recorded verdict leaves open about the property it is about (`true`: the property holds). Only PASS rules out that it
fails; a missing, skipped, waived, reused or broken check rules out nothing. -/
def leaves : Option Status → Set Bool
  | some .pass => {true}
  | some .fail => {false}
  | _ => Set.univ

open Custodes.Policy in
/-- The gate of a cold release run accepts a recorded verdict exactly when the burden is met by whoever claims the property. -/
theorem gate_is_burden (o : Option Status) : isOk .cold o = true ↔ Met (leaves o) {true} := by
  rw [isOk_cold]
  rcases o with _ | s
  · simp [isPass, leaves, Met]
  · cases s <;> simp [isPass, leaves, Met]

end Custodes.Legal.Burden
