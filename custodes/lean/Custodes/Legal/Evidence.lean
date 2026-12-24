import Mathlib.Data.Fintype.Basic

/-! # Rules of evidence and their counterpart: a verdict that reads only the admissible items (v0.1.9 step LG)

The legal idea. A case is decided on the admissible evidence; what is irrelevant is not admissible (Fed. R. Evid. 402).
Evidence that was come at by exploiting an unlawful act of the police is excluded as its fruit (Wong Sun v. United States,
371 U.S. 471, 488 (1963)), and evidence with an independent source is not (Murray v. United States, 487 U.S. 533, 537, 542
(1988)).

The counterpart. A record gives every item one of the possible contents, of which there is at least one, and some of the items
are admissible.

* `respects_iff`: a verdict is the same on any two records that agree on the admissible items exactly when it can be computed
  from these items alone. `respects_iff_update`: on finitely many items this can be tested one inadmissible item at a time.
* `not_shown_iff`: what does not follow from the admissible items by the given inferences has a certificate for that, a set
  that holds these items, is closed under the inferences and does not hold the item in question.
* `Fruit`, `independent_source_iff`: an item is fruit of `t` when it can be shown, and not with `t` taken off the list; an
  item that can be shown is no fruit exactly when it can still be shown with `t` taken off the list.
* `fruit_of_fruit`: what needs a fruit of `t` cannot be shown with `t` taken off the list either. If it can be shown at all, it
  is fruit of `t` itself. `search_and_tip` is a worked case with a search, a tip, a hiding place and a weapon.

In Custodiet. Gates G2 and G3 accept a theorem only with a derivation from the permitted axioms. They check the derivation
they are given; a refusal does not say that there is none.

Where the comparison ends. `Fruit` is a test of the form “not without `t`”, and the law asks for more. Evidence is not fruit
simply because it would not have come to light but for the unlawful act; the question is whether it was come at by exploiting
that act (Wong Sun at 487 to 488). So `Fruit` can mark items that a court admits. Attenuation (Wong Sun at 487, 491) and
inevitable discovery (Murray at 539) are not modeled. Evidence is also excluded for aims other than truth, so an excluded item
may well be true. The court that rules on admissibility is itself not bound by the evidence rules, except those on privilege
(Fed. R. Evid. 104(a)). The module states a counterpart, not the law, and gives no legal advice.
-/

namespace Custodes.Legal.Evidence

variable {E X V : Type*} {A B : Set E} {v : (E → X) → V}

/-- The verdict `v` respects the admissible items `A`: two records that agree on `A` get the same verdict. -/
def Respects (A : Set E) (v : (E → X) → V) : Prop := ∀ r r' : E → X, (∀ e ∈ A, r e = r' e) → v r = v r'

/-- If there is at least one possible content, a verdict respects the rule exactly when it can be computed from the admissible
items alone. -/
theorem respects_iff [Nonempty X] : Respects A v ↔ ∃ g : (A → X) → V, ∀ r, v r = g fun e => r e := by
  classical
  constructor
  · intro h
    refine ⟨fun s => v fun e => if he : e ∈ A then s ⟨e, he⟩ else Classical.arbitrary X,
      fun r => h _ _ fun e he => ?_⟩
    simp [he]
  · rintro ⟨g, hg⟩ r r' h
    rw [hg, hg]
    congr 1
    funext e
    exact h e e.2

/-- On finitely many items the rule can be tested one item at a time: it holds exactly when no single inadmissible item
changes the verdict. -/
theorem respects_iff_update [Finite E] [DecidableEq E] :
    Respects A v ↔ ∀ e ∉ A, ∀ (r : E → X) (x : X), v (Function.update r e x) = v r := by
  classical
  constructor
  · intro h e he r x
    refine h _ _ fun a ha => Function.update_of_ne ?_ _ _
    rintro rfl
    exact he ha
  · intro h r r' hr
    cases nonempty_fintype E
    have key : ∀ s : Finset E, (∀ e ∈ s, e ∉ A) → v (fun e => if e ∈ s then r' e else r e) = v r := by
      intro s
      induction s using Finset.induction_on with
      | empty => intro _; simp
      | insert a s ha ih =>
        intro hs
        rw [← ih fun e he => hs e (Finset.mem_insert_of_mem he),
          ← h a (hs a (Finset.mem_insert_self a s)) (fun e => if e ∈ s then r' e else r e) (r' a)]
        congr 1
        funext e
        by_cases hea : e = a
        · subst hea; simp
        · simp [hea]
    have := key (Finset.univ.filter (· ∉ A)) (by simp)
    rw [← this]
    congr 1
    funext e
    by_cases he : e ∈ A
    · simp [he, hr e he]
    · simp [he]

/-- What can be shown from the items `A` by the inferences `R`, each of which leads from a finite set of items to one. -/
inductive Shown (R : Set (Finset E × E)) (A : Set E) : E → Prop
  | item {e : E} : e ∈ A → Shown R A e
  | step {ps : Finset E} {e : E} : (ps, e) ∈ R → (∀ p ∈ ps, Shown R A p) → Shown R A e

/-- A set of items is closed under the inferences: it holds what follows from its own items. -/
def Closed (R : Set (Finset E × E)) (S : Set E) : Prop := ∀ ps e, (ps, e) ∈ R → (∀ p ∈ ps, p ∈ S) → e ∈ S

variable {R : Set (Finset E × E)} {t p e : E}

/-- What can be shown from fewer items can be shown from more. -/
theorem Shown.mono (h : A ⊆ B) (he : Shown R A e) : Shown R B e := by
  induction he with
  | item h' => exact .item (h h')
  | step hr _ ih => exact .step hr ih

/-- An item cannot be shown exactly when some closed set holds the admissible items and not the item. -/
theorem not_shown_iff : ¬Shown R A e ↔ ∃ S, A ⊆ S ∧ Closed R S ∧ e ∉ S := by
  constructor
  · intro h
    exact ⟨{x | Shown R A x}, fun x hx => Shown.item hx, fun ps x hr hp => Shown.step hr hp, h⟩
  · rintro ⟨S, hA, hS, he⟩ h
    refine he ?_
    clear he
    induction h with
    | item h' => exact hA h'
    | step hr _ ih => exact hS _ _ hr ih

/-- The item `e` is fruit of `t`: it can be shown from `A`, and not with `t` taken off the list. (Where `t` itself can be shown
from the other items, taking it off the list costs nothing.) -/
def Fruit (R : Set (Finset E × E)) (A : Set E) (t e : E) : Prop := Shown R A e ∧ ¬Shown R (A \ {t}) e

/-- An independent source: an item that can be shown is no fruit of `t` exactly when it can be shown
with `t` taken off the list. -/
theorem independent_source_iff (h : Shown R A e) : ¬Fruit R A t e ↔ Shown R (A \ {t}) e := by
  simp [Fruit, h]

/-- Fruit of the fruit: if `p` cannot be shown with `t` taken off the list, then neither can anything that needs `p`. That `e`
needs `p` means: it cannot be shown once `p` is taken off the list together with every inference that leads to it. -/
theorem fruit_of_fruit (hp : ¬Shown R (A \ {t}) p) (he : ¬Shown {r ∈ R | r.2 ≠ p} (A \ {p}) e) :
    ¬Shown R (A \ {t}) e := by
  intro h
  refine he ?_
  clear he
  induction h with
  | item h' =>
    refine .item ⟨h'.1, ?_⟩
    rintro rfl
    exact hp (.item h')
  | step hr hs ih =>
    refine .step ⟨hr, ?_⟩ ih
    rintro rfl
    exact hp (.step hr hs)

/-- Two stories about four items: 0 an unlawful search, 1 a tip, 2 the hiding place, 3 the weapon. When only the search
leads to the hiding place, the weapon is fruit of the search; when the tip leads there too, it is not. -/
theorem search_and_tip :
    Fruit {(({0} : Finset (Fin 4)), 2), ({2}, 3)} {0, 1} 0 3 ∧
      ¬Fruit {(({0} : Finset (Fin 4)), 2), ({1}, 2), ({2}, 3)} {0, 1} 0 3 := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · exact .step (ps := {2}) (by simp) fun p hp => by
      rw [Finset.mem_singleton.1 hp]
      exact .step (ps := {0}) (by simp) fun q hq => by
        rw [Finset.mem_singleton.1 hq]
        exact .item (by simp)
  · refine not_shown_iff.2 ⟨{1}, ?_, ?_, by decide⟩
    · rintro x ⟨hx, h0⟩
      simp_all
    · rintro ps e hr hp
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq] at hr
      rcases hr with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp at hp
  · rintro ⟨-, h⟩
    refine h (.step (ps := {2}) (by simp) fun p hp => ?_)
    rw [Finset.mem_singleton.1 hp]
    refine .step (ps := {1}) (by simp) fun q hq => ?_
    rw [Finset.mem_singleton.1 hq]
    exact .item (by simp)

end Custodes.Legal.Evidence
