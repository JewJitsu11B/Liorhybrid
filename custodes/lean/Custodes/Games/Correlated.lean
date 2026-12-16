import Custodes.Games.Normal

/-! # Correlated equilibria (family F2)

A correlated equilibrium (Aumann 1974) is a distribution `π` over pure profiles such that no player,
told by a mediator to play `a`, gains in expectation by playing `a'` instead. The conditions are finitely
many linear inequalities in `π`, so the claim and its negation are decided exactly over ℚ by the kernel:

* `correlated_sound`: `π` is a correlated equilibrium.
* `notCorrelated_sound`: `π` is not one (it is not a distribution, or some incentive constraint fails).

Every mixed Nash equilibrium gives one (the product of the mixtures); the converse fails, which is why
the certificate states the joint distribution itself.
-/

namespace Custodes.Games

open Finset

variable {N : ℕ} {s : Fin N → ℕ}

/-- The gain to player `i`, told to play `a`, from playing `a'` instead, summed over the profiles the
mediator can draw (the unnormalised conditional expectation). -/
def incentiveGain (u : Fin N → Profile N s → ℚ) (π : Profile N s → ℚ) (i : Fin N) (a a' : Fin (s i)) : ℚ :=
  ∑ p ∈ univ.filter (fun p : Profile N s => p i = a), π p * (u i (Function.update p i a') - u i p)

/-- Correlated equilibrium: `π` is a distribution over profiles and no recommendation is worth
deviating from. -/
def IsCorrelatedEq (u : Fin N → Profile N s → ℚ) (π : Profile N s → ℚ) : Prop :=
  IsDist π ∧ ∀ i (a a' : Fin (s i)), incentiveGain u π i a a' ≤ 0

instance (u : Fin N → Profile N s → ℚ) (π : Profile N s → ℚ) : Decidable (IsCorrelatedEq u π) := by
  unfold IsCorrelatedEq; infer_instance

/-- `π` is a correlated equilibrium. -/
def checkCorrelated (u : Fin N → Profile N s → ℚ) (π : Profile N s → ℚ) : Bool :=
  decide (IsCorrelatedEq u π)

/-- `π` is not a correlated equilibrium (exhaustive over every incentive constraint). -/
def checkNotCorrelated (u : Fin N → Profile N s → ℚ) (π : Profile N s → ℚ) : Bool :=
  decide (¬ IsCorrelatedEq u π)

theorem correlated_sound {u : Fin N → Profile N s → ℚ} {π : Profile N s → ℚ}
    (h : checkCorrelated u π = true) : IsCorrelatedEq u π := of_decide_eq_true h

theorem notCorrelated_sound {u : Fin N → Profile N s → ℚ} {π : Profile N s → ℚ}
    (h : checkNotCorrelated u π = true) : ¬ IsCorrelatedEq u π := of_decide_eq_true h

section Examples

/-- Chicken (Aumann's example; D = 0 dare, C = 1 chicken): the mediator draws (D,C), (C,D), (C,C)
with probability 1/3 each. This is a correlated equilibrium that is not a product of mixtures. -/
private def chS : Fin 2 → ℕ := ![2, 2]
private def ch : Fin 2 → Profile 2 chS → ℚ := ofTable chS ![[0, 7, 2, 6], [0, 2, 7, 6]]

example : checkCorrelated ch (beliefOfList chS [0, 1/3, 1/3, 1/3]) = true := by decide +kernel
example : checkNotCorrelated ch (beliefOfList chS [1/2, 0, 0, 1/2]) = true := by decide +kernel

end Examples

end Custodes.Games
