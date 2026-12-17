import Custodes.Games.Normal

/-! # Interval games: equilibrium verdicts under payoff uncertainty (family F2)

An interval game gives every payoff only as an interval `[lo, hi]`; the true payoffs are any real table in
that box. For a pure profile `p` the verdict is three-valued, the same logic as the mediation bounds:

* ACCEPT (`intervalAccept_sound`): `p` is a pure equilibrium for **every** real payoff table in the box.
* REJECT (`intervalReject_sound`): `p` is a pure equilibrium for **no** payoff table in the box.
* ABSTAIN (`intervalAbstain_sound`): for some tables in the box it is, for others it is not; the
  certificate exhibits one of each.

Every verdict also certifies that the box is non-empty (`lo ≤ hi` entrywise), so no verdict holds vacuously.
The payoffs of different entries vary independently, so ACCEPT reduces to `hi` at every deviation being at
most `lo` at `p`, and REJECT to one deviation whose `lo` beats `hi` at `p`.
-/

namespace Custodes.Games

open Finset

variable {N : ℕ} {s : Fin N → ℕ}

/-- The real payoff table `u` lies in the box `[lo, hi]`. -/
def InBox (lo hi : Fin N → Profile N s → ℚ) (u : Fin N → Profile N s → ℝ) : Prop :=
  ∀ i p, (lo i p : ℝ) ≤ u i p ∧ u i p ≤ (hi i p : ℝ)

/-- The box is non-empty. -/
def BoxOK (lo hi : Fin N → Profile N s → ℚ) : Prop := ∀ i p, lo i p ≤ hi i p

instance (lo hi : Fin N → Profile N s → ℚ) : Decidable (BoxOK lo hi) := by unfold BoxOK; infer_instance

/-- ACCEPT: every deviation's upper bound is at most the lower bound at `p`. -/
def checkIntervalAccept (lo hi : Fin N → Profile N s → ℚ) (p : Profile N s) : Bool :=
  decide (BoxOK lo hi) && decide (∀ i, ∀ a : Fin (s i), a ≠ p i → hi i (Function.update p i a) ≤ lo i p)

/-- REJECT: some deviation's lower bound beats the upper bound at `p`. -/
def checkIntervalReject (lo hi : Fin N → Profile N s → ℚ) (p : Profile N s) : Bool :=
  decide (BoxOK lo hi) && decide (∃ i, ∃ a : Fin (s i), hi i p < lo i (Function.update p i a))

/-- The rational table `t` lies in the box. -/
def InBoxQ (lo hi t : Fin N → Profile N s → ℚ) : Prop := ∀ i p, lo i p ≤ t i p ∧ t i p ≤ hi i p

instance (lo hi t : Fin N → Profile N s → ℚ) : Decidable (InBoxQ lo hi t) := by unfold InBoxQ; infer_instance

/-- ABSTAIN: `uy` in the box makes `p` an equilibrium, `un` in the box does not. -/
def checkIntervalAbstain (lo hi : Fin N → Profile N s → ℚ) (p : Profile N s)
    (uy un : Fin N → Profile N s → ℚ) : Bool :=
  decide (InBoxQ lo hi uy) && decide (IsPureNash uy p) && decide (InBoxQ lo hi un) &&
    decide (¬ IsPureNash un p)

lemma inBox_cast {lo hi t : Fin N → Profile N s → ℚ} (h : InBoxQ lo hi t) : InBox lo hi (ru t) :=
  fun i p => ⟨by exact_mod_cast (h i p).1, by exact_mod_cast (h i p).2⟩

lemma isPureNash_cast {u : Fin N → Profile N s → ℚ} {p : Profile N s} :
    IsPureNash (ru u) p ↔ IsPureNash u p := by
  simp only [IsPureNash, ru, Rat.cast_le]

theorem intervalAccept_sound {lo hi : Fin N → Profile N s → ℚ} {p : Profile N s}
    (h : checkIntervalAccept lo hi p = true) :
    BoxOK lo hi ∧ ∀ u, InBox lo hi u → IsPureNash u p := by
  simp only [checkIntervalAccept, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hbox, hdev⟩ := h
  refine ⟨hbox, fun u hu i a => ?_⟩
  by_cases ha : a = p i
  · subst ha
    simp
  · have h1 := (hu i (Function.update p i a)).2
    have h2 := (hu i p).1
    have h3 : (hi i (Function.update p i a) : ℝ) ≤ lo i p := by exact_mod_cast hdev i a ha
    linarith

theorem intervalReject_sound {lo hi : Fin N → Profile N s → ℚ} {p : Profile N s}
    (h : checkIntervalReject lo hi p = true) :
    BoxOK lo hi ∧ ∀ u, InBox lo hi u → ¬ IsPureNash u p := by
  simp only [checkIntervalReject, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hbox, i, a, hlt⟩ := h
  refine ⟨hbox, fun u hu hnash => ?_⟩
  have h1 := (hu i p).2
  have h2 := (hu i (Function.update p i a)).1
  have h3 : (hi i p : ℝ) < lo i (Function.update p i a) := by exact_mod_cast hlt
  have h4 := hnash i a
  linarith

theorem intervalAbstain_sound {lo hi : Fin N → Profile N s → ℚ} {p : Profile N s}
    {uy un : Fin N → Profile N s → ℚ} (h : checkIntervalAbstain lo hi p uy un = true) :
    (∃ u, InBox lo hi u ∧ IsPureNash u p) ∧ (∃ u, InBox lo hi u ∧ ¬ IsPureNash u p) := by
  simp only [checkIntervalAbstain, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hy, hny⟩, hn⟩, hnn⟩ := h
  exact ⟨⟨ru uy, inBox_cast hy, isPureNash_cast.mpr hny⟩, ⟨ru un, inBox_cast hn, fun h' => hnn (isPureNash_cast.mp h')⟩⟩

section Examples

/-- A prisoner's dilemma whose temptation payoff is only known to lie in [2, 4] (C = 0, D = 1). With
reward 3, (C, C) is an equilibrium when the temptation is at most 3 and not above it: ABSTAIN. (D, D)
holds for every table in the box: ACCEPT. -/
private def S : Fin 2 → ℕ := ![2, 2]
private def lo : Fin 2 → Profile 2 S → ℚ := ofTable S ![[3, 0, 2, 1], [3, 2, 0, 1]]
private def hi : Fin 2 → Profile 2 S → ℚ := ofTable S ![[3, 0, 4, 1], [3, 4, 0, 1]]
private def cc : Profile 2 S := mkProfile S ![0, 0] (by decide)
private def dd : Profile 2 S := mkProfile S ![1, 1] (by decide)

example : checkIntervalAccept lo hi dd = true := by decide +kernel
example : checkIntervalAbstain lo hi cc lo hi = true := by decide +kernel
example : checkIntervalReject lo hi cc = false := by decide +kernel

end Examples

end Custodes.Games
