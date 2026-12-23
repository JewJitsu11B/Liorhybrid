/-
The sharers' game, for docs/papers/gaza_information_asymmetry (LaTeX label prop:game).
N players.  Player i shares unchecked (s i = true) or checks first (s i = false).  Not checking saves
the player b.  Each unchecked share adds δ > 0 to the false volume, on top of a base volume m.  Every
player values the equilibrium credibility of testimony, 1 - volume / a (prop:lemons), at W > 0.
  payoff i s = (b if s i) + W * (1 - (m + δ * #{j | s j}) / a)
Clause index.
  G1  sharing unchecked changes a player's payoff by b - W δ / a, whatever the others do:  deviation
  G2  all unchecked against all checking changes each payoff by b - N W δ / a:              all_vs_none
  G3  W δ / a < b: sharing unchecked is strictly dominant, and all-unchecked is the only
      Nash equilibrium:                                                                    dominant, nash_iff
  G4  W δ / a < b < N W δ / a: and every player is worse off there than if all checked:     dilemma
  G5  a private penalty r > b - W δ / a on unchecked shares makes checking dominant:        penalty
-/
import Mathlib

namespace SharingGame

variable {N : ℕ}

/-- Number of players who share unchecked. -/
def count (s : Fin N → Bool) : ℕ := (Finset.univ.filter (fun j => s j = true)).card

/-- Payoff of player `i` under the profile `s`. -/
noncomputable def payoff (a m b W δ : ℝ) (s : Fin N → Bool) (i : Fin N) : ℝ :=
  (if s i then b else 0) + W * (1 - (m + δ * count s) / a)

theorem count_update (s : Fin N → Bool) (i : Fin N) :
    count (Function.update s i true) = count (Function.update s i false) + 1 := by
  unfold count
  have h : (Finset.univ.filter (fun j => Function.update s i true j = true)) =
      insert i (Finset.univ.filter (fun j => Function.update s i false j = true)) := by
    ext j
    by_cases hj : j = i
    · subst hj; simp
    · simp [hj]
  rw [h, Finset.card_insert_of_notMem (by simp)]

/-- (G1) -/
theorem deviation (a m b W δ : ℝ) (s : Fin N → Bool) (i : Fin N) :
    payoff a m b W δ (Function.update s i true) i - payoff a m b W δ (Function.update s i false) i
      = b - W * δ / a := by
  unfold payoff
  rw [count_update]
  simp only [Function.update_self, ite_true, Bool.false_eq_true, ite_false]
  push_cast
  ring

theorem count_true : count (fun _ : Fin N => true) = N := by simp [count]

theorem count_false : count (fun _ : Fin N => false) = 0 := by simp [count]

/-- (G2) -/
theorem all_vs_none (a m b W δ : ℝ) (i : Fin N) :
    payoff a m b W δ (fun _ => true) i - payoff a m b W δ (fun _ => false) i = b - N * (W * δ / a) := by
  unfold payoff
  rw [count_true, count_false]
  simp only [ite_true, Bool.false_eq_true, ite_false]
  push_cast
  ring

/-- (G3) Strict dominance. -/
theorem dominant (a m b W δ : ℝ) (h : W * δ / a < b) (s : Fin N → Bool) (i : Fin N) :
    payoff a m b W δ (Function.update s i false) i < payoff a m b W δ (Function.update s i true) i := by
  linarith [deviation a m b W δ s i]

/-- No player gains by a change of its own action. -/
def IsNash (a m b W δ : ℝ) (s : Fin N → Bool) : Prop :=
  ∀ i x, payoff a m b W δ (Function.update s i x) i ≤ payoff a m b W δ s i

/-- (G3) All-unchecked is the only Nash equilibrium. -/
theorem nash_iff (a m b W δ : ℝ) (h : W * δ / a < b) (s : Fin N → Bool) :
    IsNash a m b W δ s ↔ s = fun _ => true := by
  constructor
  · intro hs
    funext i
    by_contra hi
    have hf : s i = false := by simpa using hi
    have e : Function.update s i false = s := by rw [← hf]; exact Function.update_eq_self i s
    have d := dominant a m b W δ h s i
    rw [e] at d
    exact absurd (hs i true) (not_le.mpr d)
  · rintro rfl i x
    cases x with
    | true => exact le_of_eq (by rw [Function.update_eq_self_iff.mpr rfl])
    | false =>
      have d := dominant a m b W δ h (fun _ : Fin N => true) i
      have e : Function.update (fun _ : Fin N => true) i true = fun _ => true :=
        Function.update_eq_self_iff.mpr rfl
      rw [e] at d
      exact d.le

/-- (G4) -/
theorem dilemma (a m b W δ : ℝ) (h1 : W * δ / a < b) (h2 : b < N * (W * δ / a)) :
    (∀ s : Fin N → Bool, IsNash a m b W δ s ↔ s = fun _ => true) ∧
      ∀ i : Fin N, payoff a m b W δ (fun _ => true) i < payoff a m b W δ (fun _ => false) i :=
  ⟨nash_iff a m b W δ h1, fun i => by linarith [all_vs_none a m b W δ i]⟩

/-- (G5) A penalty `r` replaces the private saving `b` by `b - r`. -/
theorem penalty (a m b W δ r : ℝ) (h : b - W * δ / a < r) (s : Fin N → Bool) (i : Fin N) :
    payoff a m (b - r) W δ (Function.update s i true) i
      < payoff a m (b - r) W δ (Function.update s i false) i := by
  linarith [deviation a m (b - r) W δ s i]

end SharingGame

#print axioms SharingGame.count_update
#print axioms SharingGame.deviation
#print axioms SharingGame.count_true
#print axioms SharingGame.count_false
#print axioms SharingGame.all_vs_none
#print axioms SharingGame.dominant
#print axioms SharingGame.nash_iff
#print axioms SharingGame.dilemma
#print axioms SharingGame.penalty
