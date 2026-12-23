import Custodes.Games.Normal
import Mathlib.Data.Fintype.Lattice

/-! # Exact potentials (family F2-evo, second part)

A finite game has an exact potential if one function of the profile changes by exactly what the deviating player gains, for
every change of one player's strategy. One quantity then explains the incentives of all players.

* `IsExactPotential.pureNash`: a profile where the potential is largest is a pure equilibrium, so every game with an exact
  potential has one (`exists_pureNash_of_potential`). Not every equilibrium is a maximizer.
* `checkPotential_sound`: the stated table is a potential, the stated profile its maximum and an equilibrium. It need not be
  the best equilibrium for the players.
* `checkNoPotential_sound`: a loop of two players' changes, there and back, whose gains do not add up to 0 proves that no
  **real** function is an exact potential. Weighted and ordinal potentials are not meant.
-/

namespace Custodes.Games

open Finset

variable {N : ℕ} {s : Fin N → ℕ}

section Generic
variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- One function `P` of the profile changes by exactly what the deviating player gains, for every single change. -/
def IsExactPotential (u : Fin N → Profile N s → K) (P : Profile N s → K) : Prop :=
  ∀ i (p : Profile N s) (a : Fin (s i)),
    u i (Function.update p i a) - u i p = P (Function.update p i a) - P p

instance (u : Fin N → Profile N s → K) (P : Profile N s → K) : Decidable (IsExactPotential u P) := by
  unfold IsExactPotential; infer_instance

/-- Where the potential is largest, nobody gains by a change. -/
theorem IsExactPotential.pureNash {u : Fin N → Profile N s → K} {P : Profile N s → K}
    (h : IsExactPotential u P) {p : Profile N s} (hp : ∀ q, P q ≤ P p) : IsPureNash u p := by
  intro i a
  have := h i p a
  linarith [hp (Function.update p i a)]

/-- A game with an exact potential has a pure equilibrium. -/
theorem exists_pureNash_of_potential [Nonempty (Profile N s)] {u : Fin N → Profile N s → K}
    {P : Profile N s → K} (h : IsExactPotential u P) : ∃ p, IsPureNash u p := by
  obtain ⟨p, hp⟩ := Finite.exists_max P
  exact ⟨p, h.pureNash hp⟩

/-- The movers' gains on the way: `i` to `a`, `j` to `b`, `i` back, `j` back. -/
def loopSum (u : Fin N → Profile N s → K) (p : Profile N s) (i : Fin N) (a : Fin (s i)) (j : Fin N)
    (b : Fin (s j)) : K :=
  let p₁ := Function.update p i a
  let p₂ := Function.update p₁ j b
  let p₃ := Function.update p₂ i (p i)
  (u i p₁ - u i p) + (u j p₂ - u j p₁) + (u i p₃ - u i p₂) + (u j p - u j p₃)

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- With an exact potential the gains on every such loop add up to 0; also for `i = j`. -/
theorem loopSum_eq_zero {u : Fin N → Profile N s → K} {P : Profile N s → K} (h : IsExactPotential u P)
    (p : Profile N s) (i : Fin N) (a : Fin (s i)) (j : Fin N) (b : Fin (s j)) : loopSum u p i a j b = 0 := by
  have a1 := h i p a
  have a2 := h j (Function.update p i a) b
  have a3 := h i (Function.update (Function.update p i a) j b) (p i)
  have hb : Function.update (Function.update (Function.update (Function.update p i a) j b) i (p i)) j (p j) = p := by
    funext k
    by_cases hj : k = j
    · subst hj; simp
    · by_cases hi : k = i
      · subst hi; simp [Function.update_of_ne hj]
      · simp [Function.update_of_ne hj, Function.update_of_ne hi]
  have a4 := h j (Function.update (Function.update (Function.update p i a) j b) i (p i)) (p j)
  rw [hb] at a4
  simp only [loopSum]
  rw [a1, a2, a3, a4]
  ring

end Generic

/-- The table `P` is an exact potential of `u`, and it is largest at `p`. -/
def checkPotential (u : Fin N → Profile N s → ℚ) (P : Profile N s → ℚ) (p : Profile N s) : Bool :=
  decide (IsExactPotential u P) && decide (∀ q, P q ≤ P p)

theorem checkPotential_sound {u : Fin N → Profile N s → ℚ} {P : Profile N s → ℚ} {p : Profile N s}
    (h : checkPotential u P p = true) : IsExactPotential u P ∧ (∀ q, P q ≤ P p) ∧ IsPureNash u p := by
  simp only [checkPotential, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1, h.2, h.1.pureNash h.2⟩

/-- The gains on the stated loop do not add up to 0. -/
def checkNoPotential (u : Fin N → Profile N s → ℚ) (p : Profile N s) (i : Fin N) (a : Fin (s i)) (j : Fin N)
    (b : Fin (s j)) : Bool := decide (loopSum u p i a j b ≠ 0)

theorem checkNoPotential_sound {u : Fin N → Profile N s → ℚ} {p : Profile N s} {i : Fin N} {a : Fin (s i)}
    {j : Fin N} {b : Fin (s j)} (h : checkNoPotential u p i a j b = true) :
    ¬ ∃ P : Profile N s → ℝ, IsExactPotential (ru u) P := by
  rintro ⟨P, hP⟩
  have h1 := loopSum_eq_zero hP p i a j b
  have h2 : loopSum u p i a j b ≠ 0 := of_decide_eq_true h
  apply h2
  have e : loopSum (ru u) p i a j b = ((loopSum u p i a j b : ℚ) : ℝ) := by
    simp [loopSum, ru]
  rw [e] at h1
  exact_mod_cast h1

end Custodes.Games
