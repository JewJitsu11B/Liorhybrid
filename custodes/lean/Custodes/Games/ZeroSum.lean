import Custodes.Games.Normal

/-! # The value of a two-player zero-sum game (family F2)

Player 1's payoff is the negative of player 0's. A mixed profile `σ` and a number `v` certify that `v` is
the value of the game and `σ` is a pair of optimal strategies: player 0's mixture guarantees at least `v`
against **every real mixture** of player 1, and player 1's mixture holds player 0 to at most `v` against
every real mixture of player 0. The checker tests pure replies only; `payoff_update` (expected payoff is
linear in one player's mixture) covers the rest. Von Neumann's minimax theorem says such a pair exists;
the certificate does not rely on it, it exhibits the pair.

* `zeroSumValue_sound`: `IsValue (ru u) (rσ σ) v` over the reals.
-/

namespace Custodes.Games

open Finset

variable {s : Fin 2 → ℕ}

section Generic

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- `v` is the value of the zero-sum game `u`, with `σ` a pair of optimal strategies. -/
def IsValue (u : Fin 2 → Profile 2 s → K) (σ : (i : Fin 2) → Fin (s i) → K) (v : K) : Prop :=
  (∀ p, u 1 p = - u 0 p) ∧ IsMixed σ ∧
    (∀ τ : Fin (s 1) → K, IsDist τ → v ≤ payoff u (Function.update σ 1 τ) 0) ∧
    (∀ τ : Fin (s 0) → K, IsDist τ → payoff u (Function.update σ 0 τ) 0 ≤ v)

/-- If every pure strategy of player `i` leaves player `i'` at least `B`, so does every mixture. -/
lemma le_payoff_of_pure (u : Fin 2 → Profile 2 s → K) (σ : (i : Fin 2) → Fin (s i) → K) (i i' : Fin 2)
    (B : K) (h : ∀ a, B ≤ payoff u (Function.update σ i (dirac a)) i') (τ : Fin (s i) → K)
    (hτ : IsDist τ) : B ≤ payoff u (Function.update σ i τ) i' := by
  rw [payoff_update]
  calc B = ∑ a, τ a * B := by rw [← Finset.sum_mul, hτ.2, one_mul]
    _ ≤ ∑ a, τ a * payoff u (Function.update σ i (dirac a)) i' :=
      Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (hτ.1 a)

omit [IsStrictOrderedRing K] in
/-- The value is what the optimal pair itself earns: take each player's own mixture as the reply. -/
lemma IsValue.eq_payoff {u : Fin 2 → Profile 2 s → K} {σ : (i : Fin 2) → Fin (s i) → K} {v : K}
    (h : IsValue u σ v) : payoff u σ 0 = v := by
  obtain ⟨-, hmix, hlo, hhi⟩ := h
  have a := hlo (σ 1) (hmix 1)
  have b := hhi (σ 0) (hmix 0)
  simp only [Function.update_eq_self] at a b
  exact le_antisymm b a

end Generic

/-- Zero-sum, `σ` mixed, every pure reply of player 1 leaves player 0 at least `v`, and every pure
strategy of player 0 earns at most `v` against player 1's mixture. -/
def checkZeroSumValue (u : Fin 2 → Profile 2 s → ℚ) (σ : (i : Fin 2) → Fin (s i) → ℚ) (v : ℚ) : Bool :=
  decide (∀ p, u 1 p = - u 0 p) && decide (IsMixed σ) &&
    decide (∀ b : Fin (s 1), v ≤ payoff u (Function.update σ 1 (dirac b)) 0) &&
    decide (∀ a : Fin (s 0), payoff u (Function.update σ 0 (dirac a)) 0 ≤ v)

theorem zeroSumValue_sound {u : Fin 2 → Profile 2 s → ℚ} {σ : (i : Fin 2) → Fin (s i) → ℚ} {v : ℚ}
    (h : checkZeroSumValue u σ v = true) : IsValue (ru u) (rσ σ) (v : ℝ) := by
  simp only [checkZeroSumValue, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨hzs, hmix⟩, hlo⟩, hhi⟩ := h
  refine ⟨fun p => ?_, fun i => isDist_cast (σ i) (hmix i), fun τ hτ => ?_, fun τ hτ => ?_⟩
  · simp only [ru]
    exact_mod_cast hzs p
  · refine le_payoff_of_pure (ru u) (rσ σ) 1 0 _ (fun b => ?_) τ hτ
    have e1 := payoff_cast u (Function.update σ 1 (dirac b)) 0
    rw [rσ_update, dirac_cast] at e1
    rw [← e1]
    exact_mod_cast hlo b
  · refine payoff_le_of_pure (ru u) (rσ σ) 0 _ (fun a => ?_) τ hτ
    have e1 := payoff_cast u (Function.update σ 0 (dirac a)) 0
    rw [rσ_update, dirac_cast] at e1
    rw [← e1]
    exact_mod_cast hhi a

section Examples

/-- Matching pennies has value 0, both players at (1/2, 1/2). -/
private def mpS : Fin 2 → ℕ := ![2, 2]
private def mp : Fin 2 → Profile 2 mpS → ℚ := ofTable mpS ![[1, -1, -1, 1], [-1, 1, 1, -1]]

example : checkZeroSumValue mp (mixedOfLists mpS ![[1/2, 1/2], [1/2, 1/2]]) 0 = true := by decide +kernel
example : checkZeroSumValue mp (mixedOfLists mpS ![[1/2, 1/2], [1/2, 1/2]]) (1/4) = false := by decide +kernel

end Examples

end Custodes.Games
