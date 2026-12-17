import Mathlib

namespace WeakestLink

/-- Hare = 1, Boar = 2, Stag = 3 encoded as `Fin 3` values 0,1,2 (level = val+1). -/
def lvl (a : Fin 3) : ℤ := a.val + 1

/-- Poster formula: π = 3·min(choices) − 2·(your choice) + 1. -/
def pay (you m : Fin 3) : ℤ := 3 * lvl m - 2 * lvl you + 1

/-- Two-player payoff matrix. -/
def T (you other : Fin 3) : ℤ := pay you (min you other)

theorem table :
    T 0 0 = 2 ∧ T 0 1 = 2 ∧ T 0 2 = 2 ∧ T 1 0 = 0 ∧ T 1 1 = 3 ∧ T 1 2 = 3 ∧
      T 2 0 = -2 ∧ T 2 1 = 1 ∧ T 2 2 = 4 := by decide

def isNE (a b : Fin 3) : Prop := (∀ x, T x b ≤ T a b) ∧ (∀ x, T x a ≤ T b a)
instance (a b : Fin 3) : Decidable (isNE a b) := by unfold isNE; infer_instance

theorem pureNE_iff (a b : Fin 3) : isNE a b ↔ a = b := by
  revert a b; decide

theorem hare_constant (o : Fin 3) : T 0 o = 2 := by revert o; decide

/-- (Fin 3, min) is a commutative idempotent monoid: Stag (2) is the unit, Hare (0) absorbs. -/
theorem min_band (a b c : Fin 3) :
    min a (min b c) = min (min a b) c ∧ min a b = min b a ∧ min a a = a ∧
    min 2 a = a ∧ min 0 a = 0 := by
  revert a b c; decide


/-- The three payoffs used in the climbing argument, read off `pay`: at a common
    level `a` (Hare or Boar) with `b` the next level, staying pays `lvl a + 1`,
    climbing pays `lvl a + 2` if the minimum rises and `lvl a - 1` if it does not. -/
theorem climb_payoffs (L : Fin 2) :
    pay L.castSucc L.castSucc = lvl L.castSucc + 1 ∧
    pay L.succ L.succ = lvl L.castSucc + 2 ∧
    pay L.succ L.castSucc = lvl L.castSucc - 1 := by
  revert L; decide

/-- Climb one step from level k (k+2 with prob q, k−1 otherwise) beats staying (k+1) iff q > 2/3. -/
theorem climb_threshold (k q : ℚ) :
    k + 1 < q * (k + 2) + (1 - q) * (k - 1) ↔ 2 / 3 < q := by
  constructor <;> intro h <;> nlinarith

/-- With n−1 independent partners each climbing w.p. p, the condition is p^(n−1) > 2/3. -/
theorem n_player (k p : ℚ) (n : ℕ) :
    k + 1 < p ^ (n - 1) * (k + 2) + (1 - p ^ (n - 1)) * (k - 1) ↔ 2 / 3 < p ^ (n - 1) :=
  climb_threshold k (p ^ (n - 1))

end WeakestLink

namespace Dilemma

/-- Index 0 = Dissent, 1 = Conform; row player's payoff. -/
def U : Fin 2 → Fin 2 → ℤ
  | 0, 0 => 4 | 0, 1 => -3 | 1, 0 => 2 | 1, 1 => 1

theorem dissent_threshold (p : ℚ) :
    p * 1 + 1 < 4 * p + (-3) * (1 - p) ↔ 2 / 3 < p := by
  constructor <;> intro h <;> linarith

/-- Not a weakest-link game: the conformer's payoff depends on the partner. -/
theorem not_weakest_link : U 1 0 ≠ U 1 1 := by decide

/-- Risk dominance (Harsanyi–Selten, symmetric 2×2): deviation loss at (C,C) exceeds that at (D,D). -/
theorem conform_risk_dominant : U 0 0 - U 1 0 < U 1 1 - U 0 1 := by decide

end Dilemma

#print axioms WeakestLink.table
#print axioms WeakestLink.pureNE_iff
#print axioms WeakestLink.hare_constant
#print axioms WeakestLink.min_band
#print axioms WeakestLink.climb_threshold
#print axioms WeakestLink.n_player
#print axioms Dilemma.dissent_threshold
#print axioms Dilemma.not_weakest_link
#print axioms Dilemma.conform_risk_dominant
#print axioms WeakestLink.climb_payoffs
