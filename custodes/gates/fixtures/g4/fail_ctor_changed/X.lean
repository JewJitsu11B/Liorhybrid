import Mathlib
-- registry.toml was seeded with `inductive Q : ℕ → Prop | mk : Q 5`; the statement `Q 5` reads the
-- same and `Q`'s type is unchanged, but its constructor changed: G4 must reject.
inductive Q : ℕ → Prop
  | mk (n : ℕ) : 5 ≤ n → Q n
theorem q_five : Q 5 := .mk 5 (le_refl 5)
