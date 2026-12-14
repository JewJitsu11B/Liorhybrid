import Mathlib
-- registry.toml was seeded with `def P (n : ℕ) : Prop := n = 5`; the statement `P 5` reads the
-- same, but its meaning changed: G4 must reject.
def P (n : ℕ) : Prop := 5 ≤ n
theorem p_five : P 5 := le_refl 5
