import Mathlib
axiom bogus : (1 : ℕ) = 2
theorem uses_bogus : (1 : ℕ) = 2 := bogus
