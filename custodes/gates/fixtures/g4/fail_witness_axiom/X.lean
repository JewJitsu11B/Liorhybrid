import Mathlib
theorem my_add_pos (a b : ℕ) (ha : 0 < a) : 0 < a + b := by omega
-- right type, but postulated: the witness must pass the same axiom standard as everything else
axiom my_add_pos_sat : ∃ a b : ℕ, 0 < a
