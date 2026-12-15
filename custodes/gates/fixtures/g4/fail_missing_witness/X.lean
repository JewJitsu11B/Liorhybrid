import Mathlib
theorem two_add : (2 : ℕ) + 2 = 4 := rfl
theorem my_add_pos (a b : ℕ) (ha : 0 < a) : 0 < a + b := by omega
