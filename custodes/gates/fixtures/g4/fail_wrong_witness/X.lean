import Mathlib
theorem my_add_pos (a b : ℕ) (ha : 0 < a) : 0 < a + b := by omega
-- drops the binder `b`: not the satisfiability proposition of `my_add_pos`
theorem my_add_pos_sat : ∃ a : ℕ, 0 < a := ⟨1, by norm_num⟩
