import Mathlib
-- No hypotheses, only data over inhabited types: the gate discharges satisfiability itself
-- (`∃ a b : ℕ, ∃ M : Matrix (Fin 2) (Fin 2) ℚ, True`) with a kernel-checked term.
theorem add_comm_m (a b : ℕ) (M : Matrix (Fin 2) (Fin 2) ℚ) : M + 0 = M ∧ a + b = b + a :=
  ⟨add_zero M, Nat.add_comm a b⟩
