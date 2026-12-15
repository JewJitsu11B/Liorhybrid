import Mathlib
-- A binder over an empty type makes the statement vacuous; `Nonempty Empty` has no instance, so
-- automatic discharge must not apply and the citation is rejected.
theorem from_empty (x : Empty) : (1 : ℕ) = 2 := x.elim
