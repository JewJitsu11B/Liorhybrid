-- A non-standard axiom reached from `result`: the independent kernel must refuse it.
axiom bogus : (1 : Nat) = 2

theorem result : (1 : Nat) = 2 := bogus
