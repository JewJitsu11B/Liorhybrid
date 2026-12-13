-- `native_decide` proves by compiled code, through the axiom `Lean.ofReduceBool`.
theorem result : 10 < 20 := by native_decide
