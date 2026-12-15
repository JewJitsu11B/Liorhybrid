/-! Module doc: no sorry, no native_decide, no axiom, nothing unsafe. -/
/-- Docstring mentioning admit and implemented_by and @[extern]. -/
theorem sorry_free_lemma : 1 = 1 := rfl   -- trailing comment: sorry
/- block /- nested sorry -/ still comment: native_decide -/
def axiomatic : String := "sorry, axiom, unsafe, native_decide inside a string"
def quote : Char := '"'
def «sorry in a quoted name» : Nat := 0
theorem after_quote : 2 = 2 := rfl
