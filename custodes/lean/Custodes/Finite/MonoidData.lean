import Custodes.Finite.Monoid

/-! # Cayley tables as written

A table entry written straight into `Fin n` would be read as its remainder modulo `n`. `cayleyOf` takes the
plain numbers with a proof that `cayleyOK` holds: `n` rows of `n` entries, each below `n`. `cayleyOf_val`: every
product is the written entry. -/

namespace Custodes.Finite

/-- `n` rows of `n` entries, each below `n`. -/
def cayleyOK (n : ℕ) (T : List (List ℕ)) : Bool :=
  decide (T.length = n) && T.all fun r => decide (r.length = n) && r.all fun v => decide (v < n)

theorem cayleyOK_iff {n : ℕ} {T : List (List ℕ)} :
    cayleyOK n T = true ↔ T.length = n ∧ ∀ r ∈ T, r.length = n ∧ ∀ v ∈ r, v < n := by
  simp [cayleyOK]

section

variable {n : ℕ} {T : List (List ℕ)}

theorem cayley_row (h : cayleyOK n T = true) (a : Fin n) : a.val < T.length :=
  (cayleyOK_iff.mp h).1.symm ▸ a.isLt

theorem cayley_col (h : cayleyOK n T = true) (a b : Fin n) :
    b.val < (T[a.val]'(cayley_row h a)).length :=
  ((cayleyOK_iff.mp h).2 _ (List.getElem_mem _)).1.symm ▸ b.isLt

/-- The multiplication as written. -/
def cayleyOf (n : ℕ) (T : List (List ℕ)) (h : cayleyOK n T = true) : Fin n → Fin n → Fin n := fun a b =>
  ⟨(T[a.val]'(cayley_row h a))[b.val]'(cayley_col h a b),
    ((cayleyOK_iff.mp h).2 _ (List.getElem_mem _)).2 _ (List.getElem_mem _)⟩

theorem cayleyOf_val (h : cayleyOK n T = true) (a b : Fin n) :
    (cayleyOf n T h a b).val = (T[a.val]'(cayley_row h a))[b.val]'(cayley_col h a b) := rfl

end

example : checkMonoid (cayleyOf 2 [[0, 1], [1, 0]] (by decide)) 0 = true := by decide +kernel
-- planted: 3 would be read as 1 and give the group of order 2; a short row, a missing row
example : cayleyOK 2 [[0, 3], [1, 0]] = false := by decide
example : cayleyOK 2 [[0, 1], [1]] = false := by decide
example : cayleyOK 2 [[0, 1]] = false := by decide

end Custodes.Finite
