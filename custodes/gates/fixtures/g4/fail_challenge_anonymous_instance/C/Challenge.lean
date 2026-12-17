-- Challenge (statement owner): statements only, with the definitions they use.
def double (n : Nat) : Nat := n + n

def quad (n : Nat) : Nat := double (double n)

inductive Color where
  | red
  | green

def Color.isRed : Color → Bool
  | .red => true
  | .green => false

universe u

instance : Inhabited Color := ⟨.red⟩

theorem double_two : double 2 = 4 := sorry

theorem double_le (n : Nat) : n ≤ double n := sorry

theorem quad_one : quad 1 = 4 := sorry

theorem Color.red_isRed : Color.red.isRed = true := sorry

theorem id_self {α : Sort u} (a : α) : id a = a := sorry
