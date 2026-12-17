-- Solution (producer): the same definitions and statements, proved.
instance : Add Nat := ⟨fun a b => Nat.add a b⟩

def double (n : Nat) : Nat := n + n

def quad (n : Nat) : Nat := double (double n)

inductive Color where
  | red
  | green

def Color.isRed : Color → Bool
  | .red => true
  | .green => false

universe u

theorem double_two : double 2 = 4 := rfl

theorem double_le (n : Nat) : n ≤ double n := by unfold double; exact Nat.le_add_right n n

theorem quad_one : quad 1 = 4 := rfl

theorem Color.red_isRed : Color.red.isRed = true := rfl

theorem id_self {α : Sort u} (a : α) : id a = a := rfl
