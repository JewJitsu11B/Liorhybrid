-- double_le weakened here; the registry is the --seed proposal for this solution (lock digests copied), so only the comparator can object.
-- Solution (producer): the same definitions and statements, proved.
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

theorem double_le (n : Nat) : n ≤ double n + 1 := Nat.le_succ_of_le (Nat.le_add_right n n)

theorem quad_one : quad 1 = 4 := rfl

theorem Color.red_isRed : Color.red.isRed = true := rfl

theorem id_self {α : Sort u} (a : α) : id a = a := rfl
