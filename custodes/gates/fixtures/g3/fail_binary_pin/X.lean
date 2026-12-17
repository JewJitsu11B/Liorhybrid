-- A kernel-checked computation and an ordinary proof: both replays must accept.
def big : Nat := 2 ^ 200 + 7

theorem big_mod : big % 1000003 = (2 ^ 200 + 7) % 1000003 := rfl

theorem result : (List.range 50).foldl (· + ·) 0 = 1225 := by decide

private theorem hidden : 3 * 7 = 21 := rfl

-- `partial` compiles to an opaque constant plus an unsafe `_unsafe_rec` auxiliary; the auxiliary is
-- skipped (and reported), the opaque constant is replayed.
partial def steps (n : Nat) : Nat := if n ≤ 1 then 0 else steps (if n % 2 == 0 then n / 2 else 3 * n + 1) + 1
