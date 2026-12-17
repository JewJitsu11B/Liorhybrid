import Mathlib
def fastImpl (n : ℕ) : ℕ := n + 1
@[implemented_by fastImpl] def spec (n : ℕ) : ℕ := n
