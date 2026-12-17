import Mathlib
theorem level0 : Nat.choose 9 4 = 126 := by native_decide
theorem level1 : Nat.choose 9 4 + 0 = 126 := by simpa using level0
theorem level2 : Nat.choose 9 4 + 0 + 0 = 126 := by simpa using level1
