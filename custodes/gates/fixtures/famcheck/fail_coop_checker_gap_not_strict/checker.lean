namespace FamSab
open Custodes.Games Finset
/-- PLANTED: checkBalanced with the strict gap weakened to <=. -/
def sabGapNotStrict {n : ℕ} (v lam : Finset (Fin n) → ℚ) : Bool :=
  decide (v ∅ = 0 ∧ Balanced lam ∧ v univ ≤ ∑ S, lam S * v S)
end FamSab
