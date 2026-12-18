namespace FamSab
open Custodes.IIS
/-- PLANTED: checkIIS without the deletion points (minimality unchecked). -/
def sabNoPoints {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (rows : List ℕ) (y : Fin m → ℚ)
    (_pts : List (Fin n → ℚ)) : Bool :=
  decide ((∀ r ∈ rows, r < m) ∧ rows.Nodup ∧ ∀ i : Fin m, (i : ℕ) ∉ rows → y i = 0) && LP.checkInfeasible A b y
end FamSab
