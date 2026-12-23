namespace FamSab
open Custodes.Games
/-- PLANTED: checkESS without its pivot line (a mixture that another one enters gets through). -/
def sabNoPivots {n m : ℕ} (A : Matrix (Fin n) (Fin n) ℚ) (x : Fin n → ℚ) (o : Fin n) (r : Fin m → Fin n)
    (L : Matrix (Fin m) (Fin m) ℚ) (dv : Fin m → ℚ) : Bool :=
  decide (IsDist x) && decide (∀ a, A.mulVec x a ≤ earn A x x) &&
    decide (∀ a, A.mulVec x a = earn A x x ↔ a = o ∨ ∃ i, r i = a) &&
    Custodes.Cert.checkLDL (tangent A o r) L dv
end FamSab
