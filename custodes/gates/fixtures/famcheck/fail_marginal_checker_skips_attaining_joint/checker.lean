namespace FamSab
open Custodes.MarginalBounds
/-- PLANTED: checkMargUpper without the attaining joint (a bound over an empty class gets through). -/
def sabUpperNoJoint (ar : List ℕ) (sc : List (List ℕ)) (k c : ℕ) (q : Fin k → ℚ) (cf : Fin c → ℚ) (u : ℚ)
    (y : Fin k → ℚ) (_p : Fin c → ℚ) : Bool :=
  shapeOk ar sc k c && decide (∀ j, cf j ≤ (y ᵥ* margM ar sc k c) j) && decide (y ⬝ᵥ q = u)
end FamSab
