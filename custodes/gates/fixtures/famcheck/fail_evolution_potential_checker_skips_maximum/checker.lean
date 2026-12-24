namespace FamSab
open Custodes.Games
/-- PLANTED: checkPotential without its maximum line (the stated profile may be any profile). -/
def sabNoMaximum {N : ℕ} {s : Fin N → ℕ} (u : Fin N → Profile N s → ℚ) (P : Profile N s → ℚ) (_p : Profile N s) : Bool :=
  decide (IsExactPotential u P)
end FamSab
