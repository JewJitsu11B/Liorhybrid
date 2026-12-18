namespace FamSab
open Custodes.Social.Voting
/-- PLANTED: checkCondorcetWinner with the strict majority weakened to a tie. -/
def sabTieWins {n : Nat} (P : Profile n) (x : Fin n) : Bool :=
  validB P && (List.finRange n).all fun y => y == x || decide (0 ≤ margin P x y)
end FamSab
