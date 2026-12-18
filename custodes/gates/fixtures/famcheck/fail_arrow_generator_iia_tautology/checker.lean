namespace FamSab
open Custodes.Social.Rup Custodes.Social.Arrow
noncomputable section
/-- PLANTED (step 12 sabotage): the second IIA clause of each pair made a tautology. Soundness still holds. -/
def iiaTaut (n m : Nat) : List Clause :=
  (pairs m).flatMap (fun p =>
    (dedupFirst ((profiles n m).map (sig p.1 p.2))).flatMap (fun k =>
      (pairsOf (members n m p.1 p.2 k)).flatMap (fun rr =>
        [[neg (lit m rr.1 p.1 p.2), lit m rr.2 p.1 p.2], [lit m rr.1 p.1 p.2, neg (lit m rr.1 p.1 p.2)]])))
def cnfIIATaut (n m : Nat) : List Clause :=
  concat [transClauses n m, paretoClauses n m, iiaTaut n m, ndClauses n m]
end
end FamSab
