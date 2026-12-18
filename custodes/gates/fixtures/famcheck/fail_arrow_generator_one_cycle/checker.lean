namespace FamSab
open Custodes.Social.Rup Custodes.Social.Arrow
noncomputable section
/-- PLANTED (step 12 sabotage): for m = 3 one 3-cycle forbidden instead of two. Soundness still holds. -/
def triplesOne (m : Nat) : List (Nat × Nat × Nat) :=
  (List.range m).flatMap (fun x => (List.range m).flatMap (fun y =>
    ((List.range m).filter (fun z => !(x == y) && !(y == z) && !(x == z) &&
      (if m == 3 then decide (x < y) && decide (y < z) else true))).map (fun z => (x, y, z))))
def transOne (n m : Nat) : List Clause :=
  (numbered n m).flatMap (fun e => (triplesOne m).map (fun t =>
    [neg (lit m e.2 t.1 t.2.1), neg (lit m e.2 t.2.1 t.2.2), neg (lit m e.2 t.2.2 t.1)]))
def cnfOneCycle (n m : Nat) : List Clause :=
  concat [transOne n m, paretoClauses n m, iiaClauses n m, ndClauses n m]
end
end FamSab
