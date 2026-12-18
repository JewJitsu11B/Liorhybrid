namespace FamSab
open Custodes.Social.Rup
noncomputable section
/-- PLANTED: every step checked against the database holding every step's clause, so a hint may name a later
clause (circular proofs pass). -/
def sabLaterHint (f : List Clause) (steps : List Step) : Bool :=
  steps.all (fun s => checkRup (addAll (initDB f) steps) s.2.1 s.2.2) && derivesEmpty steps
end
end FamSab
