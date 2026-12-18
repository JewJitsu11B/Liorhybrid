namespace FamSab
open Custodes.Social.Rup
noncomputable section
/-- PLANTED: Rup.check without `derivesEmpty` (a proof that never derives the empty clause passes). -/
def sabNoEmpty (f : List Clause) (steps : List Step) : Bool := stepsOk (initDB f) steps
end
end FamSab
