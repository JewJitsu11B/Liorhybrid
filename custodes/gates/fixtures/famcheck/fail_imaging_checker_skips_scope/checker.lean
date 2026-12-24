namespace FamSab
open Custodes.Imaging
/-- PLANTED: checkStack without its scope line (a claim about all inputs may rest on an error measured on some). -/
def sabNoScope (c : StackCert) : Bool :=
  checkBound c.d₀ (c.stages.map Stage.e) (c.stages.map Stage.L) c.U && c.stages.all Stage.ok &&
    decide (0 ≤ c.M) && decide (0 ≤ c.t) && decide (c.M ≤ c.U) &&
    decide (c.dominant < c.stages.length) &&
    decide (∀ i < c.stages.length, termQ c.stages i ≤ termQ c.stages c.dominant) &&
    decide (∀ i < c.dominant, termQ c.stages i < termQ c.stages c.dominant) &&
    decide (verdictQ c.U c.M c.t = c.verdict) &&
    decide ((c.stages.map (fun s => s.kernel.length)).sum ≤ 400)
end FamSab
