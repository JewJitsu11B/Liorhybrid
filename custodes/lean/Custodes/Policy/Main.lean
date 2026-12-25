import Lean.Data.Json
import Custodes.Policy.Gate
import Custodes.Policy.StepReuse
import Custodes.Policy.StepStatus

/-!
# `custodes-policy`: the release decision as a program

Reads a run report (`report.json`, schema `custodes.runreport/1`; only `steps[].step`, `steps[].status`,
the optional `steps[].kind`, the top-level `record_required` and the optional top-level `cold` are used) and
prints two lines:

    CODE <n>                  `runCodeK` of the step verdicts (0, 1, 3, 4 or 5)
    RELEASE                   or   REFUSE <step> <verdict or absent>

The run mode comes from `"cold": true | false`. An absent field reads as cold, so a report written before the
amendment of A30 fails closed; any value other than a boolean is not a report the runner writes (exit 2).

A REUSED verdict (taken from a verified signed receipt, not from a run) is read as its own status, never as
PASS. In a cold run it is refused as `REFUSE <step> REUSED (REUSED is not PASS)`: `reused_step_refuses_cold` in
`Gate.lean`. In a warm run it satisfies its gate as PASS does (`judge_warm_release_iff`), and the CODE line still
says 5.

Record-only steps (A2): a step with `"kind": "record"` is kept apart from the deciding steps (`"kind":
"decide"`, the default) and decided by `judgeK`: its verdict never refuses or releases, but a step named in
`record_required` that is absent, SKIP or REUSED refuses as `REFUSE <step> absent (record-only step did not
run)` (or SKIP, REUSED). Any other `kind` is not a report the runner writes, nor is a report without
`record_required` (a list, empty when nothing is required): it does not say which steps had to run (exit 2).

Exit status: 0 RELEASE, 1 REFUSE, 2 the report could not be read (no decision; the runner refuses).

`custodes-policy --step-reuse-table` reads nothing and prints the decision of `StepReuse.lean` for every
combination of its facts, for the comparison with `python/custodes_cert/stepreuse.py` (exit 0).

`custodes-policy --decision-table` reads nothing and prints every decision of `StepStatus.lean` and `StepReuse.lean`
for every input, each line as `<input> -> <answer>`, in blocks with their number of lines (exit 0). The last line says
over which bytes a hash of the table is taken.
-/

open Lean

namespace Custodes.Policy.Cli

/-- One step of the report: id, whether it is record-only, verdict. -/
def parseStep (e : Json) : Except String (String × Bool × Status) := do
  let n ← e.getObjValAs? String "step"
  let st ← e.getObjValAs? String "status"
  let kind := (e.getObjValAs? String "kind").toOption.getD "decide"
  let record ← match kind with
    | "decide" => pure false
    | "record" => pure true
    | k => throw s!"step {n}: unknown kind {k}"
  match Status.ofName? st with
  | some s => pure (n, record, s)
  | none => throw s!"step {n}: unknown verdict {st}"

/-- The run mode of a report: `"cold": false` is warm, `"cold": true` or no field is cold (fail closed). -/
def parseMode (j : Json) : Except String Mode :=
  match j.getObjVal? "cold" with
  | .error _ => pure .cold
  | .ok (.bool true) => pure .cold
  | .ok (.bool false) => pure .warm
  | .ok v => throw s!"cold: not a boolean: {v.compress}"

/-- The mode, the deciding steps, the record-only steps and the required record-only step ids of a report. -/
def parseReport (j : Json) : Except String (Mode × Steps × Steps × List String) := do
  let mode ← parseMode j
  let arr ← j.getObjValAs? (Array Json) "steps"
  let all ← arr.toList.mapM parseStep
  let required ← match j.getObjVal? "record_required" with
    | .ok v => v.getArr? >>= fun a => a.toList.mapM (fun x => x.getStr?)
    | .error _ => throw "record_required is absent: the report does not say which record-only steps had to run"
  let ds := all.filterMap fun (n, rec, s) => if rec then none else some (n, s)
  let rs := all.filterMap fun (n, rec, s) => if rec then some (n, s) else none
  pure (mode, ds, rs, required)

/-- The verdict of the first record-only step with this id. -/
def records (rs : Steps) : Records :=
  fun n => (rs.find? (fun p => p.1 == n)).map Prod.snd

def decideFile (path : String) : IO UInt32 := do
  let txt ← IO.FS.readFile path
  match Json.parse txt >>= parseReport with
  | .error e =>
    IO.eprintln s!"custodes-policy: {path}: {e}"
    return 2
  | .ok (mode, ds, rs, required) =>
    IO.println s!"CODE {runCodeK (ds.map Prod.snd) (rs.map Prod.snd)}"
    match judgeK mode ds (records rs) required with
    | .release =>
      IO.println "RELEASE"
      return 0
    | .refuse n why =>
      -- `why` is `Status.reason`, or `recordProblem` for a required record-only step that did not run
      IO.println s!"REFUSE {n} {why}"
      return 1

end Custodes.Policy.Cli

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--step-reuse-table"] =>
    for line in Custodes.Policy.StepReuse.tableLines do
      IO.println line
    return 0
  | ["--decision-table"] =>
    for line in Custodes.Policy.StepStatus.tableLines do
      IO.println line
    return 0
  | [path] =>
    try
      Custodes.Policy.Cli.decideFile path
    catch e =>
      IO.eprintln s!"custodes-policy: {e}"
      return 2
  | _ =>
    IO.eprintln "usage: custodes-policy REPORT.json | --step-reuse-table"
    IO.eprintln "       custodes-policy --decision-table"
    return 2
