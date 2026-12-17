import Lean.Data.Json
import Custodes.Policy.Gate

/-!
# `custodes-policy`: the release decision as a program

Reads a run report (`report.json`, schema `custodes.runreport/1`; only `steps[].step` and
`steps[].status` are used) and prints two lines:

    CODE <n>                  `runCode` of the step verdicts (0, 1, 3, 4 or 5)
    RELEASE                   or   REFUSE <step> <verdict or absent>

A REUSED verdict (taken from a reuse receipt, not from a run) is read as its own status and refused as
`REFUSE <step> REUSED (REUSED is not PASS)`: `reused_step_refuses` in `Gate.lean`.

Exit status: 0 RELEASE, 1 REFUSE, 2 the report could not be read (no decision; the runner refuses).
-/

open Lean

namespace Custodes.Policy.Cli

def parseSteps (j : Json) : Except String Steps := do
  let arr ← j.getObjValAs? (Array Json) "steps"
  arr.toList.mapM fun e => do
    let n ← e.getObjValAs? String "step"
    let st ← e.getObjValAs? String "status"
    match Status.ofName? st with
    | some s => pure (n, s)
    | none => throw s!"step {n}: unknown verdict {st}"

def decideFile (path : String) : IO UInt32 := do
  let txt ← IO.FS.readFile path
  match Json.parse txt >>= parseSteps with
  | .error e =>
    IO.eprintln s!"custodes-policy: {path}: {e}"
    return 2
  | .ok steps =>
    IO.println s!"CODE {runCode (steps.map Prod.snd)}"
    match judge steps with
    | .release =>
      IO.println "RELEASE"
      return 0
    | .refuse n why =>
      -- `why` is `Status.reason`: the verdict's name, for REUSED with "(REUSED is not PASS)" added
      IO.println s!"REFUSE {n} {why}"
      return 1

end Custodes.Policy.Cli

def main (args : List String) : IO UInt32 := do
  match args with
  | [path] =>
    try
      Custodes.Policy.Cli.decideFile path
    catch e =>
      IO.eprintln s!"custodes-policy: {e}"
      return 2
  | _ =>
    IO.eprintln "usage: custodes-policy REPORT.json"
    return 2
