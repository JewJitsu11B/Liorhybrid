import Custodes.Policy.Budget

/-! # `custodes-budget`: the memory-budget grant decision as a program

Reads one case per line, prints `1` (grant) or `0` (wait), `E` for a malformed line.
Line: `free now bypass id gb prio since ; id gb prio since ; ...` (the first group is the decision's
inputs and `me`; each `;` group is a waiter). `tests/test_membudget.py` compares
`python/custodes_cert/membudget.py` against this program. Kept outside the `Custodes/` folder: every
module under it belongs to the `Custodes` library, which G3 exports together, and that library already
has a root `main` from `Custodes.Policy.Main` (two would not import together; IC 5, 17 December 2026).
The decision and its theorems stay in the library, in `Custodes.Policy.Budget`. -/

namespace Custodes.Budget.Cli
open Custodes.Budget

/-- Drop line ends, so a line read with `getLine` parses the same as one without. -/
def clean (s : String) : String := String.ofList (s.toList.filter (fun c => c != '\n' && c != '\r'))

def nats (s : String) : List Nat := ((clean s).splitOn " ").filterMap String.toNat?

def job? : List Nat → Option Job
  | [i, g, p, s] => some ⟨i, g, p, s⟩
  | _ => none

def decideLine (line : String) : String :=
  match (clean line).splitOn ";" with
  | head :: rest =>
    match nats head with
    | [free, now, bypass, i, g, p, s] =>
      let ws := rest.filterMap (fun t => job? (nats t))
      if ws.length != rest.length then "E"
      else if mayGo ⟨i, g, p, s⟩ ws free now bypass then "1" else "0"
    | _ => "E"
  | [] => "E"

partial def loop (h : IO.FS.Stream) : IO Unit := do
  let line ← h.getLine
  if line.isEmpty then return
  IO.println (decideLine line)
  loop h

end Custodes.Budget.Cli

def main : IO Unit := do
  Custodes.Budget.Cli.loop (← IO.getStdin)
