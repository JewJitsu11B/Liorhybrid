/-
G3 helper: `lean --run ModuleNames.lean <file.olean>...`

Prints, for each `.olean`, one line: a JSON array of the constants the module itself defines (each name as
an array of components). It reads the files directly, without importing their dependencies, so the
gate can group standalone files into batches whose names do not clash.
-/
import Lean
open Lean

def nameJson (n : Name) : String :=
  let parts := n.components.map fun
    | .str _ s => (Json.str s).compress
    | .num _ i => toString i
    | .anonymous => "null"
  "[" ++ ",".intercalate parts ++ "]"

def main (args : List String) : IO UInt32 := do
  for f in args do
    -- the compacted region is not freed: the process is short-lived
    let (md, _) ← readModuleData f
    IO.println ("[" ++ ",".intercalate (md.constNames.toList.map nameJson) ++ "]")
  return 0
