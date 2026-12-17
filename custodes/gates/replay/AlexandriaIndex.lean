/-
Cert Library of Alexandria, phase 3b index: `lean --run AlexandriaIndex.lean <outFile> <Mod>...`

Imports the modules and writes to `outFile`, one JSON object per line, every constant of the resulting
environment (the modules, their whole import closure: Init, Lean, Std, Batteries, Mathlib, Physlib, Custodes as
imported): its name, the module that defines it, its kind and the hash of its type (`Expr.hash`, the same hash
G2 and G4 record). Internal names are included and flagged. Nothing is checked here: every entry is `indexed`,
found and not checked; labels are assigned by custodes_cert.alexindex, never by this program. A last line
`{"end": n}` gives the count, so a truncated file is detected. Model: the G2/G4 audit body and ExportModules.lean.
-/
import Lean
open Lean

def kindOf : ConstantInfo → String
  | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "theorem"
  | .opaqueInfo _ => "opaque" | .quotInfo _ => "quot" | .inductInfo _ => "inductive"
  | .ctorInfo _ => "ctor" | .recInfo _ => "rec"

def main (args : List String) : IO UInt32 := do
  let outFile :: mods := args | IO.eprintln "usage: AlexandriaIndex <outFile> <Mod>..."; return 2
  if mods.isEmpty then IO.eprintln "no modules"; return 2
  initSearchPath (← findSysroot)
  let env ← importModules (mods.toArray.map fun m => { module := m.toName }) {}
  let names := env.header.moduleNames
  let h ← IO.FS.Handle.mk outFile .write
  let mut n : Nat := 0
  for (c, ci) in env.constants.map₁.toList do
    let m := match env.getModuleIdxFor? c with
      | some i => (names[i.toNat]!).toString
      | none => "_none"
    let j := Json.mkObj [("name", toJson c), ("module", toJson m), ("kind", toJson (kindOf ci)),
      ("type_hash", toJson (toString ci.type.hash)), ("internal", toJson c.isInternalDetail)]
    h.putStrLn j.compress
    n := n + 1
  h.putStrLn (Json.mkObj [("end", toJson n)]).compress
  h.flush
  return 0
