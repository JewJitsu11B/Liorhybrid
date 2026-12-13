/-
G3 export driver: `lean --run ExportModules.lean <rootsFile> <Mod>...`

Imports the modules and writes, in lean4export format on stdout, every constant *defined in those
modules* (internal and private names included, unlike `leanexport`'s default) together with its full
dependency closure. The root names are written to `rootsFile`, one per line as a JSON array of
components (strings and numbers), so the gate can check that each root is present in the export.

Unsafe and partial constants (e.g. the compiler's `_unsafe_rec` auxiliaries) are not roots: the kernel
never lets a safe constant refer to one, so they cannot be in the closure of any theorem, and the
independent checker does not accept them. Their names go to `<rootsFile>.skipped` for the report.
-/
import LeanExport.Basic
open Lean

def nameJson (n : Name) : String :=
  let parts := n.components.map fun
    | .str _ s => (Json.str s).compress
    | .num _ i => toString i
    | .anonymous => "null"
  "[" ++ ",".intercalate parts ++ "]"

def main (args : List String) : IO UInt32 := do
  let rootsFile :: mods := args | IO.eprintln "usage: ExportModules <rootsFile> <Mod>..."; return 2
  if mods.isEmpty then IO.eprintln "no modules"; return 2
  initSearchPath (← findSysroot)
  let modNames := mods.map String.toName
  let env ← importModules (modNames.toArray.map ({ module := · })) {}
  let mut idxs : Array ModuleIdx := #[]
  for m in modNames do
    match env.getModuleIdx? m with
    | some i => idxs := idxs.push i
    | none => IO.eprintln s!"module {m} not in environment"; return 2
  let own := env.constants.map₁.toList.filter fun (n, _) =>
    match env.getModuleIdxFor? n with
    | some i => idxs.contains i
    | none => false
  let unsafeOrPartial (ci : ConstantInfo) : Bool :=
    ci.isUnsafe || match ci with
      | .defnInfo d => d.safety == .partial
      | _ => false
  let sortNames (l : List Name) := (l.toArray.qsort (fun a b => a.toString < b.toString)).toList
  -- stable order, so exports are reproducible
  let roots := sortNames (own.filter (fun (_, ci) => !unsafeOrPartial ci) |>.map (·.1))
  let skipped := sortNames (own.filter (fun (_, ci) => unsafeOrPartial ci) |>.map (·.1))
  IO.FS.writeFile rootsFile (String.intercalate "\n" (roots.map nameJson) ++ "\n")
  IO.FS.writeFile (rootsFile ++ ".skipped") (String.intercalate "\n" (skipped.map nameJson) ++ "\n")
  LeanExport.dumpEnv env (some roots)
  return 0
