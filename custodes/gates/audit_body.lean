-- custodes G2/G4 audit body. Appended to a generated file; placeholders are filled by common.py.
open Lean Elab Command Meta in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let fileMode : Bool := {{FILEMODE}}
  let roots : List Name := {{ROOTS}}
  let mods := env.header.moduleNames
  let inRoots (m : Name) : Bool := roots.any (fun r => r.isPrefixOf m)
  let mut names : Array (Name × Name) := #[]
  if fileMode then
    for (n, _) in env.constants.map₂.toList do
      names := names.push (n, `_main)
  else
    for i in [0:mods.size] do
      let m := mods[i]!
      if inRoots m then
        IO.println s!"CUSTODES\t{(Json.mkObj [("module", toJson m)]).compress}"
        for n in env.header.moduleData[i]!.constNames do
          names := names.push (n, m)
  for (n, m) in names do
    if n.isInternalDetail then continue
    let some ci := env.find? n | continue
    let kind := match ci with
      | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "theorem"
      | .opaqueInfo _ => "opaque" | .quotInfo _ => "quot" | .inductInfo _ => "inductive"
      | .ctorInfo _ => "ctor" | .recInfo _ => "rec"
    if kind == "ctor" || kind == "rec" then continue
    let axs ← collectAxioms n
    -- A `partial def f` is stored as an opaque `f` whose body lives in the internal
    -- helper `f._unsafe_rec` (skipped above as an internal detail), so flag the
    -- opaque by its helper. A plain `opaque` has no such helper and is not flagged.
    let isPartial := match ci with
      | .defnInfo d => d.safety == DefinitionSafety.partial
      | .opaqueInfo _ => (env.find? (Name.str n "_unsafe_rec")).isSome
      | _ => false
    let implBy := (Compiler.implementedByAttr.getParam? env n).isSome
    let ext := isExtern env n
    let (vac, pp) ← liftTermElabM do
      let isProp ← try Meta.isProp ci.type catch _ => pure false
      let v ← forallTelescopeReducing ci.type fun _ b => do
        let b ← whnfR b
        pure (b.isConstOf ``True)
      let f ← ppExpr ci.type
      pure (isProp && v, toString f)
    let j := Json.mkObj [
      ("name", toJson n), ("module", toJson m), ("kind", toJson kind),
      ("axioms", toJson (axs.map toString)), ("vacuous", toJson vac),
      ("unsafe", toJson ci.isUnsafe), ("partial", toJson isPartial),
      ("implemented_by", toJson implBy), ("extern", toJson ext),
      ("hash", toJson (toString ci.type.hash)), ("pp", toJson pp)]
    IO.println s!"CUSTODES\t{j.compress}"
  IO.println "CUSTODES_END"
