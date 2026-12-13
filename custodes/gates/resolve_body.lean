-- custodes G4 resolver body. Resolves paper tags (short or qualified names) against the whole
-- environment; a tag matches a constant whose full name equals it or ends with "." ++ tag.
open Lean Elab Command Meta in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let tags : List String := {{TAGS}}
  let roots : List Name := {{ROOTS}}
  let mods := env.header.moduleNames
  let lastOf (s : String) : String := (s.splitOn ".").getLast!
  let lastSet : Std.HashSet String := tags.foldl (fun acc t => acc.insert (lastOf t)) {}
  let mut byLast : Std.HashMap String (Array Name) := {}
  for (n, _) in env.constants.toList do
    if n.isInternalDetail then continue
    match n with
    | .str _ s => if lastSet.contains s then byLast := byLast.insert s ((byLast.getD s #[]).push n)
    | _ => pure ()
  for t in tags do
    let cands := (byLast.getD (lastOf t) #[]).filter fun n =>
      let s := n.toString (escape := false)
      s == t || s.endsWith ("." ++ t)
    if cands.isEmpty then
      IO.println s!"CUSTODES\t{(Json.mkObj [("tag", toJson t), ("name", Json.null)]).compress}"
    for n in cands do
      let some ci := env.find? n | continue
      let m := match env.getModuleIdxFor? n with
        | some i => mods[i.toNat]!
        | none => `_main
      let (vac, pp) ← liftTermElabM do
        let isProp ← try Meta.isProp ci.type catch _ => pure false
        let v ← forallTelescopeReducing ci.type fun _ b => do
          pure ((← whnfR b).isConstOf ``True)
        pure (isProp && v, toString (← ppExpr ci.type))
      let j := Json.mkObj [("tag", toJson t), ("name", toJson n), ("module", toJson m),
        ("in_target", toJson (roots.any (·.isPrefixOf m) || m == `_main)),
        ("vacuous", toJson vac), ("hash", toJson (toString ci.type.hash)), ("pp", toJson pp)]
      IO.println s!"CUSTODES\t{j.compress}"
  IO.println "CUSTODES_END"
