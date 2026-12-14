-- custodes G4 resolver body. Resolves paper tags (short or qualified names) against the whole
-- environment; a tag matches a constant whose full name equals it or ends with "." ++ tag.
--
-- Satisfiability of hypotheses. For a cited declaration `d : ∀ (x₁ : T₁) … (xₙ : Tₙ), C` with
-- n ≥ 1 binders (taken syntactically with `forallTelescope`, no unfolding, so `¬ Q` in a conclusion
-- is not read as a hypothesis), the resolver builds `sat(d)` right to left:
--   sat [] = (none)                                    -- no binders: exempt
--   sat [xᵢ : Tᵢ] ++ rest, Tᵢ a Prop, rest not mentioning xᵢ  =  Tᵢ ∧ sat rest   (just Tᵢ if rest = [])
--   sat [xᵢ : Tᵢ] ++ rest, otherwise (data, instance, or a
--       Prop binder that later binders depend on)          =  ∃ xᵢ : Tᵢ, sat rest   (`∃ xᵢ : Tᵢ, True`
--                                                              if rest = [])
-- e.g. `∀ (n : ℕ) (h1 : n < 2) (h2 : 3 < n), n = 7` gives `∃ n, n < 2 ∧ 3 < n`.
-- The witness is the constant `d ++ "_sat"` (same namespace, last component suffixed `_sat`). It is
-- accepted only if its type is definitionally equal (Meta.isDefEq, default transparency) to sat(d),
-- with d's universe parameters replaced by fresh level metavariables (a witness at any universe
-- instance counts). Its axioms (Lean.collectAxioms) are reported; g4_registry.py checks them.
-- With no witness, a proposition made only of `∃ x : T` over types with a synthesizable
-- `Nonempty T` (no hypothesis conjunct) is discharged automatically by a proof term the kernel
-- checks via `addDecl` (status "auto"); anything with a hypothesis needs a written witness.
open Lean Elab Command Meta in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let tags : List String := {{TAGS}}
  let roots : List Name := {{ROOTS}}
  let hashRoots : List Name := {{HASH_ROOTS}}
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
      let wname : Name := match n with
        | .str p s => .str p (s ++ "_sat")
        | _ => n.appendAfter "_sat"
      let (vac, pp, nb, satPP, wst, wpp) ← liftTermElabM do
        let isProp ← try Meta.isProp ci.type catch _ => pure false
        let v ← forallTelescopeReducing ci.type fun _ b => do
          pure ((← whnfR b).isConstOf ``True)
        -- satisfiability proposition over d's own universe parameters
        let sat? : Option Expr ← forallTelescope ci.type fun xs _ => do
          if xs.isEmpty then return none
          let mut acc : Option Expr := none
          for x in xs.reverse do
            let T ← inferType x
            let tIsProp ← Meta.isProp T
            match acc with
            | none =>
              acc := some (← if tIsProp then pure T
                else mkAppM ``Exists #[← mkLambdaFVars #[x] (mkConst ``True)])
            | some r =>
              acc := some (← if tIsProp && !r.containsFVar x.fvarId! then pure (mkAnd T r)
                else mkAppM ``Exists #[← mkLambdaFVars #[x] r])
          return acc
        match sat? with
        | none => pure (isProp && v, toString (← ppExpr ci.type), 0, "", "exempt", "")
        | some sat =>
          let nb ← forallTelescope ci.type fun xs _ => pure xs.size
          -- binder types shown, so the printed proposition can be pasted as the witness statement
          let satPP := toString (← withOptions (·.setBool `pp.funBinderTypes true) (ppExpr sat))
          -- Automatic discharge, only for propositions with no hypothesis conjunct: every `∃ x : T`
          -- is filled with `Classical.ofNonempty` from a synthesized `Nonempty T`, the tail is
          -- `True.intro`. The proof term is added with `addDecl`, so the kernel checks it.
          let rec autoPf (e : Expr) (fuel : Nat) : MetaM (Option Expr) := do
            match fuel with
            | 0 => return none
            | fuel + 1 =>
              let e ← whnfR e
              if e.isConstOf ``True then return some (mkConst ``True.intro)
              if e.isAppOfArity ``Exists 2 then
                let T := e.appFn!.appArg!
                let p := e.appArg!
                let some inst ← (try synthInstance? (← mkAppM ``Nonempty #[T]) catch _ => pure none)
                  | return none
                let lvl ← getLevel T
                let w := mkApp2 (mkConst ``Classical.ofNonempty [lvl]) T inst
                let some pf ← autoPf (p.beta #[w]) fuel | return none
                return some (mkApp4 (mkConst ``Exists.intro [lvl]) T p w pf)
              return none
          let auto? : Option Expr ← match env.find? wname with
            | some _ => pure none
            | none => autoPf sat 64
          let autoOk : Bool ← match auto? with
            | none => pure false
            | some pf => do
              let aname := wname.appendAfter "_auto"
              try
                addDecl (.thmDecl { name := aname, levelParams := ci.levelParams, type := sat,
                                    value := pf })
                pure true
              catch _ => pure false
          match env.find? wname with
          | none =>
            pure (isProp && v, toString (← ppExpr ci.type), nb, satPP,
              if autoOk then "auto" else "missing", "")
          | some wi =>
            let wpp := toString (← withOptions (·.setBool `pp.funBinderTypes true) (ppExpr wi.type))
            let lvls ← ci.levelParams.mapM fun _ => mkFreshLevelMVar
            let satI := sat.instantiateLevelParams ci.levelParams lvls
            let ok ← try isDefEq wi.type satI
              catch _ => pure false
            pure (isProp && v, toString (← ppExpr ci.type), nb, satPP,
              if ok then "ok" else "type_mismatch", wpp)
      let wax : Array Name ← if wst == "ok" then collectAxioms wname else pure #[]
      -- Definitions the statement unfolds to. `ci.type.hash` sees `Separated Γ`, not what
      -- `Separated` means; so hash every target constant the statement reaches (transitively,
      -- through definition bodies; for theorems only their types), so that changing a cited
      -- statement's meaning through a local definition also changes its fingerprint. Inductive
      -- types contribute their constructor list, and each constructor is then hashed by type, so a
      -- changed constructor (or structure field) changes the fingerprint too.
      let inT (c : Name) : Bool := match env.getModuleIdxFor? c with
        | some i => hashRoots.any (·.isPrefixOf mods[i.toNat]!)
        | none => true
      let mut seen : Std.HashSet Name := {}
      let mut work : List Name := ci.type.getUsedConstants.toList
      let mut deps : Array String := #[]
      let mut fuel : Nat := 1000000
      while fuel > 0 do
        fuel := fuel - 1
        match work with
        | [] => break
        | c :: rest =>
          work := rest
          if seen.contains c || !inT c then continue
          seen := seen.insert c
          match env.find? c with
          | some (.defnInfo d) =>
            deps := deps.push s!"{c}:{d.type.hash}:{d.value.hash}"
            work := d.value.getUsedConstants.toList ++ d.type.getUsedConstants.toList ++ work
          | some (.opaqueInfo d) =>
            deps := deps.push s!"{c}:{d.type.hash}:{d.value.hash}"
            work := d.value.getUsedConstants.toList ++ d.type.getUsedConstants.toList ++ work
          | some (.inductInfo d) =>
            deps := deps.push s!"{c}:{d.type.hash}:{d.ctors}"
            work := d.ctors ++ d.type.getUsedConstants.toList ++ work
          | some ci' =>
            deps := deps.push s!"{c}:{ci'.type.hash}"
            work := ci'.type.getUsedConstants.toList ++ work
          | none => pure ()
      if fuel == 0 then throwError s!"G4: dependency closure of {n} did not terminate"
      let depsHash := toString (hash (deps.qsort (· < ·)).toList)
      let j := Json.mkObj [("tag", toJson t), ("name", toJson n), ("module", toJson m),
        ("in_target", toJson (roots.any (·.isPrefixOf m) || m == `_main)),
        ("vacuous", toJson vac), ("hash", toJson (toString ci.type.hash)), ("pp", toJson pp),
        ("deps_hash", toJson depsHash), ("deps", toJson deps.size),
        ("binders", toJson nb), ("sat", toJson satPP), ("witness", toJson wname),
        ("witness_status", toJson wst), ("witness_type", toJson wpp),
        ("witness_axioms", toJson (wax.map (·.toString)))]
      IO.println s!"CUSTODES\t{j.compress}"
  IO.println "CUSTODES_END"
