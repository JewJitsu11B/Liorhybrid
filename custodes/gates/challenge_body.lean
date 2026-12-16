-- custodes G4 challenge comparator (v0.1.8 step 3, decision 4: built into G4, no outside tool).
--
-- Run twice by g4_registry.py, in two separate Lean processes: once on the challenge files alone
-- (statements with `sorry`, plus the definitions they mention) and once on the solution (the
-- target's built library, or its files). For every challenge name it prints the statement and its
-- definitional closure as exact structural serializations; Python hashes them (sha256) and compares
-- the two environments. Nothing is compared through Lean's 64-bit `Expr.hash`.
--
-- Serialization: every Expr constructor is written out, names in full, universe levels in full,
-- binder info kept (an explicit argument made implicit is a different statement); binder names and
-- metadata are dropped (renaming a bound variable is the same statement), and a universe parameter
-- is written by its position in the declaration's parameter list, not its name (renaming `u` to `v`
-- is the same statement; `Sort u` against `Type u` is not).
-- Closure: starting from the statement, every constant it reaches through definition bodies (for
-- theorems only their types; inductives contribute their constructors) is followed; a constant is
-- recorded only if it comes from a module under {{ROOTS}} (the target's own libraries, the
-- `hash_roots`) or, when {{MAIN}} is true, from the file being checked itself. Constants of the
-- pinned toolchain and dependencies (Lean core, Mathlib, ...) are not recorded: G7 pins them.

namespace CustodesG4Challenge

open Lean

def biCode : BinderInfo → String
  | .default => "d" | .implicit => "i" | .strictImplicit => "s" | .instImplicit => "c"

partial def serL (lps : List Name) : Level → String
  | .zero => "0"
  | .succ l => s!"S({serL lps l})"
  | .max a b => s!"M({serL lps a},{serL lps b})"
  | .imax a b => s!"I({serL lps a},{serL lps b})"
  | .param n => match lps.findIdx? (· == n) with
    | some i => s!"P{i}"
    | none => s!"P?({n.toString (escape := true)})"
  | .mvar _ => "?L"

partial def ser (lps : List Name) : Expr → String
  | .bvar i => s!"#{i}"
  | .fvar _ => "?F"
  | .mvar _ => "?M"
  | .sort l => s!"T({serL lps l})"
  | .const n ls => s!"C({n.toString (escape := true)};{",".intercalate (ls.map (serL lps))})"
  | .app f a => s!"A({ser lps f},{ser lps a})"
  | .lam _ t b bi => s!"L{biCode bi}({ser lps t},{ser lps b})"
  | .forallE _ t b bi => s!"F{biCode bi}({ser lps t},{ser lps b})"
  | .letE _ t v b nd => s!"Z{nd}({ser lps t},{ser lps v},{ser lps b})"
  | .lit (.natVal n) => s!"N{n}"
  | .lit (.strVal s) => s!"Q{(toJson s).compress}"
  | .mdata _ e => ser lps e
  | .proj s i e => s!"J({s.toString (escape := true)};{i};{ser lps e})"

end CustodesG4Challenge

open Lean Elab Command Meta CustodesG4Challenge in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let names : List Name := {{NAMES}}
  let roots : List Name := {{ROOTS}}
  let mainToo : Bool := {{MAIN}}
  let mods := env.header.moduleNames
  let recorded (c : Name) : Bool := match env.getModuleIdxFor? c with
    | some i => roots.any (·.isPrefixOf mods[i.toNat]!)
    | none => mainToo
  for n in names do
    let some ci := env.find? n
      | IO.println s!"CUSTODES_CHAL\t{(Json.mkObj [("name", toJson n), ("found", toJson false)]).compress}"
    let pp ← liftTermElabM do pure (toString (← ppExpr ci.type))
    let kind := match ci with
      | .thmInfo _ => "theorem" | .axiomInfo _ => "axiom" | .defnInfo _ => "def"
      | .opaqueInfo _ => "opaque" | _ => "other"
    let mut seen : Std.HashSet Name := {}
    let mut work : List Name := ci.type.getUsedConstants.toList
    let mut deps : Array Json := #[]
    let mut fuel : Nat := 1000000
    while fuel > 0 do
      fuel := fuel - 1
      match work with
      | [] => break
      | c :: rest =>
        work := rest
        if seen.contains c || !recorded c then continue
        seen := seen.insert c
        -- a constant's own universe parameters are written by position; only their count is kept
        let lps (l : List Name) : String := toString l.length
        let (s, more) : String × List Name := match env.find? c with
          | some (.defnInfo d) =>
            (s!"def[{lps d.levelParams}]{ser d.levelParams d.type}:={ser d.levelParams d.value}",
             d.value.getUsedConstants.toList ++ d.type.getUsedConstants.toList)
          | some (.opaqueInfo d) =>
            (s!"opaque[{lps d.levelParams}]{ser d.levelParams d.type}:={ser d.levelParams d.value}",
             d.value.getUsedConstants.toList ++ d.type.getUsedConstants.toList)
          | some (.inductInfo d) =>
            (s!"inductive[{lps d.levelParams}]{ser d.levelParams d.type}|{d.numParams}|{d.numIndices}|{",".intercalate (d.ctors.map (·.toString (escape := true)))}",
             d.ctors ++ d.type.getUsedConstants.toList)
          | some (.thmInfo d) => (s!"theorem[{lps d.levelParams}]{ser d.levelParams d.type}", d.type.getUsedConstants.toList)
          | some (.axiomInfo d) => (s!"axiom[{lps d.levelParams}]{ser d.levelParams d.type}", d.type.getUsedConstants.toList)
          | some ci' => (s!"other[{lps ci'.levelParams}]{ser ci'.levelParams ci'.type}", ci'.type.getUsedConstants.toList)
          | none => ("missing", [])
        deps := deps.push (Json.arr #[toJson (c.toString (escape := true)), toJson s])
        work := more ++ work
    if fuel == 0 then throwError s!"G4: challenge closure of {n} did not terminate"
    let ax ← collectAxioms n
    let j := Json.mkObj [("name", toJson n), ("found", toJson true), ("kind", toJson kind),
      ("level_params", toJson (ci.levelParams.map (·.toString (escape := true)))),
      ("statement", toJson (ser ci.levelParams ci.type)), ("pp", toJson pp), ("deps", Json.arr deps),
      ("axioms", toJson (ax.map (·.toString)))]
    IO.println s!"CUSTODES_CHAL\t{j.compress}"
  IO.println "CUSTODES_CHAL_END"
