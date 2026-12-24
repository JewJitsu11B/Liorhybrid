/-
G3 cross-check driver (v0.1.8 mechanism 1, step 5.1): `OleanDigest <Mod>...`

Compiled by G3 with the pinned toolchain (`lean -c`, then `leanc`), because the Merkle hashing below runs
about 90 times slower in the interpreter of `lean --run`. Imports the modules from their .olean files and
prints, for every root (each constant defined in those modules that is neither unsafe nor partial, the same
rule as `ExportModules.lean`) and every constant in its closure, one line:

    <name as a JSON array of components> TAB <R root | C closure> TAB <kind> TAB <type sha256> TAB <value sha256 or ->

The closure follows the exporter's rules (lean4export 3.1): constants used by the type and value; for an
inductive its whole block, its constructors and its recursors (and their rule right-hand sides); for a
constructor its inductive, for a recursor its block; for a quotient constant `Eq` and the `Quot` package;
`Nat` for a Nat literal, `Char.ofNat` and `String.ofList` for a String literal. Unsafe constants are skipped.

`OleanDigest --known FILE <Mod>...` (the Library Builder, python/custodes_cert/certbatch.py): FILE lists names
(one JSON array of components per line) whose declarations the Cert Library already certifies. The closure walk
stops at them: they are neither printed nor followed. Roots are never skipped. The caller matches every such
declaration of the export against its Library line and its recomputed key instead (G3's cross_check with
`known`); without --known the output is exactly as before.

This file shares no code with the exporter. The hash is a Merkle sha256 over the expression DAG, the same
function `digest_export` in `gates/g3_replay.py` computes from the export; a node's message is a one-letter
tag, the 32-byte digests of its children, then its own variable-length field (decimal number or UTF-8 text):

    Name    anonymous "N"; str "S" pre s; num "I" pre i
    Level   zero "0"; succ "1" l; max "2" a b; imax "3" a b; param "4" name
    Expr    bvar "b" i; sort "s" l; const "c" name levels...; app "a" f x; lam "l" type body;
            forallE "p" type body; letE "e" type value body; natVal "n" v; strVal "t" s;
            proj "j" structName struct idx; mdata is transparent (the export strips it)
    rules   a recursor's value: "r" rule..., each rule "R" ctor rhs nfields
    header  the type digest: "H" params type list... facts, where params is "U" name... (the universe parameters in
            their order: `f.{1,2}` means another thing under `f.{u,v}` than under `f.{v,u}`), each list is "G" name...
            and facts is the kind and `field=value` for each single fact, as DECL_FACTS in g3_replay.py lists them

Binder names and binder info are not hashed: the exporter shares expression nodes up to `Expr` equality,
which ignores both, so the export keeps whichever spelling it met first. Neither reaches the kernel's
verdict; every literal, constant, level, de Bruijn index and the tree shape does.
-/
import Lean
open Lean

namespace OleanDigest

def K : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]

@[inline] def rotr (x n : UInt32) : UInt32 := (x >>> n) ||| (x <<< (32 - n))

/-- One SHA-256 compression of the 64-byte block of `b` at `off`. -/
def compress (h : Array UInt32) (b : ByteArray) (off : Nat) : Array UInt32 := Id.run do
  let mut w : Array UInt32 := Array.mkEmpty 64
  for i in [0:16] do
    let o := off + 4 * i
    w := w.push ((b[o]!.toUInt32 <<< 24) ||| (b[o+1]!.toUInt32 <<< 16) ||| (b[o+2]!.toUInt32 <<< 8) |||
      b[o+3]!.toUInt32)
  for i in [16:64] do
    let x := w[i-15]!
    let y := w[i-2]!
    let s0 := rotr x 7 ^^^ rotr x 18 ^^^ (x >>> 3)
    let s1 := rotr y 17 ^^^ rotr y 19 ^^^ (y >>> 10)
    w := w.push (w[i-16]! + s0 + w[i-7]! + s1)
  let mut a := h[0]!
  let mut bb := h[1]!
  let mut c := h[2]!
  let mut d := h[3]!
  let mut e := h[4]!
  let mut f := h[5]!
  let mut g := h[6]!
  let mut hh := h[7]!
  for i in [0:64] do
    let S1 := rotr e 6 ^^^ rotr e 11 ^^^ rotr e 25
    let ch := (e &&& f) ^^^ ((~~~ e) &&& g)
    let t1 := hh + S1 + ch + K[i]! + w[i]!
    let S0 := rotr a 2 ^^^ rotr a 13 ^^^ rotr a 22
    let maj := (a &&& bb) ^^^ (a &&& c) ^^^ (bb &&& c)
    let t2 := S0 + maj
    hh := g; g := f; f := e; e := d + t1; d := c; c := bb; bb := a; a := t1 + t2
  return #[h[0]! + a, h[1]! + bb, h[2]! + c, h[3]! + d, h[4]! + e, h[5]! + f, h[6]! + g, h[7]! + hh]

def sha256 (msg : ByteArray) : ByteArray := Id.run do
  let len := msg.size
  let mut m := msg.push 0x80
  while m.size % 64 != 56 do
    m := m.push 0
  let bits := len * 8
  for i in [0:8] do
    m := m.push (UInt8.ofNat ((bits >>> (8 * (7 - i))) % 256))
  let mut h : Array UInt32 :=
    #[0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
  let mut off := 0
  while off < m.size do
    h := compress h m off
    off := off + 64
  let mut out := ByteArray.emptyWithCapacity 32
  for x in h do
    out := out.push (x >>> 24).toUInt8 |>.push (x >>> 16).toUInt8 |>.push (x >>> 8).toUInt8 |>.push x.toUInt8
  return out

def hexDigit (n : UInt8) : Char := if n < 10 then Char.ofNat (48 + n.toNat) else Char.ofNat (87 + n.toNat)

def hex (b : ByteArray) : String :=
  b.foldl (fun s x => (s.push (hexDigit (x >>> 4))).push (hexDigit (x &&& 15))) ""

/-- The message of one node: tag, child digests, then the variable-length field. -/
def node (tag : String) (kids : List ByteArray) (tail : String := "") : ByteArray :=
  sha256 (kids.foldl (· ++ ·) tag.toUTF8 ++ tail.toUTF8)

structure St where
  names : Std.HashMap Name ByteArray := {}
  levels : Std.HashMap Level ByteArray := {}
  exprs : Std.HashMap Expr ByteArray := {}

abbrev M := StateM St

partial def dName (n : Name) : M ByteArray := do
  if let some d := (← get).names[n]? then return d
  let d ← match n with
    | .anonymous => pure (node "N" [])
    | .str p s => do pure (node "S" [← dName p] s)
    | .num p i => do pure (node "I" [← dName p] (toString i))
  modify fun s => { s with names := s.names.insert n d }
  return d

partial def dLevel (l : Level) : M ByteArray := do
  if let some d := (← get).levels[l]? then return d
  let d ← match l with
    | .zero => pure (node "0" [])
    | .succ a => do pure (node "1" [← dLevel a])
    | .max a b => do pure (node "2" [← dLevel a, ← dLevel b])
    | .imax a b => do pure (node "3" [← dLevel a, ← dLevel b])
    | .param n => do pure (node "4" [← dName n])
    | .mvar _ => pure (node "?" [])
  modify fun s => { s with levels := s.levels.insert l d }
  return d

partial def dExpr (e : Expr) : M ByteArray := do
  if let some d := (← get).exprs[e]? then return d
  let d ← match e with
    | .bvar i => pure (node "b" [] (toString i))
    | .sort l => do pure (node "s" [← dLevel l])
    | .const n us => do pure (node "c" ((← dName n) :: (← us.mapM dLevel)))
    | .app f a => do pure (node "a" [← dExpr f, ← dExpr a])
    | .lam _ t b _ => do pure (node "l" [← dExpr t, ← dExpr b])
    | .forallE _ t b _ => do pure (node "p" [← dExpr t, ← dExpr b])
    | .letE _ t v b _ => do pure (node "e" [← dExpr t, ← dExpr v, ← dExpr b])
    | .lit (.natVal v) => pure (node "n" [] (toString v))
    | .lit (.strVal s) => pure (node "t" [] s)
    | .mdata _ x => dExpr x
    | .proj s i x => do pure (node "j" [← dName s, ← dExpr x] (toString i))
    | .fvar _ | .mvar _ => pure (node "?" [])
  modify fun s => { s with exprs := s.exprs.insert e d }
  return d

def dRules (rules : List RecursorRule) : M ByteArray := do
  let mut ds : List ByteArray := []
  for r in rules do
    ds := ds ++ [node "R" [← dName r.ctor, ← dExpr r.rhs] (toString r.nfields)]
  return node "r" ds

def dNames (tag : String) (ns : List Name) : M ByteArray := do
  return node tag (← ns.mapM dName)

def kindOf : ConstantInfo → String
  | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "thm" | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot" | .inductInfo _ => "inductive" | .ctorInfo _ => "ctor" | .recInfo _ => "rec"

def hintsText : ReducibilityHints → String
  | .opaque => "opaque" | .abbrev => "abbrev" | .regular h => s!"regular {h.toNat}"

def safetyText : DefinitionSafety → String
  | .safe => "safe" | .partial => "partial" | _ => "unsafe"      -- the last name is a word G1 forbids in code

def quotText : QuotKind → String
  | .type => "type" | .ctor => "ctor" | .lift => "lift" | .ind => "ind"

/-- The lists of names and the single facts a constant holds beside its name, universe parameters, type and value, in
the order of DECL_FACTS (g3_replay.py). -/
def factsOf : ConstantInfo → List (List Name) × List (String × String)
  | .axiomInfo v => ([], [("isUnsafe", toString v.isUnsafe)])
  | .defnInfo v => ([v.all], [("hints", hintsText v.hints), ("safety", safetyText v.safety)])
  | .thmInfo v => ([v.all], [])
  | .opaqueInfo v => ([v.all], [("isUnsafe", toString v.isUnsafe)])
  | .quotInfo v => ([], [("kind", quotText v.kind)])
  | .inductInfo v => ([v.all, v.ctors], [("numParams", toString v.numParams), ("numIndices", toString v.numIndices),
      ("numNested", toString v.numNested), ("isRec", toString v.isRec), ("isReflexive", toString v.isReflexive),
      ("isUnsafe", toString v.isUnsafe)])
  | .ctorInfo v => ([[v.induct]], [("cidx", toString v.cidx), ("numParams", toString v.numParams),
      ("numFields", toString v.numFields), ("isUnsafe", toString v.isUnsafe)])
  | .recInfo v => ([v.all], [("numParams", toString v.numParams), ("numIndices", toString v.numIndices),
      ("numMotives", toString v.numMotives), ("numMinors", toString v.numMinors), ("k", toString v.k),
      ("isUnsafe", toString v.isUnsafe)])

/-- The type digest of a constant: `header` above. -/
def dHeader (ci : ConstantInfo) : M ByteArray := do
  let (lists, facts) := factsOf ci
  let params ← dNames "U" ci.levelParams
  let type ← dExpr ci.type
  let lists ← lists.mapM (dNames "G")
  return node "H" (params :: type :: lists) (" ".intercalate (kindOf ci :: facts.map fun (f, v) => s!"{f}={v}"))

/-- Every expression a constant carries: its type, its value, a recursor's rule right-hand sides. -/
def exprsOf : ConstantInfo → List Expr
  | .defnInfo v => [v.type, v.value]
  | .thmInfo v => [v.type, v.value]
  | .opaqueInfo v => [v.type, v.value]
  | .recInfo v => v.type :: v.rules.map (·.rhs)
  | ci => [ci.type]

def nameJson (n : Name) : String :=
  let parts := n.components.map fun
    | .str _ s => (Json.str s).compress
    | .num _ i => toString i
    | .anonymous => "null"
  "[" ++ ",".intercalate parts ++ "]"

/-- The closure of `roots` under the exporter's dependency rules, in visiting order. -/
def closure (env : Environment) (recMap : NameMap (Array Name)) (roots : List Name)
    (skip : NameHashSet := {}) : Array ConstantInfo := Id.run do
  let mut stack : Array Name := roots.toArray.reverse
  let mut seen : NameHashSet := {}
  let mut out : Array ConstantInfo := #[]
  while h : stack.size > 0 do
    let c := stack[stack.size - 1]
    stack := stack.pop
    if seen.contains c then continue
    seen := seen.insert c
    if skip.contains c then continue
    let some ci := env.find? c | continue
    if ci.isUnsafe then continue
    out := out.push ci
    let mut deps : Array Name := #[]
    for e in exprsOf ci do
      deps := deps ++ e.getUsedConstants
      if (e.find? fun x => match x with | .lit (.natVal _) => true | _ => false).isSome then
        deps := deps.push ``Nat
      if (e.find? fun x => match x with | .lit (.strVal _) => true | _ => false).isSome then
        deps := deps.push ``Char.ofNat |>.push ``String.ofList
    match ci with
    | .inductInfo v =>
      for i in v.all do
        deps := deps.push i
        if let some (.inductInfo w) := env.find? i then
          deps := deps ++ w.ctors.toArray
        deps := deps ++ (recMap.find? i).getD #[]
    | .ctorInfo v => deps := deps.push v.induct
    | .recInfo v => deps := deps ++ v.all.toArray
    | .quotInfo _ => deps := deps ++ #[``Eq, ``Quot, ``Quot.mk, ``Quot.lift, ``Quot.ind]
    | _ => pure ()
    for d in deps.reverse do
      if !seen.contains d then stack := stack.push d
  return out

end OleanDigest

/-- A name from its JSON array of components (strings and numbers), as nameJson writes it. -/
def nameOfJson (j : Json) : Option Name := do
  let arr ← j.getArr?.toOption
  arr.foldlM (init := Name.anonymous) fun n c =>
    match c with
    | .str s => some (n.str s)
    | .num k => if k.exponent == 0 && k.mantissa >= 0 then some (n.num k.mantissa.toNat) else none
    | _ => none

open OleanDigest in
def main (args0 : List String) : IO UInt32 := do
  let mut args := args0
  let mut known : NameHashSet := {}
  if args.head? == some "--known" then
    let some f := args[1]? | IO.eprintln "usage: OleanDigest [--known FILE] <Mod>..."; return 2
    for line in (← IO.FS.lines (System.FilePath.mk f)) do
      if line.all Char.isWhitespace then continue
      match Json.parse line with
      | .ok j => match nameOfJson j with
        | some n => known := known.insert n
        | none => IO.eprintln s!"--known: not a name: {line}"; return 2
      | .error e => IO.eprintln s!"--known: {e}"; return 2
    args := args.drop 2
  if args.isEmpty then
    IO.eprintln "usage: OleanDigest [--known FILE] <Mod>..."
    return 2
  initSearchPath (← findSysroot)
  let modNames := args.map String.toName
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
  let roots := own.filter (fun (_, ci) => !unsafeOrPartial ci) |>.map (·.1)
  let rootSet : NameHashSet := roots.foldl (·.insert ·) {}
  let mut recMap : NameMap (Array Name) := {}
  for (_, ci) in env.constants do
    if let .recInfo r := ci then
      for i in r.all do
        recMap := recMap.insert i (((recMap.find? i).getD #[]).push r.name)
  let skip : NameHashSet := known.fold (fun acc n => if rootSet.contains n then acc else acc.insert n) {}
  let consts := closure env recMap roots skip
  let out ← IO.getStdout
  let mut st : St := {}
  for ci in consts do
    let ((ty, val), st') := (do
        let ty ← dHeader ci
        let val ← match ci with
          | .defnInfo v => do pure (hex (← dExpr v.value))
          | .thmInfo v => do pure (hex (← dExpr v.value))
          | .opaqueInfo v => do pure (hex (← dExpr v.value))
          | .recInfo v => do pure (hex (← dRules v.rules))
          | _ => pure "-"
        pure (hex ty, val) : M (String × String)).run st
    st := st'
    let tag := if rootSet.contains ci.name then "R" else "C"
    out.putStrLn s!"{nameJson ci.name}\t{tag}\t{kindOf ci}\t{ty}\t{val}"
  return 0
