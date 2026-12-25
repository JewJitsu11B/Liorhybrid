/-
The Lean half of the reader G1 and G2 share (gates/lean_text.py): it says of given places of one source file whether they
lie in a comment, in a literal or in code.

`CUSTODES_PLACE_REQUEST=request.json lean place_body.lean` inside the target's Lake environment (run by `#eval`, as the
other fragments). The request is `{"file": name, "text": source, "at": [[start, stop], ...], "answer": path,
"packages": [folder, ...]}`, with places counted in bytes, and the folders of the packages that are not the project's own.
The file is elaborated from its first command to its last, since a notation, an `open` or an option of the file changes how
the rest of it is read. The answer, one row per place in the same order:

    {"bytes": size of the text read, "places": [{"at": [start, stop], "is": "comment"}, ...], "modules": [[name, .olean], ...]}

`is` is `comment` or `literal` only where that is certain, and otherwise `code`. It is decided from positions, never from
the name of a syntax kind, since a file can give its own syntax any name:

* between two tokens there is only a comment if Lean's own `whitespace` leads from the end of one to the start of the next;
* a token is a string or character literal if Lean's own reader of tokens, without a symbol of the file, reads the same
  stretch as one; the text parts of an interpolated string are followed with Lean's own reader of escapes;
* the token after the opening mark of a doc comment is a comment if Lean's own reader of comments ends where the token does.

A place inside a name has the parts of that name in `name`, so that a longer word can be told from the word itself. A name
that `set_option` sets to a number has that number in `value`, but only if the number that is written is the one in force:

* if the file, or anything it imports, has a macro or an elaborator of its own on `set_option` (or on the ` in ` after it), no
  place of the file has a `value`;
* a `set_option` in a quotation has none, nor one in a stretch of which Lean keeps several readings: which one it runs is
  decided later, and may be the file's own;
* nor has one inside a command, tactic or term that the file, or another module of its project, has a macro or an elaborator
  for: that may bring a macro on `set_option` with it, which is gone when the command ends. The steps of `grind =>` and `try? =>`
  count as tactics. A module is the project's unless its compiled file lies in the folder of a package that has a source
  file of its name at the top (whether that file is its source is not known here);
* if the project has one for a command, tactic or term of Lean or of a package (`section`, `open`), no place has a `value`,
  since others expand into it (` in ` into a `section`). Only a mere word (the tactic `rfl`) may have one.

Open: a proof that is stored (the default of an argument or a field, a `notation`) and run later inside a command of the
project's own keeps its number. A macro of that command changes the option there, but not the limit that stops Lean.
So does a step of the project's own in the simproc language of `sym =>`, whose kind of elaborator is not looked at.

If the file does not elaborate without an error, nothing is certain about it: its first errors are the error of this
program. No part of a library, and no part of a G3 reuse key.
-/
import Lean
open Lean Parser Elab

namespace CustodesPlace

structure Token where
  start : Nat
  stop : Nat
  /-- The token read before it. -/
  before : Nat × Nat
  /-- A text part of an interpolated string, by its kind. That alone proves nothing: `chunkEnd` does. -/
  chunk : Bool

structure Walk where
  tokens : Array Token := #[]
  last : Nat × Nat := (0, 0)
  /-- The place of a name after `set_option`, its number, and the kinds of the nodes it lies in. -/
  limits : Array (Nat × Nat × String × List Name) := #[]

def range? (s : Syntax) : Option (Nat × Nat) := do
  return ((← s.getPos?).byteIdx, (← s.getTailPos?).byteIdx)

def setOption : List Name := [``Parser.Command.set_option, ``Parser.Term.set_option, ``Parser.Tactic.set_option]

/-- `set_option name number`, with ` in ` and one more part or without: the shape of Lean's own three forms. The empty part
after the name is the place of a dot that a half-written name ends in. -/
def limit? (kind : Name) (args : Array Syntax) : Option (Nat × Nat × String) := do
  guard (setOption.contains kind && (args.size == 4 || args.size == 6 && args[4]!.isToken "in"))
  guard (args[0]!.isToken "set_option" && args[1]!.isIdent && args[2]!.getNumArgs == 0 && args[2]!.isNone)
  let (a, b) ← range? args[1]!
  return (a, b, ← args[3]!.isLit? numLitKind)

/-- What may stand before ` in ` without a macro that lives only until the end of that command (`attribute [local macro ..] f in`),
which no state after the command shows. Of attributes only `simp` and `instance` are known to add none. -/
def quietHeads : List Name := [``Parser.Command.set_option, ``Parser.Command.open, ``Parser.Command.variable,
  ``Parser.Command.include, ``Parser.Command.omit, ``Parser.Command.universe]

def quiet (head : Syntax) : Bool :=
  quietHeads.contains head.getKind || head.isOfKind ``Parser.Command.attribute && head.getNumArgs == 5
    && head[2].getSepArgs.all fun a => a.isOfKind ``Parser.Term.attrInstance && a.getNumArgs == 2
      && [``Parser.Attr.simp, ``Parser.Attr.instance].contains a[1].getKind

/-- Whether this is a quotation of any category: `quot`, `quotSeq` or `dynamicQuot`. -/
def quotes (s : Syntax) : Bool :=
  s.isQuot || match s.getKind with
    | .str _ n => n.startsWith "quot"
    | _ => false

/-- `within`: the kinds around this node, or nothing where no number counts. -/
partial def walk (chunk : Bool) (within : Option (List Name)) (w : Walk) (s : Syntax) : Walk :=
  match s with
  | .node _ kind args =>
    let v := match within, limit? kind args with
      | some ks, some (a, b, n) => { w with limits := w.limits.push (a, b, n, ks) }
      | _, _ => w
    let shut := kind == choiceKind || quotes s || kind == ``Parser.Command.in && !quiet (args.getD 0 .missing)
    let inner := if shut then none else within.map (kind :: ·)
    args.foldl (walk (kind == interpolatedStrLitKind) inner) v
  | .missing => w
  | leaf => match range? leaf with
    | some (a, b) => { w with tokens := w.tokens.push ⟨a, b, w.last, chunk⟩, last := (a, b) }
    | none => w

/-- Run one of Lean's readers at a place, with no symbols but those built into the reader. -/
def readAt (c : InputContext) (env : Environment) (p : ParserFn) (i : Nat) : ParserState :=
  p.run c { env, options := {} } {} ((mkParserState c.inputString).setPos ⟨i⟩)

def endsAt (s : ParserState) (i : Nat) : Bool := !s.hasError && s.pos.byteIdx == i

/-- The end of the text part of an interpolated string that begins at `i`, its first character included. -/
partial def chunkEnd (c : InputContext) (env : Environment) (i : String.Pos.Raw) : Option Nat :=
  if c.atEnd i then none
  else
    let next := c.next i
    match c.get i with
    | '"' | '{' => some next.byteIdx
    | '\\' =>
      let s := readAt c env (quotedCharCoreFn isQuotableCharForStrInterpolant true) next.byteIdx
      if s.hasError || s.pos ≤ i then none else chunkEnd c env s.pos
    | _ => chunkEnd c env next

inductive Place where
  | comment | literal | code
  | name (parts : List String)

def place (c : InputContext) (env : Environment) (t : Token) : Place :=
  let s := readAt c env (tokenFn []) t.start
  let token := s.stxStack.back
  let opener := c.extract ⟨t.before.1⟩ ⟨t.before.2⟩
  if (opener == "/--" || opener == "/-!") && endsAt (readAt c env whitespace t.before.2) t.start
      && endsAt (readAt c env (finishCommentBlock (pushMissingOnError := false) 1) t.start) t.stop then .comment
  else if !s.hasError && s.stxStack.size == 1 && range? token == some (t.start, t.stop) then
    if token.isOfKind strLitKind || token.isOfKind charLitKind then .literal
    else match token with
      | .ident _ _ v _ => .name (v.components.map (·.toString (escape := false)))
      | _ => .code
  else if t.chunk && (c.get ⟨t.start⟩ == '"' || c.get ⟨t.start⟩ == '}')
      && chunkEnd c env (c.next ⟨t.start⟩) == some t.stop then .literal
  else .code

/-- The answer for one place. Lean may keep several readings of a stretch: every token that touches the place counts, and
the place is no code only if none of them is. -/
def answer (c : InputContext) (env : Environment) (w : Walk) (a b : Nat) : Json := Id.run do
  let row (what : String) (more : List (String × Json)) := Json.mkObj ([("at", toJson [a, b]), ("is", toJson what)] ++ more)
  let mut before := 0
  let mut after := c.inputString.utf8ByteSize
  let mut touching : Array Token := #[]
  for t in w.tokens do
    if t.start < b && a < t.stop then touching := touching.push t
    if t.stop ≤ a && before < t.stop then before := t.stop
    if b ≤ t.start && t.start < after then after := t.start
  if touching.isEmpty then
    return row (if endsAt (readAt c env whitespace before) after then "comment" else "code") []
  let mut comments := 0
  let mut literals := 0
  let mut parts : List String := []
  for t in touching do
    match place c env t with
    | .comment => comments := comments + 1
    | .literal => literals := literals + 1
    | .code => return row "code" []
    | .name ps =>
      if a < t.start || t.stop < b then return row "code" []
      parts := parts ++ ps
  if comments == touching.size then return row "comment" []
  if literals == touching.size then return row "literal" []
  let value := (w.limits.find? fun (x, y, _) => x ≤ a && b ≤ y).map fun (_, _, v, _) => ("value", toJson v)
  return row "code" (("name", toJson parts) :: value.toList)

/-- How many macros and elaborators there are for the kinds that decide what `set_option name number` does: Lean's built-in ones
and those of attributes, the `scoped` ones of every namespace included, whether it is open or not. -/
def readers (env : Environment) : IO Nat := do
  let kinds := ``Parser.Command.in :: setOption
  let count {γ : Type} (attr : KeyedDeclsAttribute γ) : IO Nat := do
    let table (t : KeyedDeclsAttribute.Table γ) := (kinds.map fun k => (t.findD k []).length).sum
    let inScopes := (attr.ext.ext.getState env).scopedEntries.map.fold (init := 0) fun n _ es =>
      es.foldl (init := n) fun n e => if kinds.contains e.key then n + 1 else n
    return table (attr.ext.getState env).table + table (← attr.tableRef.get) + inScopes
  return (← count macroAttribute) + (← count Command.commandElabAttribute) + (← count Term.termElabAttribute)
    + (← count Tactic.tacticElabAttribute)

/-- The kinds the project has a macro or an elaborator for: in its modules `own`, a `scoped` one included, or in the file itself.
`start` is the environment after the imports, `later` those after each command. -/
def ofProject (start : Environment) (own : Array Nat) (later : Array Environment) : NameSet :=
  let add {γ : Type} (attr : KeyedDeclsAttribute γ) (all : NameSet) : NameSet := Id.run do
    let key : ScopedEnvExtension.Entry KeyedDeclsAttribute.OLeanEntry → Name
      | .global e | .scoped _ e => e.key
    let mut all := all
    for i in own do
      for e in attr.ext.ext.getModuleEntries start i do all := all.insert (key e)
    if let some e := later.back? then
      for x in (attr.ext.ext.getState e).newEntries do all := all.insert (key x)
    let first := (attr.ext.getState start).table
    let opened (x : KeyedDeclsAttribute.OLeanEntry) := match start.getModuleIdxFor? x.declName with
      | some i => !own.contains i.toNat && (attr.ext.ext.getModuleEntries start i).any fun
        | .scoped _ y => y.key == x.key && y.declName == x.declName
        | .global _ => false
      | none => false
    for e in later do                  -- the `local` ones; a `scoped` one of a package that is open now is not the project's
      all := (attr.ext.getState e).table.fold (init := all) fun all k es =>
        if (es.take (es.length - (first.findD k []).length)).all (opened ·.toOLeanEntry) then all else all.insert k
    return all
  add macroAttribute <| add Command.commandElabAttribute <| add Term.termElabAttribute <| add Tactic.tacticElabAttribute <|
    add Tactic.Grind.grindTacElabAttribute <| add Tactic.Try.tryTacticElabAttribute <|
    add Do.doElemElabAttribute <| add Command.inductiveElabAttr {}

/-- Whether a macro on this kind can change a `set_option` anywhere in the file: the kind is not the project's own, so that commands
which are not the project's may expand into it, and it is not a mere word like the tactic `rfl`, which has nothing inside. -/
def reaches (plain start last : Environment) (own : Array Nat) (k : Name) : Bool :=
  let word := match start.find? k with
    | some c => c.type.isConstOf ``ParserDescr && match c.value? with
      | some v => v.getUsedConstants.all [``ParserDescr.node, ``ParserDescr.symbol, ``ParserDescr.nonReservedSymbol,
          ``Bool.true, ``Bool.false, ``Name.anonymous, ``Name.str, ``Name.num, ``Name.mkStr, ``Name.mkSimple, ``Name.mkStr1, ``Name.mkStr2,
          ``Name.mkStr3, ``Name.mkStr4, ``OfNat.ofNat, ``instOfNatNat, ``Nat].contains
      | none => false
    | none => false
  if isValidSyntaxNodeKind plain k then true
  else match start.getModuleIdxFor? k with
    | some i => !own.contains i.toNat && !word
    | none => !last.contains k

/-- The environment after each command, since a `local` macro is gone at the end of its section. -/
partial def after (s : Language.Lean.CommandParsedSnapshot) (seen : Array Environment := #[]) : Array Environment :=
  let seen := seen.push s.elabSnap.resultSnap.get.cmdState.env
  match s.nextCmdSnap? with
  | some next => after next.get seen
  | none => seen

def refuse (msgs : MessageLog) : IO Unit := do
  let errors ← (msgs.toList.filter (·.severity == .error)).mapM fun m => m.toString
  if !errors.isEmpty then
    throw (IO.userError ("CUSTODES_PLACE_ERROR " ++ (toJson (errors.take 3)).compress))

def run (request : System.FilePath) : IO Unit := do
  let r ← IO.ofExcept (Json.parse (← IO.FS.readFile request))
  IO.FS.removeFile request             -- the file runs its own programs from here on, and needs to know nothing of this
  let text ← IO.ofExcept (r.getObjValAs? String "text")
  let places ← IO.ofExcept (r.getObjValAs? (Array (Nat × Nat)) "at")
  let out ← IO.ofExcept (r.getObjValAs? String "answer")
  let packages ← IO.ofExcept (r.getObjValAs? (Array String) "packages")
  let input := mkInputContext text (← IO.ofExcept (r.getObjValAs? String "file"))
  let plain ← mkEmptyEnvironment
  let own ← readers plain              -- before an import can add one
  let (header, start, messages) ← parseHeader input
  let (env, messages) ← processHeader header {} messages input
  refuse messages
  Command.lintersRef.set #[]            -- a linter reads what is there and changes nothing; those of Mathlib fail in here
  let done ← IO.processCommandsIncrementally input start (Command.mkState env messages {}) none
  refuse done.commandState.messages
  let core := ((← IO.appPath).parent.bind (·.parent)).getD "/"
  let mut modules : Array Json := #[]
  let mut ofIt : Array Nat := #[]
  for m in env.header.moduleNames, i in [0:env.header.moduleNames.size] do
    let p ← findOLean m
    if !p.toString.startsWith (core.toString ++ "/") then
      modules := modules.push (toJson #[m.toString, p.toString])
      -- the source too, since the project may put its own build folder anywhere
      let ofPackage ← packages.anyM fun (d : String) => do
        return p.toString.startsWith (d ++ "/") && (← (modToFilePath d m "lean").pathExists)
      if !ofPackage then ofIt := ofIt.push i
  let w := done.commands.foldl (walk false (some [])) (walk false none {} header)
  let later := if w.limits.isEmpty then #[] else after done.initialSnap
  let bad := ofProject env ofIt later
  let changed ← later.anyM fun e => return (← readers e) != own
  let changed := changed || bad.any (reaches plain env done.commandState.env ofIt)
  let w := { w with limits := if changed then #[] else w.limits.filter fun (_, _, _, ks) => !ks.any bad.contains }
  let rows := places.map fun (a, b) => answer input plain w a b
  IO.FS.writeFile out (Json.mkObj [("bytes", toJson input.inputString.utf8ByteSize), ("places", Json.arr rows),
    ("modules", Json.arr modules)]).compress

end CustodesPlace

#eval show IO Unit from do
  let some request ← IO.getEnv "CUSTODES_PLACE_REQUEST" | throw (IO.userError "CUSTODES_PLACE_REQUEST is not set")
  enableInitializersExecution           -- the imports of the file may bring syntax that has to be set up
  CustodesPlace.run request
