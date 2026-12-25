/-
The Lean half of the reader G1 and G2 share (gates/lean_text.py): it says of given places of one source file whether they
lie in a comment, in a literal or in code.

`CUSTODES_PLACE_REQUEST=request.json lean place_body.lean` inside the target's Lake environment (run by `#eval`, as the
other fragments). The request is `{"file": name, "text": source, "at": [[start, stop], ...], "answer": path}`, with places
counted in bytes. The file is elaborated from its first command to its last, since a notation, an `open` or an option of
the file changes how the rest of it is read. The answer, one row per place in the same order:

    {"bytes": size of the text read, "places": [{"at": [start, stop], "is": "comment"}, ...], "modules": [[name, .olean], ...]}

`is` is `comment` or `literal` only where that is certain, and otherwise `code`. It is decided from positions, never from
the name of a syntax kind, since a file can give its own syntax any name:

* between two tokens there is only a comment if Lean's own `whitespace` leads from the end of one to the start of the next;
* a token is a string or character literal if Lean's own reader of tokens, without a symbol of the file, reads the same
  stretch as one; the text parts of an interpolated string are followed with Lean's own reader of escapes;
* the token after the opening mark of a doc comment is a comment if Lean's own reader of comments ends where the token does.

A place inside a name has the parts of that name in `name`, so that a longer word can be told from the word itself. A name
that `set_option` sets to a number has that number in `value`.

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
  /-- The place of a name after `set_option`, and its number. -/
  limits : Array (Nat × Nat × String) := #[]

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

partial def walk (chunk : Bool) (w : Walk) (s : Syntax) : Walk :=
  match s with
  | .node _ kind args =>
    let w := match limit? kind args with
      | some l => { w with limits := w.limits.push l }
      | none => w
    args.foldl (walk (kind == interpolatedStrLitKind)) w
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
  let value := (w.limits.find? fun (x, y, _) => x ≤ a && b ≤ y).map fun (_, _, v) => ("value", toJson v)
  return row "code" (("name", toJson parts) :: value.toList)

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
  let input := mkInputContext text (← IO.ofExcept (r.getObjValAs? String "file"))
  let (header, start, messages) ← parseHeader input
  let (env, messages) ← processHeader header {} messages input
  refuse messages
  Command.lintersRef.set #[]            -- a linter reads what is there and changes nothing; those of Mathlib fail in here
  let done ← IO.processCommands input start (Command.mkState env messages {})
  refuse done.commandState.messages
  let w := done.commands.foldl (walk false) (walk false {} header)
  let plain ← mkEmptyEnvironment
  let rows := places.map fun (a, b) => answer input plain w a b
  let core := ((← IO.appPath).parent.bind (·.parent)).getD "/"
  let mut modules : Array Json := #[]
  for m in env.header.moduleNames do
    let p ← findOLean m
    if !p.toString.startsWith (core.toString ++ "/") then
      modules := modules.push (toJson #[m.toString, p.toString])
  IO.FS.writeFile out (Json.mkObj [("bytes", toJson input.inputString.utf8ByteSize), ("places", Json.arr rows),
    ("modules", Json.arr modules)]).compress

end CustodesPlace

#eval show IO Unit from do
  let some request ← IO.getEnv "CUSTODES_PLACE_REQUEST" | throw (IO.userError "CUSTODES_PLACE_REQUEST is not set")
  enableInitializersExecution           -- the imports of the file may bring syntax that has to be set up
  CustodesPlace.run request
