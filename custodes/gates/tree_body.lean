/-
The reader of last resort of G1 and G2 (gates/lean_text.py): Lean itself reads one source file, with the imports the file
names, and this program prints the words that are code in it.

`CUSTODES_TREE_FILE=... lean tree_body.lean` inside the target's Lake environment (run by `#eval`, as the other
fragments). The file is elaborated from its first command to its last, since a notation, an `open` or an option of the
file changes how the rest of it is read. Every word of the syntax trees is then printed with its line, except comments
and string and character literals:

    CUSTODES_TREE {"line": 3, "text": "axiom"}
    CUSTODES_TREE_END 17                             (the number of commands)

If the file does not elaborate without an error, nothing is certain about it: its first errors are the error of this
program. No part of a library, and no part of a G3 reuse key.
-/
import Lean
open Lean Elab

namespace CustodesTree

/-- One word of a syntax tree. A name is given as it is written and part by part, since `«axiom»` is the name `axiom`, and
a parser may give a name other letters than the source has (the superscripts of Mathlib). -/
def words (map : FileMap) : Syntax → List (Nat × String)
  | .atom info v => [(line info, v)]
  | .ident info raw v _ =>
    (line info, raw.toString) :: v.eraseMacroScopes.components.map fun p => (line info, p.toString (escape := false))
  | _ => []
where
  line (info : SourceInfo) : Nat := match info.getPos? with
    | some p => (map.toPosition p).line
    | none => 0

/-- A literal, or a comment that the language keeps in the tree. The text of a comment in the Verso format is a tree
of its own and may hold code, so it is no comment here. -/
def silent (s : Syntax) : Bool :=
  s.isOfKind strLitKind || s.isOfKind charLitKind || s.isOfKind interpolatedStrLitKind ||
    ((s.isOfKind ``Parser.Command.docComment || s.isOfKind ``Parser.Command.moduleDoc) && s[1].isAtom)

partial def walk (map : FileMap) (out : Array (Nat × String)) (s : Syntax) : Array (Nat × String) :=
  if silent s then out
  else match s with
    | .node _ _ args => args.foldl (walk map) out
    | leaf => out ++ (words map leaf).toArray

def refuse (msgs : MessageLog) : IO Unit := do
  let errors ← (msgs.toList.filter (·.severity == .error)).mapM fun m => m.toString
  if !errors.isEmpty then
    throw (IO.userError ("CUSTODES_TREE_ERROR " ++ (toJson (errors.take 3)).compress))

def readFile (path : String) : IO Unit := do
  let input := Parser.mkInputContext (← IO.FS.readFile path) path
  let (header, start, messages) ← Parser.parseHeader input
  let (env, messages) ← processHeader header {} messages input
  refuse messages
  Command.lintersRef.set #[]            -- a linter reads what is there and changes nothing; those of Mathlib fail in here
  let done ← IO.processCommands input start (Command.mkState env messages {})
  refuse done.commandState.messages
  for (line, text) in done.commands.foldl (walk input.fileMap) #[] do
    IO.println ("CUSTODES_TREE " ++ (Json.mkObj [("line", toJson line), ("text", toJson text)]).compress)
  IO.println ("CUSTODES_TREE_END " ++ toString done.commands.size)

end CustodesTree

#eval show IO Unit from do
  let some path ← IO.getEnv "CUSTODES_TREE_FILE" | throw (IO.userError "CUSTODES_TREE_FILE is not set")
  enableInitializersExecution          -- the imports of the file may bring syntax that has to be set up
  CustodesTree.readFile path
