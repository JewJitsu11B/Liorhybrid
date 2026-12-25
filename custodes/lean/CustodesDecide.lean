import Custodes.Policy.Reuse
import Custodes.Policy.ReleaseReuse
import Custodes.Policy.Kernels

/-! # `custodes-decide`: the reuse and ledger decisions of G3 as a program

Reads one batch of facts from standard input and prints the answers of `Custodes.Policy.Reuse`, `ReleaseReuse` and
`Kernels`, where every decision and its theorems stand. This file reads and prints; it decides nothing about a proof.
What it does by itself is to refuse: a batch with anything unexpected in it gets no answer at all.

Kept outside the `Custodes/` folder, as `CustodesBudget.lean` is: every module under it belongs to the `Custodes`
library, which G3 exports together, and that library already has a root `main`.

## The batch

UTF-8 text. Every line ends with a line feed; no other control character occurs. The fields of a line are separated by
exactly one space, and none is empty.

    custodes-decide/1 <question> <release> <cold>
    ... fact lines, in the order of the table below ...
    END <number of lines before this one, the first line included>

`release`, `cold`: 1 for a release run; 1 if a cold release was asked for (it counts only in a release).

Kinds of fields:

    number   decimal digits, at most 18, no sign, no leading zero
    flag     0 or 1
    line     the number of a ledger line, from 1; `-` if there is none
    place    a number counted from 0 in the list it points into; `-` if there is none
    hash     64 hexadecimal digits, small letters; `-` if there is none (nothing recorded, no such file, unreadable)
    exit     an exit code: a number, or `-` and a number from 1 for a program ended by that signal
    module   a module name as it is written, without a space
    name     a Lean name by its parts, outermost first: their count (from 1), then each part: `s` and the UTF-8 bytes of
             a text in hexadecimal, small letters, or `n` and a number
    kind     thm, axiom, def, opaque, quot, inductive, or `?` for a declaration that was not found

Fact lines, by their first field. Those marked * may occur any number of times, the others once.

    F*  <hash> <hash>                          a certificate file: hash in the ledger, hash now
    N*  <line> <flag> <place> <k> <place>...   a key: line that certifies it, revoked, its file among the F lines, then
                                               the k keys it uses among the N lines. A key stands after those it uses;
                                               one that does not is not used again. A key does not name itself.
    U   <line> <flag> <hash> <hash>            the record of the unit: line, revoked, hash in the ledger, hash now
    X*  <hash> <hash>                          a file of the unit's cached export: hash in the record, hash now
    P*  <name>                                 an axiom the policy permits
    C*  <row> <row> <kind> <place> <name>      a changed line of the export: the original, the copy, the kind by the
                                               separate reading, the key among the N lines, the name. A row is
                                               <kind> <number: name> <number: type> <unsafe> <k> <number: parameter>...
                                               with unsafe 0, 1, or `-` if the line has no such field. A line that
                                               changed and has no such row is a finding, to be counted in D.
    A*  <place> <name>                         an axiom of the copy, and the C line that made it (`-`: none)
    D   <number>                               the findings of the unit up to now
    K   <exit> <flag> <exit> <number> <number> <hash> <hash>
                                               Lean's checker: exit code, whether it printed that it accepts; the
                                               independent checker: exit code, number of declarations it checked (`-`:
                                               it printed none); declarations in the export; hash of the export when it
                                               was keyed, hash after the kernels
    M*  <line> <flag> <module>                 a module of the unit: line that records its path B, revoked, name
    B   <exit> <flag> <k> <module>...          a run of path B: exit code, whether it was a --fresh run, and the k
                                               modules it reported
    G   <flag> <flag>                          a bundle for the unit's keys was written inside the store; the unit was
                                               checked again from the cached export of a record that stays in the ledger

Questions, the lines they take, and the lines they cannot do without:

    plan      F N                    which keys are used again
    copy      F N P C A              may the changed export go to the kernels
    certify   F N P C A D K          may a certificate be written; needs D and K
    append    F N P C A D K M B G    may the unit be written to the ledger; needs D, K and G
    unit      F N U X M              may the unit be used again as a whole; needs U; its N lines name no keys
    keys      F N                    do all keys of a unit count (last look of a release); its N lines name no keys
    pathb     M B                    which modules path B has to replay, and what its run says

`copy`, `certify` and `append` work the plan out again from the F and N lines, so no answer comes back in as a fact.

Refused, all of it: an unknown word, a missing, surplus or empty field, a line out of order or not taken by the question,
a second line of a kind that stands once, a needed line that is missing, a wrong count, text after END, a place in the F
lines that is not there, two N lines with the same ledger line (each line certifies one key), two M lines with the same
name, P lines that do not name exactly the axioms of `Kernels.permitted`.

## The answer

The first line shows what the program was built from:

    custodes-decide/1 <Lean version> <number of files> (<path in lean/> <its text, UTF-8, in hexadecimal>)...

The caller compares each text with the file on disk and refuses the program if one differs. On a refusal the second
and last line is `E <reason>`, and the exit code is 2. Otherwise the exit code is 0 and there follow, in this order:

    N <word>     for each N line (plan, unit, keys): hit <line>, withheld, not-certified, revoked, not-listed <place>,
                 not-reusable <place>, late <place>, file. Only hit means: used again. file is a finding.
    C <word>     for each C line (copy): ok, not-axiom, content, not-theorem, not-reusable
    A <word>     for each A line (copy): yes, no
    M <word>     for each M line (append, unit, pathb): reused, replay-new (its key is to be recorded), replay-known
    W <place>    append: each key to certify, if the answer is yes and there is a bundle
    V <what> <word>
        copy     yes or no             (copy, certify, append)
        lean     pass, fail or killed <signal>       (certify, append)
        nanoda   the same              (certify, append)
        export   yes or no: unchanged  (certify, append)
        certify  yes or no             (certify, append)
        pathb    pass, nothing, rejected, killed <signal> or missing <k> <module>...    (append, pathb; with a B line)
        covered  yes or no: every module is recorded or was replayed    (append, pathb)
        append   yes or no             (append)
        record   yes, altered or no    (unit)
        cached   yes or no: the cached export may be used in this run   (unit)
        unit     yes or no             (unit)
        keys     yes or no             (keys)
    END <number of lines of the batch before its END> <number of lines between the first line and this one>

`V record`. yes: the ledger holds the record, it is not revoked, and its file is the recorded one. altered: the ledger
holds it, it is not revoked, and both hashes are there and differ; this is a finding, like `N file`, and fails the unit.
no: not in the ledger, revoked (altered or not), or a hash is missing; this alone is no finding. The word does not
depend on the kind of run. Whether the text of an intact record is well formed is for the caller to check.

`V cached`. yes, exactly if all of these hold: the run is not a cold release; `V record` is yes; there is an X line; the
two hashes of every X line are there and equal; and, in a release, every N line is certified and not revoked. The caller
gives one X line for each file it would copy, also for one that the record does not name (`-`).

An answer without its END line, or with another exit code than 0, is no answer.

Three facts for the caller:

1. `copy` does not see D. Its `V copy yes` can stand beside a changed line that is no declaration, or another finding of
   the unit. Only `certify` and `append` count D, there in `V copy` too.
2. One start of the program for each batch, with its own pipe: an answer does not say which batch it belongs to.
3. Split the answer at line feeds only. `missing` prints module names back, and a name may hold characters at which
   other splitters of lines (Python's `splitlines`) split too. -/

namespace Custodes.Decide
open Custodes.Policy Custodes.Policy.Reuse Custodes.Policy.Kernels

/-! ## What the program was built from -/

/-- The text of the file it stands in, as the parser of Lean holds it. `include_str` would look for a file by name, and
G2 audits this file in a copy with another name. -/
syntax "text_of_this_file%" : term
macro_rules
  | `(text_of_this_file%%$tk) =>
    match tk.getHeadInfo? with
    | some (.original leading _ _ _) => return Lean.Syntax.mkStrLit leading.str
    | _ => Lean.Macro.throwError "the parser gives no text here"

def sources : List (String × String) :=
  [("Custodes/Policy/Reuse.lean", Reuse.source), ("Custodes/Policy/ReleaseReuse.lean", ReleaseReuse.source),
   ("Custodes/Policy/Kernels.lean", Kernels.source), ("CustodesDecide.lean", text_of_this_file%)]

def hexDigit (n : UInt8) : Char := Char.ofNat (if n < 10 then 48 + n.toNat else 87 + n.toNat)

def hex (s : String) : String :=
  s.toUTF8.foldl (fun out b => (out.push (hexDigit (b / 16))).push (hexDigit (b % 16))) ""

def format : String := "custodes-decide/1"

def identity : String :=
  sources.foldl (fun out (name, text) => out ++ " " ++ name ++ " " ++ hex text)
    s!"{format} {Lean.versionString} {sources.length}"

/-! ## Fields -/

/-- Reads the fields of one line from the left, or refuses with a reason. -/
abbrev Fields := StateT (List String) (Except String)

def field : Fields String := do
  match ← get with
  | [] => throw "a field is missing"
  | f :: rest => set rest; return f

def nat? (s : String) : Option Nat :=
  if s.isEmpty || s.length > 18 || !s.all Char.isDigit || (s.length > 1 && s.front == '0') then none
  else some (s.foldl (fun n c => 10 * n + (c.toNat - 48)) 0)

def toNumber (s : String) : Fields Nat :=
  match nat? s with
  | some n => return n
  | none => throw "a field is not a number"

def number : Fields Nat := do toNumber (← field)

def flag : Fields Bool := do
  match ← field with
  | "0" => return false
  | "1" => return true
  | _ => throw "a field is not 0 or 1"

/-- `-`, or what `read` makes of the field. -/
def optional {α : Type} (read : String → Fields α) : Fields (Option α) := do
  match ← field with
  | "-" => return none
  | s => return some (← read s)

def place : Fields (Option Nat) := optional toNumber

def ledgerLine : Fields (Option Nat) := optional fun s => do
  match ← toNumber s with
  | 0 => throw "a ledger line is numbered from 1"
  | n => return n

def hash : Fields (Option String) := optional fun s =>
  if isHash s then return s else throw "a field is not a hash of 64 digits"

def file : Fields File := return ⟨← hash, ← hash⟩

def exitCode : Fields Int := do
  let s ← field
  if s.startsWith "-" then
    match ← toNumber (s.drop 1).toString with
    | 0 => throw "a signal is numbered from 1"
    | n => return -(n : Int)
  else return (← toNumber s : Nat)

def times {α : Type} (read : Fields α) : Nat → Fields (List α)
  | 0 => return []
  | n + 1 => do
    let a ← read
    return a :: (← times read n)

/-- A count and then so many of `read`. -/
def counted {α : Type} (read : Fields α) : Fields (List α) := do times read (← number)

def unhexDigit (c : Char) : Nat := if c.isDigit then c.toNat - 48 else c.toNat - 87

def unhex : List Char → Option (List UInt8)
  | [] => some []
  | [_] => none
  | a :: b :: rest =>
    if isHexDigit a && isHexDigit b then
      (unhex rest).map (UInt8.ofNat (16 * unhexDigit a + unhexDigit b) :: ·)
    else none

def part : Fields (String ⊕ Nat) := do
  match (← field).toList with
  | 's' :: h =>
    match (unhex h).bind fun bs => String.fromUTF8? ⟨bs.toArray⟩ with
    | some s => return .inl s
    | none => throw "a part of a name is not text in hexadecimal"
  | 'n' :: d => return .inr (← toNumber (String.ofList d))
  | _ => throw "a part of a name begins with neither s nor n"

def name : Fields Name := do
  match ← counted part with
  | [] => throw "a name has no part"
  | ps => return ps

def kind : Fields Kind := do
  match ← field with
  | "thm" => return .thm
  | "axiom" => return .ax
  | "def" | "opaque" | "quot" | "inductive" | "?" => return .other
  | _ => throw "an unknown kind of declaration"

def row : Fields Line := do
  let k ← kind
  let n ← number
  let t ← number
  let u ← optional fun s => match s with
    | "0" => return false
    | "1" => return true
    | _ => throw "a field is not 0, 1 or -"
  return { kind := k, name := n, params := ← counted number, type := t, isUnsafe := u }

/-! ## Lines -/

structure Facts where
  files : Array File := #[]
  nodes : Array Node := #[]
  record : Option UnitRecord := none
  cached : Array File := #[]
  policy : Array Name := #[]
  changes : Array Change := #[]
  used : Array (Name × Option Nat) := #[]
  findings : Option Nat := none
  kernels : Option KernelFacts := none
  modules : Array Module := #[]
  run : Option Replay := none
  written : Option (Bool × Bool) := none

/-- A line that stands once. -/
def once {α : Type} (old : Option α) (read : Fields α) : Fields (Option α) :=
  if old.isSome then throw "a line that stands once is given twice" else some <$> read

/-- One fact line, without its first field. -/
def factLine (f : Facts) (tag : String) : Fields Facts :=
  match tag with
  | "F" => return { f with files := f.files.push (← file) }
  | "N" => do
    let n : Node := { line := ← ledgerLine, revoked := ← flag, file := ← place, deps := ← counted number }
    if n.file.any (f.files.size ≤ ·) then throw "a key names a file that is not listed"
    return { f with nodes := f.nodes.push n }
  | "U" => return { f with record := ← once f.record (return ⟨← ledgerLine, ← flag, ← file⟩) }
  | "X" => return { f with cached := f.cached.push (← file) }
  | "P" => return { f with policy := f.policy.push (← name) }
  | "C" => return { f with changes := f.changes.push { old := ← row, new := ← row, factKind := ← kind, node := ← place, name := ← name } }
  | "A" => do
    let c ← place
    return { f with used := f.used.push (← name, c) }
  | "D" => return { f with findings := ← once f.findings number }
  | "K" => return { f with kernels := ← once f.kernels (return ⟨← exitCode, ← flag, ← exitCode, ← place, ← number, ← file⟩) }
  | "M" => do
    let l ← ledgerLine
    let r ← flag
    return { f with modules := f.modules.push ⟨← field, l, r⟩ }
  | "B" => return { f with run := ← once f.run (return ⟨← exitCode, ← flag, ← counted field⟩) }
  | "G" => return { f with written := ← once f.written (return (← flag, ← flag)) }
  | _ => throw "an unknown kind of line"

/-- The kinds of lines in their order. -/
def order : List String := ["F", "N", "U", "X", "P", "C", "A", "D", "K", "M", "B", "G"]

inductive Question where
  | plan | copy | certify | append | unit | keys | pathb
  deriving DecidableEq

def Question.read : String → Option Question
  | "plan" => some .plan | "copy" => some .copy | "certify" => some .certify | "append" => some .append
  | "unit" => some .unit | "keys" => some .keys | "pathb" => some .pathb | _ => none

def Question.takes : Question → List String
  | .plan | .keys => ["F", "N"]
  | .copy => ["F", "N", "P", "C", "A"]
  | .certify => ["F", "N", "P", "C", "A", "D", "K"]
  | .append => ["F", "N", "P", "C", "A", "D", "K", "M", "B", "G"]
  | .unit => ["F", "N", "U", "X", "M"]
  | .pathb => ["M", "B"]

structure Reading where
  facts : Facts := {}
  /-- the kinds that may still come -/
  rest : List String
  /-- lines read, the first one included -/
  lines : Nat := 1

/-- `reason`, with the number of the line. -/
def atLine {α : Type} (n : Nat) (r : Except String α) : Except String α := r.mapError fun e => s!"line {n}: {e}"

def readLine (q : Question) (s : Reading) (line : String) : Except String Reading := atLine (s.lines + 1) do
  let fields := line.splitOn " "
  if fields.any String.isEmpty then throw "an empty field, or an empty line"
  let tag := fields.headD ""
  if !order.contains tag then throw "an unknown kind of line"
  if !q.takes.contains tag then throw "a kind of line that this question does not take"
  let rest := s.rest.dropWhile (· != tag)
  if rest.isEmpty then throw "a line out of order"
  let (facts, left) ← (factLine s.facts tag).run (fields.drop 1)
  if !left.isEmpty then throw "a surplus field"
  return { facts, rest, lines := s.lines + 1 }

/-- Two equal numbers stand side by side in a sorted list. -/
def repeated : List Nat → Bool
  | a :: b :: rest => a == b || repeated (b :: rest)
  | _ => false

def sameNames (a b : List Name) : Bool := a.all b.contains && b.all a.contains

/-- What a whole batch has to be, beyond its single lines. -/
def checkFacts (q : Question) (f : Facts) : Except String Unit := do
  if repeated ((f.nodes.toList.filterMap Node.line).mergeSort (· ≤ ·)) then throw "two keys with the same ledger line"
  let names := f.modules.toList.map Module.name
  if names.eraseDups.length != names.length then throw "a module is given twice"
  if (q == .unit || q == .keys) && f.nodes.any (!·.deps.isEmpty) then throw "a key of a unit record names keys it uses"
  if (q == .copy || q == .certify || q == .append) && !sameNames f.policy.toList permitted then
    throw "the policy does not permit the same axioms as this program"

/-! ## Answers -/

def yes (b : Bool) : String := if b then "yes" else "no"

def showAnswer : Answer → String
  | .hit l => s!"N hit {l}" | .withheld => "N withheld" | .notCertified => "N not-certified" | .revoked => "N revoked"
  | .depNotListed d => s!"N not-listed {d}" | .depNotReusable d => s!"N not-reusable {d}" | .depLate d => s!"N late {d}"
  | .file => "N file"

def showChange : ChangeAnswer → String
  | .ok => "C ok" | .notAxiom => "C not-axiom" | .content => "C content" | .notTheorem => "C not-theorem"
  | .notReusable => "C not-reusable"

def showVerdict : Verdict → String
  | .pass => "pass" | .fail => "fail" | .killed s => s!"killed {s}"

def showPathB : PathB → String
  | .pass => "pass" | .nothing => "nothing" | .rejected => "rejected" | .killed s => s!"killed {s}"
  | .missing ms => ms.foldl (fun out m => out ++ " " ++ m) s!"missing {ms.length}"

def showRecord : RecordState → String
  | .alive => "yes" | .altered => "altered" | .no => "no"

def showModule (cold : Bool) (m : Module) : String :=
  if !isStale cold m then "M reused" else if m.recorded then "M replay-known" else "M replay-new"

def unitFacts (f : Facts) (findings : Nat) : UnitFacts := ⟨f.changes, f.used.toList, findings⟩

def pathBLines (cold : Bool) (f : Facts) : List String :=
  let ms := f.modules.toList
  (match f.run with
    | some r => [s!"V pathb {showPathB (replayVerdict ((staleModules cold ms).map Module.name) r)}"]
    | none => []) ++ [s!"V covered {yes (pathBStands cold ms f.run)}"]

def certifyLines (p : Array Answer) (u : UnitFacts) (k : KernelFacts) : List String :=
  [s!"V copy {yes (copySound p u)}", s!"V lean {showVerdict (leanVerdict k)}", s!"V nanoda {showVerdict (nanodaVerdict k)}",
   s!"V export {yes k.exported.intact}", s!"V certify {yes (mayCertify p u k)}"]

/-- The reuse answers of this run for the keys of the batch. -/
def reuseOf (run : ReleaseReuse.Run) (f : Facts) : Array Answer :=
  ReleaseReuse.withholdCold run (plan f.files f.nodes.toList)

/-- What a yes to `append` rests on, for the answers exactly as they are worked out here: every axiom of the copy is a
permitted one, or a theorem of the original whose key the plan uses again. -/
theorem append_rests_on (run : ReleaseReuse.Run) (f : Facts) (u : UnitFacts) (k : KernelFacts) (a : AppendFacts)
    (h : mayAppend run.cold (reuseOf run f) u k a = true) : ∀ x ∈ u.used, x.1 ∈ permitted ∨ ∃ c ∈ u.changes,
      c.name = x.1 ∧ c.old.kind = .thm ∧ c.new.type = c.old.type ∧ c.new.params = c.old.params ∧
      ∃ i l, c.node = some i ∧ (plan f.files f.nodes.toList)[i]? = some (.hit l) :=
  certified_rests_on _ _ _ (fun i l e => ReleaseReuse.withholdCold_hit run _ i l e) u k
    ((mayAppend_iff _ _ _ _ _).mp h).1

/-- The answer lines. Every word comes from a function of the three modules, applied to the facts as read. -/
def answers (q : Question) (run : ReleaseReuse.Run) (f : Facts) : Except String (List String) := do
  let ns := f.nodes.toList
  let ms := f.modules.toList
  match q with
  | .plan => return (reuseOf run f).toList.map showAnswer
  | .keys => return (plan f.files ns).toList.map showAnswer ++ [s!"V keys {yes (keysStand f.files ns)}"]
  | .unit =>
    let some u := f.record | throw "no U line"
    return (plan f.files ns).toList.map showAnswer ++ ms.map (showModule run.cold) ++
      [s!"V record {showRecord u.state}",
       s!"V cached {yes (ReleaseReuse.cachedInRun run u f.cached.toList ns)}",
       s!"V unit {yes (unitReusable run.cold u f.files ns)}"]
  | .pathb => return ms.map (showModule run.cold) ++ pathBLines run.cold f
  | .copy =>
    let p := reuseOf run f
    return f.changes.toList.map (fun c => showChange (changeAnswer p c)) ++
      f.used.toList.map (fun a => s!"A {yes (allowedIn p f.changes a.1 a.2)}") ++
      [s!"V copy {yes (copySound p (unitFacts f 0))}"]
  | .certify =>
    let some d := f.findings | throw "no D line"
    let some k := f.kernels | throw "no K line"
    return certifyLines (reuseOf run f) (unitFacts f d) k
  | .append =>
    let some d := f.findings | throw "no D line"
    let some k := f.kernels | throw "no K line"
    let some (bundle, cached) := f.written | throw "no G line"
    let p := reuseOf run f
    let u := unitFacts f d
    let a : AppendFacts := ⟨ms, f.run, bundle, cached⟩
    return ms.map (showModule run.cold) ++ (keysToRecord run.cold p u k a ns).map (s!"W {·}") ++
      certifyLines p u k ++ pathBLines run.cold f ++ [s!"V append {yes (mayAppend run.cold p u k a)}"]

/-- The first line of a batch. -/
def readHead (line : String) : Except String (Question × ReleaseReuse.Run) := atLine 1 do
  match line.splitOn " " with
  | [w, q, r, c] =>
    if w != format then throw s!"the batch does not begin with {format}"
    let some q := Question.read q | throw "an unknown question"
    let ((r, c), _) ← (return (← flag, ← flag) : Fields (Bool × Bool)).run [r, c]
    return (q, ⟨r, c⟩)
  | _ => throw "the first line has not four fields"

/-- The whole answer to a batch after the first line, or the reason of the refusal. -/
def respond (text : String) : Except String (List String) := do
  if text.any (fun c => (c < ' ' && c != '\n') || c == '\x7f') then throw "a control character"
  let end? := (text.splitOn "\n").reverse
  let "" :: last :: before := end? | throw "the last line has no line feed"
  let lines := before.reverse
  let head :: body := lines | throw "no first line, or no END line"
  let ["END", n] := last.splitOn " " | throw "the last line is not END and a count"
  if nat? n != some lines.length then throw "END states another number of lines"
  let (q, run) ← readHead head
  let s ← body.foldlM (readLine q) { rest := order }
  checkFacts q s.facts
  let out ← answers q run s.facts
  return out ++ [s!"END {lines.length} {out.length}"]

/-! ## Input and output -/

/-- All of the input, at most `fuel` pieces (structural, since G2 refuses `partial`); `none` if there is more. -/
def readAll (h : IO.FS.Stream) : Nat → ByteArray → IO (Option ByteArray)
  | 0, _ => return none
  | fuel + 1, got => do
    let piece ← h.read 1048576
    if piece.isEmpty then return some got
    readAll h fuel (got ++ piece)

/-- Far above the largest unit (about 50 MB). A pipe may give small pieces. -/
def maxPieces : Nat := 1048576

def reply (bytes : Option ByteArray) : Except String (List String) := do
  let some bytes := bytes | throw "the batch is too long"
  let some text := String.fromUTF8? bytes | throw "the batch is not UTF-8"
  respond text

end Custodes.Decide

open Custodes.Decide in
def main (args : List String) : IO UInt32 := do
  let r ← if args.isEmpty then reply <$> readAll (← IO.getStdin) maxPieces .empty
    else pure (.error "the program takes no arguments")
  let (lines, code) : List String × UInt32 := match r with
    | .ok lines => (lines, 0)
    | .error why => ([s!"E {why}"], 2)
  let out ← IO.getStdout
  out.putStr ((identity :: lines).foldl (fun s l => s ++ l ++ "\n") "")
  out.flush
  return code
