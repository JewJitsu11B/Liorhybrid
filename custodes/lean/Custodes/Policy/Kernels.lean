import Custodes.Policy.Reuse

/-!
# What G3 may write to the ledger (v0.1.9.1, orders 3 and 4)

Three decisions about one unit, each built on the one before.

* Before the kernels run, every theorem whose key is used again stands in their copy of the export as an axiom of the
  same type. `changeAnswer` judges each changed line by the content of the old and the new one, and `allowedIn` each
  axiom of the copy: it is one of the three permitted ones, or a theorem that an accepted line changed.
* After the kernels: `mayCertify`. Both accept, the independent one counted every declaration, there is at least one,
  the file they read did not change, and there is no finding.
* After path B, Lean's replay of the compiled modules: `mayAppend`, the one answer to "may this be written to the
  ledger". It asks `mayCertify` again and adds the keys, path B and the bundle.

`staleModules` says which modules path B has to replay. The reuse answers `p` are those of `Reuse.plan`, or fewer
(`ReleaseReuse.withholdCold`), worked out in the same call of the program; they are never a fact from outside.

What is proved is the decision on given facts. Not covered: that the kernels are right, that their output was read
rightly, that the lines reported as changed are all that changed, that a `--fresh` root imports every module of the
unit, that the findings were counted.

`gates/g3_replay.py` collects the facts. The program `custodes-decide` (lean/CustodesDecide.lean) runs these functions.

Lean core only. Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace Custodes.Policy.Kernels
open Custodes.Policy.Reuse

/-! ## Axioms -/

/-- A Lean name by its parts, outermost first. Two names that read alike (`«A.b»` and `A.b`) differ here. -/
abbrev Name := List (String ⊕ Nat)

/-- The axioms a proof may rest on. -/
def permitted : List Name :=
  [[.inl "propext"], [.inl "Classical", .inl "choice"], [.inl "Quot", .inl "sound"]]

/-- The kind of a declaration line: a theorem, an axiom, or anything else. -/
inductive Kind where
  | thm | ax | other
  deriving DecidableEq, Repr

/-- One declaration line of an export, with the numbers it carries: they point into the tables of the file, which are
the same in the original and in the copy. `isUnsafe`: `none` if the line has no such field, as for a theorem. -/
structure Line where
  kind : Kind
  name : Nat
  params : List Nat
  type : Nat
  isUnsafe : Option Bool
  deriving DecidableEq, Repr

/-- A line that differs between the original and the copy. `name`: the name that the number in the old line stands for.
`factKind`: the kind of that declaration by the separate reading that made the keys. `node`: the place of its key. -/
structure Change where
  old : Line
  new : Line
  name : Name
  factKind : Kind
  node : Option Nat
  deriving DecidableEq, Repr

inductive ChangeAnswer where
  | ok
  /-- the new line is not an axiom -/
  | notAxiom
  /-- another name, other universe parameters, another type, or an unsafe line -/
  | content
  /-- the old line is not a theorem -/
  | notTheorem
  /-- the key of the theorem is not used again -/
  | notReusable
  deriving DecidableEq, Repr

def reused (p : Array Answer) (node : Option Nat) : Bool :=
  match node with
  | some i => match p[i]? with
    | some a => a.isHit
    | none => false
  | none => false

def sameContent (o n : Line) : Bool :=
  o.name == n.name && o.params == n.params && o.type == n.type && o.isUnsafe != some true && n.isUnsafe == some false

def changeAnswer (p : Array Answer) (c : Change) : ChangeAnswer :=
  if c.new.kind != .ax then .notAxiom
  else if !sameContent c.old c.new then .content
  else if c.old.kind != .thm || c.factKind != .thm then .notTheorem
  else if reused p c.node then .ok else .notReusable

def mayReplace (p : Array Answer) (c : Change) : Bool := changeAnswer p c == .ok

theorem reused_iff (p : Array Answer) (node : Option Nat) :
    reused p node = true ↔ ∃ i l, node = some i ∧ p[i]? = some (.hit l) := by
  unfold reused
  cases node with
  | none => simp
  | some i =>
    cases h : p[i]? with
    | none => simp [h]
    | some a => cases a <;> simp [h, Answer.isHit]

/-- A line may be changed exactly when a safe theorem becomes a safe axiom with the same name, universe parameters and
type, and its key is used again. -/
theorem mayReplace_iff (p : Array Answer) (c : Change) : mayReplace p c = true ↔
    c.old.kind = .thm ∧ c.factKind = .thm ∧ c.old.isUnsafe ≠ some true ∧
      c.new = { c.old with kind := .ax, isUnsafe := some false } ∧
      ∃ i l, c.node = some i ∧ p[i]? = some (.hit l) := by
  rw [← reused_iff]
  obtain ⟨⟨ok, on, op, ot, ou⟩, ⟨nk, nn, np, nt, nu⟩, nm, fk, nd⟩ := c
  simp only [mayReplace, changeAnswer, sameContent, Line.mk.injEq]
  cases hr : reused p nd <;> cases nk <;> cases ok <;> cases fk <;> simp <;> grind

/-- An axiom of the copy is allowed: it is permitted, or the changed line `at?` is accepted and is of that very name. -/
def allowedIn (p : Array Answer) (cs : Array Change) (a : Name) (at? : Option Nat) : Bool :=
  permitted.contains a || match at? with
    | some i => match cs[i]? with
      | some c => c.name == a && mayReplace p c
      | none => false
    | none => false

theorem allowedIn_only (p : Array Answer) (cs : Array Change) (a : Name) (at? : Option Nat)
    (h : allowedIn p cs a at? = true) : a ∈ permitted ∨ ∃ c ∈ cs, c.name = a ∧ mayReplace p c = true := by
  unfold allowedIn at h
  rw [Bool.or_eq_true] at h
  rcases h with h | h
  · exact .inl (List.contains_iff_mem.mp h)
  · right
    split at h
    · split at h
      · rename_i c hc
        rw [Bool.and_eq_true, beq_iff_eq] at h
        exact ⟨c, Array.mem_of_getElem? hc, h⟩
      · cases h
    · cases h

/-! ## The two kernels -/

inductive Verdict where
  | pass | fail
  /-- ended by a signal (memory limit, time limit): no verdict of the kernel -/
  | killed (signal : Nat)
  deriving DecidableEq, Repr

/-- `code`: the exit code; below 0 it is the signal that ended the program. -/
def verdict (code : Int) (accepts : Bool) : Verdict :=
  if code < 0 then .killed code.natAbs else if code == 0 && accepts then .pass else .fail

theorem verdict_pass_iff (code : Int) (accepts : Bool) : verdict code accepts = .pass ↔ code = 0 ∧ accepts = true := by
  unfold verdict
  split
  · simp; omega
  · split <;> simp_all

/-- `leanAccepts`: Lean's checker printed that it accepts. `nanodaCount`: the number of declarations the independent
checker says it checked without an error. `expected`: the number in the export. `exported`: the file both read, with its
hash when it was keyed and its hash after the kernels. -/
structure KernelFacts where
  leanExit : Int
  leanAccepts : Bool
  nanodaExit : Int
  nanodaCount : Option Nat
  expected : Nat
  exported : File
  deriving DecidableEq, Repr

def leanVerdict (k : KernelFacts) : Verdict := verdict k.leanExit k.leanAccepts

/-- Nothing checked is not a pass: the count must be right and above 0. -/
def nanodaVerdict (k : KernelFacts) : Verdict :=
  verdict k.nanodaExit (decide (0 < k.expected) && k.nanodaCount == some k.expected)

/-- The unit as the kernels got it. `used`: every axiom of the copy, each with the changed line that is said to have
made it. `findings`: the findings of the unit up to the moment of asking. -/
structure UnitFacts where
  changes : Array Change
  used : List (Name × Option Nat)
  findings : Nat
  deriving DecidableEq, Repr

/-- The copy may go to the kernels: no broken certificate file, no line changed otherwise than allowed, no other axiom. -/
def copySound (p : Array Answer) (u : UnitFacts) : Bool :=
  !brokenFile p && u.changes.all (mayReplace p) && u.used.all (fun a => allowedIn p u.changes a.1 a.2)

theorem copySound_iff (p : Array Answer) (u : UnitFacts) : copySound p u = true ↔
    (∀ a ∈ p, a ≠ .file) ∧ (∀ c ∈ u.changes, mayReplace p c = true) ∧
      ∀ a ∈ u.used, allowedIn p u.changes a.1 a.2 = true := by
  simp only [copySound, brokenFile, Bool.and_eq_true, Bool.not_eq_true', Array.any_eq_false', Array.all_eq_true',
    List.all_eq_true, beq_iff_eq, and_assoc, ne_eq]

/-- The unit passed both kernels, and a certificate for its keys may be written. -/
def mayCertify (p : Array Answer) (u : UnitFacts) (k : KernelFacts) : Bool :=
  copySound p u && u.findings == 0 && leanVerdict k == .pass && nanodaVerdict k == .pass && k.exported.intact

theorem mayCertify_iff (p : Array Answer) (u : UnitFacts) (k : KernelFacts) : mayCertify p u k = true ↔
    copySound p u = true ∧ u.findings = 0 ∧ k.leanExit = 0 ∧ k.leanAccepts = true ∧ k.nanodaExit = 0 ∧
      0 < k.expected ∧ k.nanodaCount = some k.expected ∧ k.exported.intact = true := by
  simp only [mayCertify, leanVerdict, nanodaVerdict, Bool.and_eq_true, beq_iff_eq, verdict_pass_iff, decide_eq_true_eq,
    and_assoc]

/-- What a certificate rests on. If the reuse answers are those of the plan, or fewer, then every axiom of the copy is a
permitted one or a theorem of the original whose key the plan uses again; `hit_all_below` says what that means. -/
theorem certified_rests_on (files : Array File) (ns : List Node) (p : Array Answer)
    (hp : ∀ i l : Nat, p[i]? = some (Answer.hit l) → (plan files ns)[i]? = some (Answer.hit l)) (u : UnitFacts) (k : KernelFacts)
    (h : mayCertify p u k = true) : ∀ a ∈ u.used, a.1 ∈ permitted ∨ ∃ c ∈ u.changes, c.name = a.1 ∧
      c.old.kind = .thm ∧ c.new.type = c.old.type ∧ c.new.params = c.old.params ∧
      ∃ i l, c.node = some i ∧ (plan files ns)[i]? = some (.hit l) := by
  intro a ha
  have hs := ((mayCertify_iff p u k).mp h).1
  simp only [copySound, Bool.and_eq_true, List.all_eq_true] at hs
  rcases allowedIn_only _ _ _ _ (hs.2 a ha) with hm | ⟨c, hc, hn, hr⟩
  · exact .inl hm
  · obtain ⟨h1, _, _, h4, i, l, h5, h6⟩ := (mayReplace_iff p c).mp hr
    exact .inr ⟨c, hc, hn, h1, by rw [h4], by rw [h4], i, l, h5, hp i l h6⟩

/-! ## Path B -/

/-- A module of the unit, with the ledger line that says path B accepted it, if there is one. -/
structure Module where
  name : String
  line : Option Nat
  revoked : Bool
  deriving DecidableEq, Repr

/-- The ledger holds a replay of this module that counts. -/
def Module.recorded (m : Module) : Bool := m.line.isSome && !m.revoked

/-- Path B has to replay this module now. -/
def isStale (cold : Bool) (m : Module) : Bool := cold || !m.recorded

def staleModules (cold : Bool) (ms : List Module) : List Module := ms.filter (isStale cold)

/-- One run of path B: its exit code, whether it was a `--fresh` replay, and the modules it reports. -/
structure Replay where
  exit : Int
  fresh : Bool
  replayed : List String
  deriving DecidableEq, Repr

/-- The module that a `--fresh` replay is called on. It imports the requested ones and is written for that call. -/
def freshRoot : String := "G3OleanRoot"

inductive PathB where
  | pass
  /-- nothing was requested -/
  | nothing
  | rejected
  | killed (signal : Nat)
  | missing (modules : List String)
  deriving DecidableEq, Repr

/-- The modules that had to be reported and were not. More may be reported: a prefix covers modules of other units. -/
def notReplayed (requested : List String) (r : Replay) : List String :=
  (if r.fresh then [freshRoot] else requested).filter (fun m => !r.replayed.contains m)

def replayVerdict (requested : List String) (r : Replay) : PathB :=
  if requested.isEmpty then .nothing else
  match verdict r.exit true with
  | .killed s => .killed s
  | .fail => .rejected
  | .pass => match notReplayed requested r with
    | [] => .pass
    | ms => .missing ms

theorem replayVerdict_pass_iff (requested : List String) (r : Replay) : replayVerdict requested r = .pass ↔
    requested ≠ [] ∧ r.exit = 0 ∧
      if r.fresh then freshRoot ∈ r.replayed else ∀ m ∈ requested, m ∈ r.replayed := by
  have hv := verdict_pass_iff r.exit true
  have hn : notReplayed requested r = [] ↔
      if r.fresh then freshRoot ∈ r.replayed else ∀ m ∈ requested, m ∈ r.replayed := by
    unfold notReplayed
    cases r.fresh <;> simp [List.filter_eq_nil_iff]
  unfold replayVerdict
  cases requested with
  | nil => simp
  | cons m ms =>
    simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, ne_eq, reduceCtorEq, not_false_eq_true, true_and]
    rw [← hn]
    split
    · rename_i h; rw [h] at hv; simp at hv; simp [hv]
    · rename_i h; rw [h] at hv; simp at hv; simp [hv]
    · rename_i h
      have h0 := (hv.mp h).1
      split
      · rename_i e; simp [h0, e]
      · rename_i e; simp only [reduceCtorEq, false_iff, not_and]; exact fun _ => e

/-- Path B holds for the unit. Without a run every module must be recorded; a run must have covered every stale one. -/
def pathBStands (cold : Bool) (ms : List Module) (run : Option Replay) : Bool :=
  !ms.isEmpty && match run with
    | none => (staleModules cold ms).isEmpty
    | some r => replayVerdict ((staleModules cold ms).map Module.name) r == .pass

/-- Every module is covered: by a record that counts in this run, or by a replay that ended well. -/
theorem pathBStands_covers (cold : Bool) (ms : List Module) (run : Option Replay)
    (h : pathBStands cold ms run = true) : ms ≠ [] ∧ ∀ m ∈ ms, (cold = false ∧ m.recorded = true) ∨
      ∃ r, run = some r ∧ r.exit = 0 ∧ (if r.fresh then freshRoot ∈ r.replayed else m.name ∈ r.replayed) := by
  simp only [pathBStands, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at h
  refine ⟨h.1, fun m hm => ?_⟩
  cases hs : isStale cold m with
  | false =>
    left
    simpa [isStale] using hs
  | true =>
    right
    have hin : m ∈ staleModules cold ms := List.mem_filter.mpr ⟨hm, hs⟩
    cases run with
    | none =>
      have he := List.isEmpty_iff.mp h.2
      rw [he] at hin; cases hin
    | some r =>
      obtain ⟨_, h0, h1⟩ := (replayVerdict_pass_iff _ r).mp (beq_iff_eq.mp h.2)
      refine ⟨r, rfl, h0, ?_⟩
      split at h1
      · rename_i hf; rw [ite_eq_left hf]; exact h1
      · rename_i hf; rw [ite_eq_right hf]; exact h1 _ (List.mem_map_of_mem hin)

/-! ## The ledger -/

/-- `bundle`: a certificate bundle for the unit's keys was written, inside the store. `cached`: the unit was checked
again from the cached export of a record that stays in the ledger. -/
structure AppendFacts where
  modules : List Module
  run : Option Replay
  bundle : Bool
  cached : Bool
  deriving DecidableEq, Repr

/-- The one answer to "may the results of this unit be written to the ledger". -/
def mayAppend (cold : Bool) (p : Array Answer) (u : UnitFacts) (k : KernelFacts) (f : AppendFacts) : Bool :=
  mayCertify p u k && !p.isEmpty && pathBStands cold f.modules f.run && (f.bundle || !f.cached)

theorem mayAppend_iff (cold : Bool) (p : Array Answer) (u : UnitFacts) (k : KernelFacts) (f : AppendFacts) :
    mayAppend cold p u k f = true ↔ mayCertify p u k = true ∧ p ≠ #[] ∧
      pathBStands cold f.modules f.run = true ∧ (f.bundle = true ∨ f.cached = false) := by
  simp only [mayAppend, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', Array.isEmpty_eq_false_iff, and_assoc]

/-- The places of the keys to certify: those not used again. A revoked key is never certified again. -/
def newKeys (p : Array Answer) (ns : List Node) : List Nat :=
  (ns.zipIdx.filter (fun x => !x.1.revoked && !reused p (some x.2))).map Prod.snd

theorem mem_newKeys_iff (p : Array Answer) (ns : List Node) (i : Nat) : i ∈ newKeys p ns ↔
    ∃ n, ns[i]? = some n ∧ n.revoked = false ∧ ∀ l, p[i]? ≠ some (.hit l) := by
  have hr : reused p (some i) = false ↔ ∀ l, p[i]? ≠ some (.hit l) := by
    rw [← Bool.not_eq_true, reused_iff]; simp
  rw [← hr]
  simp only [newKeys, List.mem_map, List.mem_filter, Prod.exists, List.mem_zipIdx_iff_getElem?, Bool.and_eq_true,
    Bool.not_eq_true']
  constructor
  · rintro ⟨n, j, ⟨h1, h2, h3⟩, rfl⟩; exact ⟨n, h1, h2, h3⟩
  · rintro ⟨n, h1, h2, h3⟩; exact ⟨n, i, ⟨h1, h2, h3⟩, rfl⟩

/-- The keys to write to the ledger for this unit: none unless the unit may be written and a bundle certifies them. -/
def keysToRecord (cold : Bool) (p : Array Answer) (u : UnitFacts) (k : KernelFacts) (f : AppendFacts)
    (ns : List Node) : List Nat :=
  if mayAppend cold p u k f && f.bundle then newKeys p ns else []

theorem mem_keysToRecord_iff (cold : Bool) (p : Array Answer) (u : UnitFacts) (k : KernelFacts) (f : AppendFacts)
    (ns : List Node) (i : Nat) : i ∈ keysToRecord cold p u k f ns ↔
      mayAppend cold p u k f = true ∧ f.bundle = true ∧ i ∈ newKeys p ns := by
  unfold keysToRecord
  split
  · rename_i h; rw [Bool.and_eq_true] at h; simp [h.1, h.2]
  · rename_i h; rw [Bool.and_eq_true] at h
    constructor
    · intro e; cases e
    · intro e; exact absurd ⟨e.1, e.2.1⟩ h

/-- The text of this file, by which `custodes-decide` shows what it was built from. -/
def source : String := include_str "Kernels.lean"

end Custodes.Policy.Kernels
