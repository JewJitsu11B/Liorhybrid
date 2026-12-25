import Custodes.Policy.Gate

/-!
# When a whole step may take the verdict of an earlier run (v0.1.9.1, item U)

A step that takes minutes and whose inputs have not changed may take its PASS from the signed pass ledger instead
of running. This file holds that decision, as one function of twelve facts (`decideReuse`), and what becomes of it
after gate G8 has read the restored certificate and the inputs were taken a second time (`finalStatus`).

`python/custodes_cert/stepreuse.py` collects the facts and holds the same two functions. The program
`custodes-policy --step-reuse-table` prints the answer for every one of the 36,864 combinations of facts and all 8
cases of `finalStatus`; `tests/test_stepreuse.py` compares the Python with that table, line by line. What is proved
here is the decision on given facts. That the facts are true (the signature program, the hashes) is not.

Lean core only. Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace Custodes.Policy.StepReuse

/-- What was found at the place of the ledger entry. -/
inductive Entry where
  | absent | unreadable | read
  deriving DecidableEq, Repr

/-- The signature of the entry, checked against the checkout's signers and against the battery key kept outside. -/
inductive Signature where
  | valid | missing | invalid | notAllowed
  deriving DecidableEq, Repr

/-- The verdict the entry records; `other` is every word the ledger does not know. -/
inductive Verdict where
  | pass | fail | error | timeout | reused | other
  deriving DecidableEq, Repr

/-- The twelve facts, in the order they are asked. -/
structure Facts where
  /-- a cold run reuses nothing -/
  mode : Mode
  /-- the step is on the list of reusable steps and decides (it is not record-only) -/
  listed : Bool
  /-- signing is enabled and the battery's public key was read from outside the checkout -/
  signer : Bool
  /-- every input could be hashed -/
  inputs : Bool
  entry : Entry
  signature : Signature
  /-- the entry names this step and this schema -/
  names : Bool
  /-- file name, recorded key, hash of the recorded inputs and the current key are all equal -/
  key : Bool
  verdict : Verdict
  recordOnly : Bool
  /-- the stored result is the signed one, complete, with every planted fault caught at the first try -/
  evidence : Bool
  /-- a mark stands on this key or on the whole step. On the key: it once had a verdict other than PASS, and nobody has
  lifted the mark. On the whole step: a run of it failed and its key could not be marked, or a run of it has not ended
  or was stopped -/
  doubt : Bool
  deriving DecidableEq, Repr

/-- Why a step runs. -/
inductive Reason where
  | cold | notListed | noSigner | noInputs | noEntry | signature | names | key | verdict | recordOnly | evidence
  | doubt
  deriving DecidableEq, Repr

inductive Decision where
  | reuse
  | run (why : Reason)
  deriving DecidableEq, Repr

/-- The conditions of reuse, each with the reason that is given when it does not hold. -/
def checks (f : Facts) : List (Bool × Reason) :=
  [(decide (f.mode = .warm), .cold), (f.listed, .notListed), (f.signer, .noSigner), (f.inputs, .noInputs),
   (decide (f.entry = .read), .noEntry), (decide (f.signature = .valid), .signature), (f.names, .names),
   (f.key, .key), (decide (f.verdict = .pass), .verdict), (!f.recordOnly, .recordOnly),
   (f.evidence, .evidence), (!f.doubt, .doubt)]

/-- Reuse when every condition holds; otherwise run, for the first that does not. -/
def decideReuse (f : Facts) : Decision :=
  match (checks f).find? (fun c => !c.1) with
  | none => .reuse
  | some c => .run c.2

/-- The only facts on which a verdict is reused. -/
def good : Facts :=
  { mode := .warm, listed := true, signer := true, inputs := true, entry := .read, signature := .valid,
    names := true, key := true, verdict := .pass, recordOnly := false, evidence := true, doubt := false }

theorem decideReuse_good : decideReuse good = .reuse := by decide

theorem decideReuse_reuse_iff_checks (f : Facts) :
    decideReuse f = .reuse ↔ ∀ c ∈ checks f, c.1 = true := by
  unfold decideReuse
  cases h : (checks f).find? (fun c => !c.1) with
  | none =>
    rw [List.find?_eq_none] at h
    simpa using h
  | some c =>
    have hm := List.mem_of_find?_eq_some h
    have hp := List.find?_some h
    constructor
    · intro e; cases e
    · intro hall
      rw [hall c hm] at hp
      cases hp

/-- A verdict is reused exactly when all twelve facts are good. -/
theorem decideReuse_reuse_iff (f : Facts) : decideReuse f = .reuse ↔ f = good := by
  rw [decideReuse_reuse_iff_checks]
  constructor
  · intro h
    obtain ⟨m, l, s, i, e, g, n, k, v, r, ev, d⟩ := f
    simp [checks] at h
    simp [good, h]
  · intro h
    subst h
    decide

/-- Anything that differs from the good facts in any place runs the step, whatever the other facts are. -/
theorem run_of_ne_good {f : Facts} (h : f ≠ good) : ∃ why, decideReuse f = .run why := by
  cases e : decideReuse f with
  | reuse => exact absurd ((decideReuse_reuse_iff f).mp e) h
  | run why => exact ⟨why, rfl⟩

theorem cold_runs {f : Facts} (h : f.mode = .cold) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

theorem unlisted_runs {f : Facts} (h : f.listed = false) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

theorem no_signer_runs {f : Facts} (h : f.signer = false) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

theorem unhashed_runs {f : Facts} (h : f.inputs = false) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

/-- A missing or unreadable entry is not reused. -/
theorem missing_runs {f : Facts} (h : f.entry ≠ .read) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; exact h rfl

/-- An unsigned entry, or one whose signature is bad, foreign or revoked, is not reused. -/
theorem unsigned_runs {f : Facts} (h : f.signature ≠ .valid) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; exact h rfl

theorem other_step_runs {f : Facts} (h : f.names = false) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

/-- A changed input is not reused. -/
theorem changed_runs {f : Facts} (h : f.key = false) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

/-- Only a PASS is a source; an entry that is itself REUSED is none. -/
theorem nonpass_runs {f : Facts} (h : f.verdict ≠ .pass) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; exact h rfl

theorem record_only_runs {f : Facts} (h : f.recordOnly = true) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

theorem weak_evidence_runs {f : Facts} (h : f.evidence = false) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

theorem doubt_runs {f : Facts} (h : f.doubt = true) : decideReuse f ≠ .reuse := by
  intro e; rw [(decideReuse_reuse_iff f).mp e] at h; cases h

/-! ## After the decision

G8 reads the restored certificate afresh, and the inputs are taken again when the other steps have ended. -/

/-- The status a step gets without having run; `none`: it has to run and gets the status of that run. G8's refusal
comes first and sends the step to a run. Inputs that changed after a reuse make the step an ERROR: the run fails. -/
def finalStatus (d : Decision) (g8Accepts unchanged : Bool) : Option Status :=
  match d, g8Accepts, unchanged with
  | .run _, _, _ => none
  | .reuse, false, _ => none
  | .reuse, true, false => some .error
  | .reuse, true, true => some .reused

/-- REUSED is shown exactly when the decision was reuse, G8 accepted and nothing changed. -/
theorem finalStatus_reused_iff (d : Decision) (g u : Bool) :
    finalStatus d g u = some .reused ↔ d = .reuse ∧ g = true ∧ u = true := by
  cases d <;> cases g <;> cases u <;> simp [finalStatus]

/-- A step that did not run is never shown as PASS. -/
theorem finalStatus_ne_pass (d : Decision) (g u : Bool) : finalStatus d g u ≠ some .pass := by
  cases d <;> cases g <;> cases u <;> simp [finalStatus]

/-- From the facts to the shown status: REUSED only on the good facts. -/
theorem reused_only_if_good {f : Facts} {g u : Bool} (h : finalStatus (decideReuse f) g u = some .reused) :
    f = good :=
  (decideReuse_reuse_iff f).mp ((finalStatus_reused_iff _ g u).mp h).1

/-- A cold run shows no step as REUSED by this path. -/
theorem cold_never_reused {f : Facts} (g u : Bool) (h : f.mode = .cold) :
    finalStatus (decideReuse f) g u ≠ some .reused :=
  fun e => cold_runs h ((finalStatus_reused_iff _ g u).mp e).1

/-! ## The whole table, for the comparison with the Python -/

def Reason.name : Reason → String
  | .cold => "cold" | .notListed => "not-listed" | .noSigner => "no-signer" | .noInputs => "no-inputs"
  | .noEntry => "no-entry" | .signature => "signature" | .names => "names" | .key => "key"
  | .verdict => "verdict" | .recordOnly => "record-only" | .evidence => "evidence" | .doubt => "doubt"

def Decision.name : Decision → String
  | .reuse => "reuse"
  | .run why => "run " ++ why.name

def bools : List Bool := [false, true]

/-- Every combination of facts, the first fact changing slowest. -/
def allFacts : List Facts :=
  [Mode.cold, .warm].flatMap fun m => bools.flatMap fun l => bools.flatMap fun s => bools.flatMap fun i =>
  [Entry.absent, .unreadable, .read].flatMap fun e =>
  [Signature.valid, .missing, .invalid, .notAllowed].flatMap fun g =>
  bools.flatMap fun n => bools.flatMap fun k =>
  [Verdict.pass, .fail, .error, .timeout, .reused, .other].flatMap fun v =>
  bools.flatMap fun r => bools.flatMap fun ev => bools.map fun d =>
    { mode := m, listed := l, signer := s, inputs := i, entry := e, signature := g, names := n, key := k,
      verdict := v, recordOnly := r, evidence := ev, doubt := d }

/-- No combination is missing from the table. -/
theorem mem_allFacts (f : Facts) : f ∈ allFacts := by
  obtain ⟨m, l, s, i, e, g, n, k, v, r, ev, d⟩ := f
  have hb : ∀ b : Bool, b ∈ bools := by intro b; cases b <;> simp [bools]
  simp only [allFacts, List.mem_flatMap, List.mem_map]
  exact ⟨m, by cases m <;> simp, l, hb l, s, hb s, i, hb i, e, by cases e <;> simp, g, by cases g <;> simp,
    n, hb n, k, hb k, v, by cases v <;> simp, r, hb r, ev, hb ev, d, hb d, rfl⟩

/-- The lines `custodes-policy --step-reuse-table` prints. -/
def tableLines : List String :=
  allFacts.map (fun f => (decideReuse f).name) ++
  [Decision.reuse, .run .key].flatMap fun d => bools.flatMap fun g => bools.map fun u =>
    s!"FINAL {(finalStatus d g u).elim "RUN" Status.name}"

end Custodes.Policy.StepReuse
