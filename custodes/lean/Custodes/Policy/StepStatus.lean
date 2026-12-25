import Custodes.Policy.StepReuse

/-!
# Step verdicts, the acceptance of a receipt and the exit code (v0.1.9.1)

What the runner makes of a step that ran or could not run (`stepStatus`), of the G8 step (`g8Status`), of a restored
certificate (`restoredAccepts`), of a signed receipt (`receiptFindings`) and of all verdicts of a run (`exitCode`).
Each decision takes facts as they are found: an exit code, a line that was printed, a file that is there.

Some facts are themselves the verdict of another function or program. What that one looks at is not in the table:

- of a step: `noTool` (`runner._probe_tool`), `buildFailed` (`runner._build`), `noMark` (`stepreuse.begin`)
- of a certificate: `notBuilt` (`toolcert.build`), `notSigned` (`sign.sign`), `G8Run.zero` (`gates/g8_scope.py`), and
  `named` of a restored one (`stepreuse.source_problem`)
- of a receipt: `Found.problems` (`receipt.problems`), and in `ReleaseFacts` `plain` (`release_pin.signer_lines`), `pin`
  (`release_pin.problem`), `signature` and `principal` (`sign.verify`) and `key` (`release_pin.signer_key_problem`)
- in `StepReuse.Facts`: `signer` (`stepreuse.signer_problem`), `inputs` (`stepreuse.prepare`), `signature`
  (`stepreuse.signature`) and `evidence` (the `weakness` function of the step)
- of `StepReuse.finalStatus`: `g8Accepts` (here `restoredAccepts`) and `unchanged` (`stepreuse.changed`)

`custodes-policy --decision-table` prints the answer for every input of every decision, those of `StepReuse.lean`
included; `tests/test_step_status_table.py` compares each line with the functions of `python/custodes_cert/runner.py`
and `stepreuse.py`. What is proved here is the decision on given facts. That the facts are true is not: how a line of
output is recognized, what G8 checks, whether a signature is good.

One answer of the `step` block is stricter than the runner is today: a record-only step that is not known to have
started is SKIP here, where the runner says ERROR in four cases. ERROR would count as a step that ran.

For batch S4, in which the runner asks this module:

- The runner has to give SKIP to such a record-only step. Then the list `NOT_STARTED` in the test has to go.
- `final` has to be asked for every REUSED step that has a copy, not only for one that did not run: a reusable step that
  ran, printed a REUSED line and whose inputs changed meanwhile ends with ERROR (`runner._settle_reuse`), while the
  `step` block says REUSED.
- The comparison with Lean at the end of a release run needs no new interface: each answer can be looked up in the
  printed table. `custodes-policy` takes no single facts of this kind.
- Not in the table: the PASS of the preflight; an error that ends the run without a verdict; the choice of fail-fast to
  cancel the run (`smoke.on_outcome`); the rows and the exit code of `run_gates.py`; `runner._sign_run`, which only
  refuses.
- `gui.py` shows no receipt line at all when signing is off.

Lean core only. Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace Custodes.Policy.StepStatus
open Custodes.Policy.StepReuse (bools)

/-! ## 1. The certificate of a tool step -/

/-- The result file of a tool step. `noPin`: it names a tool without a pin in `steps.toml`. -/
inductive Result where
  | missing | unreadable | notObject | noPin | read
  deriving DecidableEq, Repr

/-- The certificate made from the result. `notSigned`: signing is on for the checkout and did not succeed. -/
inductive Cert where
  | notBuilt | notSigned | written
  deriving DecidableEq, Repr

/-- One run of G8 on one certificate. -/
structure G8Run where
  /-- it could not start, ran out of time or was canceled -/
  stopped : Bool
  /-- its exit code is 0 -/
  zero : Bool
  /-- it printed a WAIVED line -/
  waived : Bool
  deriving DecidableEq, Repr

structure CertFacts where
  result : Result
  cert : Cert
  g8 : G8Run
  deriving DecidableEq, Repr

def g8Refused (g : G8Run) : Bool := g.stopped || !g.zero

/-- There is no certificate that G8 accepts. A missing result file counts, since nothing can be certified. -/
def certRefused (c : CertFacts) : Bool :=
  !(decide (c.result = .read) && decide (c.cert = .written) && !g8Refused c.g8)

theorem g8Refused_eq_false_iff (g : G8Run) : g8Refused g = false ↔ g.stopped = false ∧ g.zero = true := by
  simp [g8Refused]

theorem certRefused_eq_false_iff (c : CertFacts) : certRefused c = false ↔
    c.result = .read ∧ c.cert = .written ∧ c.g8.stopped = false ∧ c.g8.zero = true := by
  simp [certRefused, g8Refused_eq_false_iff, and_assoc]

/-! ## 2. The status of a step -/

inductive Exit where
  | zero | one | other
  deriving DecidableEq, Repr

/-- A step whose program was started. -/
structure RunFacts where
  /-- it was stopped while it ran: it ran out of time or was canceled -/
  stopped : Bool
  /-- `other`: any other exit code, a signal, or none -/
  exit : Exit
  /-- it printed a line that begins with `REUSED G` -/
  reusedLine : Bool
  /-- it is a tool step: it owes a result file and a certificate -/
  tool : Bool
  cert : CertFacts
  deriving DecidableEq, Repr

/-- How far a step got. A step whose verdict was reused is decided in `StepReuse.lean`. -/
inductive StepFacts where
  /-- a tool it needs is not there -/
  | noTool
  /-- a build before the steps did not succeed -/
  | buildFailed
  /-- the run was canceled before the step started -/
  | canceled
  /-- a reusable step whose doubt mark could not be set (`stepreuse.begin`) -/
  | noMark
  /-- the operating system could not start its program -/
  | noStart
  /-- the runner itself failed while it handled the step (`RunnerError`, `OSError`), so that nobody knows whether the
  program was started; any other error ends the run -/
  | crashed
  | ran (f : RunFacts)
  deriving DecidableEq, Repr

/-- The step is known to have started: the process of its command was there, whatever became of it. -/
def StepFacts.started : StepFacts → Bool
  | .ran _ => true
  | _ => false

/-- What the program of the step says by itself. -/
def programStatus (f : RunFacts) : Status :=
  if f.stopped then .error else
    match f.exit with
    | .zero => if f.reusedLine then .reused else .pass
    | .one => .fail
    | .other => .error

/-- With the certificate: a tool step that ended well, or took over a verdict, needs one that G8 accepts. -/
def ranStatus (f : RunFacts) : Status :=
  if f.tool && (decide (programStatus f = .pass) || decide (programStatus f = .reused)) then
    if certRefused f.cert then .fail else if f.cert.g8.waived then .waived else programStatus f
  else programStatus f

/-- `record`: the step is record-only. Of such a step only whether it ran counts, and ERROR says that it ran
(`recordEffective`). So it is SKIP unless it is known to have started. -/
def stepStatus (record : Bool) : StepFacts → Status
  | .noTool | .canceled => .skip
  | .buildFailed | .noMark | .noStart | .crashed => if record then .skip else .error
  | .ran f => ranStatus f

theorem ranStatus_pass_iff (f : RunFacts) : ranStatus f = .pass ↔
    f.stopped = false ∧ f.exit = .zero ∧ f.reusedLine = false ∧
      (f.tool = true → certRefused f.cert = false ∧ f.cert.g8.waived = false) := by
  obtain ⟨s, e, r, t, c⟩ := f
  cases s <;> cases e <;> cases r <;> cases t <;> cases hc : certRefused c <;> cases hw : c.g8.waived <;>
    simp [ranStatus, programStatus, hc, hw]

theorem ranStatus_ne_skip (f : RunFacts) : ranStatus f ≠ .skip := by
  obtain ⟨s, e, r, t, c⟩ := f
  cases s <;> cases e <;> cases r <;> cases t <;> cases hc : certRefused c <;> cases hw : c.g8.waived <;>
    simp [ranStatus, programStatus, hc, hw]

theorem ranStatus_reused_iff (f : RunFacts) : ranStatus f = .reused ↔
    f.stopped = false ∧ f.exit = .zero ∧ f.reusedLine = true ∧
      (f.tool = true → certRefused f.cert = false ∧ f.cert.g8.waived = false) := by
  obtain ⟨s, e, r, t, c⟩ := f
  cases s <;> cases e <;> cases r <;> cases t <;> cases hc : certRefused c <;> cases hw : c.g8.waived <;>
    simp [ranStatus, programStatus, hc, hw]

theorem ranStatus_waived_iff (f : RunFacts) : ranStatus f = .waived ↔
    f.stopped = false ∧ f.exit = .zero ∧ f.tool = true ∧ certRefused f.cert = false ∧ f.cert.g8.waived = true := by
  obtain ⟨s, e, r, t, c⟩ := f
  cases s <;> cases e <;> cases r <;> cases t <;> cases hc : certRefused c <;> cases hw : c.g8.waived <;>
    simp [ranStatus, programStatus, hc, hw]

/-- PASS exactly if the program ran to its end with exit code 0 and took over no verdict, and, for a tool step, the
result was read, the certificate was written (and signed, where signing is on) and G8 ended with 0 and waived
nothing. The same holds for a deciding and for a record-only step. -/
theorem stepStatus_pass_iff (record : Bool) (s : StepFacts) : stepStatus record s = .pass ↔
    ∃ f, s = .ran f ∧ f.stopped = false ∧ f.exit = .zero ∧ f.reusedLine = false ∧
      (f.tool = true → f.cert.result = .read ∧ f.cert.cert = .written ∧ f.cert.g8.stopped = false ∧
        f.cert.g8.zero = true ∧ f.cert.g8.waived = false) := by
  cases s with
  | ran f => simp [stepStatus, ranStatus_pass_iff, certRefused_eq_false_iff, and_assoc]
  | _ => cases record <;> simp [stepStatus]

/-- A step that is not known to have started has no good verdict. -/
theorem not_started (record : Bool) {s : StepFacts} (h : s.started = false) :
    stepStatus record s = .skip ∨ stepStatus record s = .error := by
  cases s with
  | ran f => cases h
  | _ => cases record <;> simp [stepStatus]

/-- A record-only step is SKIP exactly if it is not known to have started. -/
theorem record_skip_iff (s : StepFacts) : stepStatus true s = .skip ↔ s.started = false := by
  cases s with
  | ran f => simp [stepStatus, StepFacts.started, ranStatus_ne_skip]
  | _ => simp [stepStatus, StepFacts.started]

/-- Once a step has started, whether it is record-only does not change its verdict. -/
theorem record_same {s : StepFacts} (h : s.started = true) : stepStatus true s = stepStatus false s := by
  cases s with
  | ran f => rfl
  | _ => cases h

/-- A verdict taken over is never shown as PASS. -/
theorem reusedLine_ne_pass (record : Bool) {f : RunFacts} (h : f.reusedLine = true) :
    stepStatus record (.ran f) ≠ .pass := by
  intro e
  have := ((ranStatus_pass_iff f).mp e).2.2.1
  rw [h] at this; cases this

/-- A tool step without a certificate that G8 accepts is FAIL or ERROR: never PASS, REUSED or WAIVED, and not SKIP. -/
theorem refused_cert (record : Bool) {f : RunFacts} (ht : f.tool = true) (hc : certRefused f.cert = true) :
    stepStatus record (.ran f) = .fail ∨ stepStatus record (.ran f) = .error := by
  obtain ⟨s, e, r, t, c⟩ := f
  simp only at ht hc
  subst ht
  cases s <;> cases e <;> cases r <;> simp [stepStatus, ranStatus, programStatus, hc]

/-- A missing result file is a refused certificate. -/
theorem missing_result {c : CertFacts} (h : c.result = .missing) : certRefused c = true := by
  simp [certRefused, h]

/-- A waived violation is never shown as PASS or REUSED. -/
theorem waived_ne_pass (record : Bool) {f : RunFacts} (ht : f.tool = true) (hw : f.cert.g8.waived = true) :
    stepStatus record (.ran f) ≠ .pass ∧ stepStatus record (.ran f) ≠ .reused := by
  constructor
  · intro e
    have := (((ranStatus_pass_iff f).mp e).2.2.2 ht).2
    rw [hw] at this; cases this
  · intro e
    have := (((ranStatus_reused_iff f).mp e).2.2.2 ht).2
    rw [hw] at this; cases this

/-! ## 3. The restored certificate of a reused step

`StepReuse.finalStatus` takes whether G8 accepts the restored certificate. This is what that means. -/

/-- `named`: the restored result names the run it came from. A certificate that needs a waiver is not accepted. -/
def restoredAccepts (named : Bool) (c : CertFacts) : Bool := named && !certRefused c && !c.g8.waived

theorem restoredAccepts_iff (named : Bool) (c : CertFacts) : restoredAccepts named c = true ↔
    named = true ∧ certRefused c = false ∧ c.g8.waived = false := by
  simp [restoredAccepts, and_assoc]

/-- A step that did not run is REUSED only with a certificate that G8 accepts now, without a waiver. -/
theorem reused_needs_cert {d : StepReuse.Decision} {named unchanged : Bool} {c : CertFacts}
    (h : StepReuse.finalStatus d (restoredAccepts named c) unchanged = some .reused) :
    named = true ∧ certRefused c = false ∧ c.g8.waived = false :=
  (restoredAccepts_iff named c).mp ((StepReuse.finalStatus_reused_iff _ _ _).mp h).2.1

/-! ## 4. The G8 step: G8 once more over every certificate of the run -/

/-- `canceled`: the run was canceled before this step. `runs`: one entry for each certificate. The cases in which no
step starts (`noTool`, `buildFailed`) are those of `stepStatus`. -/
def g8Status (canceled : Bool) (runs : List G8Run) : Status :=
  if canceled || runs.isEmpty then .skip
  else if runs.any g8Refused then .fail
  else if runs.any G8Run.waived then .waived
  else .pass

theorem g8Status_pass_iff (canceled : Bool) (runs : List G8Run) : g8Status canceled runs = .pass ↔
    canceled = false ∧ runs ≠ [] ∧ ∀ g ∈ runs, g.stopped = false ∧ g.zero = true ∧ g.waived = false := by
  have key : (∀ g ∈ runs, g.stopped = false ∧ g.zero = true ∧ g.waived = false) ↔
      runs.any g8Refused = false ∧ runs.any G8Run.waived = false := by
    simp only [List.any_eq_false, Bool.not_eq_true, g8Refused_eq_false_iff]
    exact ⟨fun h => ⟨fun g hg => ⟨(h g hg).1, (h g hg).2.1⟩, fun g hg => (h g hg).2.2⟩,
      fun h g hg => ⟨(h.1 g hg).1, (h.1 g hg).2, h.2 g hg⟩⟩
  rw [key]
  unfold g8Status
  cases canceled <;> cases runs with
  | nil => simp
  | cons g gs =>
    cases (g :: gs).any g8Refused <;> cases (g :: gs).any G8Run.waived <;> simp

/-- No certificate, no PASS: the step is SKIP. -/
theorem g8Status_empty (canceled : Bool) : g8Status canceled [] = .skip := by simp [g8Status]

/-- One refused certificate makes the step FAIL, whatever the others are. -/
theorem g8Status_refused {runs : List G8Run} {g : G8Run} (hg : g ∈ runs) (h : g8Refused g = true) :
    g8Status false runs = .fail := by
  have hne : runs.isEmpty = false := by cases runs <;> simp_all
  have : runs.any g8Refused = true := List.any_eq_true.mpr ⟨g, hg, h⟩
  simp [g8Status, hne, this]

theorem any_congr_mem {α : Type} {a b : List α} (h : ∀ x, x ∈ a ↔ x ∈ b) (p : α → Bool) : a.any p = b.any p := by
  rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
  exact ⟨fun ⟨x, hx, hp⟩ => ⟨x, (h x).mp hx, hp⟩, fun ⟨x, hx, hp⟩ => ⟨x, (h x).mpr hx, hp⟩⟩

theorem isEmpty_congr_mem {α : Type} {a b : List α} (h : ∀ x, x ∈ a ↔ x ∈ b) : a.isEmpty = b.isEmpty := by
  rw [Bool.eq_iff_iff, List.isEmpty_iff, List.isEmpty_iff, List.eq_nil_iff_forall_not_mem,
    List.eq_nil_iff_forall_not_mem]
  exact ⟨fun k x hx => k x ((h x).mpr hx), fun k x hx => k x ((h x).mp hx)⟩

/-- Only which kinds of G8 runs occur counts, not how many or in which order. -/
theorem g8Status_congr (canceled : Bool) {a b : List G8Run} (h : ∀ g, g ∈ a ↔ g ∈ b) :
    g8Status canceled a = g8Status canceled b := by
  simp only [g8Status, any_congr_mem h, isEmpty_congr_mem h]

/-! ## 5. The acceptance of a receipt -/

/-- How many lines of `keys/allowed_signers` name the release principal. -/
inductive Count where
  | none | one | several
  deriving DecidableEq, Repr

/-- The checks of `release_receipt_problem`, in the order in which they are asked. -/
structure ReleaseFacts where
  /-- `keys/allowed_signers` is there -/
  signers : Bool
  /-- each of its lines is in the plain form -/
  plain : Bool
  lines : Count
  /-- the line of the release principal allows the receipt namespace -/
  space : Bool
  /-- `release_pin.problem` found nothing: the pin outside the checkout is there, well kept and readable, and it is the
  fingerprint of that line's key. A verdict of its own, which stays with `release_pin.py` -/
  pin : Bool
  /-- the signature of the receipt verifies -/
  signature : Bool
  /-- it verifies as the release principal -/
  principal : Bool
  /-- the key inside the signature is the pinned key -/
  key : Bool
  /-- the receipt names the release principal as its signer -/
  named : Bool
  deriving DecidableEq, Repr

inductive ReleaseReason where
  | noSigners | notPlain | lines | space | pin | signature | principal | key | named
  deriving DecidableEq, Repr

def releaseChecks (r : ReleaseFacts) : List (Bool × ReleaseReason) :=
  [(r.signers, .noSigners), (r.plain, .notPlain), (decide (r.lines = .one), .lines), (r.space, .space), (r.pin, .pin),
   (r.signature, .signature), (r.principal, .principal), (r.key, .key), (r.named, .named)]

/-- The first check that does not hold; `none`: signed by the release key. -/
def releaseProblem (r : ReleaseFacts) : Option ReleaseReason :=
  ((releaseChecks r).find? (fun c => !c.1)).map Prod.snd

/-- What the receipt says. -/
inductive Body where
  | unreadable
  | notObject
  /-- `"release": true` -/
  | release
  /-- `"release": false` -/
  | noRelease
  /-- no `release` field, or one that is no boolean -/
  | unsaid
  deriving DecidableEq, Repr

structure Found where
  /-- the caller wants the report beside the receipt -/
  wanted : Bool
  /-- `report.json` is there -/
  report : Bool
  /-- `receipt.problems` found something: signature, structure, tree, override log, or the report that is there. A
  verdict of its own, which stays with `receipt.py` -/
  problems : Bool
  body : Body
  signer : ReleaseFacts
  deriving DecidableEq, Repr

inductive Receipt where
  | absent
  | found (f : Found)
  deriving DecidableEq, Repr

inductive Finding where
  | noReceipt | problems | noReport | unreadable | notObject
  | release (why : ReleaseReason)
  deriving DecidableEq, Repr

/-- What `receipt.problems` and the missing report give, before the receipt is read. -/
def ownFindings (f : Found) : List Finding :=
  (if f.problems then [.problems] else []) ++ (if f.wanted && !f.report then [.noReport] else [])

/-- Everything that speaks against a receipt, in the order in which the runner lists it. A receipt that does not say
`"release": false` is checked as a release. -/
def receiptFindings : Receipt → List Finding
  | .absent => [.noReceipt]
  | .found f =>
    match f.body with
    | .unreadable => if (ownFindings f).isEmpty then [.unreadable] else ownFindings f
    | .notObject => ownFindings f ++ [.notObject]
    | .noRelease => ownFindings f
    | .release | .unsaid => ownFindings f ++ (releaseProblem f.signer).toList.map .release

def acceptReceipt (r : Receipt) : Bool := (receiptFindings r).isEmpty

/-- The only facts of a receipt signed by the release key. -/
def signedByRelease : ReleaseFacts :=
  { signers := true, plain := true, lines := .one, space := true, pin := true, signature := true, principal := true,
    key := true, named := true }

theorem releaseProblem_none_iff (r : ReleaseFacts) : releaseProblem r = none ↔ r = signedByRelease := by
  obtain ⟨a, b, c, d, e, f, g, h, i⟩ := r
  simp [releaseProblem, releaseChecks, signedByRelease]

theorem ownFindings_nil_iff (f : Found) :
    ownFindings f = [] ↔ f.problems = false ∧ (f.wanted = true → f.report = true) := by
  obtain ⟨w, r, p, b, s⟩ := f
  cases w <;> cases r <;> cases p <;> simp [ownFindings]

/-- A receipt is accepted exactly if it is there, nothing was found against it, its report is there where the caller
wants it, and it says `"release": false` or is signed by the release key. -/
theorem acceptReceipt_iff (r : Receipt) : acceptReceipt r = true ↔
    ∃ f, r = .found f ∧ f.problems = false ∧ (f.wanted = true → f.report = true) ∧
      (f.body = .noRelease ∨ ((f.body = .release ∨ f.body = .unsaid) ∧ f.signer = signedByRelease)) := by
  cases r with
  | absent => simp [acceptReceipt, receiptFindings]
  | found f =>
    have ho := ownFindings_nil_iff f
    have hr := releaseProblem_none_iff f.signer
    simp only [acceptReceipt, List.isEmpty_iff, Receipt.found.injEq, exists_eq_left', ← hr]
    rw [← and_assoc, ← ho]
    cases hb : f.body <;> cases ho' : ownFindings f <;> cases hp : releaseProblem f.signer <;>
      simp [receiptFindings, hb, ho', hp]

/-! ## 6. The exit code of a run -/

/-- One verdict of a run: the word, `none` for one that is no verdict, and whether the step is record-only. -/
structure Occ where
  word : Option Status
  record : Bool
  deriving DecidableEq, Repr

/-- The word that counts. Every verdict of a record-only step but SKIP and REUSED counts as PASS
(`recordEffective`). -/
def Occ.effective (o : Occ) : Option Status := if o.record then o.word.map recordEffective else o.word

/-- 1 without any step or with a word that is no verdict, else `runCode` of the words that count. -/
def exitCode (os : List Occ) : Nat :=
  if os.isEmpty || os.any (fun o => o.word.isNone) then 1 else runCode (os.filterMap Occ.effective)

/-- A run without a step fails. -/
theorem exitCode_empty : exitCode [] = 1 := rfl

/-- One unknown word fails the run, whatever else is in it, in a record-only step too. -/
theorem exitCode_unknown {os : List Occ} {o : Occ} (ho : o ∈ os) (h : o.word = none) : exitCode os = 1 := by
  have : os.any (fun o => o.word.isNone) = true := List.any_eq_true.mpr ⟨o, ho, by simp [h]⟩
  simp [exitCode, this]

theorem runCode_congr {a b : List Status} (h : ∀ s, s ∈ a ↔ s ∈ b) : runCode a = runCode b := by
  simp only [runCode, any_congr_mem h]

/-- The exit code depends only on which verdicts occur, not on how often or in which order. -/
theorem exitCode_congr {a b : List Occ} (h : ∀ o, o ∈ a ↔ o ∈ b) : exitCode a = exitCode b := by
  have hf : ∀ s, s ∈ a.filterMap Occ.effective ↔ s ∈ b.filterMap Occ.effective := by
    intro s
    simp only [List.mem_filterMap, h]
  simp only [exitCode, any_congr_mem h, isEmpty_congr_mem h, runCode_congr hf]

theorem recordEffective_pass_iff (s : Status) : recordEffective s = .pass ↔ s ≠ .skip ∧ s ≠ .reused := by
  cases s <;> decide

/-- Exit code 0 exactly if the run has a step, each deciding step is PASS, and each record-only step has a known verdict
other than SKIP and REUSED. This speaks of the words alone. That a step with such a word has started follows from how
`stepStatus` gives the words: see `run_eq_zero_iff`. A run of record-only steps alone can end with 0. -/
theorem exitCode_eq_zero_iff (os : List Occ) : exitCode os = 0 ↔ os ≠ [] ∧ ∀ o ∈ os,
    (o.record = false → o.word = some .pass) ∧
    (o.record = true → ∃ s, o.word = some s ∧ s ≠ .skip ∧ s ≠ .reused) := by
  by_cases he : os = []
  · subst he; simp [exitCode]
  by_cases hu : ∃ o ∈ os, o.word = none
  · obtain ⟨o, ho, hw⟩ := hu
    rw [exitCode_unknown ho hw]
    constructor
    · intro h; cases h
    · rintro ⟨_, h⟩
      have := h o ho
      cases hr : o.record <;> simp [hr, hw] at this
  · have hk : os.any (fun o => o.word.isNone) = false := by
      rw [List.any_eq_false]
      intro o ho hn
      exact hu ⟨o, ho, by simpa using hn⟩
    have hem : os.isEmpty = false := by simpa using he
    simp only [exitCode, hem, hk, Bool.or_self, Bool.false_eq_true, ite_false, runCode_eq_zero_iff, List.mem_filterMap]
    refine ⟨fun h => ⟨he, fun o ho => ?_⟩, fun h s hs => ?_⟩
    · cases hw : o.word with
      | none => exact absurd ⟨o, ho, hw⟩ hu
      | some s =>
        constructor
        · intro hr
          rw [h s ⟨o, ho, by simp [Occ.effective, hr, hw]⟩]
        · intro hr
          exact ⟨s, rfl, (recordEffective_pass_iff s).mp
            (h (recordEffective s) ⟨o, ho, by simp [Occ.effective, hr, hw]⟩)⟩
    · obtain ⟨o, ho, e⟩ := hs
      cases hr : o.record with
      | false =>
        have := (h.2 o ho).1 hr
        simp [Occ.effective, hr, this] at e
        exact e.symm
      | true =>
        obtain ⟨t, ht, hn⟩ := (h.2 o ho).2 hr
        simp [Occ.effective, hr, ht] at e
        rw [← e]
        exact (recordEffective_pass_iff t).mpr hn

/-- No exit code but these five. -/
theorem exitCode_range (os : List Occ) :
    exitCode os = 0 ∨ exitCode os = 1 ∨ exitCode os = 3 ∨ exitCode os = 4 ∨ exitCode os = 5 := by
  unfold exitCode runCode
  repeat' split
  all_goals simp

def deciding (s : Status) : Occ := ⟨some s, false⟩
def recorded (s : Status) : Occ := ⟨some s, true⟩

/-- With at least one step and known words only, this is the code that `custodes-policy` prints for a report. -/
theorem exitCode_eq_runCodeK {ds rs : List Status} (h : ds ≠ [] ∨ rs ≠ []) :
    exitCode (ds.map deciding ++ rs.map recorded) = runCodeK ds rs := by
  have h1 : (ds.map deciding ++ rs.map recorded).isEmpty = false := by
    cases ds <;> cases rs <;> simp_all
  have h2 : (ds.map deciding ++ rs.map recorded).any (fun o => o.word.isNone) = false := by
    simp [List.any_eq_false, deciding, recorded]
  have h3 : (ds.map deciding ++ rs.map recorded).filterMap Occ.effective = ds ++ rs.map recordEffective := by
    have a : ∀ l : List Status, (l.map deciding).filterMap Occ.effective = l := by
      intro l; induction l with
      | nil => rfl
      | cons s l ih => simp [deciding, Occ.effective] at ih ⊢; exact ih
    have b : ∀ l : List Status, (l.map recorded).filterMap Occ.effective = l.map recordEffective := by
      intro l; induction l with
      | nil => rfl
      | cons s l ih => simp [recorded, Occ.effective] at ih ⊢; exact ih
    rw [List.filterMap_append, a, b]
  simp only [exitCode, h1, h2, h3, runCodeK, Bool.or_self, Bool.false_eq_true, ite_false]

/-! ## 7. From the facts to the exit code -/

/-- What a step adds to the exit code: its verdict and whether it is record-only (the first component). -/
def stepOcc (p : Bool × StepFacts) : Occ := ⟨some (stepStatus p.1 p.2), p.1⟩

/-- Exit code 0, from the facts of the steps. `steps`: those whose verdict is that of `stepStatus`. `others`: deciding
verdicts that come from elsewhere, as those of the preflight, of `g8Status` and of `StepReuse.finalStatus`. The code is
0 exactly if there is a verdict at all, all of `others` are PASS, all of `steps` are known to have started, the deciding
ones among them are PASS and no record-only one is REUSED. -/
theorem run_eq_zero_iff (steps : List (Bool × StepFacts)) (others : List Status) :
    exitCode (steps.map stepOcc ++ others.map deciding) = 0 ↔
      (steps ≠ [] ∨ others ≠ []) ∧ (∀ s ∈ others, s = .pass) ∧
        ∀ p ∈ steps, p.2.started = true ∧ (p.1 = false → stepStatus false p.2 = .pass) ∧
          (p.1 = true → stepStatus true p.2 ≠ .reused) := by
  have hne : steps.map stepOcc ++ others.map deciding ≠ [] ↔ (steps ≠ [] ∨ others ≠ []) := by
    cases steps <;> cases others <;> simp
  have ho : ∀ s, ((deciding s).record = false → (deciding s).word = some .pass) ∧
      ((deciding s).record = true → ∃ t, (deciding s).word = some t ∧ t ≠ .skip ∧ t ≠ .reused) ↔ s = .pass := by
    intro s; simp [deciding]
  have hs : ∀ p : Bool × StepFacts, ((stepOcc p).record = false → (stepOcc p).word = some .pass) ∧
      ((stepOcc p).record = true → ∃ t, (stepOcc p).word = some t ∧ t ≠ .skip ∧ t ≠ .reused) ↔
      p.2.started = true ∧ (p.1 = false → stepStatus false p.2 = .pass) ∧
        (p.1 = true → stepStatus true p.2 ≠ .reused) := by
    rintro ⟨r, f⟩
    cases r with
    | false =>
      have hp : stepStatus false f = .pass → f.started = true := by
        intro h
        obtain ⟨g, rfl, _⟩ := (stepStatus_pass_iff false f).mp h
        rfl
      simp only [stepOcc, Option.some.injEq, forall_const, Bool.false_eq_true, false_implies, and_true]
      exact ⟨fun h => ⟨hp h, h⟩, fun h => h.2⟩
    | true =>
      have := record_skip_iff f
      cases hf : f.started <;> simp_all [stepOcc]
  rw [exitCode_eq_zero_iff, hne]
  refine and_congr_right fun _ => ⟨fun h => ⟨fun s m => ?_, fun p m => ?_⟩, fun h o m => ?_⟩
  · exact (ho s).mp (h _ (List.mem_append_right _ (List.mem_map_of_mem m)))
  · exact (hs p).mp (h _ (List.mem_append_left _ (List.mem_map_of_mem m)))
  · rcases List.mem_append.mp m with m | m
    · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp m
      exact (hs p).mpr (h.2 p hp)
    · obtain ⟨s, hs', rfl⟩ := List.mem_map.mp m
      exact (ho s).mpr (h.1 s hs')

/-- What exit code 0 means for a run with at least one step whose verdict is that of `stepStatus`: at least one step
started, every deciding verdict is PASS, and every record-only step started. Without such a step no program need have
started: a run of the preflight alone, which works inside the runner, can end with 0. -/
theorem run_zero_means {steps : List (Bool × StepFacts)} {others : List Status} (hne : steps ≠ [])
    (h : exitCode (steps.map stepOcc ++ others.map deciding) = 0) :
    (∃ p ∈ steps, p.2.started = true) ∧
    ((∀ p ∈ steps, p.1 = false → stepStatus false p.2 = .pass) ∧ ∀ s ∈ others, s = .pass) ∧
    (∀ p ∈ steps, p.1 = true → p.2.started = true) := by
  obtain ⟨_, ho, hs⟩ := (run_eq_zero_iff steps others).mp h
  obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil steps hne
  exact ⟨⟨p, hp, (hs p hp).1⟩, ⟨fun q hq => (hs q hq).2.1, ho⟩, fun q hq _ => (hs q hq).1⟩

/-- No release if a required record-only step is not known to have started. -/
theorem not_started_refuses {m : Mode} {steps : Steps} {r : Records} {required : List String} {n : String}
    {s : StepFacts} (hn : n ∈ required) (hr : r n = some (stepStatus true s)) (hs : s.started = false) :
    judgeK m steps r required ≠ .release := by
  intro h
  have := ((judgeK_eq_release_iff _ _ _ _).mp h).2 n hn
  rw [hr, (record_skip_iff s).mpr hs] at this
  cases this

/-! ## 8. The release decision and the exit code -/

theorem judgeK_release_nonempty {m : Mode} {steps : Steps} {r : Records} {required : List String}
    (h : judgeK m steps r required = .release) : steps.map Prod.snd ≠ [] := by
  intro e
  have : steps = [] := by simpa using e
  subst this
  exact empty_report_refuses m (judgeK_release_judge h)

/-- A released run ends with 0 or 5. `hrs`: each record-only verdict of the run belongs to a required step; the runner
requires all of them in a release. -/
theorem release_exitCode {m : Mode} {steps : Steps} {r : Records} {required : List String} {rs : List Status}
    (hrs : ∀ s ∈ rs, ∃ n ∈ required, r n = some s) (h : judgeK m steps r required = .release) :
    exitCode ((steps.map Prod.snd).map deciding ++ rs.map recorded) = 0 ∨
    exitCode ((steps.map Prod.snd).map deciding ++ rs.map recorded) = 5 := by
  rw [exitCode_eq_runCodeK (.inl (judgeK_release_nonempty h))]
  obtain ⟨hj, hr⟩ := (judgeK_eq_release_iff _ _ _ _).mp h
  have hd := ((judge_eq_release_iff m steps).mp hj).2
  have hok : ∀ s ∈ steps.map Prod.snd ++ rs.map recordEffective, okIn m s = true := by
    intro s hs
    rcases List.mem_append.mp hs with hs | hs
    · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hs
      exact hd p hp
    · obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hs
      obtain ⟨n, hn, e⟩ := hrs t ht
      have := hr n hn
      rw [e] at this
      cases m <;> cases t <;> simp_all [recordProblem, recordEffective, okIn]
  have hb := any_eq_false_of_okIn (f := isBad) m hok rfl rfl
  have hw := any_eq_false_of_okIn (f := isWaived) m hok rfl rfl
  have hk := any_eq_false_of_okIn (f := isSkip) m hok rfl rfl
  unfold runCodeK runCode
  rw [hb, hw, hk]
  by_cases hx : (steps.map Prod.snd ++ rs.map recordEffective).any isReused = true <;> simp [hx]

/-- A cold release ends with 0. -/
theorem cold_release_exitCode {steps : Steps} {r : Records} {required : List String} {rs : List Status}
    (hrs : ∀ s ∈ rs, ∃ n ∈ required, r n = some s) (h : judgeK .cold steps r required = .release) :
    exitCode ((steps.map Prod.snd).map deciding ++ rs.map recorded) = 0 := by
  rw [exitCode_eq_runCodeK (.inl (judgeK_release_nonempty h)), runCodeK, runCode_eq_zero_iff]
  obtain ⟨hj, hr⟩ := (judgeK_eq_release_iff _ _ _ _).mp h
  intro s hs
  rcases List.mem_append.mp hs with hs | hs
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hs
    exact ((judge_cold_eq_release_iff steps).mp hj).2 p hp
  · obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hs
    obtain ⟨n, hn, e⟩ := hrs t ht
    have := hr n hn
    rw [e] at this
    cases t <;> simp_all [recordProblem, recordEffective]

/-! ## 9. Every input of every decision -/

/-- Every selection from a list, in the order of the list. -/
def subsets {α : Type} : List α → List (List α)
  | [] => [[]]
  | a :: l => subsets l ++ (subsets l).map (a :: ·)

theorem length_subsets {α : Type} (l : List α) : (subsets l).length = 2 ^ l.length := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [subsets, ih, Nat.pow_succ]; omega

theorem filter_mem_subsets {α : Type} (p : α → Bool) (l : List α) : l.filter p ∈ subsets l := by
  induction l with
  | nil => simp [subsets]
  | cons a l ih => cases h : p a <;> simp [subsets, h, ih]

theorem length_flatMap_const {α β : Type} (l : List α) (f : α → List β) (n : Nat) (h : ∀ a, (f a).length = n) :
    (l.flatMap f).length = l.length * n := by
  induction l with
  | nil => simp
  | cons a l ih => simp [List.flatMap_cons, h, ih, Nat.succ_mul, Nat.add_comm]

theorem mem_bools (b : Bool) : b ∈ bools := by cases b <;> simp [bools]

def allG8 : List G8Run :=
  bools.flatMap fun s => bools.flatMap fun z => bools.map fun w => { stopped := s, zero := z, waived := w }

def allCerts : List CertFacts :=
  [Result.missing, .unreadable, .notObject, .noPin, .read].flatMap fun r =>
  [Cert.notBuilt, .notSigned, .written].flatMap fun c => allG8.map fun g => { result := r, cert := c, g8 := g }

def allRuns : List RunFacts :=
  bools.flatMap fun s => [Exit.zero, .one, .other].flatMap fun e => bools.flatMap fun r => bools.flatMap fun t =>
  allCerts.map fun c => { stopped := s, exit := e, reusedLine := r, tool := t, cert := c }

def allStepFacts : List StepFacts :=
  [.noTool, .buildFailed, .canceled, .noMark, .noStart, .crashed] ++ allRuns.map .ran

def allSteps : List (Bool × StepFacts) := bools.flatMap fun r => allStepFacts.map fun s => (r, s)

def allRestored : List (Bool × CertFacts) := bools.flatMap fun n => allCerts.map fun c => (n, c)

def allG8Steps : List (Bool × List G8Run) := bools.flatMap fun c => (subsets allG8).map fun s => (c, s)

def allRelease : List ReleaseFacts :=
  bools.flatMap fun a => bools.flatMap fun b => [Count.none, .one, .several].flatMap fun c => bools.flatMap fun d =>
  bools.flatMap fun e => bools.flatMap fun f => bools.flatMap fun g => bools.flatMap fun h => bools.map fun i =>
    { signers := a, plain := b, lines := c, space := d, pin := e, signature := f, principal := g, key := h, named := i }

def allFound : List Found :=
  bools.flatMap fun w => bools.flatMap fun r => bools.flatMap fun p =>
  [Body.unreadable, .notObject, .release, .noRelease, .unsaid].flatMap fun b =>
  allRelease.map fun s => { wanted := w, report := r, problems := p, body := b, signer := s }

def allReceipts : List Receipt := .absent :: allFound.map .found

def allOccs : List Occ :=
  bools.flatMap fun r => [some Status.pass, some .fail, some .skip, some .error, some .waived, some .reused, none].map
    fun w => { word := w, record := r }

def allSets : List (List Occ) := subsets allOccs

def allFinal : List (StepReuse.Decision × Bool × Bool) :=
  (StepReuse.Decision.reuse :: [StepReuse.Reason.cold, .notListed, .noSigner, .noInputs, .noEntry, .signature, .names,
    .key, .verdict, .recordOnly, .evidence, .doubt].map .run).flatMap fun d =>
  bools.flatMap fun g => bools.map fun u => (d, g, u)

/-! No input is missing. -/

theorem mem_allG8 (g : G8Run) : g ∈ allG8 := by
  obtain ⟨s, z, w⟩ := g
  simp only [allG8, List.mem_flatMap, List.mem_map]
  exact ⟨s, mem_bools s, z, mem_bools z, w, mem_bools w, rfl⟩

theorem mem_allCerts (c : CertFacts) : c ∈ allCerts := by
  obtain ⟨r, c, g⟩ := c
  simp only [allCerts, List.mem_flatMap, List.mem_map]
  exact ⟨r, by cases r <;> simp, c, by cases c <;> simp, g, mem_allG8 g, rfl⟩

theorem mem_allStepFacts (s : StepFacts) : s ∈ allStepFacts := by
  cases s with
  | ran f =>
    obtain ⟨s, e, r, t, c⟩ := f
    simp only [allStepFacts, allRuns, List.mem_append, List.mem_flatMap, List.mem_map]
    exact .inr ⟨_, ⟨s, mem_bools s, e, by cases e <;> simp, r, mem_bools r, t, mem_bools t, c,
      mem_allCerts c, rfl⟩, rfl⟩
  | _ => simp [allStepFacts]

theorem mem_allSteps (r : Bool) (s : StepFacts) : (r, s) ∈ allSteps := by
  simp only [allSteps, List.mem_flatMap, List.mem_map]
  exact ⟨r, mem_bools r, s, mem_allStepFacts s, rfl⟩

theorem mem_allRestored (n : Bool) (c : CertFacts) : (n, c) ∈ allRestored := by
  simp only [allRestored, List.mem_flatMap, List.mem_map]
  exact ⟨n, mem_bools n, c, mem_allCerts c, rfl⟩

theorem mem_allRelease (r : ReleaseFacts) : r ∈ allRelease := by
  obtain ⟨a, b, c, d, e, f, g, h, i⟩ := r
  simp only [allRelease, List.mem_flatMap, List.mem_map]
  exact ⟨a, mem_bools a, b, mem_bools b, c, by cases c <;> simp, d, mem_bools d, e, mem_bools e, f, mem_bools f,
    g, mem_bools g, h, mem_bools h, i, mem_bools i, rfl⟩

theorem mem_allReceipts (r : Receipt) : r ∈ allReceipts := by
  cases r with
  | absent => simp [allReceipts]
  | found f =>
    obtain ⟨w, r, p, b, s⟩ := f
    simp only [allReceipts, allFound, List.mem_cons, List.mem_flatMap, List.mem_map]
    exact .inr ⟨_, ⟨w, mem_bools w, r, mem_bools r, p, mem_bools p, b, by cases b <;> simp, s,
      mem_allRelease s, rfl⟩, rfl⟩

theorem mem_allOccs (o : Occ) : o ∈ allOccs := by
  obtain ⟨w, r⟩ := o
  simp only [allOccs, List.mem_flatMap, List.mem_map]
  exact ⟨r, mem_bools r, w, by cases w with | none => simp | some s => cases s <;> simp, rfl⟩

theorem mem_allFinal (d : StepReuse.Decision) (g u : Bool) : (d, g, u) ∈ allFinal := by
  simp only [allFinal, List.mem_flatMap, List.mem_map]
  refine ⟨d, ?_, g, mem_bools g, u, mem_bools u, rfl⟩
  cases d with
  | reuse => simp
  | run w => cases w <;> simp

/-- Whatever certificates a run has, the answer of the G8 step stands in the table. -/
theorem g8Status_in_table (canceled : Bool) (runs : List G8Run) :
    ∃ s, (canceled, s) ∈ allG8Steps ∧ g8Status canceled runs = g8Status canceled s := by
  refine ⟨allG8.filter (fun g => decide (g ∈ runs)), ?_, g8Status_congr canceled fun g => ?_⟩
  · simp only [allG8Steps, List.mem_flatMap, List.mem_map]
    exact ⟨canceled, mem_bools _, _, filter_mem_subsets _ _, rfl⟩
  · simp [mem_allG8]

/-- Whatever steps a run has, its exit code stands in the table. -/
theorem exitCode_in_table (os : List Occ) : ∃ s ∈ allSets, exitCode os = exitCode s :=
  ⟨allOccs.filter (fun o => decide (o ∈ os)), filter_mem_subsets _ _, exitCode_congr fun o => by simp [mem_allOccs]⟩

/-! ## 10. The table -/

def bit (b : Bool) : String := if b then "1" else "0"

def Result.name : Result → String
  | .missing => "missing" | .unreadable => "unreadable" | .notObject => "not-object" | .noPin => "no-pin"
  | .read => "read"

def Cert.name : Cert → String
  | .notBuilt => "not-built" | .notSigned => "not-signed" | .written => "written"

def Exit.name : Exit → String
  | .zero => "0" | .one => "1" | .other => "other"

def Count.name : Count → String
  | .none => "0" | .one => "1" | .several => "2+"

def Body.name : Body → String
  | .unreadable => "unreadable" | .notObject => "not-object" | .release => "true" | .noRelease => "false"
  | .unsaid => "unsaid"

def ReleaseReason.name : ReleaseReason → String
  | .noSigners => "no-signers" | .notPlain => "not-plain" | .lines => "lines" | .space => "namespace" | .pin => "pin"
  | .signature => "signature" | .principal => "principal" | .key => "key" | .named => "named"

def Finding.name : Finding → String
  | .noReceipt => "no-receipt" | .problems => "problems" | .noReport => "no-report" | .unreadable => "unreadable"
  | .notObject => "not-object" | .release why => "release-" ++ why.name

def Occ.name (o : Occ) : String := (if o.record then "r:" else "") ++ o.word.elim "?" Status.name

def entryName : StepReuse.Entry → String
  | .absent => "absent" | .unreadable => "unreadable" | .read => "read"

def signatureName : StepReuse.Signature → String
  | .valid => "valid" | .missing => "missing" | .invalid => "invalid" | .notAllowed => "not-allowed"

def verdictName : StepReuse.Verdict → String
  | .pass => "PASS" | .fail => "FAIL" | .error => "ERROR" | .timeout => "TIMEOUT" | .reused => "REUSED"
  | .other => "other"

def words (l : List String) : String := " ".intercalate l

/-- A selection, `-` if it is empty. -/
def setText (l : List String) : String := if l.isEmpty then "-" else words l

def G8Run.text (g : G8Run) : String := bit g.stopped ++ bit g.zero ++ bit g.waived

def CertFacts.text (c : CertFacts) : String :=
  words [c.result.name, c.cert.name, bit c.g8.stopped, bit c.g8.zero, bit c.g8.waived]

def StepFacts.text : StepFacts → String
  | .noTool => "no-tool" | .buildFailed => "build-failed" | .canceled => "canceled" | .noMark => "no-mark"
  | .noStart => "no-start" | .crashed => "crashed"
  | .ran f => words ["ran", bit f.stopped, f.exit.name, bit f.reusedLine, bit f.tool, f.cert.text]

def ReleaseFacts.text (r : ReleaseFacts) : String :=
  words [bit r.signers, bit r.plain, r.lines.name, bit r.space, bit r.pin, bit r.signature, bit r.principal, bit r.key,
    bit r.named]

def Receipt.text : Receipt → String
  | .absent => "absent"
  | .found f => words ["found", bit f.wanted, bit f.report, bit f.problems, f.body.name, f.signer.text]

def modeText : Mode → String
  | .cold => "cold" | .warm => "warm"

def reuseText (f : StepReuse.Facts) : String :=
  words [modeText f.mode, bit f.listed, bit f.signer, bit f.inputs, entryName f.entry, signatureName f.signature,
    bit f.names, bit f.key, verdictName f.verdict, bit f.recordOnly, bit f.evidence, bit f.doubt]

def receiptAnswer (r : Receipt) : String :=
  if acceptReceipt r then "ACCEPT" else "REFUSE " ++ ",".intercalate ((receiptFindings r).map Finding.name)

/-- One decision with all its inputs. `fields` names what stands in a line, in order; each line is
`<input> -> <answer>`. -/
structure Block where
  name : String
  fields : String
  lines : List String

def line (input answer : String) : String := input ++ " -> " ++ answer

def stepBlock : Block where
  name := "step"
  fields := "kind start stopped exit reused-line tool-step result certificate g8-stopped g8-zero waived-line"
  lines := allSteps.map fun p =>
    line (words [if p.1 then "record" else "decide", p.2.text]) (stepStatus p.1 p.2).name

def restoredBlock : Block where
  name := "restored"
  fields := "source-named result certificate g8-stopped g8-zero waived-line"
  lines := allRestored.map fun p =>
    line (words [bit p.1, p.2.text]) (if restoredAccepts p.1 p.2 then "accept" else "refuse")

def g8Block : Block where
  name := "g8"
  fields := "canceled {g8-stopped,g8-zero,waived-line of each kind of G8 run that occurs}"
  lines := allG8Steps.map fun p => line (words [bit p.1, setText (p.2.map G8Run.text)]) (g8Status p.1 p.2).name

def receiptBlock : Block where
  name := "receipt"
  fields := "receipt report-wanted report-there problems release-field signers-file plain-lines release-lines " ++
    "namespace pin signature principal key-in-signature signer-field"
  lines := allReceipts.map fun r => line r.text (receiptAnswer r)

def exitBlock : Block where
  name := "exit"
  fields := "{verdicts that occur, r: record-only, ?: no verdict}"
  lines := allSets.map fun s => line (setText (s.map Occ.name)) (toString (exitCode s))

def reuseBlock : Block where
  name := "reuse"
  fields := "mode listed signer inputs entry signature names key verdict record-only evidence doubt"
  lines := StepReuse.allFacts.map fun f => line (reuseText f) (StepReuse.decideReuse f).name

def finalBlock : Block where
  name := "final"
  fields := "decision g8-accepts unchanged"
  lines := allFinal.map fun p =>
    line (words [p.1.name, bit p.2.1, bit p.2.2]) ((StepReuse.finalStatus p.1 p.2.1 p.2.2).elim "RUN" Status.name)

def blocks : List Block := [stepBlock, restoredBlock, g8Block, receiptBlock, exitBlock, reuseBlock, finalBlock]

/-! How many lines each block has. -/

theorem length_allG8 : allG8.length = 8 := rfl
theorem length_allCerts : allCerts.length = 120 := rfl

theorem stepBlock_count : stepBlock.lines.length = 5772 := by
  have h : allRuns.length = 2880 := by
    unfold allRuns
    rw [length_flatMap_const _ _ 1440 fun s => ?_]; · rfl
    rw [length_flatMap_const _ _ 480 fun e => ?_]; · rfl
    rw [length_flatMap_const _ _ 240 fun r => ?_]; · rfl
    rw [length_flatMap_const _ _ 120 fun t => by rw [List.length_map]; rfl]; rfl
  have hf : allStepFacts.length = 2886 := by simp [allStepFacts, h]
  simp only [stepBlock, allSteps, List.length_map]
  rw [length_flatMap_const _ _ 2886 fun r => by rw [List.length_map, hf]]; rfl

theorem restoredBlock_count : restoredBlock.lines.length = 240 := by
  simp only [restoredBlock, allRestored, List.length_map]
  rw [length_flatMap_const _ _ 120 fun n => by rw [List.length_map]; rfl]; rfl

theorem g8Block_count : g8Block.lines.length = 512 := by
  simp only [g8Block, allG8Steps, List.length_map]
  rw [length_flatMap_const _ _ 256 fun c => by rw [List.length_map, length_subsets, length_allG8]]; rfl

theorem length_allRelease : allRelease.length = 768 := by
  unfold allRelease
  rw [length_flatMap_const _ _ 384 fun a => ?_]; · rfl
  rw [length_flatMap_const _ _ 192 fun b => ?_]; · rfl
  rw [length_flatMap_const _ _ 64 fun c => rfl]; rfl

theorem receiptBlock_count : receiptBlock.lines.length = 30721 := by
  have h : allFound.length = 30720 := by
    unfold allFound
    rw [length_flatMap_const _ _ 15360 fun w => ?_]; · rfl
    rw [length_flatMap_const _ _ 7680 fun r => ?_]; · rfl
    rw [length_flatMap_const _ _ 3840 fun p => ?_]; · rfl
    rw [length_flatMap_const _ _ 768 fun b => by rw [List.length_map, length_allRelease]]; rfl
  simp [receiptBlock, allReceipts, h]

theorem exitBlock_count : exitBlock.lines.length = 16384 := by
  simp only [exitBlock, allSets, List.length_map, length_subsets]; rfl

theorem reuseBlock_count : reuseBlock.lines.length = 36864 := by
  simp only [reuseBlock, List.length_map]
  unfold StepReuse.allFacts
  rw [length_flatMap_const _ _ 18432 fun m => ?_]; · rfl
  rw [length_flatMap_const _ _ 9216 fun l => ?_]; · rfl
  rw [length_flatMap_const _ _ 4608 fun s => ?_]; · rfl
  rw [length_flatMap_const _ _ 2304 fun i => ?_]; · rfl
  rw [length_flatMap_const _ _ 768 fun e => ?_]; · rfl
  rw [length_flatMap_const _ _ 192 fun g => ?_]; · rfl
  rfl

theorem finalBlock_count : finalBlock.lines.length = 52 := rfl

theorem block_counts : blocks.map (fun b => (b.name, b.lines.length)) =
    [("step", 5772), ("restored", 240), ("g8", 512), ("receipt", 30721), ("exit", 16384), ("reuse", 36864),
     ("final", 52)] := by
  simp only [blocks, List.map_cons, List.map_nil, stepBlock_count, restoredBlock_count, g8Block_count,
    receiptBlock_count, exitBlock_count, reuseBlock_count, finalBlock_count]
  rfl

/-- The table without its last line: a title, then for each block `BLOCK <name> <count>`, `FIELDS <names>` and its
lines. -/
def tableBody : List String :=
  "custodes-policy decision-table/1" :: blocks.flatMap fun b =>
    s!"BLOCK {b.name} {b.lines.length}" :: ("FIELDS " ++ b.fields) :: b.lines

/-- The last line: what a hash of the table is taken over. A table cut short does not have it. -/
def tableEnd (body : List String) : String :=
  s!"HASH-INPUT the {body.length} lines above, UTF-8, each with its line feed: " ++
    s!"{body.foldl (fun n l => n + l.utf8ByteSize + 1) 0} bytes"

/-- The lines `custodes-policy --decision-table` prints. -/
def tableLines : List String := tableBody ++ [tableEnd tableBody]

end Custodes.Policy.StepStatus
