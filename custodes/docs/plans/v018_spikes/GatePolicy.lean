/-!
# Gate decision policy (v0.1.8 spike)

Two things are modelled here, side by side, so that the difference between them is a theorem rather
than a remark:

1. `Runner`: the release rule the shipped code actually applies today, transcribed from
   `python/custodes_cert/runner.py` (`_exit_code`, lines 814-819) and `run_gates.py` (`main`, lines 80-98).
2. `Policy`: the rule the v0.1.8 plan states (fail closed; WAIVED never counts as PASS; a missing gate
   refuses), as a decision function over the nine release gates G0..G8, with its properties proved.

Lean core only (no Mathlib). Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace F2prep.GatePolicy

/-- A step or gate verdict, as `runner.py` spells them (`Status = Literal["PASS", "FAIL", "SKIP",
"ERROR", "WAIVED"]`, runner.py:55). -/
inductive Status where
  | pass | fail | skip | error | waived
  deriving DecidableEq, Repr

/-! ## 1. The runner as shipped -/

namespace Runner

def isBad : Status → Bool
  | .fail => true
  | .error => true
  | _ => false

def isSkip : Status → Bool
  | .skip => true
  | _ => false

/-- runner.py:814-819, verbatim in structure:
`1` if any FAIL or ERROR, else `3` if any SKIP, else `0`. -/
def exitCode (os : List Status) : Nat :=
  if os.any isBad then 1 else if os.any isSkip then 3 else 0

/-- What `exitCode = 0` actually admits. -/
def ok (s : Status) : Prop := s = .pass ∨ s = .waived

theorem exitCode_eq_zero_iff (os : List Status) :
    exitCode os = 0 ↔ ∀ s ∈ os, ok s := by
  unfold exitCode
  constructor
  · intro h s hs
    by_cases hb : os.any isBad = true
    · simp [hb] at h
    · by_cases hk : os.any isSkip = true
      · simp [hb, hk] at h
      · simp only [Bool.not_eq_true, List.any_eq_false] at hb hk
        have h1 := hb s hs
        have h2 := hk s hs
        cases s <;> simp [isBad, isSkip, ok] at h1 h2 ⊢
  · intro h
    have hb : os.any isBad = false := by
      rw [List.any_eq_false]
      intro s hs
      rcases h s hs with rfl | rfl <;> simp [isBad]
    have hk : os.any isSkip = false := by
      rw [List.any_eq_false]
      intro s hs
      rcases h s hs with rfl | rfl <;> simp [isSkip]
    simp [hb, hk]

/-- DISCREPANCY 1: the runner exits 0 on a WAIVED step. A WAIVED verdict is counted with PASS for the
exit code (runner.py:814-819 never mentions WAIVED). Only `--no-waivers` prevents it, and it does so
upstream: G8 then turns each waived violation into a FAIL (gates/g8_scope.py:324-325). -/
theorem runner_releases_with_waiver : exitCode [.pass, .waived] = 0 := by decide

/-- DISCREPANCY 2: the runner has no list of required gates. A run that selected only some steps
(here: none of the gate steps but one) exits 0; report.md only gains a note that G0 was not selected
(runner.py:848-852). -/
theorem runner_releases_without_g0 :
    let report : List (String × Status) := [("g1", .pass)]
    exitCode (report.map Prod.snd) = 0 ∧ "g0" ∉ report.map Prod.fst := by
  decide

/-- `os'` arises from `os` by changing some verdicts that were PASS (and only those). -/
inductive Degrade : List Status → List Status → Prop
  | nil : Degrade [] []
  | keep {a os os'} : Degrade os os' → Degrade (a :: os) (a :: os')
  | fromPass {b os os'} : Degrade os os' → Degrade (.pass :: os) (b :: os')

theorem Degrade.ok_back {os os' : List Status} (d : Degrade os os')
    (h : ∀ s ∈ os', ok s) : ∀ s ∈ os, ok s := by
  induction d with
  | nil => intro s hs; cases hs
  | keep d ih =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | hs
    · exact h _ (List.mem_cons_self ..)
    · exact ih (fun t ht => h t (List.mem_cons_of_mem _ ht)) s hs
  | fromPass d ih =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | hs
    · exact Or.inl rfl
    · exact ih (fun t ht => h t (List.mem_cons_of_mem _ ht)) s hs

/-- Monotonicity of the runner (it does hold): changing verdicts away from PASS never turns a
non-zero exit into 0. -/
theorem runner_monotone {os os' : List Status} (d : Degrade os os')
    (h : exitCode os ≠ 0) : exitCode os' ≠ 0 := by
  intro h'
  exact h ((exitCode_eq_zero_iff os).mpr
    (d.ok_back ((exitCode_eq_zero_iff os').mp h')))

/-- On a report with no WAIVED verdict, the runner's exit 0 means exactly "every step PASS". This is
the condition under which runner and the proposed policy agree (given that every required gate is
present in the report). -/
theorem runner_zero_iff_all_pass_of_no_waiver (os : List Status) (hw : Status.waived ∉ os) :
    exitCode os = 0 ↔ ∀ s ∈ os, s = .pass := by
  rw [exitCode_eq_zero_iff]
  constructor
  · intro h s hs
    rcases h s hs with h1 | h1
    · exact h1
    · subst h1; exact absurd hs hw
  · intro h s hs
    exact Or.inl (h s hs)

/-- run_gates.py:85-98. A row is (verdict, exit code); an undeclared gate and a G8 with no
certificates are SKIP rows with code 0, and the run is OK iff every code is 0. -/
def runGatesOk (codes : List Nat) : Bool := codes.all (· == 0)

/-- DISCREPANCY 3: run_gates.py accepts a run in which every gate is SKIP (code 0), and G8 exits 0
on waived violations without `--no-waivers`, which run_gates.py never passes (run_gates.py:62-63). -/
theorem runGates_accepts_all_skipped : runGatesOk [0, 0, 0, 0, 0, 0, 0, 0, 0] = true := by decide

end Runner

/-! ## 2. The proposed policy -/

namespace Policy

/-- The nine release gates. -/
inductive Gate where
  | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8
  deriving DecidableEq, Repr

def allGates : List Gate := [.g0, .g1, .g2, .g3, .g4, .g5, .g6, .g7, .g8]

/-- A report: the verdict each gate produced, `none` if the gate did not run or its result is absent. -/
abbrev Report := Gate → Option Status

def isPass : Option Status → Bool
  | some .pass => true
  | _ => false

theorem isPass_iff (o : Option Status) : isPass o = true ↔ o = some .pass := by
  cases o with
  | none => simp [isPass]
  | some s => cases s <;> simp [isPass]

/-- Release iff the required list is non-empty and every required gate is present and PASS. -/
def release (required : List Gate) (r : Report) : Bool :=
  !required.isEmpty && required.all (fun g => isPass (r g))

theorem release_iff (required : List Gate) (r : Report) :
    release required r = true ↔ required ≠ [] ∧ ∀ g ∈ required, r g = some .pass := by
  unfold release
  cases required with
  | nil => simp
  | cons g gs =>
    simp only [List.isEmpty_cons, Bool.not_false, Bool.true_and, List.all_eq_true, isPass_iff]
    simp

/-- Fail closed: nothing required, nothing released. -/
theorem empty_refuses (r : Report) : release [] r = false := by
  simp [release]

/-- A missing required gate refuses. -/
theorem missing_refuses {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hm : r g = none) : release required r = false := by
  cases h : release required r with
  | false => rfl
  | true =>
    have := ((release_iff required r).mp h).2 g hg
    rw [hm] at this; cases this

/-- A WAIVED verdict never counts as PASS. -/
theorem waived_refuses {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hw : r g = some .waived) : release required r = false := by
  cases h : release required r with
  | false => rfl
  | true =>
    have := ((release_iff required r).mp h).2 g hg
    rw [hw] at this; cases this

/-- More generally: any required gate whose verdict is not PASS refuses. -/
theorem nonpass_refuses {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hn : r g ≠ some .pass) : release required r = false := by
  cases h : release required r with
  | false => rfl
  | true => exact absurd (((release_iff required r).mp h).2 g hg) hn

/-- `r'` is no better than `r`: wherever `r'` says PASS, so does `r`. -/
def NoBetter (r' r : Report) : Prop := ∀ g, r' g = some .pass → r g = some .pass

/-- Monotonicity: release is preserved upward, so refusal is preserved downward. -/
theorem release_mono {required : List Gate} {r r' : Report} (hle : NoBetter r' r)
    (h : release required r' = true) : release required r = true := by
  rw [release_iff] at h ⊢
  exact ⟨h.1, fun g hg => hle g (h.2 g hg)⟩

def update (r : Report) (g : Gate) (v : Option Status) : Report :=
  fun g' => if g' = g then v else r g'

/-- Changing one verdict away from PASS (to anything, including WAIVED or absent) cannot turn a
refusal into a release. -/
theorem change_cannot_release {required : List Gate} {r : Report} (g : Gate) (v : Option Status)
    (hv : v ≠ some .pass) (h : release required r = false) :
    release required (update r g v) = false := by
  cases h' : release required (update r g v) with
  | false => rfl
  | true =>
    have hle : NoBetter (update r g v) r := by
      intro g' hp
      unfold update at hp
      by_cases e : g' = g
      · simp only [e, ite_true] at hp; exact absurd hp hv
      · simp only [e, ite_false] at hp; exact hp
    rw [release_mono hle h'] at h; cases h

/-- The release policy proper: all nine gates required. -/
def releaseAll (r : Report) : Bool := release allGates r

theorem releaseAll_iff (r : Report) : releaseAll r = true ↔ ∀ g, r g = some .pass := by
  unfold releaseAll
  rw [release_iff]
  constructor
  · intro h g
    exact h.2 g (by cases g <;> simp [allGates])
  · intro h
    exact ⟨by simp [allGates], fun g _ => h g⟩

end Policy

end F2prep.GatePolicy

#print axioms F2prep.GatePolicy.Runner.exitCode_eq_zero_iff
#print axioms F2prep.GatePolicy.Runner.runner_monotone
#print axioms F2prep.GatePolicy.Runner.runner_releases_with_waiver
#print axioms F2prep.GatePolicy.Runner.runner_releases_without_g0
#print axioms F2prep.GatePolicy.Runner.runGates_accepts_all_skipped
#print axioms F2prep.GatePolicy.Policy.release_iff
#print axioms F2prep.GatePolicy.Policy.missing_refuses
#print axioms F2prep.GatePolicy.Policy.waived_refuses
#print axioms F2prep.GatePolicy.Policy.change_cannot_release
#print axioms F2prep.GatePolicy.Policy.releaseAll_iff
