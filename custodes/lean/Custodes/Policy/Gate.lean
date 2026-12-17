/-!
# The release decision (v0.1.8, mechanism 4)

The function that decides whether a run may be released, with its properties proved. It replaces the
spike `docs/plans/v018_spikes/GatePolicy.lean` (namespace `Policy`), which also records why: the runner as
shipped counted a WAIVED step with PASS, had no list of required gates, and accepted a run in which every
gate was skipped (discrepancies D1 to D4 of the v0.1.8 plan).

The compiled program `custodes-policy` (`Custodes.Policy.Main`) runs `judge` and `runCode` on a run report,
so the functions these theorems are about are the code that decides (decision 7 of 16 December 2026).

Lean core only. Expected axioms: none beyond propext, Classical.choice, Quot.sound.
-/

namespace Custodes.Policy

/-- A step or gate verdict, as the runner spells them (`Status` in `python/custodes_cert/runner.py`).
`reused` (speed item 3, attack A27) is a verdict taken from a reuse receipt instead of a run: its own status,
distinct from PASS, as WAIVED is. -/
inductive Status where
  | pass | fail | skip | error | waived | reused
  deriving DecidableEq, Repr

def Status.name : Status → String
  | .pass => "PASS"
  | .fail => "FAIL"
  | .skip => "SKIP"
  | .error => "ERROR"
  | .waived => "WAIVED"
  | .reused => "REUSED"

/-- The runner's spelling, and nothing else: an unknown word is not a verdict. -/
def Status.ofName? : String → Option Status
  | "PASS" => some .pass
  | "FAIL" => some .fail
  | "SKIP" => some .skip
  | "ERROR" => some .error
  | "WAIVED" => some .waived
  | "REUSED" => some .reused
  | _ => none

theorem Status.ofName?_name (s : Status) : Status.ofName? s.name = some s := by
  cases s <;> rfl

/-- The reason a refusal prints for a verdict: its name, and for REUSED why it cannot release. -/
def Status.reason : Status → String
  | .reused => "REUSED (REUSED is not PASS)"
  | s => s.name

/-- REUSED is not PASS: not the same verdict, and not spelled the same. -/
theorem reused_ne_pass : Status.reused ≠ Status.pass := by decide

theorem reused_name_ne_pass : Status.reused.name ≠ Status.pass.name := by decide

/-! ## 1. The release policy over the nine gates -/

/-- The nine release gates. -/
inductive Gate where
  | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8
  deriving DecidableEq, Repr

/-- The runner's step id of each gate. -/
def Gate.id : Gate → String
  | .g0 => "g0" | .g1 => "g1" | .g2 => "g2" | .g3 => "g3" | .g4 => "g4"
  | .g5 => "g5" | .g6 => "g6" | .g7 => "g7" | .g8 => "g8"

def allGates : List Gate := [.g0, .g1, .g2, .g3, .g4, .g5, .g6, .g7, .g8]

theorem mem_allGates (g : Gate) : g ∈ allGates := by
  cases g <;> simp [allGates]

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

/-- REUSED never counts as PASS. -/
theorem isPass_reused : isPass (some .reused) = false := rfl

/-- A required gate whose verdict is REUSED refuses (A27). -/
theorem reused_refuses {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hr : r g = some .reused) : release required r = false := by
  cases h : release required r with
  | false => rfl
  | true =>
    have := ((release_iff required r).mp h).2 g hg
    rw [hr] at this; cases this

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
    exact h.2 g (mem_allGates g)
  · intro h
    exact ⟨by simp [allGates], fun g _ => h g⟩

/-! ## 2. The exit code of a run (decision 5: a run with waivers exits 4, never 0) -/

def isBad : Status → Bool
  | .fail => true
  | .error => true
  | _ => false

def isWaived : Status → Bool
  | .waived => true
  | _ => false

def isSkip : Status → Bool
  | .skip => true
  | _ => false

def isReused : Status → Bool
  | .reused => true
  | _ => false

/-- 1 if any step failed or erred, else 4 if any step passed only with waivers, else 3 if any step was
skipped, else 5 if any step's verdict was reused rather than run, else 0. `python/custodes_cert/runner.py`
(`_exit_code`) must agree; `custodes-policy` prints this value so the runner can check that it does on every
release run. -/
def runCode (os : List Status) : Nat :=
  if os.any isBad then 1 else if os.any isWaived then 4 else if os.any isSkip then 3
  else if os.any isReused then 5 else 0

/-- Exit 0 means exactly: every step PASS. -/
theorem runCode_eq_zero_iff (os : List Status) : runCode os = 0 ↔ ∀ s ∈ os, s = .pass := by
  unfold runCode
  constructor
  · intro h s hs
    by_cases hb : os.any isBad = true
    · simp [hb] at h
    · by_cases hw : os.any isWaived = true
      · simp [hb, hw] at h
      · by_cases hk : os.any isSkip = true
        · simp [hb, hw, hk] at h
        · by_cases hr : os.any isReused = true
          · simp [hb, hw, hk, hr] at h
          · simp only [Bool.not_eq_true, List.any_eq_false] at hb hw hk hr
            have h1 := hb s hs
            have h2 := hw s hs
            have h3 := hk s hs
            have h4 := hr s hs
            cases s <;> simp [isBad, isWaived, isSkip, isReused] at h1 h2 h3 h4 ⊢
  · intro h
    have e : ∀ f : Status → Bool, f .pass = false → os.any f = false := by
      intro f hf
      rw [List.any_eq_false]
      intro s hs
      rw [h s hs]
      simp [hf]
    simp [e isBad rfl, e isWaived rfl, e isSkip rfl, e isReused rfl]

/-- A REUSED step never exits 0. -/
theorem reused_never_zero {os : List Status} (hr : Status.reused ∈ os) : runCode os ≠ 0 := by
  intro h
  cases (runCode_eq_zero_iff os).mp h _ hr

/-- A WAIVED step never exits 0 (D1). -/
theorem waived_never_zero {os : List Status} (hw : Status.waived ∈ os) : runCode os ≠ 0 := by
  intro h
  cases (runCode_eq_zero_iff os).mp h _ hw

/-- With no failure, a WAIVED step exits 4, whatever was skipped. -/
theorem runCode_waived {os : List Status} (hb : os.any isBad = false) (hw : Status.waived ∈ os) :
    runCode os = 4 := by
  have : os.any isWaived = true := List.any_eq_true.mpr ⟨_, hw, rfl⟩
  simp [runCode, hb, this]

/-! ## 3. The decision on a run report -/

/-- A run report as the program reads it: (step id, verdict), in report order. -/
abbrev Steps := List (String × Status)

/-- The verdict of a gate in a report: the first step with the gate's id; `none` if there is none. -/
def lookup (steps : Steps) (g : Gate) : Option Status :=
  (steps.find? (fun p => p.1 == g.id)).map Prod.snd

inductive Decision where
  | release
  | refuse (step : String) (reason : String)
  deriving DecidableEq, Repr

/-- The first required gate that is not PASS, with its verdict, or `absent`. -/
def firstGateProblem (steps : Steps) : List Gate → Option (String × String)
  | [] => none
  | g :: gs =>
    match lookup steps g with
    | some .pass => firstGateProblem steps gs
    | none => some (g.id, "absent")
    | some s => some (g.id, s.reason)

/-- The first step of the report, gate or not, that is not PASS. -/
def firstStepProblem : Steps → Option (String × String)
  | [] => none
  | (n, s) :: rest => if s = .pass then firstStepProblem rest else some (n, s.reason)

/-- RELEASE, or REFUSE naming the first gate (in order G0 to G8), then the first other step, that blocks it. -/
def judge (steps : Steps) : Decision :=
  match firstGateProblem steps allGates with
  | some (n, why) => .refuse n why
  | none =>
    match firstStepProblem steps with
    | some (n, why) => .refuse n why
    | none => .release

theorem firstGateProblem_eq_none_iff (steps : Steps) (gs : List Gate) :
    firstGateProblem steps gs = none ↔ ∀ g ∈ gs, lookup steps g = some .pass := by
  induction gs with
  | nil => simp [firstGateProblem]
  | cons g gs ih =>
    simp only [firstGateProblem, List.forall_mem_cons]
    cases lookup steps g with
    | none => simp
    | some s => cases s <;> simp [ih]

theorem firstStepProblem_eq_none_iff (steps : Steps) :
    firstStepProblem steps = none ↔ ∀ p ∈ steps, p.2 = .pass := by
  induction steps with
  | nil => simp [firstStepProblem]
  | cons p rest ih =>
    obtain ⟨n, s⟩ := p
    simp only [List.forall_mem_cons]
    by_cases hs : s = .pass
    · simp [firstStepProblem, hs, ih]
    · simp [firstStepProblem, hs]

/-- RELEASE exactly when all nine gates are present and PASS and every step of the report is PASS. -/
theorem judge_eq_release_iff (steps : Steps) :
    judge steps = .release ↔
      (∀ g ∈ allGates, lookup steps g = some .pass) ∧ ∀ p ∈ steps, p.2 = .pass := by
  rw [← firstGateProblem_eq_none_iff, ← firstStepProblem_eq_none_iff]
  unfold judge
  cases firstGateProblem steps allGates with
  | some q =>
    obtain ⟨n, why⟩ := q
    simp
  | none =>
    cases firstStepProblem steps with
    | some q =>
      obtain ⟨n, why⟩ := q
      simp
    | none => simp

/-- A released report satisfies the gate policy of section 1. -/
theorem judge_release_releaseAll {steps : Steps} (h : judge steps = .release) :
    releaseAll (lookup steps) = true :=
  (releaseAll_iff _).mpr fun g => ((judge_eq_release_iff steps).mp h).1 g (mem_allGates g)

/-- A released report exits 0: the decision and the exit code cannot disagree that way. -/
theorem judge_release_runCode {steps : Steps} (h : judge steps = .release) :
    runCode (steps.map Prod.snd) = 0 := by
  rw [runCode_eq_zero_iff]
  intro s hs
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hs
  exact ((judge_eq_release_iff steps).mp h).2 p hp

/-- Any WAIVED step, gate or not, refuses a release. -/
theorem waived_step_refuses {steps : Steps} {n : String} (hm : (n, Status.waived) ∈ steps) :
    judge steps ≠ .release := by
  intro h
  cases ((judge_eq_release_iff steps).mp h).2 _ hm

/-- Any REUSED step, gate or not, refuses a release: a release run is always cold (A27, A30). -/
theorem reused_step_refuses {steps : Steps} {n : String} (hm : (n, Status.reused) ∈ steps) :
    judge steps ≠ .release := by
  intro h
  cases ((judge_eq_release_iff steps).mp h).2 _ hm

/-- A gate absent from the report refuses a release. -/
theorem absent_gate_refuses {steps : Steps} {g : Gate} (hm : lookup steps g = none) :
    judge steps ≠ .release := by
  intro h
  have := ((judge_eq_release_iff steps).mp h).1 g (mem_allGates g)
  rw [hm] at this
  cases this

/-- The empty report refuses: there is nothing to release. -/
theorem empty_report_refuses : judge [] ≠ .release :=
  absent_gate_refuses (g := .g0) rfl

end Custodes.Policy
