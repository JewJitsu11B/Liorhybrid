/-!
# The release decision (v0.1.8, mechanism 4)

The function that decides whether a run may be released, with its properties proved. It replaces the
spike `docs/plans/v018_spikes/GatePolicy.lean` (namespace `Policy`), which also records why: the runner as
shipped counted a WAIVED step with PASS, had no list of required gates, and accepted a run in which every
gate was skipped (discrepancies D1 to D4 of the v0.1.8 plan).

The compiled program `custodes-policy` (`Custodes.Policy.Main`) runs `judgeK` and `runCodeK` on a run report,
so the functions these theorems are about are the code that decides (decision 7 of 16 December 2026).

Run mode (A30 as amended, owner's ruling of 18 December 2026, confirmed 19 December 2026: "Reuse signed
receipts. I'll do cold on v0.2."). A release run is warm by default: a REUSED step, whose verdict was taken from
a verified signed receipt or ledger entry, satisfies its gate exactly as PASS does for the release decision. It
is still reported as REUSED, never relabeled PASS (A27), and the exit code still tells it apart (5). A cold run
(the release command's `--cold`, for v0.2) refuses any REUSED step, as before the amendment. WAIVED, SKIP, FAIL,
ERROR and an absent gate refuse in both modes.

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

/-- The reason a refusal prints for a verdict: its name, and for REUSED why it cannot release (a cold run). -/
def Status.reason : Status → String
  | .reused => "REUSED (REUSED is not PASS)"
  | s => s.name

/-- REUSED is not PASS: not the same verdict, and not spelled the same. -/
theorem reused_ne_pass : Status.reused ≠ Status.pass := by decide

theorem reused_name_ne_pass : Status.reused.name ≠ Status.pass.name := by decide

/-- The run mode: `cold` reuses nothing (the release command's `--cold`, G0); `warm` is a release run that may
count a verdict reused from a verified signed receipt (A30 as amended). A report that does not say reads as cold
(`Main.lean`), so an old report fails closed. -/
inductive Mode where
  | cold | warm
  deriving DecidableEq, Repr

/-- Whether a verdict satisfies a gate in a mode: PASS in both modes, REUSED in a warm run only. -/
def okIn (m : Mode) (s : Status) : Bool :=
  match m, s with
  | _, .pass => true
  | .warm, .reused => true
  | _, _ => false

theorem okIn_pass (m : Mode) : okIn m .pass = true := by cases m <;> rfl
theorem okIn_waived (m : Mode) : okIn m .waived = false := by cases m <;> rfl
theorem okIn_skip (m : Mode) : okIn m .skip = false := by cases m <;> rfl
theorem okIn_fail (m : Mode) : okIn m .fail = false := by cases m <;> rfl
theorem okIn_error (m : Mode) : okIn m .error = false := by cases m <;> rfl
theorem okIn_cold_reused : okIn .cold .reused = false := rfl
theorem okIn_warm_reused : okIn .warm .reused = true := rfl

theorem okIn_cold (s : Status) : okIn .cold s = true ↔ s = .pass := by
  cases s <;> decide

theorem okIn_warm (s : Status) : okIn .warm s = true ↔ s = .pass ∨ s = .reused := by
  cases s <;> decide

/-- Whatever a cold run accepts, a warm run accepts: warm only adds REUSED. -/
theorem okIn_cold_warm {s : Status} (h : okIn .cold s = true) : okIn .warm s = true := by
  cases s <;> first | rfl | exact absurd h (by decide)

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

/-- Whether a gate's verdict satisfies it in a mode; an absent verdict never does. -/
def isOk (m : Mode) : Option Status → Bool
  | some s => okIn m s
  | none => false

theorem isOk_cold (o : Option Status) : isOk .cold o = isPass o := by
  cases o with
  | none => rfl
  | some s => cases s <;> rfl

theorem isOk_cold_iff (o : Option Status) : isOk .cold o = true ↔ o = some .pass := by
  rw [isOk_cold, isPass_iff]

theorem isOk_warm_iff (o : Option Status) : isOk .warm o = true ↔ o = some .pass ∨ o = some .reused := by
  cases o with
  | none => decide
  | some s => cases s <;> decide

/-- Release iff the required list is non-empty and every required gate is present and satisfied in the mode. -/
def release (m : Mode) (required : List Gate) (r : Report) : Bool :=
  !required.isEmpty && required.all (fun g => isOk m (r g))

theorem release_iff (m : Mode) (required : List Gate) (r : Report) :
    release m required r = true ↔ required ≠ [] ∧ ∀ g ∈ required, isOk m (r g) = true := by
  unfold release
  cases required with
  | nil => simp
  | cons g gs =>
    simp only [List.isEmpty_cons, Bool.not_false, Bool.true_and, List.all_eq_true]
    simp

/-- Cold: every required gate present and PASS (the policy before the amendment). -/
theorem release_cold_iff (required : List Gate) (r : Report) :
    release .cold required r = true ↔ required ≠ [] ∧ ∀ g ∈ required, r g = some .pass := by
  simp only [release_iff, isOk_cold_iff]

/-- Warm: every required gate present and PASS or REUSED. -/
theorem release_warm_iff (required : List Gate) (r : Report) :
    release .warm required r = true ↔
      required ≠ [] ∧ ∀ g ∈ required, r g = some .pass ∨ r g = some .reused := by
  simp only [release_iff, isOk_warm_iff]

/-- Fail closed: nothing required, nothing released, in either mode. -/
theorem empty_refuses (m : Mode) (r : Report) : release m [] r = false := by
  simp [release]

/-- Any required gate whose verdict does not satisfy it in the mode refuses. -/
theorem nonok_refuses (m : Mode) {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hn : isOk m (r g) = false) : release m required r = false := by
  cases h : release m required r with
  | false => rfl
  | true =>
    have := ((release_iff m required r).mp h).2 g hg
    rw [hn] at this; cases this

/-- A missing required gate refuses, in either mode. -/
theorem missing_refuses (m : Mode) {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hm : r g = none) : release m required r = false :=
  nonok_refuses m hg (by rw [hm]; rfl)

/-- A WAIVED verdict never counts as PASS, in either mode. -/
theorem waived_refuses (m : Mode) {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hw : r g = some .waived) : release m required r = false :=
  nonok_refuses m hg (by rw [hw]; exact okIn_waived m)

/-- A SKIP verdict refuses, in either mode. -/
theorem skip_refuses (m : Mode) {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hs : r g = some .skip) : release m required r = false :=
  nonok_refuses m hg (by rw [hs]; exact okIn_skip m)

/-- REUSED never counts as PASS. -/
theorem isPass_reused : isPass (some .reused) = false := rfl

/-- Cold: a required gate whose verdict is REUSED refuses (A27, A30). -/
theorem reused_refuses_cold {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hr : r g = some .reused) : release .cold required r = false :=
  nonok_refuses .cold hg (by rw [hr]; rfl)

/-- Cold: any required gate whose verdict is not PASS refuses. -/
theorem nonpass_refuses_cold {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hn : r g ≠ some .pass) : release .cold required r = false :=
  nonok_refuses .cold hg (by
    cases h : isOk .cold (r g) with
    | false => rfl
    | true => exact absurd ((isOk_cold_iff _).mp h) hn)

/-- Warm: any required gate whose verdict is neither PASS nor REUSED refuses. -/
theorem nonpass_refuses_warm {required : List Gate} {r : Report} {g : Gate}
    (hg : g ∈ required) (hn : r g ≠ some .pass) (hn' : r g ≠ some .reused) :
    release .warm required r = false :=
  nonok_refuses .warm hg (by
    cases h : isOk .warm (r g) with
    | false => rfl
    | true =>
      rcases (isOk_warm_iff _).mp h with e | e
      · exact absurd e hn
      · exact absurd e hn')

/-- `r'` is no better than `r` in the mode: wherever `r'` satisfies a gate, so does `r`. -/
def NoBetter (m : Mode) (r' r : Report) : Prop := ∀ g, isOk m (r' g) = true → isOk m (r g) = true

/-- Monotonicity: release is preserved upward, so refusal is preserved downward, in either mode. -/
theorem release_mono (m : Mode) {required : List Gate} {r r' : Report} (hle : NoBetter m r' r)
    (h : release m required r' = true) : release m required r = true := by
  rw [release_iff] at h ⊢
  exact ⟨h.1, fun g hg => hle g (h.2 g hg)⟩

def update (r : Report) (g : Gate) (v : Option Status) : Report :=
  fun g' => if g' = g then v else r g'

/-- Changing one verdict to anything that does not satisfy a gate in the mode (WAIVED, SKIP, FAIL, ERROR,
absent, and in a cold run REUSED) cannot turn a refusal into a release. -/
theorem change_cannot_release (m : Mode) {required : List Gate} {r : Report} (g : Gate) (v : Option Status)
    (hv : isOk m v = false) (h : release m required r = false) :
    release m required (update r g v) = false := by
  cases h' : release m required (update r g v) with
  | false => rfl
  | true =>
    have hle : NoBetter m (update r g v) r := by
      intro g' hp
      unfold update at hp
      by_cases e : g' = g
      · simp only [e, ite_true] at hp; rw [hv] at hp; cases hp
      · simp only [e, ite_false] at hp; exact hp
    rw [release_mono m hle h'] at h; cases h

/-- Cold: changing one verdict away from PASS (to anything, REUSED, WAIVED or absent included) cannot turn a
refusal into a release. -/
theorem change_cannot_release_cold {required : List Gate} {r : Report} (g : Gate) (v : Option Status)
    (hv : v ≠ some .pass) (h : release .cold required r = false) :
    release .cold required (update r g v) = false :=
  change_cannot_release .cold g v (by
    cases e : isOk .cold v with
    | false => rfl
    | true => exact absurd ((isOk_cold_iff v).mp e) hv) h

/-- The release policy proper: all nine gates required. -/
def releaseAll (m : Mode) (r : Report) : Bool := release m allGates r

theorem releaseAll_iff (m : Mode) (r : Report) : releaseAll m r = true ↔ ∀ g, isOk m (r g) = true := by
  unfold releaseAll
  rw [release_iff]
  constructor
  · intro h g
    exact h.2 g (mem_allGates g)
  · intro h
    exact ⟨by simp [allGates], fun g _ => h g⟩

theorem releaseAll_cold_iff (r : Report) : releaseAll .cold r = true ↔ ∀ g, r g = some .pass := by
  rw [releaseAll_iff]
  simp only [isOk_cold_iff]

theorem releaseAll_warm_iff (r : Report) :
    releaseAll .warm r = true ↔ ∀ g, r g = some .pass ∨ r g = some .reused := by
  rw [releaseAll_iff]
  simp only [isOk_warm_iff]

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
release run. The exit code has no mode: a warm release with a REUSED step is released and still exits 5. -/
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

/-- A REUSED step never exits 0, in either mode. -/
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

/-- A list of verdicts all satisfied in some mode has none that a test false on PASS and REUSED picks out. -/
theorem any_eq_false_of_okIn {os : List Status} {f : Status → Bool} (m : Mode)
    (hok : ∀ s ∈ os, okIn m s = true) (hp : f .pass = false) (hr : f .reused = false) :
    os.any f = false := by
  rw [List.any_eq_false]
  intro s hs
  have h := hok s hs
  cases m <;> cases s <;> simp_all [okIn]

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

/-- The first required gate not satisfied in the mode, with its verdict, or `absent`. -/
def firstGateProblem (m : Mode) (steps : Steps) : List Gate → Option (String × String)
  | [] => none
  | g :: gs =>
    match lookup steps g with
    | none => some (g.id, "absent")
    | some s => if okIn m s = true then firstGateProblem m steps gs else some (g.id, s.reason)

/-- The first step of the report, gate or not, not satisfied in the mode. -/
def firstStepProblem (m : Mode) : Steps → Option (String × String)
  | [] => none
  | (n, s) :: rest => if okIn m s = true then firstStepProblem m rest else some (n, s.reason)

/-- RELEASE, or REFUSE naming the first gate (in order G0 to G8), then the first other step, that blocks it.
A REUSED step is reported as REUSED by the runner whatever the mode; the mode only says whether it may count. -/
def judge (m : Mode) (steps : Steps) : Decision :=
  match firstGateProblem m steps allGates with
  | some (n, why) => .refuse n why
  | none =>
    match firstStepProblem m steps with
    | some (n, why) => .refuse n why
    | none => .release

theorem firstGateProblem_eq_none_iff (m : Mode) (steps : Steps) (gs : List Gate) :
    firstGateProblem m steps gs = none ↔ ∀ g ∈ gs, isOk m (lookup steps g) = true := by
  induction gs with
  | nil => simp [firstGateProblem]
  | cons g gs ih =>
    simp only [firstGateProblem, List.forall_mem_cons]
    cases lookup steps g with
    | none => simp [isOk]
    | some s =>
      by_cases h : okIn m s = true
      · simp [h, ih, isOk]
      · simp [h, isOk]

theorem firstStepProblem_eq_none_iff (m : Mode) (steps : Steps) :
    firstStepProblem m steps = none ↔ ∀ p ∈ steps, okIn m p.2 = true := by
  induction steps with
  | nil => simp [firstStepProblem]
  | cons p rest ih =>
    obtain ⟨n, s⟩ := p
    simp only [List.forall_mem_cons]
    by_cases hs : okIn m s = true
    · simp [firstStepProblem, hs, ih]
    · simp [firstStepProblem, hs]

/-- RELEASE exactly when all nine gates are present and satisfied in the mode and so is every step. -/
theorem judge_eq_release_iff (m : Mode) (steps : Steps) :
    judge m steps = .release ↔
      (∀ g ∈ allGates, isOk m (lookup steps g) = true) ∧ ∀ p ∈ steps, okIn m p.2 = true := by
  rw [← firstGateProblem_eq_none_iff, ← firstStepProblem_eq_none_iff]
  unfold judge
  cases firstGateProblem m steps allGates with
  | some q =>
    obtain ⟨n, why⟩ := q
    simp
  | none =>
    cases firstStepProblem m steps with
    | some q =>
      obtain ⟨n, why⟩ := q
      simp
    | none => simp

/-- Cold: RELEASE exactly when all nine gates are present and PASS and every step of the report is PASS (the
decision before the amendment). -/
theorem judge_cold_eq_release_iff (steps : Steps) :
    judge .cold steps = .release ↔
      (∀ g ∈ allGates, lookup steps g = some .pass) ∧ ∀ p ∈ steps, p.2 = .pass := by
  simp only [judge_eq_release_iff, isOk_cold_iff, okIn_cold]

/-- Warm: RELEASE exactly when every gate is present and PASS or REUSED, and no step of the report is WAIVED,
SKIP, FAIL or ERROR. -/
theorem judge_warm_release_iff (steps : Steps) :
    judge .warm steps = .release ↔
      (∀ g ∈ allGates, lookup steps g = some .pass ∨ lookup steps g = some .reused) ∧
      ∀ p ∈ steps, p.2 ≠ .waived ∧ p.2 ≠ .skip ∧ p.2 ≠ .fail ∧ p.2 ≠ .error := by
  have h : ∀ s : Status, okIn .warm s = true ↔ (s ≠ .waived ∧ s ≠ .skip ∧ s ≠ .fail ∧ s ≠ .error) := by
    intro s; cases s <;> decide
  simp only [judge_eq_release_iff, isOk_warm_iff, h]

/-- A cold release is a warm release: the amendment only adds REUSED. -/
theorem judge_cold_release_warm {steps : Steps} (h : judge .cold steps = .release) :
    judge .warm steps = .release := by
  rw [judge_eq_release_iff] at h ⊢
  refine ⟨fun g hg => ?_, fun p hp => okIn_cold_warm (h.2 p hp)⟩
  have hc := h.1 g hg
  cases e : lookup steps g with
  | none => rw [e] at hc; cases hc
  | some s => rw [e] at hc; exact okIn_cold_warm hc

/-- A released report satisfies the gate policy of section 1, in the same mode. -/
theorem judge_release_releaseAll (m : Mode) {steps : Steps} (h : judge m steps = .release) :
    releaseAll m (lookup steps) = true :=
  (releaseAll_iff m _).mpr fun g => ((judge_eq_release_iff m steps).mp h).1 g (mem_allGates g)

/-- Cold: a released report exits 0: the decision and the exit code cannot disagree that way. -/
theorem judge_cold_release_runCode {steps : Steps} (h : judge .cold steps = .release) :
    runCode (steps.map Prod.snd) = 0 := by
  rw [runCode_eq_zero_iff]
  intro s hs
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hs
  exact ((judge_cold_eq_release_iff steps).mp h).2 p hp

/-- Warm: a released report exits 0 (every step PASS) or 5 (a step REUSED), never 1, 3 or 4. -/
theorem judge_warm_release_runCode {steps : Steps} (h : judge .warm steps = .release) :
    runCode (steps.map Prod.snd) = 0 ∨ runCode (steps.map Prod.snd) = 5 := by
  have hok : ∀ s ∈ steps.map Prod.snd, okIn .warm s = true := by
    intro s hs
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hs
    exact ((judge_eq_release_iff .warm steps).mp h).2 p hp
  have hb := any_eq_false_of_okIn (f := isBad) .warm hok rfl rfl
  have hw := any_eq_false_of_okIn (f := isWaived) .warm hok rfl rfl
  have hk := any_eq_false_of_okIn (f := isSkip) .warm hok rfl rfl
  by_cases hr : (steps.map Prod.snd).any isReused = true
  · simp [runCode, hb, hw, hk, hr]
  · simp [runCode, hb, hw, hk, hr]

/-- Any step, gate or not, whose verdict is not satisfied in the mode refuses a release. -/
theorem nonok_step_refuses {m : Mode} {steps : Steps} {n : String} {s : Status} (hm : (n, s) ∈ steps)
    (hs : okIn m s = false) : judge m steps ≠ .release := by
  intro h
  have h' : okIn m s = true := ((judge_eq_release_iff m steps).mp h).2 _ hm
  rw [hs] at h'
  cases h'

/-- Any WAIVED step, gate or not, refuses a release, in either mode. -/
theorem waived_step_refuses (m : Mode) {steps : Steps} {n : String} (hm : (n, Status.waived) ∈ steps) :
    judge m steps ≠ .release :=
  nonok_step_refuses hm (okIn_waived m)

/-- Any SKIP step refuses a release, in either mode. -/
theorem skip_step_refuses (m : Mode) {steps : Steps} {n : String} (hm : (n, Status.skip) ∈ steps) :
    judge m steps ≠ .release :=
  nonok_step_refuses hm (okIn_skip m)

/-- Any FAIL step refuses a release, in either mode. -/
theorem fail_step_refuses (m : Mode) {steps : Steps} {n : String} (hm : (n, Status.fail) ∈ steps) :
    judge m steps ≠ .release :=
  nonok_step_refuses hm (okIn_fail m)

/-- Any ERROR step refuses a release, in either mode. -/
theorem error_step_refuses (m : Mode) {steps : Steps} {n : String} (hm : (n, Status.error) ∈ steps) :
    judge m steps ≠ .release :=
  nonok_step_refuses hm (okIn_error m)

/-- Cold: any REUSED step, gate or not, refuses a release (A27, A30: a `--cold` release reuses nothing). -/
theorem reused_step_refuses_cold {steps : Steps} {n : String} (hm : (n, Status.reused) ∈ steps) :
    judge .cold steps ≠ .release :=
  nonok_step_refuses hm okIn_cold_reused

/-- A gate absent from the report refuses a release, in either mode. -/
theorem absent_gate_refuses (m : Mode) {steps : Steps} {g : Gate} (hm : lookup steps g = none) :
    judge m steps ≠ .release := by
  intro h
  have := ((judge_eq_release_iff m steps).mp h).1 g (mem_allGates g)
  rw [hm] at this
  cases this

/-- The empty report refuses, in either mode: there is nothing to release. -/
theorem empty_report_refuses (m : Mode) : judge m [] ≠ .release :=
  absent_gate_refuses m (g := .g0) rfl

/-! ## 4. Record-only steps (A2, v0.1.8.1 step 15)

A record-only step (`kind = "record"` in `steps.toml`) runs and its verdict is signed into the receipt, but it
never decides release or refuse. The report's deciding steps (`Steps`) and its record-only verdicts are kept
apart: gates are looked up among the deciding steps only, so a record-only step can never stand in for a gate,
and the record-only verdicts enter the decision only through whether the step ran at all. A required record-only
step that did not run (absent, SKIP, or in a cold run a verdict REUSED from an earlier run) refuses the release,
for a named reason. In a warm run a REUSED record-only verdict counts as run, as REUSED counts for a gate. -/

/-- The record-only verdicts of a report, by step id; `none`: the step is not in the report. -/
abbrev Records := String → Option Status

/-- Why a required record-only step blocks a release: only when it did not run. Any verdict of a step that ran
(PASS, FAIL, ERROR, WAIVED) is recorded, not judged; REUSED blocks only a cold run. -/
def recordProblem (m : Mode) : Option Status → Option String
  | none => some "absent (record-only step did not run)"
  | some .skip => some "SKIP (record-only step did not run)"
  | some .reused =>
    match m with
    | .cold => some "REUSED (record-only step did not run)"
    | .warm => none
  | some _ => none

/-- The first required record-only step that did not run, with the reason. -/
def firstRecordProblem (m : Mode) (r : Records) : List String → Option (String × String)
  | [] => none
  | n :: ns =>
    match recordProblem m (r n) with
    | some why => some (n, why)
    | none => firstRecordProblem m r ns

/-- The release decision with record-only steps: `judge` on the deciding steps, then, only if that releases,
every required record-only step must have run. -/
def judgeK (m : Mode) (steps : Steps) (r : Records) (required : List String) : Decision :=
  match judge m steps with
  | .release =>
    match firstRecordProblem m r required with
    | some (n, why) => .refuse n why
    | none => .release
  | d => d

/-- The status a record-only verdict contributes to the exit code: PASS for a step that ran, whatever its
verdict; its own status for one that did not (SKIP, REUSED). The exit code has no mode. -/
def recordEffective (s : Status) : Status :=
  if (recordProblem .cold (some s)).isNone then .pass else s

/-- `runCode` with record-only steps: the deciding verdicts, then each record-only verdict as `recordEffective`. -/
def runCodeK (ds rs : List Status) : Nat :=
  runCode (ds ++ rs.map recordEffective)

def setRecord (r : Records) (n : String) (v : Option Status) : Records :=
  fun m => if m = n then v else r m

theorem firstRecordProblem_congr {m : Mode} {r r' : Records}
    (h : ∀ n, recordProblem m (r n) = recordProblem m (r' n))
    (ns : List String) : firstRecordProblem m r ns = firstRecordProblem m r' ns := by
  induction ns with
  | nil => rfl
  | cons n ns ih => simp only [firstRecordProblem, h n, ih]

/-- Any two verdicts of a step that ran give the same decision: the record-only verdict does not decide. -/
theorem record_verdict_irrelevant (m : Mode) (steps : Steps) (r : Records) (required : List String) (n : String)
    {s s' : Status} (hs : recordProblem m (some s) = none) (hs' : recordProblem m (some s') = none) :
    judgeK m steps (setRecord r n (some s)) required = judgeK m steps (setRecord r n (some s')) required := by
  have h : ∀ k, recordProblem m (setRecord r n (some s) k) = recordProblem m (setRecord r n (some s') k) := by
    intro k
    unfold setRecord
    by_cases e : k = n
    · simp only [e, ite_true, hs, hs']
    · simp only [e, ite_false]
  unfold judgeK
  rw [firstRecordProblem_congr h]

/-- A record-only PASS and a record-only FAIL decide the same, in either mode: a FAIL cannot refuse, a PASS
cannot release. -/
theorem record_pass_fail_same (m : Mode) (steps : Steps) (r : Records) (required : List String) (n : String) :
    judgeK m steps (setRecord r n (some .pass)) required = judgeK m steps (setRecord r n (some .fail)) required :=
  record_verdict_irrelevant m steps r required n rfl rfl

/-- Record-only steps can only refuse, never release: a release with them is a release of the deciding steps,
so all nine gates are satisfied among the deciding steps (a record-only step cannot stand in for one). -/
theorem judgeK_release_judge {m : Mode} {steps : Steps} {r : Records} {required : List String}
    (h : judgeK m steps r required = .release) : judge m steps = .release := by
  unfold judgeK at h
  cases hj : judge m steps with
  | release => rfl
  | refuse n why => rw [hj] at h; cases h

/-- A deciding refusal stands whatever the record-only verdicts are. -/
theorem judgeK_refuse_of_judge {m : Mode} {steps : Steps} {n why : String} (r : Records) (required : List String)
    (h : judge m steps = .refuse n why) : judgeK m steps r required = .refuse n why := by
  unfold judgeK
  rw [h]

theorem firstRecordProblem_eq_none_iff (m : Mode) (r : Records) (ns : List String) :
    firstRecordProblem m r ns = none ↔ ∀ n ∈ ns, recordProblem m (r n) = none := by
  induction ns with
  | nil => simp [firstRecordProblem]
  | cons n ns ih =>
    simp only [firstRecordProblem, List.forall_mem_cons]
    cases recordProblem m (r n) with
    | none => simp [ih]
    | some why => simp

/-- RELEASE with record-only steps exactly when the deciding steps release and every required record-only
step ran, in the mode. -/
theorem judgeK_eq_release_iff (m : Mode) (steps : Steps) (r : Records) (required : List String) :
    judgeK m steps r required = .release ↔
      judge m steps = .release ∧ ∀ n ∈ required, recordProblem m (r n) = none := by
  rw [← firstRecordProblem_eq_none_iff]
  unfold judgeK
  cases judge m steps with
  | refuse n why => simp
  | release =>
    cases firstRecordProblem m r required with
    | some q => obtain ⟨n, why⟩ := q; simp
    | none => simp

/-- A required record-only step that is absent from the report refuses the release, in either mode. -/
theorem absent_record_refuses {m : Mode} {steps : Steps} {r : Records} {required : List String} {n : String}
    (hn : n ∈ required) (ha : r n = none) : judgeK m steps r required ≠ .release := by
  intro h
  have := ((judgeK_eq_release_iff m steps r required).mp h).2 n hn
  rw [ha] at this
  cases this

/-- A required record-only step that was skipped refuses the release, in either mode: SKIP is not a run. -/
theorem skipped_record_refuses {m : Mode} {steps : Steps} {r : Records} {required : List String} {n : String}
    (hn : n ∈ required) (hs : r n = some .skip) : judgeK m steps r required ≠ .release := by
  intro h
  have := ((judgeK_eq_release_iff m steps r required).mp h).2 n hn
  rw [hs] at this
  cases this

/-- Cold: a required record-only step whose verdict was REUSED refuses the release: it did not run. -/
theorem reused_record_refuses_cold {steps : Steps} {r : Records} {required : List String} {n : String}
    (hn : n ∈ required) (hr : r n = some .reused) : judgeK .cold steps r required ≠ .release := by
  intro h
  have := ((judgeK_eq_release_iff .cold steps r required).mp h).2 n hn
  rw [hr] at this
  cases this

/-- The exit code does not see a record-only PASS or FAIL: both count as a step that ran. -/
theorem record_pass_fail_same_code (ds pre post : List Status) :
    runCodeK ds (pre ++ .pass :: post) = runCodeK ds (pre ++ .fail :: post) := by
  simp [runCodeK, recordEffective, recordProblem]

end Custodes.Policy
