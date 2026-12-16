/-!
F3b feasibility spike: a small RUP-only LRAT checker whose definitions the kernel can unfold.

Why this exists: the toolchain's `Std.Tactic.BVDecide.LRAT.check` is proved sound
(`LRAT.check_sound`), but its implementation lives in `module` files whose bodies are not
exposed (`Internal/Checker.lean` has no `@[expose]`), so `decide +kernel` gets stuck at
`Internal.check.go`. The only way to run it is compiled native evaluation, which adds an
auxiliary axiom per use and is banned by the gate. This file checks that an owned checker, written over
plain lists, can be proved sound and evaluated by the kernel with only the standard axioms.

Scope of the spike: RUP steps only (no RAT), deletions dropped by the parser (dropping deletions
is sound: it only keeps more clauses available as hints). Literals are nonzero `Int`s in DIMACS
style; clause ids are `Nat`s, the input clauses are numbered 1..m.
-/

namespace F2prep.Rup

abbrev Clause := List Int
abbrev Assign := Nat → Bool

/-- Value of a DIMACS literal under an assignment. -/
def litVal (a : Assign) (l : Int) : Bool := if 0 < l then a l.natAbs else !(a l.natAbs)

def clauseVal (a : Assign) (c : Clause) : Bool := c.any (litVal a)

/-- `a` satisfies every clause of `f`. -/
def Sat (a : Assign) (f : List Clause) : Prop := ∀ c ∈ f, clauseVal a c = true

/-- No assignment satisfies `f`. This is the whole claim an LRAT certificate makes. -/
def Unsat (f : List Clause) : Prop := ∀ a, ¬ Sat a f

theorem litVal_neg (a : Assign) (l : Int) (h : l ≠ 0) : litVal a (-l) = !litVal a l := by
  unfold litVal
  rw [Int.natAbs_neg]
  by_cases hl : 0 < l
  · have h2 : 0 ≤ l := by omega
    simp [hl, h2]
  · have h2 : l < 0 := by omega
    simp [hl, h2]

/-- Clause database: (id, clause), newest first. -/
def lookup : List (Nat × Clause) → Nat → Option Clause
  | [], _ => none
  | (j, c) :: rest, i => if j == i then some c else lookup rest i

theorem lookup_mem : ∀ {db : List (Nat × Clause)} {i : Nat} {h : Clause},
    lookup db i = some h → ∃ j, (j, h) ∈ db
  | [], _, _, hl => by simp [lookup] at hl
  | (j, c) :: rest, i, h, hl => by
    unfold lookup at hl
    split at hl
    · cases hl; exact ⟨j, List.mem_cons_self⟩
    · obtain ⟨k, hk⟩ := lookup_mem hl
      exact ⟨k, List.mem_cons_of_mem _ hk⟩

def DBSat (a : Assign) (db : List (Nat × Clause)) : Prop := ∀ p ∈ db, clauseVal a p.2 = true

/-- Unit propagation along the hint list. `τ` holds literals assumed true.
Succeeds when some hint clause has every literal falsified by `τ`. -/
def propagate (db : List (Nat × Clause)) : List Int → List Nat → Bool
  | _, [] => false
  | τ, i :: hs =>
    match lookup db i with
    | none => false
    | some h =>
      if h.all (· != 0) then
        match h.filter (fun l => !(τ.contains (-l))) with
        | [] => true
        | [l] => propagate db (l :: τ) hs
        | _ :: _ :: _ => false
      else false

theorem propagate_sound (a : Assign) (db : List (Nat × Clause)) (hdb : DBSat a db) :
    ∀ (hs : List Nat) (τ : List Int), propagate db τ hs = true →
      (∀ l ∈ τ, litVal a l = true) → False := by
  intro hs
  induction hs with
  | nil => intro τ hp; simp [propagate] at hp
  | cons i hs ih =>
    intro τ hp hτ
    unfold propagate at hp
    split at hp
    · simp at hp
    · rename_i h hlk
      obtain ⟨j, hj⟩ := lookup_mem hlk
      have hsat : clauseVal a h = true := hdb (j, h) hj
      unfold clauseVal at hsat
      obtain ⟨l0, hl0, hv0⟩ := List.any_eq_true.mp hsat
      split at hp
      · rename_i hnz
        have hnz' : ∀ l ∈ h, l ≠ 0 := by
          intro l hl
          have := List.all_eq_true.mp hnz l hl
          simpa using this
        -- every literal of `h` outside the filter is false under `a`
        have hfalse : ∀ l ∈ h, (τ.contains (-l)) = true → litVal a l = false := by
          intro l hl hc
          have hmem : -l ∈ τ := by simpa using hc
          have := hτ (-l) hmem
          rw [litVal_neg a l (hnz' l hl)] at this
          simpa using this
        split at hp
        · rename_i hf
          -- l0 is true, so it must survive the filter, but the filter is empty
          have hin : l0 ∈ h.filter (fun l => !(τ.contains (-l))) := by
            rw [List.mem_filter]
            refine ⟨hl0, ?_⟩
            cases hc : τ.contains (-l0)
            · rfl
            · have := hfalse l0 hl0 hc; rw [hv0] at this; cases this
          rw [hf] at hin
          simp at hin
        · rename_i l hf
          have hlt : litVal a l = true := by
            have hin : l0 ∈ h.filter (fun l => !(τ.contains (-l))) := by
              rw [List.mem_filter]
              refine ⟨hl0, ?_⟩
              cases hc : τ.contains (-l0)
              · rfl
              · have := hfalse l0 hl0 hc; rw [hv0] at this; cases this
            rw [hf] at hin
            simp at hin
            rw [← hin]; exact hv0
          apply ih (l :: τ) hp
          intro l' hl'
          rcases List.mem_cons.mp hl' with h1 | h1
          · rw [h1]; exact hlt
          · exact hτ l' h1
        · simp at hp
      · simp at hp

/-- RUP check of clause `c` against the database with the given hints. -/
def checkRup (db : List (Nat × Clause)) (c : Clause) (hints : List Nat) : Bool :=
  c.all (· != 0) && propagate db (c.map (fun l => -l)) hints

theorem checkRup_sound (a : Assign) (db : List (Nat × Clause)) (c : Clause) (hints : List Nat)
    (hdb : DBSat a db) (hc : checkRup db c hints = true) : clauseVal a c = true := by
  unfold checkRup at hc
  simp only [Bool.and_eq_true] at hc
  obtain ⟨hnz, hp⟩ := hc
  cases hv : clauseVal a c
  · exfalso
    apply propagate_sound a db hdb hints _ hp
    intro l hl
    obtain ⟨l1, hl1, rfl⟩ := List.mem_map.mp hl
    have hne : l1 ≠ 0 := by
      have := List.all_eq_true.mp hnz l1 hl1
      simpa using this
    rw [litVal_neg a l1 hne]
    have : litVal a l1 = false := by
      unfold clauseVal at hv
      have := List.any_eq_false.mp hv l1 hl1
      simpa using this
    simp [this]
  · rfl

/-- One LRAT addition step: (new id, clause, RUP hints). -/
abbrev Step := Nat × Clause × List Nat

/-- Run the steps; succeed exactly when an empty clause is derived by a checked RUP step. -/
def run : List (Nat × Clause) → List Step → Bool
  | _, [] => false
  | db, (i, c, hs) :: rest =>
    checkRup db c hs && (c.isEmpty || run ((i, c) :: db) rest)

theorem run_sound (a : Assign) :
    ∀ (steps : List Step) (db : List (Nat × Clause)), DBSat a db → run db steps = true → False := by
  intro steps
  induction steps with
  | nil => intro db _ h; simp [run] at h
  | cons s rest ih =>
    obtain ⟨i, c, hs⟩ := s
    intro db hdb h
    simp only [run, Bool.and_eq_true, Bool.or_eq_true] at h
    obtain ⟨hr, hrest⟩ := h
    have hcv := checkRup_sound a db c hs hdb hr
    rcases hrest with he | hn
    · have : c = [] := List.isEmpty_iff.mp he
      subst this
      simp [clauseVal] at hcv
    · apply ih ((i, c) :: db) _ hn
      intro p hp
      rcases List.mem_cons.mp hp with h1 | h1
      · rw [h1]; exact hcv
      · exact hdb p h1

/-- Number the input clauses 1..m. -/
def number : Nat → List Clause → List (Nat × Clause)
  | _, [] => []
  | k, c :: cs => (k, c) :: number (k + 1) cs

theorem mem_number : ∀ {k : Nat} {f : List Clause} {p : Nat × Clause}, p ∈ number k f → p.2 ∈ f
  | _, [], _, hp => by simp [number] at hp
  | k, c :: cs, p, hp => by
    simp only [number, List.mem_cons] at hp
    rcases hp with h1 | h1
    · rw [h1]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (mem_number h1)

/-- The checker: an LRAT (RUP-only) refutation of `f`. -/
def check (f : List Clause) (steps : List Step) : Bool := run (number 1 f) steps

/-- Soundness: if the checker accepts, the CNF is unsatisfiable. -/
theorem check_sound (f : List Clause) (steps : List Step) (h : check f steps = true) : Unsat f := by
  intro a hsat
  apply run_sound a steps (number 1 f) _ h
  intro p hp
  exact hsat p.2 (mem_number hp)

/-! ### Proof of concept: 3 variables, 4 clauses, hand-written LRAT -/

/-- `(x1 or x2) (-x1 or x2) (-x2 or x3) (-x2 or -x3)` -/
def cnf3 : List Clause := [[1, 2], [-1, 2], [-2, 3], [-2, -3]]

/-- LRAT text: `5 2 0 1 2 0` then `6 0 5 3 4 0`. -/
def lrat3 : List Step := [(5, [2], [1, 2]), (6, [], [5, 3, 4])]

theorem cnf3_unsat : Unsat cnf3 := check_sound cnf3 lrat3 (by decide)

/-- Corruption: a hint list that does not propagate to a conflict is refused. -/
theorem bad_hints_refused : check cnf3 [(5, [], [1, 3])] = false := by decide

/-- Corruption: a satisfiable CNF (drop C4) cannot be refuted by the same proof. -/
theorem sat_instance_refused : check [[1, 2], [-1, 2], [-2, 3]] lrat3 = false := by decide

end F2prep.Rup

#print axioms F2prep.Rup.cnf3_unsat
#print axioms F2prep.Rup.check_sound
