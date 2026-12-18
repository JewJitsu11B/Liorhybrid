/-! # Collective decision (family F3): Condorcet, scoring rules, manipulation

Built from the feasibility spike `docs/plans/v017_spikes/Condorcet.lean` (plan v0.1.8.1, step 4, item B1).
Core Lean only; every checker is a `Bool` the kernel evaluates on small instances (`decide`).

Objects. `n` alternatives are `Fin n`. A ballot is a strict ranking written best first, as a list of
alternatives; a profile is a list of ballots, one per voter (repeats allowed; `Profile.ofCounts` expands
multiplicities). Voter `v` prefers `x` to `y` when `x` occurs earlier in `v`'s list. Ballot validity (a
permutation of all `n` alternatives) is a decidable predicate checked by every checker; the soundness
theorems do not need it, because each claim is stated about the same relations the checker computes.

Claims and their checkers (spec ids are step 9's; listed here for the reader):

* `Q.vote_condorcet_winner`: `IsCondorcetWinner P x`, by `checkCondorcetWinner` (sound and complete).
* `Q.vote_no_condorcet` (impossibility): `NoCondorcetWinner P`, by `checkNoCondorcet` with a defeater
  for every alternative (sound, and complete: a refused witness never means the claim is false). A
  majority cycle among some alternatives is NOT a witness: an alternative outside it may beat every member.
* `Q.vote_plurality`, `Q.vote_borda`, `Q.vote_copeland`: the exact winner set `W` of the rule
  (`x ∈ W ↔ x maximises the rule's score`), by `checkPlurality`, `checkBorda`, `checkCopeland`
  (sound and complete). Ties are the winner set itself; no tie-break is involved.
* `Q.vote_manipulable`: `Manipulable r t P i`, by `checkManipulation` with the misreport as witness.
  The rule is made resolute by the stated tie-break order `t`: the outcome is the first alternative of `t`
  that maximises the score.
* `Q.vote_not_manipulable`: `NotManipulable r t P i`, by `checkNoManipulation`, exhaustive over the
  `n!` valid ballots (`arrangements`, with the completeness lemma `mem_arrangements`).

Scope: every certificate states one profile; a manipulation certificate states one profile, one voter,
one rule and one tie-break order, never that a rule is manipulable in general.
-/

namespace Custodes.Social.Voting

abbrev Ballot (n : Nat) := List (Fin n)
abbrev Profile (n : Nat) := List (Ballot n)

variable {n : Nat}

/-! ### Ballots and profiles -/

/-- A ballot is valid when it lists every alternative exactly once. -/
def Ballot.Valid (b : Ballot n) : Prop := b.Nodup ∧ b.length = n

instance (b : Ballot n) : Decidable b.Valid := by
  unfold Ballot.Valid; infer_instance

/-- Every ballot of the profile is valid. -/
def Profile.Valid (P : Profile n) : Prop := ∀ b ∈ P, b.Valid

instance (P : Profile n) : Decidable P.Valid := by
  unfold Profile.Valid; infer_instance

/-- The checkers' validity test. -/
def validB (P : Profile n) : Bool := P.all fun b => decide b.Valid

theorem validB_iff (P : Profile n) : validB P = true ↔ P.Valid := by
  unfold validB Profile.Valid
  simp only [List.all_eq_true, decide_eq_true_eq]

/-- A profile given as ballots with multiplicities (`counts` in the certificate JSON). -/
def Profile.ofCounts (l : List (Nat × Ballot n)) : Profile n :=
  l.flatMap fun cb => List.replicate cb.1 cb.2

/-- Voter with ballot `b` ranks `x` strictly above `y`. -/
def prefers (b : Ballot n) (x y : Fin n) : Bool := b.idxOf x < b.idxOf y

theorem prefers_irrefl (b : Ballot n) (x : Fin n) : prefers b x x = false := by
  simp [prefers]

/-! ### Majority margins and Condorcet -/

/-- Number of voters ranking `x` above `y`. -/
def support (P : Profile n) (x y : Fin n) : Nat := (P.filter fun b => prefers b x y).length

/-- Majority margin of `x` over `y`: supporters of `x` minus supporters of `y`. -/
def margin (P : Profile n) (x y : Fin n) : Int :=
  (support P x y : Int) - (support P y x : Int)

theorem margin_antisymm (P : Profile n) (x y : Fin n) : margin P x y = - margin P y x := by
  unfold margin; omega

theorem margin_self (P : Profile n) (x : Fin n) : margin P x x = 0 := by
  unfold margin; omega

/-- `x` beats every other alternative by a strict majority. -/
def IsCondorcetWinner (P : Profile n) (x : Fin n) : Prop :=
  ∀ y : Fin n, y ≠ x → 0 < margin P x y

/-- No alternative is a Condorcet winner. -/
def NoCondorcetWinner (P : Profile n) : Prop := ∀ x : Fin n, ¬ IsCondorcetWinner P x

instance (P : Profile n) (x : Fin n) : Decidable (IsCondorcetWinner P x) := by
  unfold IsCondorcetWinner; infer_instance

instance (P : Profile n) : Decidable (NoCondorcetWinner P) := by
  unfold NoCondorcetWinner; infer_instance

/-- Positive claim: the profile is valid and the margins of `x` against every other alternative are
all positive. The margins are recomputed from the ballots, never read. -/
def checkCondorcetWinner (P : Profile n) (x : Fin n) : Bool :=
  validB P && (List.finRange n).all fun y => y == x || decide (0 < margin P x y)

theorem checkCondorcetWinner_sound (P : Profile n) (x : Fin n)
    (h : checkCondorcetWinner P x = true) : IsCondorcetWinner P x := by
  intro y hy
  simp only [checkCondorcetWinner, Bool.and_eq_true] at h
  have := List.all_eq_true.mp h.2 y (List.mem_finRange y)
  simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at this
  rcases this with h1 | h1
  · exact absurd h1 hy
  · exact h1

theorem checkCondorcetWinner_complete (P : Profile n) (x : Fin n) (hv : P.Valid)
    (h : IsCondorcetWinner P x) : checkCondorcetWinner P x = true := by
  simp only [checkCondorcetWinner, Bool.and_eq_true, (validB_iff P).mpr hv, true_and]
  apply List.all_eq_true.mpr
  intro y _
  simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq]
  by_cases hy : y = x
  · exact Or.inl hy
  · exact Or.inr (h y hy)

/-- Impossibility claim: the profile is valid and `w x` is a defeater of `x` for every `x`
(different from `x`, and beats or ties it: `margin P x (w x) ≤ 0`). -/
def checkNoCondorcet (P : Profile n) (w : Fin n → Fin n) : Bool :=
  validB P && (List.finRange n).all fun x => w x != x && decide (margin P x (w x) ≤ 0)

theorem checkNoCondorcet_sound (P : Profile n) (w : Fin n → Fin n)
    (h : checkNoCondorcet P w = true) : NoCondorcetWinner P := by
  intro x hx
  simp only [checkNoCondorcet, Bool.and_eq_true] at h
  have := List.all_eq_true.mp h.2 x (List.mem_finRange x)
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at this
  obtain ⟨hne, hle⟩ := this
  have := hx (w x) hne
  omega

/-- Completeness: whenever a valid profile has no Condorcet winner, a defeater map exists that the
checker accepts. So refusing a witness never means the claim is false; only that the witness is. -/
theorem checkNoCondorcet_complete (P : Profile n) (hv : P.Valid) (h : NoCondorcetWinner P) :
    ∃ w : Fin n → Fin n, checkNoCondorcet P w = true := by
  have hd : ∀ x : Fin n, ∃ d : Fin n, d ≠ x ∧ margin P x d ≤ 0 := by
    intro x
    have hx := h x
    unfold IsCondorcetWinner at hx
    apply Classical.byContradiction
    intro hno
    apply hx
    intro y hy
    apply Classical.byContradiction
    intro hneg
    exact hno ⟨y, hy, by omega⟩
  refine ⟨fun x => Classical.choose (hd x), ?_⟩
  simp only [checkNoCondorcet, Bool.and_eq_true, (validB_iff P).mpr hv, true_and]
  apply List.all_eq_true.mpr
  intro x _
  have := Classical.choose_spec (hd x)
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq]
  exact this

/-- The certificate's defeater list `[[x, d], ...]` as a map. An alternative missing from the list is
sent to itself, so a list that omits an alternative is refused by `checkNoCondorcet`. -/
def defeatersOfList (l : List (Fin n × Fin n)) (x : Fin n) : Fin n := (l.lookup x).getD x

/-! ### Winner sets of score rules -/

/-- `x` maximises the score `s`, as the checkers compute it. -/
def isMaxB (s : Fin n → Int) (x : Fin n) : Bool := (List.finRange n).all fun y => decide (s y ≤ s x)

theorem isMaxB_iff (s : Fin n → Int) (x : Fin n) : isMaxB s x = true ↔ ∀ y, s y ≤ s x := by
  unfold isMaxB
  simp only [List.all_eq_true, decide_eq_true_eq, List.mem_finRange, true_implies]

/-- `W` is exactly the set of maximisers of `s` (checked alternative by alternative). -/
def checkWinnerSet (s : Fin n → Int) (W : List (Fin n)) : Bool :=
  (List.finRange n).all fun x => decide (x ∈ W) == isMaxB s x

theorem checkWinnerSet_sound (s : Fin n → Int) (W : List (Fin n))
    (h : checkWinnerSet s W = true) : ∀ x, x ∈ W ↔ ∀ y, s y ≤ s x := by
  intro x
  have hx := beq_iff_eq.mp (List.all_eq_true.mp h x (List.mem_finRange x))
  rw [← isMaxB_iff, ← hx]
  simp

theorem checkWinnerSet_complete (s : Fin n → Int) (W : List (Fin n))
    (h : ∀ x, x ∈ W ↔ ∀ y, s y ≤ s x) : checkWinnerSet s W = true := by
  apply List.all_eq_true.mpr
  intro x _
  apply beq_iff_eq.mpr
  have hx := h x
  rw [← isMaxB_iff] at hx
  by_cases hw : x ∈ W
  · simp only [hw, decide_true]; exact (hx.mp hw).symm
  · simp only [hw, decide_false]
    cases hm : isMaxB s x
    · rfl
    · exact absurd (hx.mpr hm) hw

/-! ### Plurality -/

/-- Number of ballots ranking `x` first. -/
def firsts (P : Profile n) (x : Fin n) : Nat := (P.filter fun b => decide (b.head? = some x)).length

def IsPluralityWinner (P : Profile n) (x : Fin n) : Prop := ∀ y, firsts P y ≤ firsts P x

/-- `W` is the exact plurality winner set of the valid profile `P`. -/
def checkPlurality (P : Profile n) (W : List (Fin n)) : Bool :=
  validB P && checkWinnerSet (fun y => (firsts P y : Int)) W

theorem plurality_sound (P : Profile n) (W : List (Fin n)) (h : checkPlurality P W = true) :
    ∀ x, x ∈ W ↔ IsPluralityWinner P x := by
  simp only [checkPlurality, Bool.and_eq_true] at h
  intro x
  rw [checkWinnerSet_sound _ W h.2 x]
  unfold IsPluralityWinner
  exact forall_congr' fun y => Int.ofNat_le

/-! ### Borda -/

/-- Borda score: on each ballot, `n - 1 - position` points (best first, position from 0). -/
def borda (P : Profile n) (x : Fin n) : Nat := (P.map fun b => n - 1 - b.idxOf x).sum

def IsBordaWinner (P : Profile n) (x : Fin n) : Prop := ∀ y, borda P y ≤ borda P x

/-- `W` is the exact Borda winner set of the valid profile `P`. -/
def checkBorda (P : Profile n) (W : List (Fin n)) : Bool :=
  validB P && checkWinnerSet (fun y => (borda P y : Int)) W

theorem borda_sound (P : Profile n) (W : List (Fin n)) (h : checkBorda P W = true) :
    ∀ x, x ∈ W ↔ IsBordaWinner P x := by
  simp only [checkBorda, Bool.and_eq_true] at h
  intro x
  rw [checkWinnerSet_sound _ W h.2 x]
  unfold IsBordaWinner
  exact forall_congr' fun y => Int.ofNat_le

/-- The certificate's `scores` field is a convenience: the checker compares it with the recomputed
scores and never uses it otherwise. -/
def checkBordaScores (P : Profile n) (scores : List Nat) : Bool :=
  scores == (List.finRange n).map (borda P)

/-! ### Copeland -/

/-- Copeland score: pairwise majority wins minus pairwise majority losses. -/
def copeland (P : Profile n) (x : Fin n) : Int :=
  ((List.finRange n).countP fun y => decide (0 < margin P x y) : Int) -
  ((List.finRange n).countP fun y => decide (margin P x y < 0) : Int)

def IsCopelandWinner (P : Profile n) (x : Fin n) : Prop := ∀ y, copeland P y ≤ copeland P x

/-- `W` is the exact Copeland winner set of the valid profile `P`. -/
def checkCopeland (P : Profile n) (W : List (Fin n)) : Bool :=
  validB P && checkWinnerSet (copeland P) W

theorem copeland_sound (P : Profile n) (W : List (Fin n)) (h : checkCopeland P W = true) :
    ∀ x, x ∈ W ↔ IsCopelandWinner P x := by
  simp only [checkCopeland, Bool.and_eq_true] at h
  exact checkWinnerSet_sound _ W h.2

theorem checkPlurality_complete (P : Profile n) (W : List (Fin n)) (hv : P.Valid)
    (h : ∀ x, x ∈ W ↔ IsPluralityWinner P x) : checkPlurality P W = true := by
  simp only [checkPlurality, Bool.and_eq_true, (validB_iff P).mpr hv, true_and]
  apply checkWinnerSet_complete
  intro x
  rw [h x]
  exact forall_congr' fun y => Int.ofNat_le.symm

theorem checkBorda_complete (P : Profile n) (W : List (Fin n)) (hv : P.Valid)
    (h : ∀ x, x ∈ W ↔ IsBordaWinner P x) : checkBorda P W = true := by
  simp only [checkBorda, Bool.and_eq_true, (validB_iff P).mpr hv, true_and]
  apply checkWinnerSet_complete
  intro x
  rw [h x]
  exact forall_congr' fun y => Int.ofNat_le.symm

theorem checkCopeland_complete (P : Profile n) (W : List (Fin n)) (hv : P.Valid)
    (h : ∀ x, x ∈ W ↔ IsCopelandWinner P x) : checkCopeland P W = true := by
  simp only [checkCopeland, Bool.and_eq_true, (validB_iff P).mpr hv, true_and]
  exact checkWinnerSet_complete _ W h

/-! ### Resolute rules with a tie-break order -/

/-- The rules a manipulation certificate may name. `dictator i` elects voter `i`'s top choice. -/
inductive Rule where
  | plurality
  | borda
  | copeland
  | dictator (i : Nat)
  deriving DecidableEq, Repr

/-- The score each rule maximises. -/
def Rule.score : Rule → Profile n → Fin n → Int
  | .plurality, P, x => firsts P x
  | .borda, P, x => Voting.borda P x
  | .copeland, P, x => Voting.copeland P x
  | .dictator i, P, x => if (P.getD i []).head? = some x then 1 else 0

/-- The resolute outcome: the first alternative of the tie-break order `t` that maximises the score. -/
def outcome (r : Rule) (t : Ballot n) (P : Profile n) : Option (Fin n) :=
  t.find? fun x => isMaxB (r.score P) x

/-- The outcome is a maximiser of the rule's score (so a plurality, Borda or Copeland winner). -/
theorem outcome_isMax {r : Rule} {t : Ballot n} {P : Profile n} {x : Fin n}
    (h : outcome r t P = some x) : ∀ y, r.score P y ≤ r.score P x :=
  (isMaxB_iff _ x).mp (List.find?_some h)

/-- The outcome is an alternative of the tie-break order. -/
theorem outcome_mem {r : Rule} {t : Ballot n} {P : Profile n} {x : Fin n}
    (h : outcome r t P = some x) : x ∈ t :=
  List.mem_of_find?_eq_some h

/-- Ballot `b` strictly prefers outcome `a` to outcome `c` (both must exist). -/
def better (b : Ballot n) : Option (Fin n) → Option (Fin n) → Bool
  | some a, some c => prefers b a c
  | _, _ => false

/-- Voter `i` (an index into the profile) gains by some valid misreport, under rule `r` made resolute
by the tie-break order `t`. Preferences are voter `i`'s sincere ballot `P.getD i []`. -/
def Manipulable (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat) : Prop :=
  i < P.length ∧ ∃ b' : Ballot n, b'.Valid ∧ better (P.getD i []) (outcome r t (P.set i b')) (outcome r t P) = true

/-- No valid misreport of voter `i` gives an outcome voter `i` strictly prefers. -/
def NotManipulable (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat) : Prop :=
  i < P.length ∧ ∀ b' : Ballot n, b'.Valid → better (P.getD i []) (outcome r t (P.set i b')) (outcome r t P) = false

/-- The common preconditions: valid profile, valid tie-break order, voter in range. -/
def setupB (t : Ballot n) (P : Profile n) (i : Nat) : Bool :=
  validB P && decide t.Valid && decide (i < P.length)

/-- Manipulation claim with the misreport `b'` as witness. -/
def checkManipulation (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat) (b' : Ballot n) : Bool :=
  setupB t P i && decide b'.Valid && better (P.getD i []) (outcome r t (P.set i b')) (outcome r t P)

theorem manipulation_sound (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat) (b' : Ballot n)
    (h : checkManipulation r t P i b' = true) : Manipulable r t P i := by
  simp only [checkManipulation, setupB, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.2, b', h.1.2, h.2⟩

theorem checkManipulation_complete (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat)
    (hv : P.Valid) (ht : t.Valid) (h : Manipulable r t P i) :
    ∃ b', checkManipulation r t P i b' = true := by
  obtain ⟨hi, b', hb, hgain⟩ := h
  refine ⟨b', ?_⟩
  simp only [checkManipulation, setupB, Bool.and_eq_true, decide_eq_true_eq, (validB_iff P).mpr hv]
  exact ⟨⟨⟨⟨trivial, ht⟩, hi⟩, hb⟩, hgain⟩

/-! ### Exhaustive enumeration of ballots -/

/-- All duplicate-free lists of length `k` over `Fin n` (for `k = n`: the `n!` valid ballots). -/
def arrangements (n : Nat) : Nat → List (Ballot n)
  | 0 => [[]]
  | k + 1 => (arrangements n k).flatMap fun l =>
      ((List.finRange n).filter fun x => !(l.contains x)).map fun x => x :: l

theorem mem_arrangements_of_nodup : ∀ (l : Ballot n), l.Nodup → l ∈ arrangements n l.length
  | [], _ => by simp [arrangements]
  | x :: r, h => by
    have hx : x ∉ r := (List.nodup_cons.mp h).1
    have ih := mem_arrangements_of_nodup r (List.nodup_cons.mp h).2
    simp only [List.length_cons, arrangements, List.mem_flatMap, List.mem_map, List.mem_filter,
      List.mem_finRange, true_and]
    refine ⟨r, ih, x, ?_, rfl⟩
    simpa using hx

/-- Every valid ballot is enumerated. -/
theorem mem_arrangements {b : Ballot n} (h : b.Valid) : b ∈ arrangements n n := by
  have := mem_arrangements_of_nodup b h.1
  rwa [h.2] at this

/-- Not-manipulable claim: every one of the `n!` valid misreports is tried. No witness. -/
def checkNoManipulation (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat) : Bool :=
  setupB t P i && (arrangements n n).all fun b' =>
    !(better (P.getD i []) (outcome r t (P.set i b')) (outcome r t P))

theorem noManipulation_sound (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat)
    (h : checkNoManipulation r t P i = true) : NotManipulable r t P i := by
  simp only [checkNoManipulation, setupB, Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨h.1.2, fun b' hb => ?_⟩
  have := List.all_eq_true.mp h.2 b' (mem_arrangements hb)
  simpa using this

/-- The two manipulation claims exclude each other. -/
theorem not_manipulable_and_not (r : Rule) (t : Ballot n) (P : Profile n) (i : Nat)
    (h1 : Manipulable r t P i) (h2 : NotManipulable r t P i) : False := by
  obtain ⟨_, b', hb, hgain⟩ := h1
  rw [h2.2 b' hb] at hgain
  exact Bool.false_ne_true hgain

end Custodes.Social.Voting
