/-!
F3 feasibility spike: Condorcet winners and the no-Condorcet-winner impossibility certificate.

Objects. `n` alternatives are `Fin n`. A ballot is a strict ranking written best first, as a list
of alternatives; a profile is a list of ballots (one per voter, repeats allowed). Voter `v` prefers
`x` to `y` when `x` occurs earlier in `v`'s list. Ballot validity (a permutation of all `n`
alternatives) is a separate decidable predicate; the soundness theorem does not need it, because
the claim is stated about the same `prefers` relation the checker uses.

Claim kinds.
* `IsCondorcetWinner P x`: `x` beats every other alternative by a strict majority
  (`margin P x y > 0`).
* `NoCondorcetWinner P`: no alternative is a Condorcet winner.

Impossibility witness. A defeater for every alternative: a map `w` with `w x ≠ x` and
`margin P (w x) x ≥ 0` (the defeater beats or ties `x`). A majority cycle among some alternatives is
NOT accepted as a witness: an alternative outside the cycle may beat every member.

The margins are integers; the theorem is stated over the integer margins themselves, which are the
real objects here (no rounding anywhere).
-/

namespace F2prep.Condorcet

abbrev Ballot (n : Nat) := List (Fin n)
abbrev Profile (n : Nat) := List (Ballot n)

/-- A ballot is valid when it lists every alternative exactly once. -/
def Ballot.Valid {n : Nat} (b : Ballot n) : Prop := b.Nodup ∧ b.length = n

instance {n : Nat} (b : Ballot n) : Decidable b.Valid := by
  unfold Ballot.Valid; infer_instance

/-- Voter with ballot `b` ranks `x` strictly above `y`. -/
def prefers {n : Nat} (b : Ballot n) (x y : Fin n) : Bool := b.idxOf x < b.idxOf y

/-- Number of voters ranking `x` above `y`. -/
def support {n : Nat} (P : Profile n) (x y : Fin n) : Nat := (P.filter (fun b => prefers b x y)).length

/-- Majority margin of `x` over `y`: supporters of `x` minus supporters of `y`. -/
def margin {n : Nat} (P : Profile n) (x y : Fin n) : Int :=
  (support P x y : Int) - (support P y x : Int)

theorem margin_antisymm {n : Nat} (P : Profile n) (x y : Fin n) : margin P x y = - margin P y x := by
  unfold margin; omega

/-- `x` beats every other alternative by a strict majority. -/
def IsCondorcetWinner {n : Nat} (P : Profile n) (x : Fin n) : Prop :=
  ∀ y : Fin n, y ≠ x → 0 < margin P x y

/-- No alternative is a Condorcet winner. -/
def NoCondorcetWinner {n : Nat} (P : Profile n) : Prop := ∀ x : Fin n, ¬ IsCondorcetWinner P x

instance {n : Nat} (P : Profile n) (x : Fin n) : Decidable (IsCondorcetWinner P x) := by
  unfold IsCondorcetWinner; infer_instance

instance {n : Nat} (P : Profile n) : Decidable (NoCondorcetWinner P) := by
  unfold NoCondorcetWinner; infer_instance

/-! ### Checkers -/

/-- Positive claim: the pairwise margins of `x` against every other alternative are all positive.
(The witness is the profile itself; the margins are recomputed, never read.) -/
def checkCondorcetWinner {n : Nat} (P : Profile n) (x : Fin n) : Bool :=
  (List.finRange n).all fun y => y == x || decide (0 < margin P x y)

theorem checkCondorcetWinner_sound {n : Nat} (P : Profile n) (x : Fin n)
    (h : checkCondorcetWinner P x = true) : IsCondorcetWinner P x := by
  intro y hy
  have := List.all_eq_true.mp h y (List.mem_finRange y)
  simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at this
  rcases this with h1 | h1
  · exact absurd h1 hy
  · exact h1

/-- Impossibility claim: `w x` is a defeater of `x` for every `x`
(different from `x`, and beats or ties it: `margin P x (w x) ≤ 0`). -/
def checkNoCondorcet {n : Nat} (P : Profile n) (w : Fin n → Fin n) : Bool :=
  (List.finRange n).all fun x => w x != x && decide (margin P x (w x) ≤ 0)

theorem checkNoCondorcet_sound {n : Nat} (P : Profile n) (w : Fin n → Fin n)
    (h : checkNoCondorcet P w = true) : NoCondorcetWinner P := by
  intro x hx
  have := List.all_eq_true.mp h x (List.mem_finRange x)
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at this
  obtain ⟨hne, hle⟩ := this
  have := hx (w x) hne
  omega

/-- Completeness: whenever there is no Condorcet winner, a defeater map exists that the checker
accepts. (So refusing a witness never means the claim is false; only that the witness is.) -/
theorem checkNoCondorcet_complete {n : Nat} (P : Profile n) (h : NoCondorcetWinner P) :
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
  apply List.all_eq_true.mpr
  intro x _
  have := Classical.choose_spec (hd x)
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq]
  exact this

/-! ### Example: Condorcet's paradox, three voters, three alternatives

Alternatives `0 = A`, `1 = B`, `2 = C`. Ballots `A > B > C`, `B > C > A`, `C > A > B`.
Each pairwise contest is won 2 to 1, and the majority relation cycles A > B > C > A. -/

def paradox : Profile 3 := [[0, 1, 2], [1, 2, 0], [2, 0, 1]]

theorem paradox_valid : paradox.all (fun b => decide b.Valid) = true := by decide

/-- Defeaters: C defeats A, A defeats B, B defeats C. -/
def paradoxDefeaters : Fin 3 → Fin 3
  | ⟨0, _⟩ => 2
  | ⟨1, _⟩ => 0
  | _ => 1

theorem paradox_check : checkNoCondorcet paradox paradoxDefeaters = true := by decide

theorem paradox_no_winner : NoCondorcetWinner paradox :=
  checkNoCondorcet_sound paradox paradoxDefeaters paradox_check

/-- The decision procedure agrees without any witness. -/
theorem paradox_no_winner_decide : NoCondorcetWinner paradox := by decide

/-- Planted fault: a "cycle-only" witness that sends an alternative to itself is refused. -/
theorem paradox_self_defeater_refused :
    checkNoCondorcet paradox (fun x => if x = 2 then 1 else 0) = false := by decide

/-! ### Control: a profile with a Condorcet winner

Ballots `A > B > C`, `A > C > B`, `B > C > A`: A beats B 2 to 1 and C 2 to 1. -/

def withWinner : Profile 3 := [[0, 1, 2], [0, 2, 1], [1, 2, 0]]

theorem withWinner_A : IsCondorcetWinner withWinner 0 :=
  checkCondorcetWinner_sound withWinner 0 (by decide)

/-- Every defeater map is refused, because A has no defeater. -/
theorem withWinner_no_witness : ∀ w : Fin 3 → Fin 3, checkNoCondorcet withWinner w = false := by
  intro w
  cases h : checkNoCondorcet withWinner w
  · rfl
  · exact absurd (withWinner_A) (checkNoCondorcet_sound withWinner w h 0)

/-! ### Tie case: two voters with opposite ballots. Every margin is 0, so every alternative is tied
with every other and there is no Condorcet winner; a defeater that only ties is accepted. -/

def tie : Profile 2 := [[0, 1], [1, 0]]

theorem tie_no_winner : NoCondorcetWinner tie :=
  checkNoCondorcet_sound tie (fun x => if x = 0 then 1 else 0) (by decide)

end F2prep.Condorcet

#print axioms F2prep.Condorcet.paradox_no_winner
#print axioms F2prep.Condorcet.checkNoCondorcet_sound
#print axioms F2prep.Condorcet.checkNoCondorcet_complete
#print axioms F2prep.Condorcet.withWinner_no_witness
