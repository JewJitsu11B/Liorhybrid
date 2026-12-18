import Custodes.Social.Voting

/-! # Examples and planted faults for `Custodes.Social.Voting`

Every accepted example is a checker evaluated by the kernel (`decide`) and closed by the matching soundness
theorem; every planted fault is a checker the kernel evaluates to `false`. Alternatives are written
`0 = A`, `1 = B`, `2 = C`, `3 = D`. Sources are listed in the plan's corpus table (all unvalidated).
-/

namespace Custodes.Social.Voting.Examples

open Custodes.Social.Voting

/-! ### Condorcet's paradox: three voters, three alternatives

Ballots `A > B > C`, `B > C > A`, `C > A > B`. Each pairwise contest is won 2 to 1 and the majority
relation cycles A > B > C > A. -/

def paradox : Profile 3 := [[0, 1, 2], [1, 2, 0], [2, 0, 1]]

theorem paradox_valid : paradox.Valid := by decide

/-- Defeaters as the certificate lists them: C defeats A, A defeats B, B defeats C. -/
def paradoxDefeaters : Fin 3 → Fin 3 := defeatersOfList [(0, 2), (1, 0), (2, 1)]

theorem paradox_check : checkNoCondorcet paradox paradoxDefeaters = true := by decide

theorem paradox_no_winner : NoCondorcetWinner paradox :=
  checkNoCondorcet_sound paradox paradoxDefeaters paradox_check

/-- The decision procedure agrees without any witness. -/
theorem paradox_no_winner_decide : NoCondorcetWinner paradox := by decide

/-- Planted fault: a defeater equal to its alternative (A sent to A). -/
theorem paradox_self_defeater_refused :
    checkNoCondorcet paradox (defeatersOfList [(0, 0), (1, 0), (2, 1)]) = false := by decide

/-- Planted fault: a defeater that loses strictly (B is beaten by A, so B does not defeat A). -/
theorem paradox_losing_defeater_refused :
    checkNoCondorcet paradox (defeatersOfList [(0, 1), (1, 0), (2, 1)]) = false := by decide

/-- Planted fault: the defeater list misses an alternative (C has none). -/
theorem paradox_missing_defeater_refused :
    checkNoCondorcet paradox (defeatersOfList [(0, 2), (1, 0)]) = false := by decide

/-- Every alternative of the paradox ties at Copeland score 0: the winner set is all three. -/
theorem paradox_copeland_all : ∀ x, x ∈ ([0, 1, 2] : List (Fin 3)) ↔ IsCopelandWinner paradox x :=
  copeland_sound paradox [0, 1, 2] (by decide)

/-! ### Cycle-only witness (fixture `condorcet_paradox_cycle_only`)

Four alternatives; D is ranked first by every voter and A, B, C cycle below it. D is a Condorcet winner,
so a witness that only names the 3-cycle (and therefore no defeater for D) is refused, and so is every
other witness. -/

def cycleOnly : Profile 4 := [[3, 0, 1, 2], [3, 1, 2, 0], [3, 2, 0, 1]]

theorem cycleOnly_D_wins : IsCondorcetWinner cycleOnly 3 :=
  checkCondorcetWinner_sound cycleOnly 3 (by decide)

theorem cycleOnly_cycle_refused :
    checkNoCondorcet cycleOnly (defeatersOfList [(0, 2), (1, 0), (2, 1)]) = false := by decide

theorem cycleOnly_every_witness_refused :
    ∀ w : Fin 4 → Fin 4, checkNoCondorcet cycleOnly w = false := by
  intro w
  cases h : checkNoCondorcet cycleOnly w
  · rfl
  · exact absurd cycleOnly_D_wins (checkNoCondorcet_sound cycleOnly w h 3)

/-! ### A profile with a Condorcet winner (fixture `condorcet_winner_simple`)

Ballots `A > B > C`, `A > C > B`, `B > C > A`: A beats B 2 to 1 and C 2 to 1. -/

def withWinner : Profile 3 := [[0, 1, 2], [0, 2, 1], [1, 2, 0]]

theorem withWinner_A : IsCondorcetWinner withWinner 0 :=
  checkCondorcetWinner_sound withWinner 0 (by decide)

/-- Planted fault: B is not a Condorcet winner. -/
theorem withWinner_B_refused : checkCondorcetWinner withWinner 1 = false := by decide

/-- Every defeater map is refused, because A has no defeater. -/
theorem withWinner_no_witness : ∀ w : Fin 3 → Fin 3, checkNoCondorcet withWinner w = false := by
  intro w
  cases h : checkNoCondorcet withWinner w
  · rfl
  · exact absurd withWinner_A (checkNoCondorcet_sound withWinner w h 0)

/-! ### Ties (fixture `two_voter_tie_no_winner`)

Two voters with opposite ballots: every margin is 0, there is no Condorcet winner, and a defeater that
only ties is accepted. -/

def tie : Profile 2 := [[0, 1], [1, 0]]

theorem tie_no_winner : NoCondorcetWinner tie :=
  checkNoCondorcet_sound tie (defeatersOfList [(0, 1), (1, 0)]) (by decide)

theorem tie_plurality_both : ∀ x, x ∈ ([0, 1] : List (Fin 2)) ↔ IsPluralityWinner tie x :=
  plurality_sound tie [0, 1] (by decide)

/-- Planted fault: a winner set off by one (only A) is refused for a tie. -/
theorem tie_plurality_one_refused : checkPlurality tie [0] = false := by decide

/-! ### Borda against Condorcet (fixture `borda_vs_condorcet`)

Three voters `A > B > C` and two voters `B > C > A`, written with counts. A beats B and C 3 to 2, so A is
the Condorcet winner; Borda scores are A 6, B 7, C 2, so B is the Borda winner. -/

def bordaVsCondorcet : Profile 3 := Profile.ofCounts [(3, [0, 1, 2]), (2, [1, 2, 0])]

theorem bordaVsCondorcet_A_condorcet : IsCondorcetWinner bordaVsCondorcet 0 :=
  checkCondorcetWinner_sound bordaVsCondorcet 0 (by decide)

theorem bordaVsCondorcet_B_borda : ∀ x, x ∈ ([1] : List (Fin 3)) ↔ IsBordaWinner bordaVsCondorcet x :=
  borda_sound bordaVsCondorcet [1] (by decide)

theorem bordaVsCondorcet_scores : checkBordaScores bordaVsCondorcet [6, 7, 2] = true := by decide

/-- Planted fault: the Condorcet winner A claimed as Borda winner. -/
theorem bordaVsCondorcet_A_borda_refused : checkBorda bordaVsCondorcet [0] = false := by decide

/-- Planted fault: a wrong scores field. -/
theorem bordaVsCondorcet_scores_refused : checkBordaScores bordaVsCondorcet [7, 6, 2] = false := by
  decide

/-- Planted fault: the two ballots' counts swapped (two `A > B > C`, three `B > C > A`) changes the
Condorcet winner, so the original claim is refused on the swapped profile. -/
theorem bordaVsCondorcet_swapped_counts_refused :
    checkCondorcetWinner (Profile.ofCounts (n := 3) [(2, [0, 1, 2]), (3, [1, 2, 0])]) 0 = false := by
  decide

/-! ### Plurality elects the Condorcet loser (fixture `plurality_condorcet_loser`)

Four voters `A > B > C`, three `B > C > A`, two `C > B > A`. Plurality elects A (4 firsts), but A loses
both pairwise contests 4 to 5. -/

def pluralityLoser : Profile 3 := Profile.ofCounts [(4, [0, 1, 2]), (3, [1, 2, 0]), (2, [2, 1, 0])]

theorem pluralityLoser_A_plurality : ∀ x, x ∈ ([0] : List (Fin 3)) ↔ IsPluralityWinner pluralityLoser x :=
  plurality_sound pluralityLoser [0] (by decide)

theorem pluralityLoser_A_loses : margin pluralityLoser 0 1 < 0 ∧ margin pluralityLoser 0 2 < 0 := by
  decide

theorem pluralityLoser_B_condorcet : IsCondorcetWinner pluralityLoser 1 :=
  checkCondorcetWinner_sound pluralityLoser 1 (by decide)

/-! ### Copeland with a two-way winner set (fixture `copeland_tie`)

Ballots `A > B > C` and `B > A > C`: A and B tie, both beat C. Copeland scores A 1, B 1, C -2. -/

def copelandTie : Profile 3 := [[0, 1, 2], [1, 0, 2]]

theorem copelandTie_AB : ∀ x, x ∈ ([0, 1] : List (Fin 3)) ↔ IsCopelandWinner copelandTie x :=
  copeland_sound copelandTie [0, 1] (by decide)

/-- Planted faults: winner sets off by one in each direction. -/
theorem copelandTie_A_only_refused : checkCopeland copelandTie [0] = false := by decide
theorem copelandTie_all_refused : checkCopeland copelandTie [0, 1, 2] = false := by decide

/-! ### Manipulation under Borda by burying (fixture `borda_manipulation`)

Voter 0 sincerely `A > B > C`; voters 1 and 2 `B > A > C`. Borda: A 4, B 5, C 0, so B wins. Voter 0
reports `A > C > B` (burying B): A 4, B 4, C 1; the tie-break order `A, B, C` elects A, which voter 0
prefers to B. -/

def buryProfile : Profile 3 := [[0, 1, 2], [1, 0, 2], [1, 0, 2]]
def abc : Ballot 3 := [0, 1, 2]

theorem bury_outcome : outcome .borda abc buryProfile = some 1 := by decide

theorem bury_manipulable : Manipulable .borda abc buryProfile 0 :=
  manipulation_sound .borda abc buryProfile 0 [0, 2, 1] (by decide)

/-- Planted fault: a misreport that does not change the outcome (`C > A > B` still elects B). -/
theorem bury_no_change_refused : checkManipulation .borda abc buryProfile 0 [2, 0, 1] = false := by
  decide

/-- Planted fault: the same misreport claimed for voter 1, whose sincere favourite B already wins. -/
theorem bury_other_voter_refused : checkManipulation .borda abc buryProfile 1 [0, 2, 1] = false := by
  decide

/-- Planted fault: a misreport that is not a permutation (repeat). -/
theorem bury_invalid_misreport_refused :
    checkManipulation .borda abc buryProfile 0 [0, 0, 1] = false := by decide

/-- Planted fault: a tie-break order that is not a permutation. -/
theorem bury_invalid_tiebreak_refused :
    checkManipulation .borda [0, 0, 1] buryProfile 0 [0, 2, 1] = false := by decide

/-- Planted fault: a voter index out of range. -/
theorem bury_voter_out_of_range_refused :
    checkManipulation .borda abc buryProfile 3 [0, 2, 1] = false := by decide

/-- Voter 1 cannot gain: B, voter 1's favourite, already wins. Exhaustive over the 6 ballots. -/
theorem bury_voter1_not_manipulable : NotManipulable .borda abc buryProfile 1 :=
  noManipulation_sound .borda abc buryProfile 1 (by decide)

/-- The exhaustive check refuses the false claim that voter 0 cannot manipulate. -/
theorem bury_voter0_not_manipulable_refused : checkNoManipulation .borda abc buryProfile 0 = false := by
  decide

/-! ### Dictatorship (fixture `dictatorship_not_manipulable`)

Under the rule that elects voter 0's top choice, voter 0 always gets the favourite. -/

theorem dictator_not_manipulable : NotManipulable (.dictator 0) abc buryProfile 0 :=
  noManipulation_sound (.dictator 0) abc buryProfile 0 (by decide)

/-! ### Invalid profiles are refused by every checker -/

def badProfile : Profile 3 := [[0, 0, 1], [1, 2, 0]]
def shortProfile : Profile 3 := [[0, 1], [1, 2, 0]]

theorem bad_condorcet_refused : checkCondorcetWinner badProfile 0 = false := by decide
theorem bad_plurality_refused : checkPlurality badProfile [0, 1] = false := by decide
theorem short_borda_refused : checkBorda shortProfile [1] = false := by decide
theorem bad_no_condorcet_refused :
    checkNoCondorcet badProfile (defeatersOfList [(0, 1), (1, 0), (2, 0)]) = false := by decide

/-- Four alternatives: 24 ballots enumerated. -/
theorem arrangements_four : (arrangements 4 4).length = 24 := by decide

end Custodes.Social.Voting.Examples
