import Custodes.Games.Normal

/-! # The prisoner's dilemma played twice, with memory

Two players play the same game two rounds; in the second round each of them knows what the other did in the first. A plan
says what to do first and how to answer either act of the other: eight plans, so a table of 8 x 8 payoffs.

* `repeated_table`: the 64 numbers for each player are the payoffs of that game.
* `nash_iff`, `defection_only`: the only pure equilibrium of the table is defection in both rounds, whatever was seen.
* `history_matters`: a table that ignores the first round pays something else at the plans 1 and 7, and still has
  (7, 7) as an equilibrium. So a certificate that (7, 7) is an equilibrium does not show that its table is the right one.
* `full_equilibrium`: a full strategy may also look at the own first act. The 32 full strategies reduce to the eight
  plans without changing a payoff, so nothing is lost by the smaller table.

What this does not say: anything about more than two rounds, about an end that the players do not know, about later
payoffs that count less, or about mixed strategies.
-/

namespace Custodes.Games.Repeated

/-- One round. Act 0 cooperates, act 1 defects; `pd i a b` is what player `i` gets when player 0 does `a` and player 1 does `b`. -/
def pd (i a b : Fin 2) : ℚ := (![![![3, 0], ![5, 1]], ![![3, 5], ![0, 1]]] : Fin 2 → Fin 2 → Fin 2 → ℚ) i a b

/-- A plan for two rounds: number `4 a + 2 r + q` acts `a` first, then `r` after cooperation and `q` after defection. -/
def first (x : Fin 8) : Fin 2 := ⟨x.val / 4, by omega⟩

/-- What plan `x` does in the second round after it saw `seen`. -/
def reply (x : Fin 8) (seen : Fin 2) : Fin 2 := ⟨(if seen = 0 then x.val / 2 else x.val) % 2, Nat.mod_lt _ (by decide)⟩

/-- What player `i` gets in both rounds together when player 0 follows plan `x` and player 1 plan `y`. -/
def total (i : Fin 2) (x y : Fin 8) : ℚ := pd i (first x) (first y) + pd i (reply x (first y)) (reply y (first x))

/-- The same two rounds when the second act does not look at the first: history is dropped. -/
def dropped (i : Fin 2) (x y : Fin 8) : ℚ := pd i (first x) (first y) + pd i (reply x 0) (reply y 0)

/-- The numbers 0 to 7 are all plans, each once. -/
theorem plan_bijective : Function.Bijective fun x : Fin 8 => (first x, reply x) := by decide +kernel

abbrev S8 : Fin 2 → ℕ := ![8, 8]

/-- The payoffs of player 0, row by row: the plan of player 0 picks the row, that of player 1 the column. -/
def t0 : List ℚ := [6, 6, 3, 3, 3, 3, 0, 0, 6, 6, 3, 3, 5, 5, 1, 1, 8, 8, 4, 4, 3, 3, 0, 0, 8, 8, 4, 4, 5, 5, 1, 1,
  8, 5, 8, 5, 4, 1, 4, 1, 8, 5, 8, 5, 6, 2, 6, 2, 10, 6, 10, 6, 4, 1, 4, 1, 10, 6, 10, 6, 6, 2, 6, 2]

/-- The payoffs of player 1 in the same order. -/
def t1 : List ℚ := [6, 6, 8, 8, 8, 8, 10, 10, 6, 6, 8, 8, 5, 5, 6, 6, 3, 3, 4, 4, 8, 8, 10, 10, 3, 3, 4, 4, 5, 5, 6, 6,
  3, 5, 3, 5, 4, 6, 4, 6, 3, 5, 3, 5, 1, 2, 1, 2, 0, 1, 0, 1, 4, 6, 4, 6, 0, 1, 0, 1, 1, 2, 1, 2]

/-- The table of the certificates in python/corpus/heldout is the table of the game played twice. -/
theorem repeated_table : ofTable S8 ![t0, t1] = fun i p => total i (p 0) (p 1) := by
  funext i p; revert i p; decide +kernel

/-- Neither player gains by another plan. -/
def IsEq (x y : Fin 8) : Prop := (∀ a, total 0 a y ≤ total 0 x y) ∧ ∀ b, total 1 x b ≤ total 1 x y

instance (x y : Fin 8) : Decidable (IsEq x y) := by unfold IsEq; infer_instance

/-- An equilibrium of the table is an equilibrium of the game played twice, and the reverse. -/
theorem nash_iff (p : Profile 2 S8) : IsPureNash (ofTable S8 ![t0, t1]) p ↔ IsEq (p 0) (p 1) := by
  rw [repeated_table]
  constructor
  · intro h
    exact ⟨fun a => h 0 a, fun b => h 1 b⟩
  · rintro ⟨h0, h1⟩
    exact Fin.forall_fin_two.2 ⟨fun a => h0 a, fun b => h1 b⟩

/-- The only pure equilibrium: both defect in both rounds, whatever they saw. -/
theorem defection_only : ∀ x y, IsEq x y ↔ x = 7 ∧ y = 7 := by decide +kernel

/-- Plan 1 cooperates and then copies. Against plan 7 it gets 1 and the other 6; without the memory the table would say 0
and 10. In that wrong table (7, 7) is an equilibrium as well. -/
theorem history_matters : total 0 1 7 = 1 ∧ total 1 1 7 = 6 ∧ dropped 0 1 7 = 0 ∧ dropped 1 1 7 = 10 ∧
    (∀ a, dropped 0 a 7 ≤ dropped 0 7 7) ∧ ∀ b, dropped 1 7 b ≤ dropped 1 7 7 := by decide +kernel

/-- Plan 1 against itself pays 6, and plan 3, which cooperates and then defects, gets 8 there. -/
theorem copy_refuted : total 0 1 1 = 6 ∧ total 0 3 1 = 8 := by decide +kernel

/-- A full strategy: the first act, and a second act that may look at both first acts, the own one and the other. -/
abbrev Full := Fin 2 × (Fin 2 → Fin 2 → Fin 2)

/-- What player `i` gets in both rounds together when the players follow the full strategies `P` and `Q`. -/
def totalFull (i : Fin 2) (P Q : Full) : ℚ := pd i P.1 Q.1 + pd i (P.2 P.1 Q.1) (Q.2 Q.1 P.1)

/-- The plan that a full strategy follows when it is played: its answers after its own first act. -/
def reduce (P : Full) : Fin 8 := ⟨4 * P.1.val + 2 * (P.2 P.1 0).val + (P.2 P.1 1).val, by omega⟩

/-- A full strategy pays what its plan pays. -/
theorem totalFull_eq : ∀ i P Q, totalFull i P Q = total i (reduce P) (reduce Q) := by decide +kernel

/-- Every plan is the plan of some full strategy. -/
theorem reduce_surjective : Function.Surjective reduce := by decide +kernel

/-- Two full strategies are an equilibrium exactly when both reduce to plan 7. -/
theorem full_equilibrium (P Q : Full) : ((∀ P', totalFull 0 P' Q ≤ totalFull 0 P Q) ∧ ∀ Q', totalFull 1 P Q' ≤ totalFull 1 P Q) ↔
    reduce P = 7 ∧ reduce Q = 7 := by
  simp only [totalFull_eq]
  rw [← reduce_surjective.forall (p := fun a => total 0 a (reduce Q) ≤ total 0 (reduce P) (reduce Q)),
    ← reduce_surjective.forall (p := fun b => total 1 (reduce P) b ≤ total 1 (reduce P) (reduce Q))]
  exact defection_only _ _

end Custodes.Games.Repeated
