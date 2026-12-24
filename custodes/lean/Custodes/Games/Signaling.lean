import Custodes.Games.Normal

/-! # Signaling games: when a message can carry information (v0.1.9 step 3)

A sender sees the state of the world and sends one of two messages, which cost nothing; a receiver sees the message only
and picks an act. Two games with two states and two acts are worked out; the first three theorems are more general.

* `pooling_always`, `pooling_exists`: with any number of states and at least one act, one message always and the act that is
  best before any message are an equilibrium.
* `state_free_sender_unheard`: with two states, both possible, a sender whose payoff does not depend on the state, and who is
  never indifferent between two acts, is answered alike at both messages in every pure equilibrium in which the states send
  different messages.
* `nash_iff_equilibrium`, `common_table`, `conflict_table`: the payoff tables of the certificates in
  `python/corpus/signaling` are the tables of the two stated games, and an equilibrium of the table is one of the game.
* `common_equilibria`: with a common interest two pure equilibria separate the states and two pool them.
* `conflict_equilibria`, `conflict_no_separating`: with a sender who wants act 0 in every state, all of them pool.
* `deception_gain`: what that sender gains, and the receiver loses, while the receiver still believes the truthful code.
* `babbling_says_nothing`, `babbling_equilibrium`: the mixed equilibrium in which the message is a coin toss.

Nothing here says what a message means, that any speaker plays such a game, or why. The equilibria are in pure strategies,
except the one stated mixture; equilibria in mixed strategies that carry some information are not treated.
-/

namespace Custodes.Games.Signaling
open Finset

/-! ## Games with messages -/

/-- A game with messages: `w` states with a prior, two messages that cost nothing, `k` acts. The sender (player 0)
sees the state, the receiver (player 1) sees only the message. `v i ω a` is what player `i` gets. -/
structure Game (w k : ℕ) where
  prior : Fin w → ℚ
  v : Fin 2 → Fin w → Fin k → ℚ

variable {w k : ℕ}

/-- Expected payoff of player `i` when the sender plays `f` and the receiver answers with `g`. -/
def Game.ev (G : Game w k) (i : Fin 2) (f : Fin w → Fin 2) (g : Fin 2 → Fin k) : ℚ :=
  ∑ ω, G.prior ω * G.v i ω (g (f ω))

/-- Neither player gains by another pure strategy. -/
def IsEquilibrium (G : Game w k) (f : Fin w → Fin 2) (g : Fin 2 → Fin k) : Prop :=
  (∀ f' : Fin w → Fin 2, G.ev 0 f' g ≤ G.ev 0 f g) ∧ ∀ g' : Fin 2 → Fin k, G.ev 1 f g' ≤ G.ev 1 f g

instance (G : Game w k) (f : Fin w → Fin 2) (g : Fin 2 → Fin k) : Decidable (IsEquilibrium G f g) := by
  unfold IsEquilibrium; infer_instance

/-- Different states send different messages. -/
def Separating (f : Fin w → Fin 2) : Prop := Function.Injective f

/-- Every state sends the same message. -/
def Pooling (f : Fin w → Fin 2) : Prop := ∀ ω ω', f ω = f ω'

instance (f : Fin w → Fin 2) : Decidable (Separating f) := by unfold Separating; infer_instance

instance (f : Fin w → Fin 2) : Decidable (Pooling f) := by unfold Pooling; infer_instance

/-- One message always and one act always are an equilibrium, when the act is best before any message. -/
theorem pooling_always (G : Game w k) (m : Fin 2) (a : Fin k)
    (ha : ∀ b, ∑ ω, G.prior ω * G.v 1 ω b ≤ ∑ ω, G.prior ω * G.v 1 ω a) :
    IsEquilibrium G (fun _ => m) (fun _ => a) :=
  ⟨fun _ => le_rfl, fun g' => ha (g' m)⟩

/-- Every game with at least one act has an equilibrium in which the message says nothing. -/
theorem pooling_exists [NeZero k] (G : Game w k) : ∃ a, IsEquilibrium G (fun _ => 0) (fun _ => a) := by
  have : Nonempty (Fin k) := ⟨0⟩
  obtain ⟨a, -, ha⟩ := Finset.exists_max_image univ (fun a => ∑ ω, G.prior ω * G.v 1 ω a) univ_nonempty
  exact ⟨a, pooling_always G 0 a fun b => ha b (mem_univ b)⟩

/-- If the receiver answered the two messages differently, the sender would always send the one with the better answer:
both states are possible, so a sender who still separates them gives something away. -/
theorem state_free_sender_unheard (G : Game 2 k) (c : Fin k → ℚ) (hc : ∀ ω a, G.v 0 ω a = c a)
    (hinj : Function.Injective c) (hp : ∀ ω, 0 < G.prior ω) {f : Fin 2 → Fin 2} {g : Fin 2 → Fin k}
    (h : IsEquilibrium G f g) (hs : Separating f) : g 0 = g 1 := by
  by_contra hne
  have hcne : c (g 0) ≠ c (g 1) := fun e => hne (hinj e)
  have e1 : ∀ f', G.ev 0 f' g = G.prior 0 * c (g (f' 0)) + G.prior 1 * c (g (f' 1)) := by
    intro f'; simp only [Game.ev, Fin.sum_univ_two, hc]
  have h0 := h.1 (fun _ => 0)
  have h1 := h.1 (fun _ => 1)
  rw [e1, e1] at h0 h1
  have p0 := hp 0
  have p1 := hp 1
  have hf : f 0 ≠ f 1 := fun e => absurd (hs e) (by decide)
  have cs : (f 0 = 0 ∧ f 1 = 1) ∨ (f 0 = 1 ∧ f 1 = 0) := by
    revert hf; generalize f 0 = u; generalize f 1 = w; revert u w; decide
  rcases cs with ⟨a, b⟩ | ⟨a, b⟩ <;> rw [a, b] at h0 h1 <;> rcases lt_or_gt_of_ne hcne with l | l <;>
    nlinarith [mul_pos p0 (sub_pos.2 l), mul_pos p1 (sub_pos.2 l)]

/-! ## Two states, two messages, two acts: the game as a table -/

/-- The four pure strategies of either player: strategy `x` maps 0 to `x / 2` and 1 to `x % 2`. -/
def strat : Fin 4 → Fin 2 → Fin 2 := ![![0, 0], ![0, 1], ![1, 0], ![1, 1]]

/-- The numbers 0 to 3 are all strategies, each once. -/
theorem strat_bijective : Function.Bijective strat := by decide +kernel

/-- Strategies 1 and 2 separate the states, 0 and 3 pool them. -/
theorem labels : ∀ x, (Separating (strat x) ↔ x = 1 ∨ x = 2) ∧ (Pooling (strat x) ↔ x = 0 ∨ x = 3) := by decide +kernel

abbrev S4 : Fin 2 → ℕ := ![4, 4]

/-- The game as a table: player 0 picks the number of `f`, player 1 the number of `g`. -/
def tableOf (G : Game 2 2) : Fin 2 → Profile 2 S4 → ℚ := fun i p => G.ev i (strat (p 0)) (strat (p 1))

/-- An equilibrium of the table is an equilibrium of the game, and the reverse. -/
theorem nash_iff_equilibrium (G : Game 2 2) (p : Profile 2 S4) :
    IsPureNash (tableOf G) p ↔ IsEquilibrium G (strat (p 0)) (strat (p 1)) := by
  constructor
  · intro h
    refine ⟨fun f' => ?_, fun g' => ?_⟩
    · obtain ⟨a, rfl⟩ := strat_bijective.2 f'
      exact h 0 a
    · obtain ⟨a, rfl⟩ := strat_bijective.2 g'
      exact h 1 a
  · rintro ⟨h0, h1⟩
    refine Fin.forall_fin_two.2 ⟨fun a => ?_, fun a => ?_⟩
    · exact h0 (strat a)
    · exact h1 (strat a)

/-! ## The two games -/

/-- State 0 has probability 2/3. Both players get 1 when the act matches the state. -/
def common : Game 2 2 := ⟨![2/3, 1/3], fun _ ω a => if ω = a then 1 else 0⟩

/-- The same receiver; the sender gets 1 for act 0, whatever the state is. -/
def conflict : Game 2 2 :=
  ⟨![2/3, 1/3], fun i ω a => if i = 0 then (if a = 0 then 1 else 0) else (if ω = a then 1 else 0)⟩

theorem prior_isDist : IsDist common.prior ∧ IsDist conflict.prior := by decide +kernel

/-- Payoffs of a player who gets 1 when the act matches the state, as in the certificates: entry `4 * x + y` belongs to
sender strategy `x` and receiver strategy `y`. `gen_signaling_corpus.py --check` compares this line and the next. -/
def matchTbl : List ℚ := [2/3, 2/3, 1/3, 1/3, 2/3, 1, 0, 1/3, 2/3, 0, 1, 1/3, 2/3, 1/3, 2/3, 1/3]

/-- Payoffs of a player who gets 1 for act 0. -/
def act0Tbl : List ℚ := [1, 1, 0, 0, 1, 2/3, 1/3, 0, 1, 1/3, 2/3, 0, 1, 0, 1, 0]

/-- The numbers in the certificates of the common game are its expected payoffs. -/
theorem common_table : ofTable S4 ![matchTbl, matchTbl] = tableOf common := by
  funext i p; revert i p; decide +kernel

/-- The numbers in the certificates of the conflict game are its expected payoffs. -/
theorem conflict_table : ofTable S4 ![act0Tbl, matchTbl] = tableOf conflict := by
  funext i p; revert i p; decide +kernel

/-- Common interest: the truthful code and its mirror are equilibria, and so are two that pool. -/
theorem common_equilibria : ∀ x y : Fin 4, IsEquilibrium common (strat x) (strat y) ↔
    (x, y) ∈ ([(0, 0), (1, 1), (2, 2), (3, 0)] : List (Fin 4 × Fin 4)) := by decide +kernel

/-- A sender who wants act 0: all four pure equilibria pool. -/
theorem conflict_equilibria : ∀ x y : Fin 4, IsEquilibrium conflict (strat x) (strat y) ↔
    (x, y) ∈ ([(0, 0), (0, 1), (3, 0), (3, 2)] : List (Fin 4 × Fin 4)) := by decide +kernel

/-- No pure equilibrium of the conflict game has a message that tells the state. -/
theorem conflict_no_separating : ∀ f g : Fin 2 → Fin 2, IsEquilibrium conflict f g → ¬ Separating f := by decide +kernel

/-- The receiver believes the truthful code (strategy 1). The sender gets 2/3 by keeping to it and 1 by always sending
message 0; the receiver gets 1 in the first case and 2/3 in the second. -/
theorem deception_gain : conflict.ev 0 (strat 1) (strat 1) = 2/3 ∧ conflict.ev 0 (strat 0) (strat 1) = 1 ∧
    conflict.ev 1 (strat 1) (strat 1) = 1 ∧ conflict.ev 1 (strat 0) (strat 1) = 2/3 := by decide +kernel

/-! ## A message that says nothing -/

/-- Probability that a sender who mixes over the four strategies with `σ` sends message `m` in state `ω`. -/
def sends (σ : Fin 4 → ℚ) (ω m : Fin 2) : ℚ := ∑ x, if strat x ω = m then σ x else 0

/-- Half the time message 0, half the time message 1, in either state. -/
def babble : Fin 4 → ℚ := ![1/2, 0, 0, 1/2]

/-- Each message has probability 1/2 in either state. -/
theorem babbling_says_nothing : IsDist babble ∧ ∀ ω m, sends babble ω m = 1/2 := by decide +kernel

/-- For comparison: under the truthful code the message is the state. -/
theorem truthful_says_all : ∀ ω m, sends (dirac 1) ω m = if ω = m then 1 else 0 := by decide +kernel

/-- Babbling against a receiver who always picks act 0 is a mixed equilibrium of the conflict game. -/
theorem babbling_equilibrium :
    IsMixedNash (ru (tableOf conflict)) (rσ (mixedOfLists S4 ![[1/2, 0, 0, 1/2], [1, 0, 0, 0]])) :=
  mixedNash_sound (by decide +kernel)

end Custodes.Games.Signaling
