import Custodes.Games.Normal
import Mathlib.Analysis.SpecificLimits.Basic

/-! # Perfect equilibria: equilibria that survive small mistakes

An equilibrium is perfect in the sense of R. Selten if it is the limit of profiles in which every strategy of every player
has positive probability, and every player's part of it is a best reply to each of these profiles.

* `perfect_isMixedNash`: a perfect profile is an equilibrium.
* `perfect_of_tau`: for two players one such profile `τ` is enough. For three or more players this is false.
* `not_perfect_of_dominated`: if one player's part, as a whole, is weakly dominated by another mixture, the profile is not
  perfect. Any number of players.
* `not_weaklyDominated_of_belief`: a belief without a zero to which a strategy is a best reply rules out every mixture that
  would weakly dominate the strategy.
* Two games. In `both` the two equilibria in pure strategies are told apart: one is perfect, the other is not, although the
  shipped check of strict dominance accepts its strategy. In `rowGame` every strategy that is used is undominated, and the
  mixture of them is dominated: testing the used strategies one by one is not enough.

What this does not say: the converse for two players (an undominated equilibrium is perfect), which is neither used nor
claimed; anything about games in which moves follow each other; or that players make mistakes in this way.
-/

namespace Custodes.Games.Perfect
open Finset Filter Topology

variable {N : ℕ} {s : Fin N → ℕ}

section Generic
variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Every strategy of every player has positive probability. -/
def IsCompletelyMixed (σ : (i : Fin N) → Fin (s i) → K) : Prop := IsMixed σ ∧ ∀ i a, 0 < σ i a

/-- No pure strategy of player `i` earns more against `τ` than the mixture `ρ`. -/
def IsBestReply (u : Fin N → Profile N s → K) (τ : (i : Fin N) → Fin (s i) → K) (i : Fin N) (ρ : Fin (s i) → K) : Prop :=
  ∀ a, payoff u (Function.update τ i (dirac a)) i ≤ payoff u (Function.update τ i ρ) i

/-- `μ` earns at least as much as `ρ` against every profile of the others, and more against one. -/
def WeaklyDominates (u : Fin N → Profile N s → K) (i : Fin N) (μ ρ : Fin (s i) → K) : Prop :=
  IsDist μ ∧ (∀ p : Profile N s, ∑ b, ρ b * u i (Function.update p i b) ≤ ∑ b, μ b * u i (Function.update p i b)) ∧
    ∃ p : Profile N s, ∑ b, ρ b * u i (Function.update p i b) < ∑ b, μ b * u i (Function.update p i b)

instance (σ : (i : Fin N) → Fin (s i) → K) : Decidable (IsCompletelyMixed σ) := by
  unfold IsCompletelyMixed; infer_instance

instance (u : Fin N → Profile N s → K) (τ : (i : Fin N) → Fin (s i) → K) (i : Fin N) (ρ : Fin (s i) → K) :
    Decidable (IsBestReply u τ i ρ) := by unfold IsBestReply; infer_instance

instance (u : Fin N → Profile N s → K) (i : Fin N) (μ ρ : Fin (s i) → K) : Decidable (WeaklyDominates u i μ ρ) := by
  unfold WeaklyDominates; infer_instance

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- What a mixture `ρ` of player `i` earns against `σ` is its mean over all profiles, weighted by their probability. -/
theorem payoff_as_belief (u : Fin N → Profile N s → K) (σ : (i : Fin N) → Fin (s i) → K) (i : Fin N)
    (ρ : Fin (s i) → K) (h : ∑ a, σ i a = 1) :
    payoff u (Function.update σ i ρ) i = ∑ p, prob σ p * ∑ b, ρ b * u i (Function.update p i b) := by
  classical
  have key : ∀ p : Profile N s, prob σ p = σ i (p i) * ∏ j ∈ univ.erase i, σ j (p j) := fun p => by
    unfold prob; rw [← Finset.mul_prod_erase univ _ (mem_univ i)]
  have inv : ∀ (p : Profile N s) (b : Fin (s i)),
      ∏ j ∈ univ.erase i, σ j (Function.update p i b j) = ∏ j ∈ univ.erase i, σ j (p j) := fun p b =>
    Finset.prod_congr rfl fun j hj => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  let T : Profile N s × Fin (s i) → Profile N s × Fin (s i) := fun x => (Function.update x.1 i x.2, x.1 i)
  have hT : Function.Involutive T := fun x => by
    simp only [T, Function.update_idem, Function.update_eq_self, Function.update_self]
  have l : payoff u (Function.update σ i ρ) i = ∑ x : Profile N s × Fin (s i),
      σ i x.2 * (ρ (x.1 i) * (∏ j ∈ univ.erase i, σ j (x.1 j)) * u i x.1) := by
    rw [Fintype.sum_prod_type]
    unfold payoff
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [prob_update]
    show _ = ∑ y, σ i y * (ρ (p i) * (∏ j ∈ univ.erase i, σ j (p j)) * u i p)
    rw [← Finset.sum_mul, h, one_mul]
  have rr : ∑ p, prob σ p * ∑ b, ρ b * u i (Function.update p i b) = ∑ x : Profile N s × Fin (s i),
      σ i (x.1 i) * (ρ x.2 * (∏ j ∈ univ.erase i, σ j (x.1 j)) * u i (Function.update x.1 i x.2)) := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [key, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  rw [l, rr, ← Equiv.sum_comp hT.toPerm]
  refine Finset.sum_congr rfl fun x _ => ?_
  simp only [Function.Involutive.coe_toPerm, T, Function.update_self, inv]

/-- A belief without a zero to which `a` is a best reply: no mixture weakly dominates `a`. -/
theorem not_weaklyDominated_of_belief (u : Fin N → Profile N s → K) (i : Fin N) (a : Fin (s i)) (β : Profile N s → K)
    (hβ : ∀ p, 0 < β p)
    (hbr : ∀ b, ∑ p, β p * u i (Function.update p i b) ≤ ∑ p, β p * u i (Function.update p i a))
    (μ : Fin (s i) → K) : ¬ WeaklyDominates u i μ (dirac a) := by
  rintro ⟨hμ, hle, p₀, hp₀⟩
  have hd : ∀ p : Profile N s, ∑ b, (dirac a : Fin (s i) → K) b * u i (Function.update p i b) =
      u i (Function.update p i a) := by
    intro p; simp [dirac]
  simp only [hd] at hle hp₀
  have strict : ∑ p, β p * u i (Function.update p i a) < ∑ p, β p * ∑ b, μ b * u i (Function.update p i b) :=
    Finset.sum_lt_sum (fun p _ => mul_le_mul_of_nonneg_left (hle p) (hβ p).le)
      ⟨p₀, mem_univ _, mul_lt_mul_of_pos_left hp₀ (hβ p₀)⟩
  have swap : ∑ p, β p * ∑ b, μ b * u i (Function.update p i b)
      = ∑ b, μ b * ∑ p, β p * u i (Function.update p i b) := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun p _ => ?_
    ring
  have le : ∑ b, μ b * ∑ p, β p * u i (Function.update p i b) ≤ ∑ p, β p * u i (Function.update p i a) := by
    calc ∑ b, μ b * ∑ p, β p * u i (Function.update p i b)
        ≤ ∑ b, μ b * ∑ p, β p * u i (Function.update p i a) :=
          Finset.sum_le_sum fun b _ => mul_le_mul_of_nonneg_left (hbr b) (hμ.1 b)
      _ = _ := by rw [← Finset.sum_mul, hμ.2, one_mul]
  linarith

end Generic

/-! ## Perfection, over the reals -/

/-- Perfect in the sense of Selten: the limit of completely mixed profiles, with every part a best reply to each. -/
def IsPerfect (u : Fin N → Profile N s → ℝ) (σ : (i : Fin N) → Fin (s i) → ℝ) : Prop :=
  IsMixed σ ∧ ∃ τ : ℕ → (i : Fin N) → Fin (s i) → ℝ, (∀ k, IsCompletelyMixed (τ k)) ∧ Tendsto τ atTop (𝓝 σ) ∧
    ∀ k i, IsBestReply u (τ k) i (σ i)

/-- What a fixed mixture of player `i` earns depends continuously on the others. -/
theorem continuous_payoff_update (u : Fin N → Profile N s → ℝ) (i : Fin N) (ρ : Fin (s i) → ℝ) :
    Continuous fun σ : (i : Fin N) → Fin (s i) → ℝ => payoff u (Function.update σ i ρ) i := by
  unfold payoff
  simp only [prob_update]
  exact continuous_finsetSum _ fun p _ => (continuous_const.mul (continuous_finsetProd _ fun j _ =>
    (continuous_apply (p j)).comp (continuous_apply j))).mul continuous_const

/-- A perfect profile is an equilibrium. -/
theorem perfect_isMixedNash {u : Fin N → Profile N s → ℝ} {σ : (i : Fin N) → Fin (s i) → ℝ} (h : IsPerfect u σ) :
    IsMixedNash u σ := by
  obtain ⟨hm, τ, -, ht, hb⟩ := h
  have lim : ∀ i (ρ : Fin (s i) → ℝ), Tendsto (fun k => payoff u (Function.update (τ k) i ρ) i) atTop
      (𝓝 (payoff u (Function.update σ i ρ) i)) := fun i ρ => ((continuous_payoff_update u i ρ).tendsto σ).comp ht
  have key : ∀ i a, payoff u (Function.update σ i (dirac a)) i ≤ payoff u σ i := fun i a => by
    have l2 := lim i (σ i)
    rw [Function.update_eq_self] at l2
    exact le_of_tendsto_of_tendsto' (lim i (dirac a)) l2 fun k => hb k i a
  exact ⟨hm, fun i ρ hρ => payoff_le_of_pure u σ i _ (key i) ρ hρ⟩

/-- If another mixture weakly dominates the whole part of one player, the profile is not perfect. -/
theorem not_perfect_of_dominated {u : Fin N → Profile N s → ℝ} {σ : (i : Fin N) → Fin (s i) → ℝ} {i : Fin N}
    {μ : Fin (s i) → ℝ} (h : WeaklyDominates u i μ (σ i)) : ¬ IsPerfect u σ := by
  rintro ⟨-, τ, hc, -, hb⟩
  obtain ⟨hμ, hle, p₀, hp₀⟩ := h
  have hsum := ((hc 0).1 i).2
  have h1 := payoff_le_of_pure u (τ 0) i _ (hb 0 i) μ hμ
  rw [payoff_as_belief u (τ 0) i μ hsum, payoff_as_belief u (τ 0) i (σ i) hsum] at h1
  have pos : ∀ p, 0 < prob (τ 0) p := fun p => Finset.prod_pos fun j _ => (hc 0).2 j (p j)
  have lt := Finset.sum_lt_sum (fun p _ => mul_le_mul_of_nonneg_left (hle p) (pos p).le)
    ⟨p₀, mem_univ _, mul_lt_mul_of_pos_left hp₀ (pos p₀)⟩
  exact absurd h1 (not_le.2 lt)

theorem erase_two : ∀ i j : Fin 2, j ≠ i → (univ.erase i : Finset (Fin 2)) = {j} := by decide

/-- With two players, the payoff against `σ` reads the other player's part only. -/
theorem payoff_two {s : Fin 2 → ℕ} (u : Fin 2 → Profile 2 s → ℝ) (σ : (i : Fin 2) → Fin (s i) → ℝ) (i j : Fin 2)
    (hij : j ≠ i) (ρ : Fin (s i) → ℝ) :
    payoff u (Function.update σ i ρ) i = ∑ p, ρ (p i) * σ j (p j) * u i p := by
  unfold payoff
  simp only [prob_update, erase_two i j hij, Finset.prod_singleton]

/-- With two players, the payoff is linear along the line between two profiles. This fails for three. -/
theorem payoff_line {s : Fin 2 → ℕ} (u : Fin 2 → Profile 2 s → ℝ) (σ τ : (i : Fin 2) → Fin (s i) → ℝ) (e : ℝ) (i : Fin 2)
    (ρ : Fin (s i) → ℝ) : payoff u (Function.update (fun j a => (1 - e) * σ j a + e * τ j a) i ρ) i =
      (1 - e) * payoff u (Function.update σ i ρ) i + e * payoff u (Function.update τ i ρ) i := by
  obtain ⟨j, hj⟩ : ∃ j : Fin 2, j ≠ i := (by decide : ∀ i : Fin 2, ∃ j : Fin 2, j ≠ i) i
  rw [payoff_two u _ i j hj, payoff_two u _ i j hj, payoff_two u _ i j hj, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun p _ => by ring

theorem isDist_dirac {n : ℕ} (a : Fin n) : IsDist (dirac a : Fin n → ℝ) :=
  ⟨fun b => by unfold dirac; split_ifs <;> norm_num, by simp [dirac]⟩

/-- Two players: an equilibrium whose parts are best replies to one completely mixed `τ` is perfect. The profiles that
converge to it are `(1 - e) σ + e τ`, with `e = 1 / (k + 2)`. -/
theorem perfect_of_tau {s : Fin 2 → ℕ} {u : Fin 2 → Profile 2 s → ℝ} {σ τ : (i : Fin 2) → Fin (s i) → ℝ}
    (hσ : IsMixedNash u σ) (hτ : IsCompletelyMixed τ) (h : ∀ i, IsBestReply u τ i (σ i)) : IsPerfect u σ := by
  let e : ℕ → ℝ := fun k => 1 / (((k + 1 : ℕ) : ℝ) + 1)
  have e0 : ∀ k, 0 < e k := fun k => by positivity
  have e1 : ∀ k, e k < 1 := fun k => by
    have : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    simp only [e]; rw [div_lt_one (by positivity)]; push_cast; linarith
  have et : Tendsto e atTop (𝓝 0) :=
    (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).comp (tendsto_add_atTop_nat 1)
  refine ⟨hσ.1, fun k j a => (1 - e k) * σ j a + e k * τ j a, fun k => ⟨fun i => ⟨fun a => ?_, ?_⟩, fun i a => ?_⟩, ?_, ?_⟩
  · have := (hσ.1 i).1 a; have := (hτ.2 i a).le; have := e0 k; have := e1 k
    have h1 : 0 ≤ 1 - e k := by linarith
    positivity
  · rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, (hσ.1 i).2, (hτ.1 i).2]; ring
  · have h0 := mul_nonneg (by linarith [e1 k] : 0 ≤ 1 - e k) ((hσ.1 i).1 a)
    have h1 := mul_pos (e0 k) (hτ.2 i a)
    linarith
  · refine tendsto_pi_nhds.2 fun j => tendsto_pi_nhds.2 fun a => ?_
    have t : Tendsto (fun k => (1 - e k) * σ j a + e k * τ j a) atTop (𝓝 ((1 - 0) * σ j a + 0 * τ j a)) :=
      ((tendsto_const_nhds.sub et).mul_const _).add (et.mul_const _)
    simpa using t
  · intro k i a
    show payoff u (Function.update (fun j a => (1 - e k) * σ j a + e k * τ j a) i (dirac a)) i ≤
      payoff u (Function.update (fun j a => (1 - e k) * σ j a + e k * τ j a) i (σ i)) i
    rw [payoff_line, payoff_line]
    have n1 := hσ.2 i (dirac a) (isDist_dirac a)
    rw [← Function.update_eq_self i σ, Function.update_idem] at n1
    have n2 := h i a
    exact add_le_add (mul_le_mul_of_nonneg_left (by simpa using n1) (by linarith [e1 k])) (mul_le_mul_of_nonneg_left n2 (e0 k).le)

/-! ## Checkers on rational numbers, and what they show about the reals -/

/-- `σ` is an equilibrium, `τ` is completely mixed, and each part of `σ` is a best reply to `τ`. -/
def checkPerfect {s : Fin 2 → ℕ} (u : Fin 2 → Profile 2 s → ℚ) (σ τ : (i : Fin 2) → Fin (s i) → ℚ) : Bool :=
  checkMixedNash u σ && decide (IsCompletelyMixed τ) && decide (∀ i, IsBestReply u τ i (σ i))

/-- `μ` weakly dominates the part of player `i`. -/
def checkNotPerfect (u : Fin N → Profile N s → ℚ) (σ : (i : Fin N) → Fin (s i) → ℚ) (i : Fin N)
    (μ : Fin (s i) → ℚ) : Bool := decide (WeaklyDominates u i μ (σ i))

/-- The belief `β` has no zero, and `a` is a best reply to it. -/
def checkAdmissible (u : Fin N → Profile N s → ℚ) (i : Fin N) (a : Fin (s i)) (β : Profile N s → ℚ) : Bool :=
  decide (∀ p, 0 < β p) &&
    decide (∀ b, ∑ p, β p * u i (Function.update p i b) ≤ ∑ p, β p * u i (Function.update p i a))

theorem perfect_sound {s : Fin 2 → ℕ} {u : Fin 2 → Profile 2 s → ℚ} {σ τ : (i : Fin 2) → Fin (s i) → ℚ}
    (h : checkPerfect u σ τ = true) : IsPerfect (ru u) (rσ σ) := by
  simp only [checkPerfect, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  refine perfect_of_tau (τ := rσ τ) (mixedNash_sound h1) ⟨fun i => isDist_cast _ (h2.1 i), fun i a => ?_⟩ fun i a => ?_
  · have := h2.2 i a
    exact_mod_cast this
  · have t := h3 i a
    have q1 := payoff_cast u (Function.update τ i (dirac a)) i
    have q2 := payoff_cast u (Function.update τ i (σ i)) i
    rw [rσ_update, dirac_cast] at q1
    rw [rσ_update] at q2
    refine q1.symm.trans_le (le_trans ?_ q2.le)
    exact_mod_cast t

theorem notPerfect_sound {u : Fin N → Profile N s → ℚ} {σ : (i : Fin N) → Fin (s i) → ℚ} {i : Fin N}
    {μ : Fin (s i) → ℚ} (h : checkNotPerfect u σ i μ = true) : ¬ IsPerfect (ru u) (rσ σ) := by
  obtain ⟨h1, h2, p, h3⟩ := of_decide_eq_true h
  refine not_perfect_of_dominated (i := i) (μ := fun a => (μ a : ℝ)) ⟨isDist_cast μ h1, fun p => ?_, p, ?_⟩
  · have := h2 p
    simp only [ru, rσ]; rw [← cast_sum_mul, ← cast_sum_mul]; exact_mod_cast this
  · simp only [ru, rσ]; rw [← cast_sum_mul, ← cast_sum_mul]; exact_mod_cast h3

/-- No mixture of real numbers weakly dominates a strategy that passes `checkAdmissible`. -/
theorem admissible_sound {u : Fin N → Profile N s → ℚ} {i : Fin N} {a : Fin (s i)} {β : Profile N s → ℚ}
    (h : checkAdmissible u i a β = true) (μ : Fin (s i) → ℝ) : ¬ WeaklyDominates (ru u) i μ (dirac a) := by
  simp only [checkAdmissible, Bool.and_eq_true, decide_eq_true_eq] at h
  refine not_weaklyDominated_of_belief (ru u) i a (fun p => (β p : ℝ)) (fun p => by exact_mod_cast h.1 p) (fun b => ?_) μ
  have := h.2 b
  simp only [ru]
  rw [← cast_sum_mul, ← cast_sum_mul]
  exact_mod_cast this

/-! ## A game with two equilibria, one of them perfect -/

def S2 : Fin 2 → ℕ := ![2, 2]

/-- Both players get 1 if both choose their first strategy, and 0 otherwise. -/
def both : Fin 2 → Profile 2 S2 → ℚ := ofTable S2 ![[1, 0, 0, 0], [1, 0, 0, 0]]
def firsts : (i : Fin 2) → Fin (S2 i) → ℚ := mixedOfLists S2 ![[1, 0], [1, 0]]
def seconds : (i : Fin 2) → Fin (S2 i) → ℚ := mixedOfLists S2 ![[0, 1], [0, 1]]
def evens : (i : Fin 2) → Fin (S2 i) → ℚ := mixedOfLists S2 ![[1/2, 1/2], [1/2, 1/2]]

/-- Both first strategies: each is a best reply to even chances. -/
theorem perfect_both_first : IsPerfect (ru both) (rσ firsts) :=
  perfect_sound (τ := evens) (by decide +kernel)

/-- Both second strategies are an equilibrium that is not perfect: the first strategy weakly dominates. -/
theorem not_perfect_both_second : IsMixedNash (ru both) (rσ seconds) ∧ ¬ IsPerfect (ru both) (rσ seconds) :=
  ⟨mixedNash_sound (by decide +kernel), notPerfect_sound (i := 0) (μ := (![1, 0] : Fin 2 → ℚ)) (by decide +kernel)⟩

/-- The shipped check of strict dominance accepts the second strategy, and the equilibrium is not perfect. -/
theorem undominated_is_not_enough : checkUndominated both 0 ⟨1, by decide⟩ (beliefOfList S2 [0, 1, 0, 0]) = true ∧
    ¬ IsPerfect (ru both) (rσ seconds) :=
  ⟨by decide +kernel, not_perfect_both_second.2⟩

/-! ## A mixture that is dominated although no strategy in it is -/

def S3 : Fin 2 → ℕ := ![3, 3]

/-- Player 0 picks the row and gets the entry of the rows 4 0 1, 0 4 1 and 3 3 1; player 1 gets 0 always. -/
def rowGame : Fin 2 → Profile 2 S3 → ℚ := ofTable S3 ![[4, 0, 1, 0, 4, 1, 3, 3, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]]
def halves : (i : Fin 2) → Fin (S3 i) → ℚ := mixedOfLists S3 ![[1/2, 1/2, 0], [0, 0, 1]]

/-- Beliefs without a zero: column 0 with probability 4/5 in the first, column 1 in the second. -/
def nearFirst : Profile 2 S3 → ℚ := beliefOfList S3 [4/15, 1/30, 1/30, 4/15, 1/30, 1/30, 4/15, 1/30, 1/30]
def nearSecond : Profile 2 S3 → ℚ := beliefOfList S3 [1/30, 4/15, 1/30, 1/30, 4/15, 1/30, 1/30, 4/15, 1/30]

/-- Rows 0 and 1, half and half, against column 2: an equilibrium; no mixture weakly dominates row 0 or row 1; the
equilibrium is not perfect, since row 2 weakly dominates the mixture. -/
theorem support_is_not_enough : IsMixedNash (ru rowGame) (rσ halves) ∧
    (∀ μ : Fin (S3 0) → ℝ, ¬ WeaklyDominates (ru rowGame) 0 μ (dirac ⟨0, by decide⟩)) ∧
    (∀ μ : Fin (S3 0) → ℝ, ¬ WeaklyDominates (ru rowGame) 0 μ (dirac ⟨1, by decide⟩)) ∧
    ¬ IsPerfect (ru rowGame) (rσ halves) :=
  ⟨mixedNash_sound (by decide +kernel), admissible_sound (β := nearFirst) (by decide +kernel),
    admissible_sound (β := nearSecond) (by decide +kernel),
    notPerfect_sound (i := 0) (μ := (![0, 0, 1] : Fin 3 → ℚ)) (by decide +kernel)⟩

end Custodes.Games.Perfect
