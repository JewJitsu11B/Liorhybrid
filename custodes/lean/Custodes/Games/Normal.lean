import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Basic.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.Linarith

/-! # Finite strategic games (family F2, first part)

A game has `N` players; player `i` has `s i` pure strategies; a *profile* picks one strategy per player,
`p : (i : Fin N) → Fin (s i)`; `u i p` is player `i`'s payoff at `p`. A *mixed profile* `σ` gives each
player a probability vector over their own strategies, chosen independently.

Every checker is a `Bool` on the certificate's rational payoffs and witnesses, evaluated by the kernel
over every profile where the definition quantifies over profiles. The soundness theorems state the claims
in their standard form:

* `pureNash_sound`: no player gains by a unilateral pure deviation.
* `noPureNash_sound`: no profile is a pure equilibrium (an impossibility claim; no witness needed).
* `mixedNash_sound`: over the **reals**, no player gains by switching to *any* mixture. The checker only
  tests pure deviations; `payoff_update` (expected payoff is linear in one player's mixture) closes the gap.
* `epsNash_sound`: the same with a stated tolerance `ε`.
* `dominated_sound`: strategy `a` of player `i` is strictly worse than the stated real mixture against
  every profile of the others.
* `undominated_sound`: Pearce's direction: a belief over profiles to which `a` is a best response proves
  that **no** real mixture strictly dominates `a`.
* `paretoEfficient_sound`, `paretoDominated_sound`: pure outcomes, exhaustive or by the dominating outcome.

The generic lemmas hold in any ordered field; the real statements are reached through `Rat.castHom`.
-/

namespace Custodes.Games

open Finset

/-- A pure strategy profile. -/
abbrev Profile (N : ℕ) (s : Fin N → ℕ) := (i : Fin N) → Fin (s i)

variable {N : ℕ} {s : Fin N → ℕ}

section Generic

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- `τ` is a probability vector. -/
def IsDist {α : Type*} [Fintype α] (τ : α → K) : Prop := (∀ a, 0 ≤ τ a) ∧ ∑ a, τ a = 1

instance {α : Type*} [Fintype α] (τ : α → K) : Decidable (IsDist τ) := by unfold IsDist; infer_instance

/-- The pure strategy `a` as a mixture. -/
def dirac {n : ℕ} (a : Fin n) : Fin n → K := fun b => if b = a then 1 else 0

/-- Probability of the pure profile `p` under independent mixtures `σ`. -/
def prob (σ : (i : Fin N) → Fin (s i) → K) (p : Profile N s) : K := ∏ j, σ j (p j)

/-- Expected payoff of player `i` under the mixed profile `σ`. -/
def payoff (u : Fin N → Profile N s → K) (σ : (i : Fin N) → Fin (s i) → K) (i : Fin N) : K :=
  ∑ p, prob σ p * u i p

/-- Every player's mixture is a probability vector. -/
def IsMixed (σ : (i : Fin N) → Fin (s i) → K) : Prop := ∀ i, IsDist (σ i)

instance (σ : (i : Fin N) → Fin (s i) → K) : Decidable (IsMixed σ) := by unfold IsMixed; infer_instance

/-- Pure Nash equilibrium: no unilateral pure deviation pays. -/
def IsPureNash (u : Fin N → Profile N s → K) (p : Profile N s) : Prop :=
  ∀ i, ∀ a : Fin (s i), u i (Function.update p i a) ≤ u i p

instance (u : Fin N → Profile N s → K) (p : Profile N s) : Decidable (IsPureNash u p) := by
  unfold IsPureNash; infer_instance

/-- Mixed Nash equilibrium, the standard definition: no player gains by switching to any mixture. -/
def IsMixedNash (u : Fin N → Profile N s → K) (σ : (i : Fin N) → Fin (s i) → K) : Prop :=
  IsMixed σ ∧ ∀ i (τ : Fin (s i) → K), IsDist τ → payoff u (Function.update σ i τ) i ≤ payoff u σ i

/-- `ε`-equilibrium: no player gains more than `ε` by switching to any mixture. -/
def IsEpsNash (u : Fin N → Profile N s → K) (σ : (i : Fin N) → Fin (s i) → K) (ε : K) : Prop :=
  IsMixed σ ∧ ∀ i (τ : Fin (s i) → K), IsDist τ → payoff u (Function.update σ i τ) i ≤ payoff u σ i + ε

/-- Strategy `a` of player `i` is strictly worse than the mixture `μ` against every profile of the others. -/
def DominatedBy (u : Fin N → Profile N s → K) (i : Fin N) (a : Fin (s i)) (μ : Fin (s i) → K) : Prop :=
  IsDist μ ∧ ∀ p : Profile N s, u i (Function.update p i a) < ∑ b, μ b * u i (Function.update p i b)

instance (u : Fin N → Profile N s → K) (i : Fin N) (a : Fin (s i)) (μ : Fin (s i) → K) :
    Decidable (DominatedBy u i a μ) := by unfold DominatedBy; infer_instance

/-- Strategy `a` of player `i` is strictly dominated by some mixture. -/
def IsStrictlyDominated (u : Fin N → Profile N s → K) (i : Fin N) (a : Fin (s i)) : Prop :=
  ∃ μ : Fin (s i) → K, DominatedBy u i a μ

/-- `q` Pareto-dominates `p`: weakly better for everyone, strictly for someone. -/
def ParetoDominates (u : Fin N → Profile N s → K) (q p : Profile N s) : Prop :=
  (∀ i, u i p ≤ u i q) ∧ ∃ i, u i p < u i q

instance (u : Fin N → Profile N s → K) (q p : Profile N s) : Decidable (ParetoDominates u q p) := by
  unfold ParetoDominates; infer_instance

/-- No pure outcome Pareto-dominates `p`. -/
def IsParetoEfficient (u : Fin N → Profile N s → K) (p : Profile N s) : Prop :=
  ∀ q, ¬ ParetoDominates u q p

instance (u : Fin N → Profile N s → K) (p : Profile N s) : Decidable (IsParetoEfficient u p) := by
  unfold IsParetoEfficient; infer_instance

omit [LinearOrder K] [IsStrictOrderedRing K] in
lemma prob_update (σ : (i : Fin N) → Fin (s i) → K) (i : Fin N) (τ : Fin (s i) → K) (p : Profile N s) :
    prob (Function.update σ i τ) p = τ (p i) * ∏ j ∈ univ.erase i, σ j (p j) := by
  unfold prob
  rw [← Finset.mul_prod_erase univ _ (mem_univ i)]
  congr 1
  · simp
  · refine Finset.prod_congr rfl fun j hj => ?_
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- Expected payoff is linear in one player's mixture. -/
lemma payoff_update (u : Fin N → Profile N s → K) (σ : (i : Fin N) → Fin (s i) → K) (i : Fin N)
    (τ : Fin (s i) → K) (i' : Fin N) :
    payoff u (Function.update σ i τ) i' = ∑ a, τ a * payoff u (Function.update σ i (dirac a)) i' := by
  simp only [payoff, prob_update, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.sum_eq_single (p i)]
  · simp [dirac, mul_assoc]
  · intro b _ hb
    simp [dirac, Ne.symm hb]
  · simp

/-- If every pure deviation of player `i` earns at most `B`, so does every mixed deviation. -/
lemma payoff_le_of_pure (u : Fin N → Profile N s → K) (σ : (i : Fin N) → Fin (s i) → K) (i : Fin N)
    (B : K) (h : ∀ a, payoff u (Function.update σ i (dirac a)) i ≤ B) (τ : Fin (s i) → K)
    (hτ : IsDist τ) : payoff u (Function.update σ i τ) i ≤ B := by
  rw [payoff_update]
  calc ∑ a, τ a * payoff u (Function.update σ i (dirac a)) i
      ≤ ∑ a, τ a * B := Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (hτ.1 a)
    _ = B := by rw [← Finset.sum_mul, hτ.2, one_mul]

/-- Pearce's direction: a belief `β` over profiles to which `a` is a best response rules out every
strictly dominating mixture. -/
lemma not_dominated_of_belief (u : Fin N → Profile N s → K) (i : Fin N) (a : Fin (s i))
    (β : Profile N s → K) (hβ : IsDist β)
    (hbr : ∀ b, ∑ p, β p * u i (Function.update p i b) ≤ ∑ p, β p * u i (Function.update p i a)) :
    ¬ IsStrictlyDominated u i a := by
  rintro ⟨μ, hμ, hdom⟩
  obtain ⟨p₀, hp₀⟩ : ∃ p, 0 < β p := by
    by_contra h
    simp only [not_exists, not_lt] at h
    have : ∑ p, β p = 0 := le_antisymm (Finset.sum_nonpos fun p _ => h p)
      (Finset.sum_nonneg fun p _ => hβ.1 p)
    rw [hβ.2] at this
    exact one_ne_zero this
  have strict : ∑ p, β p * u i (Function.update p i a)
      < ∑ p, β p * ∑ b, μ b * u i (Function.update p i b) := by
    refine Finset.sum_lt_sum (fun p _ => mul_le_mul_of_nonneg_left (hdom p).le (hβ.1 p)) ⟨p₀, mem_univ _, ?_⟩
    exact mul_lt_mul_of_pos_left (hdom p₀) hp₀
  have swap : ∑ p, β p * ∑ b, μ b * u i (Function.update p i b)
      = ∑ b, μ b * ∑ p, β p * u i (Function.update p i b) := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun p _ => ?_
    ring
  have le : ∑ b, μ b * ∑ p, β p * u i (Function.update p i b)
      ≤ ∑ p, β p * u i (Function.update p i a) := by
    calc ∑ b, μ b * ∑ p, β p * u i (Function.update p i b)
        ≤ ∑ b, μ b * ∑ p, β p * u i (Function.update p i a) :=
          Finset.sum_le_sum fun b _ => mul_le_mul_of_nonneg_left (hbr b) (hμ.1 b)
      _ = _ := by rw [← Finset.sum_mul, hμ.2, one_mul]
  linarith

end Generic

/-! ## From the rational certificate to the real statement -/

section Cast

/-- The payoffs, read in `ℝ`. -/
abbrev ru (u : Fin N → Profile N s → ℚ) : Fin N → Profile N s → ℝ := fun i p => (u i p : ℝ)

/-- A mixed profile, read in `ℝ`. -/
abbrev rσ (σ : (i : Fin N) → Fin (s i) → ℚ) : (i : Fin N) → Fin (s i) → ℝ := fun i a => (σ i a : ℝ)

lemma rσ_update (σ : (i : Fin N) → Fin (s i) → ℚ) (i : Fin N) (τ : Fin (s i) → ℚ) :
    rσ (Function.update σ i τ) = Function.update (rσ σ) i (fun a => (τ a : ℝ)) := by
  funext j
  exact Function.apply_update (fun k (x : Fin (s k) → ℚ) (b : Fin (s k)) => (x b : ℝ)) σ i τ j

lemma payoff_cast (u : Fin N → Profile N s → ℚ) (σ : (i : Fin N) → Fin (s i) → ℚ) (i : Fin N) :
    ((payoff u σ i : ℚ) : ℝ) = payoff (ru u) (rσ σ) i := by
  have h := map_sum (Rat.castHom ℝ) (fun p => prob σ p * u i p) univ
  simp only [payoff, prob]
  rw [show ((∑ p, (∏ j, σ j (p j)) * u i p : ℚ) : ℝ) = Rat.castHom ℝ (∑ p, (∏ j, σ j (p j)) * u i p) from rfl]
  rw [map_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [map_mul, map_prod]
  rfl

lemma dirac_cast {n : ℕ} (a : Fin n) : (fun b => ((dirac a b : ℚ) : ℝ)) = dirac a := by
  funext b
  by_cases h : b = a <;> simp [dirac, h]

lemma cast_sum_mul {α : Type*} [Fintype α] (f g : α → ℚ) :
    ((∑ x, f x * g x : ℚ) : ℝ) = ∑ x, (f x : ℝ) * (g x : ℝ) := by
  rw [show ((∑ x, f x * g x : ℚ) : ℝ) = Rat.castHom ℝ (∑ x, f x * g x) from rfl, map_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [map_mul]
  rfl

lemma isDist_cast {α : Type*} [Fintype α] (τ : α → ℚ) (h : IsDist τ) : IsDist (fun a => (τ a : ℝ)) := by
  refine ⟨fun a => Rat.cast_nonneg.mpr (h.1 a), ?_⟩
  have := congrArg (Rat.castHom ℝ) h.2
  rw [map_sum, map_one] at this
  exact this

end Cast

/-! ## Checkers over ℚ and their soundness -/

/-- Pure equilibrium at `p`. -/
def checkPureNash (u : Fin N → Profile N s → ℚ) (p : Profile N s) : Bool := decide (IsPureNash u p)

/-- No profile is a pure equilibrium (exhaustive over all profiles). -/
def checkNoPureNash (u : Fin N → Profile N s → ℚ) : Bool := decide (∀ p, ¬ IsPureNash u p)

/-- `σ` is a mixed profile, and no pure deviation of any player beats `σ` by more than `ε`. -/
def checkEpsNash (u : Fin N → Profile N s → ℚ) (σ : (i : Fin N) → Fin (s i) → ℚ) (ε : ℚ) : Bool :=
  decide (IsMixed σ) &&
    decide (∀ i, ∀ a : Fin (s i), payoff u (Function.update σ i (dirac a)) i ≤ payoff u σ i + ε)

/-- Mixed equilibrium: `checkEpsNash` with `ε = 0`. -/
def checkMixedNash (u : Fin N → Profile N s → ℚ) (σ : (i : Fin N) → Fin (s i) → ℚ) : Bool :=
  checkEpsNash u σ 0

/-- `μ` strictly dominates strategy `a` of player `i`. -/
def checkDominated (u : Fin N → Profile N s → ℚ) (i : Fin N) (a : Fin (s i)) (μ : Fin (s i) → ℚ) : Bool :=
  decide (DominatedBy u i a μ)

/-- `β` is a belief over profiles to which strategy `a` of player `i` is a best response. -/
def checkUndominated (u : Fin N → Profile N s → ℚ) (i : Fin N) (a : Fin (s i)) (β : Profile N s → ℚ) :
    Bool :=
  decide (IsDist β) &&
    decide (∀ b, ∑ p, β p * u i (Function.update p i b) ≤ ∑ p, β p * u i (Function.update p i a))

/-- No pure outcome Pareto-dominates `p` (exhaustive). -/
def checkParetoEfficient (u : Fin N → Profile N s → ℚ) (p : Profile N s) : Bool :=
  decide (IsParetoEfficient u p)

/-- `q` Pareto-dominates `p`. -/
def checkParetoDominated (u : Fin N → Profile N s → ℚ) (p q : Profile N s) : Bool :=
  decide (ParetoDominates u q p)

theorem pureNash_sound {u : Fin N → Profile N s → ℚ} {p : Profile N s} (h : checkPureNash u p = true) :
    IsPureNash u p := of_decide_eq_true h

theorem noPureNash_sound {u : Fin N → Profile N s → ℚ} (h : checkNoPureNash u = true) :
    ∀ p, ¬ IsPureNash u p := of_decide_eq_true h

theorem epsNash_sound {u : Fin N → Profile N s → ℚ} {σ : (i : Fin N) → Fin (s i) → ℚ} {ε : ℚ}
    (h : checkEpsNash u σ ε = true) : IsEpsNash (ru u) (rσ σ) (ε : ℝ) := by
  simp only [checkEpsNash, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hmix, hdev⟩ := h
  refine ⟨fun i => isDist_cast (σ i) (hmix i), fun i τ hτ => ?_⟩
  refine payoff_le_of_pure (ru u) (rσ σ) i _ (fun a => ?_) τ hτ
  have ha := hdev i a
  have e1 := payoff_cast u (Function.update σ i (dirac a)) i
  rw [rσ_update, dirac_cast] at e1
  rw [← e1, ← payoff_cast]
  exact_mod_cast ha

theorem mixedNash_sound {u : Fin N → Profile N s → ℚ} {σ : (i : Fin N) → Fin (s i) → ℚ}
    (h : checkMixedNash u σ = true) : IsMixedNash (ru u) (rσ σ) := by
  have := epsNash_sound h
  refine ⟨this.1, fun i τ hτ => ?_⟩
  simpa using this.2 i τ hτ

theorem dominated_sound {u : Fin N → Profile N s → ℚ} {i : Fin N} {a : Fin (s i)} {μ : Fin (s i) → ℚ}
    (h : checkDominated u i a μ = true) : IsStrictlyDominated (ru u) i a := by
  obtain ⟨hμ, hdom⟩ := of_decide_eq_true h
  refine ⟨fun b => (μ b : ℝ), isDist_cast μ hμ, fun p => ?_⟩
  have := hdom p
  simp only [ru]
  rw [← cast_sum_mul]
  exact_mod_cast this

theorem undominated_sound {u : Fin N → Profile N s → ℚ} {i : Fin N} {a : Fin (s i)} {β : Profile N s → ℚ}
    (h : checkUndominated u i a β = true) : ¬ IsStrictlyDominated (ru u) i a := by
  simp only [checkUndominated, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hβ, hbr⟩ := h
  refine not_dominated_of_belief (ru u) i a (fun p => (β p : ℝ)) (isDist_cast β hβ) fun b => ?_
  have := hbr b
  simp only [ru]
  rw [← cast_sum_mul, ← cast_sum_mul]
  exact_mod_cast this

theorem paretoEfficient_sound {u : Fin N → Profile N s → ℚ} {p : Profile N s}
    (h : checkParetoEfficient u p = true) : IsParetoEfficient u p := of_decide_eq_true h

theorem paretoDominated_sound {u : Fin N → Profile N s → ℚ} {p q : Profile N s}
    (h : checkParetoDominated u p q = true) : ¬ IsParetoEfficient u p :=
  fun he => he q (of_decide_eq_true h)

/-! ## Reading a game out of a certificate -/

/-- Mixed-radix index of a profile: player 0 most significant, the last player fastest. -/
def index (s : Fin N → ℕ) (p : Profile N s) : ℕ :=
  (List.finRange N).foldl (fun acc i => acc * s i + (p i).val) 0

/-- Payoffs from one flat table per player, indexed by `index`. -/
def ofTable (s : Fin N → ℕ) (t : Fin N → List ℚ) : Fin N → Profile N s → ℚ :=
  fun i p => (t i).getD (index s p) 0

/-- A mixed profile from one probability list per player. -/
def mixedOfLists (s : Fin N → ℕ) (t : Fin N → List ℚ) : (i : Fin N) → Fin (s i) → ℚ :=
  fun i a => (t i).getD a.val 0

/-- A belief over profiles from one flat list, indexed by `index`. -/
def beliefOfList (s : Fin N → ℕ) (t : List ℚ) : Profile N s → ℚ := fun p => t.getD (index s p) 0

/-- A profile from its strategy numbers. -/
def mkProfile (s : Fin N → ℕ) (l : Fin N → ℕ) (h : ∀ i, l i < s i) : Profile N s := fun i => ⟨l i, h i⟩

/-! ## Smoke tests (each is also a kernel evaluation) -/

section Examples

/-- Matching pennies: no pure equilibrium; (1/2, 1/2) for both is the mixed equilibrium. -/
private def mpS : Fin 2 → ℕ := ![2, 2]
private def mp : Fin 2 → Profile 2 mpS → ℚ := ofTable mpS ![[1, -1, -1, 1], [-1, 1, 1, -1]]

example : checkNoPureNash mp = true := by decide +kernel
example : checkMixedNash mp (mixedOfLists mpS ![[1/2, 1/2], [1/2, 1/2]]) = true := by decide +kernel
example : checkMixedNash mp (mixedOfLists mpS ![[1/3, 2/3], [1/2, 1/2]]) = false := by decide +kernel

/-- Prisoner's dilemma (C = 0, D = 1): (D, D) is the unique pure equilibrium and is Pareto-dominated by
(C, C); D strictly dominates C. -/
private def pdS : Fin 2 → ℕ := ![2, 2]
private def pd : Fin 2 → Profile 2 pdS → ℚ := ofTable pdS ![[3, 0, 5, 1], [3, 5, 0, 1]]
private def dd : Profile 2 pdS := mkProfile pdS ![1, 1] (by decide)
private def cc : Profile 2 pdS := mkProfile pdS ![0, 0] (by decide)

example : checkPureNash pd dd = true := by decide +kernel
example : checkPureNash pd cc = false := by decide +kernel
example : checkParetoDominated pd dd cc = true := by decide +kernel
example : checkParetoEfficient pd cc = true := by decide +kernel
example : checkDominated pd 0 ⟨0, by decide⟩ ![0, 1] = true := by decide +kernel
example : checkUndominated pd 0 ⟨1, by decide⟩ (beliefOfList pdS [1, 0, 0, 0]) = true := by decide +kernel

end Examples

end Custodes.Games
