import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Powerset
import Custodes.Optimization.LP

/-! # Transferable-utility games: the core (coalitions, on family F1)

A game with `n` players is a characteristic function `v : Finset (Fin n) → K` (the worth of each
coalition), with `v ∅ = 0`. An allocation `x : Fin n → K` is in the **core** when it distributes exactly
the worth of the grand coalition and no coalition can do better on its own:

  `Σ i, x i = v univ`  and  `v S ≤ Σ i ∈ S, x i` for every coalition `S`.

The core is the feasible set of a linear system, so both answers have F1 witnesses:

* `coreMember_sound`: an allocation, checked against every coalition, is a real core point.
* `coreEmpty_sound` (an impossibility certificate): balancing weights `λ ≥ 0` with `Σ_{S ∋ i} λ S = 1` for
  every player and `Σ_S λ S · v S > v univ` prove that **no real allocation** is in the core. This is the
  direction of the Bondareva-Shapley theorem that is proved by summing: it is the Farkas certificate of the
  core's linear system (the F1 argument of `LP.no_feasible_of_farkas`, specialised to the core LP, whose
  variables are free), written out directly so the claim is stated in the game's own terms.

Certificates give `v` as a table of `2 ^ n` rationals indexed by bitmask (bit `i` set when player `i` is in
the coalition), read by `ofMasks`, and the weights as a sparse list of `(mask, weight)` pairs, read by
`lamOfList`. Checkers decide over every coalition (`Finset (Fin n)` is a finite type) on exactly those
rationals; the soundness theorems state the claims over the **reals**.
-/

namespace Custodes.Games

open Finset

variable {n : ℕ}

section Generic

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- `x` is in the core of `v`: efficient, and no coalition blocks it. -/
def InCore (v : Finset (Fin n) → K) (x : Fin n → K) : Prop :=
  ∑ i, x i = v univ ∧ ∀ S : Finset (Fin n), v S ≤ ∑ i ∈ S, x i

instance (v : Finset (Fin n) → K) (x : Fin n → K) : Decidable (InCore v x) := by
  unfold InCore; infer_instance

/-- `λ` is a balanced family of weights: nonnegative, and every player's coalitions weigh exactly 1. -/
def Balanced (lam : Finset (Fin n) → K) : Prop :=
  (∀ S, 0 ≤ lam S) ∧ ∀ i : Fin n, ∑ S, (if i ∈ S then lam S else 0) = 1

instance (lam : Finset (Fin n) → K) : Decidable (Balanced lam) := by
  unfold Balanced; infer_instance

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- Exchange of summation: weighting every coalition's total by `λ` is weighting every player by the
total weight of the coalitions containing them. -/
lemma sum_lam_mul_sum (lam : Finset (Fin n) → K) (x : Fin n → K) :
    ∑ S, lam S * ∑ i ∈ S, x i = ∑ i, x i * ∑ S, (if i ∈ S then lam S else 0) := by
  have h : ∀ S : Finset (Fin n), lam S * ∑ i ∈ S, x i = ∑ i, (if i ∈ S then lam S * x i else 0) := by
    intro S
    rw [Finset.mul_sum, ← Finset.sum_filter]
    congr 1
    ext i; simp
  simp_rw [h, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun S _ => ?_
  split_ifs <;> ring

/-- **Bondareva-Shapley, the summing direction.** A balanced family whose weighted worth exceeds the
grand coalition's worth leaves the core empty. -/
theorem core_empty_of_balanced {v : Finset (Fin n) → K} {lam : Finset (Fin n) → K}
    (hb : Balanced lam) (hgap : v univ < ∑ S, lam S * v S) : ∀ x, ¬ InCore v x := by
  rintro x ⟨heff, hS⟩
  have h1 : ∑ S, lam S * v S ≤ ∑ S, lam S * ∑ i ∈ S, x i :=
    Finset.sum_le_sum fun S _ => mul_le_mul_of_nonneg_left (hS S) (hb.1 S)
  rw [sum_lam_mul_sum] at h1
  simp only [hb.2, mul_one] at h1
  rw [heff] at h1
  exact absurd hgap (not_lt.mpr h1)

end Generic

/-! ## Data: tables indexed by bitmask -/

/-- The bitmask of a coalition: bit `i` is set when player `i` is a member. -/
def mask (S : Finset (Fin n)) : ℕ := ∑ i ∈ S, 2 ^ (i : ℕ)

/-- The characteristic function read from a table of `2 ^ n` values indexed by bitmask. -/
def ofMasks (tbl : List ℚ) (S : Finset (Fin n)) : ℚ := tbl.getD (mask S) 0

/-- Balancing weights read from a sparse list of `(mask, weight)` pairs; absent coalitions weigh 0. -/
def lamOfList (L : List (ℕ × ℚ)) (S : Finset (Fin n)) : ℚ := (L.lookup (mask S)).getD 0

/-- Entrywise cast of a rational characteristic function to the reals. -/
abbrev rg (v : Finset (Fin n) → ℚ) : Finset (Fin n) → ℝ := fun S => (v S : ℝ)

/-! ## Checkers and their soundness -/

/-- `v ∅ = 0` and `x` is in the core of `v` (checked against every coalition). -/
def checkCoreMember (v : Finset (Fin n) → ℚ) (x : Fin n → ℚ) : Bool :=
  decide (v ∅ = 0 ∧ InCore v x)

/-- `v ∅ = 0`, `λ` is balanced, and `Σ_S λ S · v S > v univ` (strictly: equality leaves the core
possibly nonempty and is refused). -/
def checkBalanced (v : Finset (Fin n) → ℚ) (lam : Finset (Fin n) → ℚ) : Bool :=
  decide (v ∅ = 0 ∧ Balanced lam ∧ v univ < ∑ S, lam S * v S)

lemma cast_sum {ι : Type*} (s : Finset ι) (f : ι → ℚ) :
    (((∑ i ∈ s, f i : ℚ)) : ℝ) = ∑ i ∈ s, (f i : ℝ) :=
  map_sum (Rat.castHom ℝ) f s

/-- **Core membership**: the allocation is a real core point of the game. -/
theorem coreMember_sound {v : Finset (Fin n) → ℚ} {x : Fin n → ℚ} (h : checkCoreMember v x = true) :
    InCore (rg v) (LP.rv x) := by
  obtain ⟨_, heff, hS⟩ := of_decide_eq_true h
  refine ⟨?_, fun S => ?_⟩
  · show ∑ i, (x i : ℝ) = (v univ : ℝ)
    rw [← cast_sum, heff]
  · show (v S : ℝ) ≤ ∑ i ∈ S, (x i : ℝ)
    rw [← cast_sum]
    exact_mod_cast hS S

/-- **Empty core** (an impossibility certificate): no real allocation is in the core of the game. -/
theorem coreEmpty_sound {v : Finset (Fin n) → ℚ} {lam : Finset (Fin n) → ℚ}
    (h : checkBalanced v lam = true) : ∀ x : Fin n → ℝ, ¬ InCore (rg v) x := by
  obtain ⟨_, ⟨hnn, hcov⟩, hgap⟩ := of_decide_eq_true h
  refine core_empty_of_balanced (lam := fun S => (lam S : ℝ)) ⟨fun S => ?_, fun i => ?_⟩ ?_
  · show (0 : ℝ) ≤ (lam S : ℝ)
    exact_mod_cast hnn S
  · have h2 := congrArg (Rat.cast (K := ℝ)) (hcov i)
    rw [cast_sum] at h2
    simpa [apply_ite (Rat.cast (K := ℝ))] using h2
  · have h2 := (Rat.cast_lt (K := ℝ)).mpr hgap
    rw [cast_sum] at h2
    push_cast at h2
    exact h2

/-! ## Smoke tests, checked by the kernel -/

section Examples

/-- Glove game: player 0 holds the only left glove, players 1 and 2 a right glove each; a pair is worth 1.
The core is the single allocation giving everything to the scarce side. -/
private def glove : Finset (Fin 3) → ℚ := ofMasks [0, 0, 0, 1, 0, 1, 0, 1]

example : checkCoreMember glove ![1, 0, 0] = true := by decide +kernel
example : checkCoreMember glove ![1/2, 1/2, 0] = false := by decide +kernel

/-- Three-player majority game: any two players win. Weights `1/2` on each pair balance and give
`3/2 > 1`, so the core is empty. -/
private def maj : Finset (Fin 3) → ℚ := ofMasks [0, 0, 0, 1, 0, 1, 1, 1]

example : checkBalanced maj (lamOfList [(3, 1/2), (5, 1/2), (6, 1/2)]) = true := by decide +kernel
/-- The grand coalition alone balances but gives no strict gap: refused (the tie case). -/
example : checkBalanced maj (lamOfList [(7, 1)]) = false := by decide +kernel
/-- Weights that cover player 0 twice: refused. -/
example : checkBalanced maj (lamOfList [(3, 1), (5, 1), (6, 1/2)]) = false := by decide +kernel

end Examples

end Custodes.Games
