import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Basic.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.Linarith

/-! # Linear-programming certificates (family F1)

The program is `maximize c ⬝ x subject to A x ≤ b, x ≥ 0` (entrywise), with `A`, `b`, `c` rational.
Its dual is `minimize b ⬝ y subject to yᵀ A ≥ c, y ≥ 0`.

Every checker below is a `Bool` computed on the certificate's rational numbers, so the kernel evaluates
it on exactly those numbers. Every soundness theorem states its conclusion over the **reals**: feasible
points are arbitrary real vectors, not only rational ones.

* `optimal_sound`: a primal point and a dual point, both feasible, with equal objective values `v`, prove
  that `v` is attained and that no real feasible point does better (weak duality closes the gap).
* `infeasible_sound`: a Farkas vector `y ≥ 0` with `yᵀ A ≥ 0` and `b ⬝ y < 0` proves that no real `x ≥ 0`
  has `A x ≤ b`. This is an impossibility certificate.
* `unbounded_sound`: a feasible point and a ray `r ≥ 0` with `A r ≤ 0` and `c ⬝ r > 0` prove the objective
  exceeds every real bound on the feasible set.
* `feasible_sound`: a point that satisfies the constraints.

The generic lemmas hold in any ordered field; the real statements are reached by casting.
-/

namespace Custodes.LP

open Matrix

variable {m n : ℕ}

section Generic

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- `x` is feasible for `A x ≤ b, x ≥ 0`. -/
def Feasible (A : Matrix (Fin m) (Fin n) K) (b : Fin m → K) (x : Fin n → K) : Prop :=
  (∀ i, (A *ᵥ x) i ≤ b i) ∧ ∀ j, 0 ≤ x j

/-- `y` is feasible for the dual `yᵀ A ≥ c, y ≥ 0`. -/
def DualFeasible (A : Matrix (Fin m) (Fin n) K) (c : Fin n → K) (y : Fin m → K) : Prop :=
  (∀ j, c j ≤ (y ᵥ* A) j) ∧ ∀ i, 0 ≤ y i

private lemma dot_le_of_le_nonneg {u v w : Fin n → K}
    (huv : ∀ j, u j ≤ v j) (hw : ∀ j, 0 ≤ w j) : u ⬝ᵥ w ≤ v ⬝ᵥ w :=
  Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (huv j) (hw j)

/-- **Weak duality.** -/
theorem weak_duality {A : Matrix (Fin m) (Fin n) K} {b : Fin m → K} {c : Fin n → K}
    {x : Fin n → K} {y : Fin m → K} (hx : Feasible A b x) (hy : DualFeasible A c y) :
    c ⬝ᵥ x ≤ b ⬝ᵥ y := by
  have h1 : c ⬝ᵥ x ≤ (y ᵥ* A) ⬝ᵥ x := dot_le_of_le_nonneg hy.1 hx.2
  have h2 : y ⬝ᵥ (A *ᵥ x) ≤ y ⬝ᵥ b := by
    rw [dotProduct_comm y, dotProduct_comm y]
    exact dot_le_of_le_nonneg hx.1 hy.2
  rw [← dotProduct_mulVec] at h1
  rw [dotProduct_comm b]
  linarith

/-- A Farkas vector excludes every feasible point. -/
theorem no_feasible_of_farkas {A : Matrix (Fin m) (Fin n) K} {b : Fin m → K} {y : Fin m → K}
    (hy : ∀ i, 0 ≤ y i) (hyA : ∀ j, 0 ≤ (y ᵥ* A) j) (hb : y ⬝ᵥ b < 0) :
    ¬ ∃ x, Feasible A b x := by
  rintro ⟨x, hx⟩
  have h1 : 0 ≤ (y ᵥ* A) ⬝ᵥ x := Finset.sum_nonneg fun j _ => mul_nonneg (hyA j) (hx.2 j)
  have h2 : y ⬝ᵥ (A *ᵥ x) ≤ y ⬝ᵥ b := by
    rw [dotProduct_comm y, dotProduct_comm y]
    exact dot_le_of_le_nonneg hx.1 hy
  rw [← dotProduct_mulVec] at h1
  linarith

/-- A feasible point plus an improving ray: the objective is unbounded above on the feasible set. -/
theorem unbounded_of_ray {A : Matrix (Fin m) (Fin n) K} {b : Fin m → K} {c : Fin n → K}
    {x r : Fin n → K} (hx : Feasible A b x) (hAr : ∀ i, (A *ᵥ r) i ≤ 0) (hr : ∀ j, 0 ≤ r j)
    (hcr : 0 < c ⬝ᵥ r) (M : K) : ∃ x', Feasible A b x' ∧ M < c ⬝ᵥ x' := by
  set t : K := max 0 ((M - c ⬝ᵥ x) / (c ⬝ᵥ r)) + 1 with ht
  have t0 : 0 ≤ t := by positivity
  refine ⟨x + t • r, ⟨fun i => ?_, fun j => ?_⟩, ?_⟩
  · rw [mulVec_add, mulVec_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    nlinarith [hx.1 i, hAr i]
  · rw [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    nlinarith [hx.2 j, hr j]
  · rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
    have hq : (M - c ⬝ᵥ x) / (c ⬝ᵥ r) * (c ⬝ᵥ r) = M - c ⬝ᵥ x := div_mul_cancel₀ _ hcr.ne'
    have hle : (M - c ⬝ᵥ x) / (c ⬝ᵥ r) ≤ max 0 ((M - c ⬝ᵥ x) / (c ⬝ᵥ r)) := le_max_right _ _
    nlinarith

end Generic

/-! ## From ℚ to ℝ -/

/-- Entrywise cast of a rational vector to the reals. -/
abbrev rv {k : ℕ} (v : Fin k → ℚ) : Fin k → ℝ := fun i => (v i : ℝ)

/-- Entrywise cast of a rational matrix to the reals. -/
abbrev rm (A : Matrix (Fin m) (Fin n) ℚ) : Matrix (Fin m) (Fin n) ℝ := A.map (Rat.cast : ℚ → ℝ)

lemma rv_dot {k : ℕ} (u v : Fin k → ℚ) : rv u ⬝ᵥ rv v = ((u ⬝ᵥ v : ℚ) : ℝ) := by
  simp only [dotProduct, rv]; exact ((map_sum (Rat.castHom ℝ) _ _).trans (by simp)).symm

lemma rm_mulVec (A : Matrix (Fin m) (Fin n) ℚ) (x : Fin n → ℚ) : rm A *ᵥ rv x = rv (A *ᵥ x) := by
  funext i; simp only [mulVec, dotProduct, rv, rm, Matrix.map_apply]; exact ((map_sum (Rat.castHom ℝ) _ _).trans (by simp)).symm

lemma rm_vecMul (A : Matrix (Fin m) (Fin n) ℚ) (y : Fin m → ℚ) : rv y ᵥ* rm A = rv (y ᵥ* A) := by
  funext j; simp only [vecMul, dotProduct, rv, rm, Matrix.map_apply]; exact ((map_sum (Rat.castHom ℝ) _ _).trans (by simp)).symm

/-! ## Checkers and their soundness -/

/-- `x` satisfies `A x ≤ b` and `x ≥ 0`. -/
def checkFeasible (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (x : Fin n → ℚ) : Bool :=
  decide ((∀ i, (A *ᵥ x) i ≤ b i) ∧ ∀ j, 0 ≤ x j)

/-- `y` satisfies `yᵀ A ≥ c` and `y ≥ 0`. -/
def checkDualFeasible (A : Matrix (Fin m) (Fin n) ℚ) (c : Fin n → ℚ) (y : Fin m → ℚ) : Bool :=
  decide ((∀ j, c j ≤ (y ᵥ* A) j) ∧ ∀ i, 0 ≤ y i)

/-- Both feasible, both objectives equal to `v`. -/
def checkOptimal (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (c : Fin n → ℚ)
    (x : Fin n → ℚ) (y : Fin m → ℚ) (v : ℚ) : Bool :=
  checkFeasible A b x && checkDualFeasible A c y && decide (c ⬝ᵥ x = v ∧ b ⬝ᵥ y = v)

/-- `y ≥ 0`, `yᵀ A ≥ 0`, `b ⬝ y < 0`. -/
def checkInfeasible (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (y : Fin m → ℚ) : Bool :=
  decide ((∀ i, 0 ≤ y i) ∧ (∀ j, 0 ≤ (y ᵥ* A) j) ∧ y ⬝ᵥ b < 0)

/-- `x` feasible; `r ≥ 0`, `A r ≤ 0`, `c ⬝ r > 0`. -/
def checkUnbounded (A : Matrix (Fin m) (Fin n) ℚ) (b : Fin m → ℚ) (c : Fin n → ℚ)
    (x r : Fin n → ℚ) : Bool :=
  checkFeasible A b x && decide ((∀ i, (A *ᵥ r) i ≤ 0) ∧ (∀ j, 0 ≤ r j) ∧ 0 < c ⬝ᵥ r)

lemma feasible_real {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {x : Fin n → ℚ}
    (h : checkFeasible A b x = true) : Feasible (rm A) (rv b) (rv x) := by
  obtain ⟨h1, h2⟩ := of_decide_eq_true h
  refine ⟨fun i => ?_, fun j => ?_⟩
  · rw [rm_mulVec]; exact_mod_cast h1 i
  · exact_mod_cast h2 j

lemma dual_real {A : Matrix (Fin m) (Fin n) ℚ} {c : Fin n → ℚ} {y : Fin m → ℚ}
    (h : checkDualFeasible A c y = true) : DualFeasible (rm A) (rv c) (rv y) := by
  obtain ⟨h1, h2⟩ := of_decide_eq_true h
  refine ⟨fun j => ?_, fun i => ?_⟩
  · rw [rm_vecMul]; exact_mod_cast h1 j
  · exact_mod_cast h2 i

theorem feasible_sound {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {x : Fin n → ℚ}
    (h : checkFeasible A b x = true) : ∃ x' : Fin n → ℝ, Feasible (rm A) (rv b) x' :=
  ⟨_, feasible_real h⟩

/-- **Optimality.** `v` is attained by a real feasible point, and no real feasible point exceeds it. -/
theorem optimal_sound {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {c : Fin n → ℚ}
    {x : Fin n → ℚ} {y : Fin m → ℚ} {v : ℚ} (h : checkOptimal A b c x y v = true) :
    (∃ x' : Fin n → ℝ, Feasible (rm A) (rv b) x' ∧ rv c ⬝ᵥ x' = v) ∧
    ∀ x' : Fin n → ℝ, Feasible (rm A) (rv b) x' → rv c ⬝ᵥ x' ≤ v := by
  simp only [checkOptimal, Bool.and_eq_true] at h
  obtain ⟨⟨hf, hd⟩, hv⟩ := h
  obtain ⟨hcx, hby⟩ := of_decide_eq_true hv
  refine ⟨⟨rv x, feasible_real hf, by rw [rv_dot, hcx]⟩, fun x' hx' => ?_⟩
  have := weak_duality hx' (dual_real hd)
  rwa [rv_dot, hby] at this

/-- **Infeasibility** (an impossibility certificate): no real `x ≥ 0` satisfies `A x ≤ b`. -/
theorem infeasible_sound {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {y : Fin m → ℚ}
    (h : checkInfeasible A b y = true) : ¬ ∃ x : Fin n → ℝ, Feasible (rm A) (rv b) x := by
  obtain ⟨h1, h2, h3⟩ := of_decide_eq_true h
  refine no_feasible_of_farkas (y := rv y) (fun i => by exact_mod_cast h1 i)
    (fun j => by rw [rm_vecMul]; exact_mod_cast h2 j) ?_
  rw [rv_dot]; exact_mod_cast h3

/-- **Unboundedness**: the objective exceeds every real bound on the feasible set. -/
theorem unbounded_sound {A : Matrix (Fin m) (Fin n) ℚ} {b : Fin m → ℚ} {c : Fin n → ℚ}
    {x r : Fin n → ℚ} (h : checkUnbounded A b c x r = true) :
    ∀ M : ℝ, ∃ x' : Fin n → ℝ, Feasible (rm A) (rv b) x' ∧ M < rv c ⬝ᵥ x' := by
  simp only [checkUnbounded, Bool.and_eq_true] at h
  obtain ⟨hf, hr⟩ := h
  obtain ⟨h1, h2, h3⟩ := of_decide_eq_true hr
  exact unbounded_of_ray (feasible_real hf) (fun i => by rw [rm_mulVec]; exact_mod_cast h1 i)
    (fun j => by exact_mod_cast h2 j) (by rw [rv_dot]; exact_mod_cast h3)

/-! ## Smoke tests: one certificate of each kind, checked by the kernel -/

/-- `max x₀ + x₁` s.t. `x₀ + 2x₁ ≤ 4`, `3x₀ + x₁ ≤ 6`: optimum `14/5` at `(8/5, 6/5)`, dual `(2/5, 1/5)`. -/
example : checkOptimal !![1, 2; 3, 1] ![4, 6] ![1, 1] ![8/5, 6/5] ![2/5, 1/5] (14/5) = true := by
  decide +kernel

/-- `x₀ ≤ -1` with `x₀ ≥ 0` is infeasible: `y = 1`. -/
example : checkInfeasible !![1] ![-1] ![1] = true := by decide +kernel

/-- `max x₀` s.t. `-x₀ ≤ 0`: unbounded along `r = 1`. -/
example : checkUnbounded !![-1] ![0] ![1] ![0] ![1] = true := by decide +kernel

/-- A wrong optimum is refused: `3` is not the value. -/
example : checkOptimal !![1, 2; 3, 1] ![4, 6] ![1, 1] ![8/5, 6/5] ![2/5, 1/5] 3 = false := by
  decide +kernel

end Custodes.LP
