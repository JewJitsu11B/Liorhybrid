/-
Cl(3,0), Clifford-native and computable over ℚ.

Elements are 8 blade coordinates in the order 1, γ₀, γ₁, γ₂, γ₀γ₁, γ₀γ₂, γ₁γ₂, γ₀γ₁γ₂.
The product is built from the generator relations alone (γᵢγᵢ = 1, γᵢγⱼ = −γⱼγᵢ): a blade is a
bit mask, the product of two blades is the XOR of their masks, and the sign is (−1)^(swaps).
No matrix enters the definition.

Bridges:
* `toM2_mul`: γᵢ ↦ σᵢ (as in `CalChecks.cliffordEquiv`) is multiplicative, so the blade table is
  checked against the Pauli representation;
* `toM2_injective`: the representation is faithful;
* `cliffordLift`: Mathlib's `CliffordAlgebra` of Σ vᵢ² over ℚ maps into the same M₂(ℚ(i)), agreeing
  with `toM2` on generators (`cliffordLift_ι`).
-/
import Mathlib.LinearAlgebra.CliffordAlgebra.Basic
import Custodes.Algebra.Pauli

namespace Custodes.Cl3

open Matrix Custodes.Pauli Custodes.Cert

noncomputable section

/-- Blade mask of each basis index. -/
def mask : Fin 8 → ℕ := ![0, 1, 2, 4, 3, 5, 6, 7]

/-- Basis index of each mask. -/
def ofMask : ℕ → Fin 8
  | 0 => 0 | 1 => 1 | 2 => 2 | 4 => 3 | 3 => 4 | 5 => 5 | 6 => 6 | _ => 7

/-- Number of transpositions to bring `γ_A γ_B` into canonical order. -/
def swaps (A B : ℕ) : ℕ :=
  ∑ b : Fin 3, if B.testBit b then ∑ a : Fin 3, (if b.val < a.val ∧ A.testBit a then 1 else 0) else 0

/-- Sign of the blade product (metric +1 on every generator). -/
def sgn (i j : Fin 8) : ℚ := (-1) ^ swaps (mask i) (mask j)

/-- Index of the blade product. -/
def prodIdx (i j : Fin 8) : Fin 8 := ofMask (mask i ^^^ mask j)

/-- A Cl(3,0) element: blade coordinates. -/
abbrev Cl3Q := Fin 8 → ℚ

/-- Geometric product. -/
def mul (a b : Cl3Q) : Cl3Q :=
  fun k => ∑ i, ∑ j, if prodIdx i j = k then sgn i j * a i * b j else 0

/-- Basis blade. -/
def blade (i : Fin 8) : Cl3Q := Pi.single i 1

/-! Generator relations, decided by the kernel from the definition of `mul`. -/
theorem gen_sq : mul (blade 1) (blade 1) = blade 0 ∧ mul (blade 2) (blade 2) = blade 0 ∧
    mul (blade 3) (blade 3) = blade 0 := by decide +kernel

theorem gen_anticomm : mul (blade 1) (blade 2) = -mul (blade 2) (blade 1) ∧
    mul (blade 1) (blade 3) = -mul (blade 3) (blade 1) ∧
    mul (blade 2) (blade 3) = -mul (blade 3) (blade 2) := by decide +kernel

theorem pseudoscalar_sq : mul (blade 7) (blade 7) = -blade 0 := by decide +kernel

/-! ### The Pauli representation -/

/-- Blade images: γ₀, γ₁, γ₂ ↦ σx, σy, σz. -/
def bladeM : Fin 8 → M2 := ![1, σx, σy, σz, σx * σy, σx * σz, σy * σz, σx * σy * σz]

/-- The representation on elements. -/
def toM2 (a : Cl3Q) : M2 := ∑ k, ((a k : ℚ) : QI) • bladeM k

/-- The blade table agrees with the Pauli matrices: 64 identities, decided by the kernel. -/
theorem bladeM_mul : ∀ ij : Fin 8 × Fin 8,
    bladeM ij.1 * bladeM ij.2 = ((sgn ij.1 ij.2 : ℚ) : QI) • bladeM (prodIdx ij.1 ij.2) := by
  decide +kernel

theorem toM2_mul (a b : Cl3Q) : toM2 (mul a b) = toM2 a * toM2 b := by
  have hite : ∀ (c : Prop) [Decidable c] (x : ℚ) (B : M2),
      (((if c then x else 0 : ℚ)) : QI) • B = if c then (x : QI) • B else 0 := by
    intro c _ x B; split_ifs <;> simp
  have lhs : toM2 (mul a b) =
      ∑ i, ∑ j, ((sgn i j * a i * b j : ℚ) : QI) • bladeM (prodIdx i j) := by
    simp only [toM2, mul, Rat.cast_sum, Finset.sum_smul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [hite]
    rw [Finset.sum_ite_eq]
    simp
  have rhs : toM2 a * toM2 b =
      ∑ i, ∑ j, ((sgn i j * a i * b j : ℚ) : QI) • bladeM (prodIdx i j) := by
    simp only [toM2, Finset.sum_mul_sum, smul_mul_smul_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have h := bladeM_mul (i, j)
    simp only at h
    rw [h, smul_smul]
    congr 1
    push_cast
    ring
  rw [lhs, rhs]

theorem toM2_add (a b : Cl3Q) : toM2 (a + b) = toM2 a + toM2 b := by
  simp only [toM2, Pi.add_apply, Rat.cast_add, add_smul, Finset.sum_add_distrib]

/-- Coordinates back from the matrix: a left inverse of `toM2`. -/
def ofM2 (M : M2) : Cl3Q :=
  ![(M 0 0 + M 1 1).re / 2, (M 0 1 + M 1 0).re / 2, (M 1 0 - M 0 1).im / 2, (M 0 0 - M 1 1).re / 2,
    (M 0 0 - M 1 1).im / 2, (M 1 0 - M 0 1).re / 2, (M 0 1 + M 1 0).im / 2, (M 0 0 + M 1 1).im / 2]

theorem ofM2_toM2 (a : Cl3Q) : ofM2 (toM2 a) = a := by
  funext k
  fin_cases k <;>
  · simp [ofM2, toM2, bladeM, σx, σy, σz, Fin.sum_univ_eight, Matrix.mul_apply, QI.I]
    try ring

theorem toM2_injective : Function.Injective toM2 :=
  Function.LeftInverse.injective ofM2_toM2

/-! ### Mathlib's Clifford algebra over ℚ -/

/-- The quadratic form Σ vᵢ² on ℚ³ (as `CalChecks.Q3` over ℝ). -/
abbrev Q3Q : QuadraticForm ℚ (Fin 3 → ℚ) := QuadraticMap.weightedSumSquares ℚ (fun _ : Fin 3 => (1 : ℚ))

/-- v ↦ Σ vᵢ σᵢ, as a ℚ-linear map into M₂(ℚ(i)). -/
def dotσ : (Fin 3 → ℚ) →ₗ[ℚ] M2 where
  toFun v := ((v 0 : ℚ) : QI) • σx + ((v 1 : ℚ) : QI) • σy + ((v 2 : ℚ) : QI) • σz
  map_add' v w := by simp only [Pi.add_apply, Rat.cast_add, add_smul]; abel
  map_smul' c v := by
    have hq : ∀ (x : QI) (M : M2), c • (x • M) = ((c : QI) * x) • M := fun x M => by
      rw [← smul_assoc, Rat.smul_def]
    simp only [Pi.smul_apply, smul_eq_mul, Rat.cast_mul, RingHom.id_apply, smul_add, hq]

theorem dotσ_sq (v : Fin 3 → ℚ) : dotσ v * dotσ v = algebraMap ℚ M2 (Q3Q v) := by
  refine Matrix.ext fun i j => ?_
  fin_cases i <;> fin_cases j <;>
  · simp [dotσ, σx, σy, σz, Q3Q, QuadraticMap.weightedSumSquares_apply, Fin.sum_univ_three,
      Matrix.mul_apply, Matrix.algebraMap_matrix_apply, QI.I]
    try (apply QI.ext <;> simp <;> ring)

/-- Mathlib's `CliffordAlgebra Q3Q` represented on M₂(ℚ(i)). -/
def cliffordLift : CliffordAlgebra Q3Q →ₐ[ℚ] M2 := CliffordAlgebra.lift Q3Q ⟨dotσ, dotσ_sq⟩

/-- On generators the lift is the concrete model: `ι v ↦ toM2 (v₀γ₀ + v₁γ₁ + v₂γ₂)`. -/
theorem cliffordLift_ι (v : Fin 3 → ℚ) :
    cliffordLift (CliffordAlgebra.ι Q3Q v) = toM2 ![0, v 0, v 1, v 2, 0, 0, 0, 0] := by
  rw [cliffordLift, CliffordAlgebra.lift_ι_apply]
  simp [toM2, dotσ, bladeM, Fin.sum_univ_eight]

end

end Custodes.Cl3
