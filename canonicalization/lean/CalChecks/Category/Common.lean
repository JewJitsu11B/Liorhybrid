/-
Category edition, shared helpers: ONE copy of the Minkowski pairing on `M₂(ℂ)` and the
Hermitian slice, used by `Hyperbolic` (C2.*), `Wedge` (C5.*), `Closure` (C1.8) and the
round-2 modules.

* C2.1  `minkC`, `mink`, `minkC_symm`, `minkC_self`, `minkC_herm`, `mink_herm`,
        `cat_minkC_real`, `cat_mink_symm`, `mink_add_left`, `mink_smul_left`,
        `mink_add_right`, `mink_smul_right`
* C2.2  `adj_congr_aux` (contragredient identity for determinant-one matrices)
* C2.3  `HermR`, `mem_HermR`, `hermR`
* C2.7  `herm_decomp`
* C2.4 / C1.8 `trace_mul_conjTranspose_re`

`Wedge` names (`wPairC`, `wPair`, `HermW`, `hermW`, ...) are abbreviations of these.
-/
import Mathlib
import CalChecks.Naturality

open Matrix Complex
open scoped ComplexOrder

namespace CalChecks.Category

open CalChecks

/-- The complex Minkowski pairing `½ tr(X adj Y)`. -/
noncomputable def minkC (X Y : M2) : ℂ := (1 / 2 : ℂ) * (X * adjugate Y).trace

/-- The Minkowski form `⟨X,Y⟩ = ½ Re tr(X adj Y)`. -/
noncomputable def mink (X Y : M2) : ℝ := (minkC X Y).re

/-- C2.1 helper: `½ tr(X adj Y)` is symmetric on all of `M₂(ℂ)`. -/
theorem minkC_symm (X Y : M2) : minkC X Y = minkC Y X := by
  simp [minkC, adjugate_fin_two, trace_fin_two, mul_apply, Fin.sum_univ_two]; ring

/-- C2.1 helper (also C5.4 `wPairC_self`): `½ tr(X adj X) = det X`. -/
theorem minkC_self (X : M2) : minkC X X = X.det := by
  simp [minkC, adjugate_fin_two, trace_fin_two, mul_apply, det_fin_two]; ring

/-- C2.1 helper (also C5.3 `wPairC_herm`): in Minkowski coordinates the pairing is
`t t' - x·x'`. -/
theorem minkC_herm (t x y z t' x' y' z' : ℝ) :
    minkC (herm t x y z) (herm t' x' y' z')
      = ((t * t' - x * x' - y * y' - z * z' : ℝ) : ℂ) := by
  rw [herm_eq, herm_eq]
  simp [minkC, adjugate_fin_two, trace_fin_two]
  ring_nf
  simp [Complex.I_sq]
  ring

/-- C2.1 helper (also C5.3 `wPair_herm`): `⟨X,Y⟩ = t t' - x x' - y y' - z z'`
(signature `(+,-,-,-)`). -/
theorem mink_herm (t x y z t' x' y' z' : ℝ) :
    mink (herm t x y z) (herm t' x' y' z') = t * t' - x * x' - y * y' - z * z' := by
  rw [mink, minkC_herm, Complex.ofReal_re]

/-- C2.1 (reality). On Hermitian matrices the complex pairing `½ tr(X adj Y)` is real. -/
theorem cat_minkC_real (X Y : M2) (hX : Xᴴ = X) (hY : Yᴴ = Y) :
    minkC X Y = (mink X Y : ℂ) := by
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX
  obtain ⟨t', x', y', z', rfl⟩ := exists_herm Y hY
  rw [mink_herm, minkC_herm]

/-- C2.1 (symmetry). `⟨X,Y⟩ = ⟨Y,X⟩` (for all `X Y`, in particular on Herm). -/
theorem cat_mink_symm (X Y : M2) : mink X Y = mink Y X := by
  rw [mink, mink, minkC_symm]

/-- C2.1, the form is ℝ-bilinear (additivity in the first slot). -/
theorem mink_add_left (X X' Y : M2) : mink (X + X') Y = mink X Y + mink X' Y := by
  simp [mink, minkC, Matrix.add_mul, Matrix.trace_add, mul_add]

/-- C2.1 helper: ℝ-homogeneity in the first slot. -/
theorem mink_smul_left (r : ℝ) (X Y : M2) : mink (r • X) Y = r * mink X Y := by
  have h1 : (r • X) = (r : ℂ) • X := (Complex.coe_smul r X).symm
  unfold mink minkC
  rw [h1, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul, mul_left_comm, Complex.re_ofReal_mul]

/-- C2.3 helper: additivity in the second slot. -/
theorem mink_add_right (X Y Y' : M2) : mink X (Y + Y') = mink X Y + mink X Y' := by
  rw [cat_mink_symm, mink_add_left, cat_mink_symm, cat_mink_symm Y']

/-- C2.3 helper: ℝ-homogeneity in the second slot. -/
theorem mink_smul_right (r : ℝ) (X Y : M2) : mink X (r • Y) = r * mink X Y := by
  rw [cat_mink_symm, mink_smul_left, cat_mink_symm]

/-- C2.2 / C5.1 helper: the contragredient identity for any matrix of determinant one. -/
theorem adj_congr_aux (G X : M2) (hG : G.det = 1) :
    adjugate (G * X * Gᴴ) = (Gᴴ)⁻¹ * adjugate X * G⁻¹ := by
  have hGh : (Gᴴ).det = 1 := by rw [det_conjTranspose, hG, star_one]
  rw [adjugate_mul_distrib, adjugate_mul_distrib, Matrix.inv_def G, Matrix.inv_def Gᴴ, hG, hGh]
  simp [Matrix.mul_assoc]

/-- The Hermitian slice `Herm` as a real subspace of `M₂(ℂ)`. -/
def HermR : Submodule ℝ M2 where
  carrier := {X | Xᴴ = X}
  add_mem' := by
    intro a b ha hb
    change aᴴ = a at ha
    change bᴴ = b at hb
    change (a + b)ᴴ = a + b
    rw [conjTranspose_add, ha, hb]
  zero_mem' := by simp
  smul_mem' := by
    intro r X hX
    change Xᴴ = X at hX
    change (r • X)ᴴ = r • X
    rw [conjTranspose_smul, hX, star_trivial]

/-- C2.3 helper: membership in `Herm`. -/
theorem mem_HermR {X : M2} : X ∈ HermR ↔ Xᴴ = X := Iff.rfl

/-- A point of the Hermitian slice from Minkowski coordinates. -/
def hermR (t x y z : ℝ) : HermR := ⟨herm t x y z, herm_isHermitian t x y z⟩

/-- C2.7 / C5.4 helper: `X = t·1 + x σx + y σy + z σz` in `Herm`. -/
theorem herm_decomp (t x y z : ℝ) :
    hermR t x y z = t • hermR 1 0 0 0 + x • hermR 0 1 0 0 + y • hermR 0 0 1 0
      + z • hermR 0 0 0 1 := by
  apply Subtype.ext
  simp only [hermR, Submodule.coe_add, Submodule.coe_smul]
  rw [herm_eq, herm_eq, herm_eq, herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Complex.ext_iff]
  ring

/-- C2.4 / C1.8 helper: `Re tr(K K†) = Σ |K_ij|²`. -/
theorem trace_mul_conjTranspose_re (K : M2) :
    ((K * Kᴴ).trace).re = normSq (K 0 0) + normSq (K 0 1) + normSq (K 1 0) + normSq (K 1 1) := by
  simp [trace_fin_two, mul_apply, Fin.sum_univ_two, conjTranspose_apply, normSq_apply]
  ring

end CalChecks.Category

#print axioms CalChecks.Category.cat_minkC_real
#print axioms CalChecks.Category.cat_mink_symm
#print axioms CalChecks.Category.mink_add_right
#print axioms CalChecks.Category.mink_smul_right
#print axioms CalChecks.Category.adj_congr_aux
#print axioms CalChecks.Category.herm_decomp
#print axioms CalChecks.Category.trace_mul_conjTranspose_re
