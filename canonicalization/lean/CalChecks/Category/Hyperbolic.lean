/-
Category edition, module M2: observer, Minkowski form, Klein model, Born in the slice.

* C2.1  `cat_minkC_real`, `cat_mink_symm`, `cat_mink_self`
* C2.2  `cat_adj_contragredient`, `cat_minkC_invariant`, `cat_mink_invariant`
* C2.3  `cat_mink_nondegenerate`, `flatEquiv`, `cat_flatEquiv_apply`
* C2.4  `cat_H3_orbit`, `cat_H3_transitive`, `cat_H3_stabilizer`
* C2.5  `cat_born_natural`, `cat_born_one`, `cat_born_one_herm`, `cat_born_not_natural_state`
* C2.6  `cat_effect_pairing`, `cat_effect_sum_iff_unitary`
* C2.7  (CORRECTED) `cat_def1_separates`, `cat_def1_invariant_zero`, `cat_def1_printed_false`
* C2.8  `cat_klein_mem`, `cat_klein_dilation`, `cat_rhohat_dilation`, `cat_klein_eq_iff`,
        `cat_klein_H3`, `cat_kleinQ_bijective`, `kleinEquiv`, `cat_null_ray`, `cat_null_ray_CP1`
* C2.9  `cat_mink_H3_ge_one`, `cat_mink_H3_eq_one_iff`, `cat_cosh_dH`, `cat_dH_eq_zero_iff`,
        `cat_dH_symm`, `cat_dH_invariant`
* C2.10 `cat_purity_gamma`, `cat_purity_tanh`, `cat_purity_sech`
* C2.11 `cat_concU_sech`, `cat_concU_natural`, `cat_concU_closure`
* C2.12 `cat_boost_distance`, `cat_boost_distance_add`, `cat_boost_adds_rapidity` (EXISTING)
* C2.13 `cat_born_real_channels` (EXISTING), `cat_real_channels_observer`, `cat_pure_iff_det`,
        `cat_born_singular_iff` (EXISTING), `cat_dagger_projector`,
        `cat_dagger_projector_boundary`, `cat_real_channels_dagger_adj`
* C2.14 `cat_mink_clifford`, `cat_mink_clifford_pre`
-/
import Mathlib
import CalChecks.Entanglement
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

/-- C2.1 helper: `½ tr(X adj X) = det X`. -/
theorem minkC_self (X : M2) : minkC X X = X.det := by
  simp [minkC, adjugate_fin_two, trace_fin_two, mul_apply, det_fin_two]; ring

/-- C2.1 helper: in Minkowski coordinates the pairing is `t t' - x·x'`. -/
theorem minkC_herm (t x y z t' x' y' z' : ℝ) :
    minkC (herm t x y z) (herm t' x' y' z')
      = ((t * t' - x * x' - y * y' - z * z' : ℝ) : ℂ) := by
  rw [herm_eq, herm_eq]
  simp [minkC, adjugate_fin_two, trace_fin_two]
  ring_nf
  simp [Complex.I_sq]
  ring

/-- C2.1 helper: `⟨X,Y⟩ = t t' - x x' - y y' - z z'` (signature `(+,-,-,-)`). -/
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

/-- C2.1 (norm). `⟨X,X⟩ = det X` on Herm (the determinant is real there). -/
theorem cat_mink_self (X : M2) (hX : Xᴴ = X) : (mink X X : ℂ) = X.det := by
  rw [← cat_minkC_real X X hX hX, minkC_self]

/-- C2.1, the form is ℝ-bilinear (additivity in the first slot). -/
theorem mink_add_left (X X' Y : M2) : mink (X + X') Y = mink X Y + mink X' Y := by
  simp [mink, minkC, Matrix.add_mul, Matrix.trace_add, mul_add]

/-- C2.1 helper: ℝ-homogeneity in the first slot. -/
theorem mink_smul_left (r : ℝ) (X Y : M2) : mink (r • X) Y = r * mink X Y := by
  have h1 : (r • X) = (r : ℂ) • X := (Complex.coe_smul r X).symm
  unfold mink minkC
  rw [h1, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul, mul_left_comm, Complex.re_ofReal_mul]

/-- C2.2 helper: the contragredient identity for any matrix of determinant one. -/
theorem adj_congr_aux (G X : M2) (hG : G.det = 1) :
    adjugate (G * X * Gᴴ) = (Gᴴ)⁻¹ * adjugate X * G⁻¹ := by
  have hGh : (Gᴴ).det = 1 := by rw [det_conjTranspose, hG, star_one]
  rw [adjugate_mul_distrib, adjugate_mul_distrib, Matrix.inv_def G, Matrix.inv_def Gᴴ, hG, hGh]
  simp [Matrix.mul_assoc]

/-- C2.2 Contragredient: `adj (G X G†) = (G†)⁻¹ (adj X) G⁻¹` for `G ∈ SL(2,ℂ)`. -/
theorem cat_adj_contragredient (G : SL2) (X : M2) :
    adjugate ((G : M2) * X * (G : M2)ᴴ) = ((G : M2)ᴴ)⁻¹ * adjugate X * (G : M2)⁻¹ :=
  adj_congr_aux _ X G.det_coe

/-- C2.2 Invariance of the complex pairing under `SL(2,ℂ)` congruence (all `X Y`). -/
theorem cat_minkC_invariant (G : SL2) (X Y : M2) :
    minkC ((G : M2) * X * (G : M2)ᴴ) ((G : M2) * Y * (G : M2)ᴴ) = minkC X Y := by
  have hG : IsUnit (G : M2).det := by rw [G.det_coe]; exact isUnit_one
  have hGh : IsUnit ((G : M2)ᴴ).det := by
    rw [det_conjTranspose, G.det_coe, star_one]; exact isUnit_one
  unfold minkC
  rw [cat_adj_contragredient]
  congr 1
  have : (G : M2) * X * (G : M2)ᴴ * (((G : M2)ᴴ)⁻¹ * adjugate Y * (G : M2)⁻¹)
      = (G : M2) * (X * adjugate Y * (G : M2)⁻¹) := by
    simp only [Matrix.mul_assoc]
    rw [mul_nonsing_inv_cancel_left _ _ hGh]
  rw [this, Matrix.trace_mul_comm, Matrix.mul_assoc, nonsing_inv_mul _ hG, Matrix.mul_one]

/-- C2.2 `⟨G X G†, G Y G†⟩ = ⟨X,Y⟩` for `G ∈ SL(2,ℂ)`. -/
theorem cat_mink_invariant (G : SL2) (X Y : M2) :
    mink ((G : M2) * X * (G : M2)ᴴ) ((G : M2) * Y * (G : M2)ᴴ) = mink X Y := by
  rw [mink, mink, cat_minkC_invariant]


/-! ## C2.3 The musical isomorphism -/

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

/-- C2.3 helper: additivity in the second slot. -/
theorem mink_add_right (X Y Y' : M2) : mink X (Y + Y') = mink X Y + mink X Y' := by
  rw [cat_mink_symm, mink_add_left, cat_mink_symm, cat_mink_symm Y']

/-- C2.3 helper: ℝ-homogeneity in the second slot. -/
theorem mink_smul_right (r : ℝ) (X Y : M2) : mink X (r • Y) = r * mink X Y := by
  rw [cat_mink_symm, mink_smul_left, cat_mink_symm]

/-- The Minkowski form as an ℝ-bilinear map on `Herm`. -/
noncomputable def minkB : HermR →ₗ[ℝ] HermR →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun X Y => mink X Y)
    (fun _ _ _ => mink_add_left _ _ _) (fun r _ _ => mink_smul_left r _ _)
    (fun _ _ _ => mink_add_right _ _ _) (fun r _ _ => mink_smul_right r _ _)

@[simp] theorem minkB_apply (X Y : HermR) : minkB X Y = mink X Y := rfl

/-- C2.3 Nondegeneracy: a Hermitian `X` with `⟨X,Y⟩ = 0` for all Hermitian `Y` is `0`. -/
theorem cat_mink_nondegenerate (X : M2) (hX : Xᴴ = X)
    (h : ∀ Y : M2, Yᴴ = Y → mink X Y = 0) : X = 0 := by
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX
  have h0 := h _ (herm_isHermitian 1 0 0 0)
  have h1 := h _ (herm_isHermitian 0 1 0 0)
  have h2 := h _ (herm_isHermitian 0 0 1 0)
  have h3 := h _ (herm_isHermitian 0 0 0 1)
  simp only [mink_herm] at h0 h1 h2 h3
  have ht : t = 0 := by linarith
  have hx : x = 0 := by linarith
  have hy : y = 0 := by linarith
  have hz : z = 0 := by linarith
  subst ht hx hy hz
  simp [herm]

/-- The musical map `♭ : Herm → Herm*`, `X ↦ ⟨X,-⟩`. -/
noncomputable def flat : HermR →ₗ[ℝ] Module.Dual ℝ HermR := minkB

/-- C2.3 helper: `♭` is injective (nondegeneracy). -/
theorem flat_injective : Function.Injective flat := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro X hX
  apply Subtype.ext
  apply cat_mink_nondegenerate X.1 X.2
  intro Y hY
  have := LinearMap.congr_fun hX ⟨Y, hY⟩
  simpa [flat] using this

/-- C2.3 The musical isomorphism `♭ : Herm ≃ Herm*` as an ℝ-linear equivalence. -/
noncomputable def flatEquiv : HermR ≃ₗ[ℝ] Module.Dual ℝ HermR :=
  LinearMap.linearEquivOfInjective flat flat_injective Subspace.dual_finrank_eq.symm

/-- C2.3 `♭ X Y = ⟨X,Y⟩`. -/
theorem cat_flatEquiv_apply (X Y : HermR) : flatEquiv X Y = mink X Y := rfl


/-! ## C2.7 Definition 1, corrected -/

/-- Congruence `X ↦ G X G†` of `G ∈ SL(2,ℂ)` on `Herm`. -/
def congrH (G : SL2) (X : HermR) : HermR :=
  ⟨(G : M2) * X.1 * (G : M2)ᴴ, congruence_herm _ _ X.2⟩

/-- C2.7(a) (in Vect): ℝ-linear functionals separate the points of `Herm`;
indeed the functionals `⟨-, Z⟩` of the Minkowski form already do. -/
theorem cat_def1_separates (X Y : HermR) (hXY : X ≠ Y) :
    ∃ φ : Module.Dual ℝ HermR, φ X ≠ φ Y := by
  have hne : (X - Y : HermR) ≠ 0 := sub_ne_zero.mpr hXY
  have : flatEquiv (X - Y) ≠ 0 := by
    intro h; exact hne (flatEquiv.map_eq_zero_iff.mp h)
  obtain ⟨Z, hZ⟩ : ∃ Z, flatEquiv (X - Y) Z ≠ 0 := by
    by_contra h; push Not at h; exact this (LinearMap.ext h)
  refine ⟨flatEquiv Z, ?_⟩
  intro h
  apply hZ
  rw [cat_flatEquiv_apply, cat_mink_symm, ← cat_flatEquiv_apply, map_sub, h, sub_self]

/-- C2.7 helper: `X = t·1 + x σx + y σy + z σz` in `Herm`. -/
theorem herm_decomp (t x y z : ℝ) :
    hermR t x y z = t • hermR 1 0 0 0 + x • hermR 0 1 0 0 + y • hermR 0 0 1 0
      + z • hermR 0 0 0 1 := by
  apply Subtype.ext
  simp only [hermR, Submodule.coe_add, Submodule.coe_smul]
  rw [herm_eq, herm_eq, herm_eq, herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Complex.ext_iff]
  ring

/-- C2.7 helper: a functional on `Herm` is determined by its values on `1, σx, σy, σz`. -/
theorem phi_herm (φ : Module.Dual ℝ HermR) (t x y z : ℝ) :
    φ (hermR t x y z) = t * φ (hermR 1 0 0 0) + x * φ (hermR 0 1 0 0)
      + y * φ (hermR 0 0 1 0) + z * φ (hermR 0 0 0 1) := by
  rw [herm_decomp]; simp [smul_eq_mul]

/-- The boost `diag(2, 1/2)` along `z`. -/
noncomputable def bz : SL2 := ⟨!![2, 0; 0, 1 / 2], by simp [det_fin_two_of]⟩
/-- The boost `5/4 + 3/4 σx`. -/
noncomputable def bx : SL2 := ⟨!![5 / 4, 3 / 4; 3 / 4, 5 / 4], by simp [det_fin_two_of]; norm_num⟩
/-- The boost `5/4 + 3/4 σy`. -/
noncomputable def byy : SL2 := ⟨!![5 / 4, -(3 / 4) * I; (3 / 4) * I, 5 / 4], by
  simp [det_fin_two_of]; ring_nf; simp [Complex.I_sq]; norm_num⟩

/-- C2.7 helper: the boost `diag(2,½)` on `1`. -/
theorem congrH_bz_1 : congrH bz (hermR 1 0 0 0) = hermR (17 / 8) 0 0 (15 / 8) := by
  apply Subtype.ext
  simp only [congrH, hermR, bz]
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, map_ofNat] <;> norm_num

/-- C2.7 helper: the boost `diag(2,½)` on `σz`. -/
theorem congrH_bz_z : congrH bz (hermR 0 0 0 1) = hermR (15 / 8) 0 0 (17 / 8) := by
  apply Subtype.ext
  simp only [congrH, hermR, bz]
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, map_ofNat] <;> norm_num

/-- C2.7 helper: the boost `5/4 + 3/4 σx` on `1`. -/
theorem congrH_bx_1 : congrH bx (hermR 1 0 0 0) = hermR (17 / 8) (15 / 8) 0 0 := by
  apply Subtype.ext
  simp only [congrH, hermR, bx]
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, map_ofNat] <;> norm_num

/-- C2.7 helper: the boost `5/4 + 3/4 σx` on `σx`. -/
theorem congrH_bx_x : congrH bx (hermR 0 1 0 0) = hermR (15 / 8) (17 / 8) 0 0 := by
  apply Subtype.ext
  simp only [congrH, hermR, bx]
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, map_ofNat] <;> norm_num

/-- C2.7 helper: the boost `5/4 + 3/4 σy` on `1`. -/
theorem congrH_by_1 : congrH byy (hermR 1 0 0 0) = hermR (17 / 8) 0 (15 / 8) 0 := by
  apply Subtype.ext
  simp only [congrH, hermR, byy]
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, map_ofNat] <;> ring_nf <;>
    simp [Complex.I_sq] <;> norm_num

/-- C2.7 helper: the boost `5/4 + 3/4 σy` on `σy`. -/
theorem congrH_by_y : congrH byy (hermR 0 0 1 0) = hermR (15 / 8) 0 (17 / 8) 0 := by
  apply Subtype.ext
  simp only [congrH, hermR, byy]
  rw [herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, map_ofNat] <;> ring_nf <;>
    simp [Complex.I_sq] <;> ring

/-- C2.7(b) `Hom_{Rep(S)}(Herm, ℝ) = 0`: the only ℝ-linear functional on `Herm` invariant
under every congruence `X ↦ G X G†`, `G ∈ SL(2,ℂ)`, is zero. -/
theorem cat_def1_invariant_zero (φ : Module.Dual ℝ HermR)
    (hφ : ∀ (G : SL2) (X : HermR), φ (congrH G X) = φ X) : φ = 0 := by
  have e1 := hφ bz (hermR 1 0 0 0)
  have e2 := hφ bz (hermR 0 0 0 1)
  have e3 := hφ bx (hermR 1 0 0 0)
  have e4 := hφ bx (hermR 0 1 0 0)
  have e5 := hφ byy (hermR 1 0 0 0)
  have e6 := hφ byy (hermR 0 0 1 0)
  rw [congrH_bz_1, phi_herm] at e1
  rw [congrH_bz_z, phi_herm] at e2
  rw [congrH_bx_1, phi_herm] at e3
  rw [congrH_bx_x, phi_herm] at e4
  rw [congrH_by_1, phi_herm] at e5
  rw [congrH_by_y, phi_herm] at e6
  have h0 : φ (hermR 1 0 0 0) = 0 := by linarith
  have hx : φ (hermR 0 1 0 0) = 0 := by linarith
  have hy : φ (hermR 0 0 1 0) = 0 := by linarith
  have hz : φ (hermR 0 0 0 1) = 0 := by linarith
  ext X
  obtain ⟨t, x, y, z, hX⟩ := exists_herm X.1 X.2
  have : X = hermR t x y z := Subtype.ext hX.symm
  rw [this, phi_herm, h0, hx, hy, hz]
  simp

/-- C2.7 CORRECTED: the printed claim "the effects separate the states in `Rep_ℝ(S)`" is false:
no `S`-invariant functional separates `1` from `0`. -/
theorem cat_def1_printed_false :
    ¬ ∀ X Y : HermR, X ≠ Y →
      ∃ φ : Module.Dual ℝ HermR, (∀ (G : SL2) (Z : HermR), φ (congrH G Z) = φ Z) ∧ φ X ≠ φ Y := by
  intro h
  have hne : hermR 1 0 0 0 ≠ 0 := by
    intro h0
    have := congrArg (fun X : HermR => (X.1 0 0)) h0
    simp [hermR, herm_eq] at this
  obtain ⟨φ, hinv, hφ⟩ := h _ _ hne
  rw [cat_def1_invariant_zero φ hinv] at hφ
  exact hφ rfl


/-! ## C2.4 The hyperboloid `H³` -/

/-- `H³ = {u ∈ Herm | det u = 1, tr u > 0}`, the observers. -/
def H3 : Set M2 := {u | uᴴ = u ∧ u.det = 1 ∧ 0 < u.trace.re}

/-- C2.4 helper: `Re tr(K K†) = Σ |K_ij|²`. -/
theorem trace_mul_conjTranspose_re (K : M2) :
    ((K * Kᴴ).trace).re = normSq (K 0 0) + normSq (K 0 1) + normSq (K 1 0) + normSq (K 1 1) := by
  simp [trace_fin_two, mul_apply, Fin.sum_univ_two, conjTranspose_apply, normSq_apply]
  ring

/-- `K K† ∈ H³` for `K ∈ SL(2,ℂ)`. -/
theorem mul_conjTranspose_mem_H3 (K : M2) (hK : K.det = 1) : K * Kᴴ ∈ H3 := by
  refine ⟨by simp [conjTranspose_mul], by rw [det_mul, det_conjTranspose, hK, star_one, one_mul],
    ?_⟩
  rw [trace_mul_conjTranspose_re]
  by_contra hle
  push Not at hle
  have h0 := normSq_nonneg (K 0 0)
  have h1 := normSq_nonneg (K 0 1)
  have h2 := normSq_nonneg (K 1 0)
  have h3 := normSq_nonneg (K 1 1)
  have e0 : K 0 0 = 0 := normSq_eq_zero.mp (by linarith)
  have e1 : K 0 1 = 0 := normSq_eq_zero.mp (by linarith)
  rw [det_fin_two, e0, e1] at hK
  simp at hK

/-- Cholesky: every `u ∈ H³` is `K K†` with `K ∈ SL(2,ℂ)` lower triangular. -/
theorem H3_eq_mul_conjTranspose {u : M2} (hu : u ∈ H3) :
    ∃ K : SL2, u = (K : M2) * (K : M2)ᴴ := by
  obtain ⟨hH, hdet, htr⟩ := hu
  have h00 : ((u 0 0).re : ℂ) = u 0 0 := by
    have := congrFun (congrFun hH 0) 0
    simp only [conjTranspose_apply, RCLike.star_def] at this
    exact Complex.conj_eq_iff_re.mp this
  have h11 : ((u 1 1).re : ℂ) = u 1 1 := by
    have := congrFun (congrFun hH 1) 1
    simp only [conjTranspose_apply, RCLike.star_def] at this
    exact Complex.conj_eq_iff_re.mp this
  have h10 : u 1 0 = starRingEnd ℂ (u 0 1) := by
    have := congrFun (congrFun hH 1) 0
    simp only [conjTranspose_apply, RCLike.star_def] at this
    exact this.symm
  set a := (u 0 0).re
  set d := (u 1 1).re
  set b := u 0 1
  have hdet' : a * d - normSq b = 1 := by
    rw [det_fin_two, ← h00, ← h11, h10, Complex.mul_conj] at hdet
    have := congrArg Complex.re hdet
    simpa using this
  have htr' : 0 < a + d := by
    rw [trace_fin_two, ← h00, ← h11] at htr
    simpa using htr
  have ha : 0 < a := by nlinarith [normSq_nonneg b]
  set s := Real.sqrt a
  have hs : 0 < s := Real.sqrt_pos.mpr ha
  have hs2 : s * s = a := Real.mul_self_sqrt ha.le
  have hsC : (s : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
  have hd : d = (1 + normSq b) / a := by field_simp; linarith
  refine ⟨⟨!![(s : ℂ), 0; starRingEnd ℂ b / s, 1 / s], ?_⟩, ?_⟩
  · simp [det_fin_two_of]; field_simp
  · ext i j
    fin_cases i <;> fin_cases j
    · simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
      rw [← h00, ← Complex.ofReal_mul, hs2]
    · simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
      field_simp
      rfl
    · simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply, h10]
      field_simp
    · simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]
      rw [← h11, hd, ← hs2]
      push_cast
      rw [Complex.normSq_eq_conj_mul_self]
      field_simp
      ring


/-- The points of `H³`. -/
abbrev H3pt := {u : M2 // u ∈ H3}

/-- `SL(2,ℂ)` congruence preserves `H³`. -/
theorem congr_mem_H3 (G : SL2) {u : M2} (hu : u ∈ H3) : (G : M2) * u * (G : M2)ᴴ ∈ H3 := by
  obtain ⟨K, rfl⟩ := H3_eq_mul_conjTranspose hu
  have : (G : M2) * ((K : M2) * (K : M2)ᴴ) * (G : M2)ᴴ
      = ((G : M2) * (K : M2)) * ((G : M2) * (K : M2))ᴴ := by
    simp [conjTranspose_mul, Matrix.mul_assoc]
  rw [this]
  exact mul_conjTranspose_mem_H3 _ (by rw [det_mul, G.det_coe, K.det_coe, one_mul])

/-- C2.4 `SL(2,ℂ)` acts on `H³` by congruence `u ↦ G u G†`. -/
instance : MulAction SL2 H3pt where
  smul G u := ⟨(G : M2) * u.1 * (G : M2)ᴴ, congr_mem_H3 G u.2⟩
  one_smul u := Subtype.ext (by
    change ((1 : SL2) : M2) * u.1 * ((1 : SL2) : M2)ᴴ = u.1
    simp)
  mul_smul G H u := Subtype.ext (by
    change ((G * H : SL2) : M2) * u.1 * ((G * H : SL2) : M2)ᴴ
      = (G : M2) * ((H : M2) * u.1 * (H : M2)ᴴ) * (G : M2)ᴴ
    simp [conjTranspose_mul, Matrix.mul_assoc])

/-- C2.4 helper: the action on `H³` is congruence. -/
theorem smul_H3_val (G : SL2) (u : H3pt) : (G • u).1 = (G : M2) * u.1 * (G : M2)ᴴ := rfl

/-- The base observer `1 ∈ H³`. -/
def H3one : H3pt := ⟨1, by simpa using mul_conjTranspose_mem_H3 1 det_one⟩

/-- C2.4 Every observer is `G·1·G†` for some `G ∈ SL(2,ℂ)`. -/
theorem cat_H3_orbit (u : H3pt) : ∃ G : SL2, G • H3one = u := by
  obtain ⟨K, hK⟩ := H3_eq_mul_conjTranspose u.2
  exact ⟨K, Subtype.ext (by simp [smul_H3_val, H3one, hK])⟩

/-- C2.4 `SL(2,ℂ)` acts transitively on `H³` by congruence. -/
theorem cat_H3_transitive : MulAction.IsPretransitive SL2 H3pt := by
  refine ⟨fun u v => ?_⟩
  obtain ⟨K, rfl⟩ := cat_H3_orbit u
  obtain ⟨L, rfl⟩ := cat_H3_orbit v
  exact ⟨L * K⁻¹, by rw [smul_smul, inv_mul_cancel_right]⟩

/-- C2.4 The stabilizer of the observer `1` is `SU(2)`. -/
theorem cat_H3_stabilizer (G : SL2) :
    G ∈ MulAction.stabilizer SL2 H3one ↔ (G : M2) ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ := by
  rw [MulAction.mem_stabilizer_iff, mem_specialUnitaryGroup_iff, mem_unitaryGroup_iff,
    star_eq_conjTranspose]
  constructor
  · intro h
    have := congrArg Subtype.val h
    simp only [smul_H3_val, H3one, Matrix.mul_one] at this
    exact ⟨this, G.det_coe⟩
  · rintro ⟨h, -⟩
    exact Subtype.ext (by simp [smul_H3_val, H3one, h])


/-! ## C2.5 Born in the slice -/

/-- The Born pairing of a state `X` with an observer `u`: `born u X = ⟨X,u⟩`. -/
noncomputable def born (u X : M2) : ℝ := mink X u

/-- C2.5 helper: the observer `1` in coordinates. -/
theorem herm_one : herm 1 0 0 0 = 1 := by simp [herm]

/-- C2.5 Born is natural on pairs (observer, state): `born (G u G†) (G X G†) = born u X`. -/
theorem cat_born_natural (G : SL2) (u X : M2) :
    born ((G : M2) * u * (G : M2)ᴴ) ((G : M2) * X * (G : M2)ᴴ) = born u X :=
  cat_mink_invariant G X u

/-- C2.5 At the observer `u = 1` the Born pairing is `½ tr X`. -/
theorem cat_born_one (X : M2) : born 1 X = X.trace.re / 2 := by
  simp [born, mink, minkC, adjugate_one]
  ring

/-- C2.5 For Hermitian `X`, `born 1 X = ½ tr X` as a complex number. -/
theorem cat_born_one_herm (X : M2) (hX : Xᴴ = X) : (born 1 X : ℂ) = (1 / 2 : ℂ) * X.trace := by
  rw [born, ← cat_minkC_real X 1 hX (by simp)]
  simp [minkC, adjugate_one]

/-- C2.5 Born is not natural in the state alone: for every observer `u` some
`G ∈ SL(2,ℂ)` (a boost conjugated to `u`) changes `born u u`. -/
theorem cat_born_not_natural_state (u : H3pt) :
    ∃ G : SL2, born u.1 (G • u).1 ≠ born u.1 u.1 := by
  obtain ⟨K, rfl⟩ := cat_H3_orbit u
  refine ⟨K * bz * K⁻¹, ?_⟩
  have h1 : (K * bz * K⁻¹) • K • H3one = K • (bz • H3one) := by
    rw [smul_smul, smul_smul, inv_mul_cancel_right]
  rw [h1, smul_H3_val, smul_H3_val K, born, born, cat_mink_invariant, cat_mink_invariant]
  have h2 : (bz • H3one).1 = herm (17 / 8) 0 0 (15 / 8) := by
    have := congrArg Subtype.val congrH_bz_1
    simpa [congrH, hermR, herm_one, smul_H3_val, H3one] using this
  rw [h2]
  simp only [H3one]
  rw [← herm_one, mink_herm, mink_herm]
  norm_num


/-! ## C2.6 Effects transform contragrediently -/

/-- C2.6 `tr((G⁻† E G⁻¹)(G X G†)) = tr(E X)` for `G ∈ GL(2,ℂ)`
(re-export of `CalChecks.povm_pairing`). -/
theorem cat_effect_pairing (G : GL2) (E X : M2) :
    ((((G⁻¹ : GL2) : M2)ᴴ * E * ((G⁻¹ : GL2) : M2)) * ((G : M2) * X * (G : M2)ᴴ)).trace
      = (E * X).trace :=
  povm_pairing (G : M2) ((G⁻¹ : GL2) : M2) E X (Units.inv_mul G)

/-- C2.6 For a resolution of the identity `Σ Eₙ = 1`, the contragredient family
`G⁻† Eₙ G⁻¹` again sums to `1` iff `G ∈ GL(2,ℂ)` is unitary
(from `CalChecks.povm_sum`, `CalChecks.povm_sum_survives_iff`). -/
theorem cat_effect_sum_iff_unitary {ι : Type*} [Fintype ι] (E : ι → M2) (hE : ∑ n, E n = 1)
    (G : GL2) :
    (∑ n, ((G⁻¹ : GL2) : M2)ᴴ * E n * ((G⁻¹ : GL2) : M2) = 1)
      ↔ (G : M2) ∈ Matrix.unitaryGroup (Fin 2) ℂ := by
  rw [povm_sum E _ hE, povm_sum_survives_iff (G : M2) _ (Units.inv_mul G), mem_unitaryGroup_iff,
    star_eq_conjTranspose]


/-! ## C2.8 Klein model -/

/-- The open future cone: Hermitian, `det > 0`, `tr > 0`. -/
def Cone : Set M2 := {X | Xᴴ = X ∧ 0 < X.det.re ∧ 0 < X.trace.re}

/-- The determinant of a Hermitian matrix is real. -/
theorem det_real_of_herm (X : M2) (hX : Xᴴ = X) : ((X.det.re : ℝ) : ℂ) = X.det := by
  rw [← cat_mink_self X hX, Complex.ofReal_re]

/-- The Klein normalisation `X ↦ X / √det X`. -/
noncomputable def klein (X : M2) : M2 := (((Real.sqrt X.det.re)⁻¹ : ℝ) : ℂ) • X

/-- The normalised state `ϱ̂ = X / tr X`. -/
noncomputable def rhohat (X : M2) : M2 := (X.trace)⁻¹ • X

/-- C2.8 For `X` in the open future cone, `X / √det X ∈ H³`. -/
theorem cat_klein_mem (X : M2) (hX : X ∈ Cone) : klein X ∈ H3 := by
  obtain ⟨hH, hd, ht⟩ := hX
  have hs : 0 < Real.sqrt X.det.re := Real.sqrt_pos.mpr hd
  refine ⟨?_, ?_, ?_⟩
  · rw [klein, conjTranspose_smul, hH, Complex.star_def, Complex.conj_ofReal]
  · have hdet := det_real_of_herm X hH
    rw [klein, det_smul, Fintype.card_fin]
    set D := X.det.re
    rw [← hdet, ← Complex.ofReal_pow, ← Complex.ofReal_mul, inv_pow, Real.sq_sqrt hd.le,
      inv_mul_cancel₀ hd.ne', Complex.ofReal_one]
  · rw [klein, trace_smul, smul_eq_mul, Complex.re_ofReal_mul]
    exact mul_pos (inv_pos.mpr hs) ht

/-- C2.8 helper: the open cone is closed under positive dilations. -/
theorem cone_smul (r : ℝ) (hr : 0 < r) {X : M2} (hX : X ∈ Cone) : (r : ℂ) • X ∈ Cone := by
  obtain ⟨hH, hd, ht⟩ := hX
  refine ⟨?_, ?_, ?_⟩
  · rw [conjTranspose_smul, hH, Complex.star_def, Complex.conj_ofReal]
  · rw [det_smul, Fintype.card_fin, ← Complex.ofReal_pow, Complex.re_ofReal_mul]; positivity
  · rw [trace_smul, smul_eq_mul, Complex.re_ofReal_mul]; positivity

/-- C2.8 The Klein normalisation is dilation invariant. -/
theorem cat_klein_dilation (r : ℝ) (hr : 0 < r) (X : M2) (hX : X ∈ Cone) :
    klein ((r : ℂ) • X) = klein X := by
  obtain ⟨hH, hd, -⟩ := hX
  have hdet : ((r : ℂ) • X).det.re = r ^ 2 * X.det.re := by
    rw [det_smul, Fintype.card_fin, ← Complex.ofReal_pow, Complex.re_ofReal_mul]
  rw [klein, klein, hdet, Real.sqrt_mul (by positivity), Real.sqrt_sq hr.le, smul_smul,
    ← Complex.ofReal_mul]
  congr 2
  field_simp

/-- C2.8 `ϱ̂ = X / tr X` is dilation invariant. -/
theorem cat_rhohat_dilation (r : ℂ) (hr : r ≠ 0) (X : M2) : rhohat (r • X) = rhohat X := by
  rw [rhohat, rhohat, trace_smul, smul_smul, smul_eq_mul]
  congr 1
  field_simp

/-- C2.8 Two cone points have the same Klein point iff they lie on one ray. -/
theorem cat_klein_eq_iff (X Y : M2) (hX : X ∈ Cone) (hY : Y ∈ Cone) :
    klein X = klein Y ↔ ∃ r : ℝ, 0 < r ∧ Y = (r : ℂ) • X := by
  constructor
  · intro h
    have hsX : 0 < Real.sqrt X.det.re := Real.sqrt_pos.mpr hX.2.1
    have hsY : 0 < Real.sqrt Y.det.re := Real.sqrt_pos.mpr hY.2.1
    refine ⟨Real.sqrt Y.det.re / Real.sqrt X.det.re, div_pos hsY hsX, ?_⟩
    have h2 := congrArg (fun M => ((Real.sqrt Y.det.re : ℝ) : ℂ) • M) h
    simp only [klein, smul_smul, ← Complex.ofReal_mul] at h2
    rw [mul_inv_cancel₀ hsY.ne', Complex.ofReal_one, one_smul] at h2
    rw [div_eq_mul_inv]; exact h2.symm
  · rintro ⟨r, hr, rfl⟩
    exact (cat_klein_dilation r hr X hX).symm

/-- C2.8 Points of `H³` are fixed by the normalisation (surjectivity onto `H³`). -/
theorem cat_klein_H3 (u : M2) (hu : u ∈ H3) : u ∈ Cone ∧ klein u = u := by
  obtain ⟨hH, hd, ht⟩ := hu
  refine ⟨⟨hH, by rw [hd]; norm_num, ht⟩, ?_⟩
  rw [klein, hd]; simp

/-- The ray relation on the open cone. -/
def raySetoid : Setoid {X : M2 // X ∈ Cone} where
  r X Y := ∃ r : ℝ, 0 < r ∧ Y.1 = (r : ℂ) • X.1
  iseqv := {
    refl := fun X => ⟨1, one_pos, by simp⟩
    symm := by
      rintro X Y ⟨r, hr, h⟩
      refine ⟨r⁻¹, inv_pos.mpr hr, ?_⟩
      rw [h, smul_smul, ← Complex.ofReal_mul, inv_mul_cancel₀ hr.ne', Complex.ofReal_one,
        one_smul]
    trans := by
      rintro X Y Z ⟨r, hr, h⟩ ⟨s, hs, h'⟩
      exact ⟨s * r, mul_pos hs hr, by rw [h', h, smul_smul, Complex.ofReal_mul]⟩ }

/-- The Klein map on the quotient (open future cone)/ℝ>0 → H³. -/
noncomputable def kleinQ : Quotient raySetoid → H3pt :=
  Quotient.lift (fun X => ⟨klein X.1, cat_klein_mem X.1 X.2⟩)
    (fun X Y h => Subtype.ext ((cat_klein_eq_iff X.1 Y.1 X.2 Y.2).mpr h))

/-- C2.8 The Klein model: (open future cone)/ℝ>0 → H³ is a bijection. -/
theorem cat_kleinQ_bijective : Function.Bijective kleinQ := by
  constructor
  · intro p q h
    induction p using Quotient.inductionOn
    induction q using Quotient.inductionOn
    rename_i X Y
    apply Quotient.sound
    exact (cat_klein_eq_iff X.1 Y.1 X.2 Y.2).mp (congrArg Subtype.val h)
  · intro u
    obtain ⟨hc, hk⟩ := cat_klein_H3 u.1 u.2
    exact ⟨Quotient.mk _ ⟨u.1, hc⟩, Subtype.ext hk⟩

/-- C2.8 The bijection as an `Equiv`. -/
noncomputable def kleinEquiv : Quotient raySetoid ≃ H3pt :=
  Equiv.ofBijective kleinQ cat_kleinQ_bijective


/-- C2.8 Null rays (boundary of the Klein model): a nonzero positive semidefinite `X` has
`det X = 0` iff `X = v v†` for some `v ≠ 0`. -/
theorem cat_null_ray (X : M2) :
    (X.PosSemidef ∧ X ≠ 0 ∧ X.det = 0) ↔
      ∃ v : Fin 2 → ℂ, v ≠ 0 ∧ X = vecMulVec v (star v) := by
  constructor
  · rintro ⟨hP, hne, hdet⟩
    have hH : Xᴴ = X := hP.1
    have h00 : ((X 0 0).re : ℂ) = X 0 0 := by
      have := congrFun (congrFun hH 0) 0
      simp only [conjTranspose_apply, RCLike.star_def] at this
      exact Complex.conj_eq_iff_re.mp this
    have h11 : ((X 1 1).re : ℂ) = X 1 1 := by
      have := congrFun (congrFun hH 1) 1
      simp only [conjTranspose_apply, RCLike.star_def] at this
      exact Complex.conj_eq_iff_re.mp this
    have h10 : X 1 0 = starRingEnd ℂ (X 0 1) := by
      have := congrFun (congrFun hH 1) 0
      simp only [conjTranspose_apply, RCLike.star_def] at this
      exact this.symm
    have ha : 0 ≤ (X 0 0).re := (Complex.nonneg_iff.mp (hP.diag_nonneg (i := 0))).1
    have hd : 0 ≤ (X 1 1).re := (Complex.nonneg_iff.mp (hP.diag_nonneg (i := 1))).1
    set a := (X 0 0).re
    set d := (X 1 1).re
    set b := X 0 1
    have hdet' : a * d - normSq b = 0 := by
      rw [det_fin_two, ← h00, ← h11, h10, Complex.mul_conj] at hdet
      have := congrArg Complex.re hdet
      simpa using this
    rcases ha.lt_or_eq with ha | ha
    · set s := Real.sqrt a
      have hs : 0 < s := Real.sqrt_pos.mpr ha
      have hs2 : s * s = a := Real.mul_self_sqrt ha.le
      have hsC : (s : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
      have hd' : d = normSq b / a := by field_simp; linarith
      refine ⟨![(s : ℂ), starRingEnd ℂ b / s], ?_, ?_⟩
      · intro h; exact hsC (congrFun h 0)
      · ext i j
        fin_cases i <;> fin_cases j
        · simp [vecMulVec_apply]
          rw [← h00, ← Complex.ofReal_mul, hs2]
        · simp [vecMulVec_apply]
          field_simp
          rfl
        · simp [vecMulVec_apply, h10]
          field_simp
        · simp [vecMulVec_apply]
          rw [← h11, hd', ← hs2]
          push_cast
          rw [Complex.normSq_eq_conj_mul_self]
          field_simp
    · have ha0 : a = 0 := ha.symm
      have hb : b = 0 := by
        rw [ha0, zero_mul, zero_sub, neg_eq_zero] at hdet'
        exact normSq_eq_zero.mp hdet'
      have hdpos : 0 < d := by
        rcases hd.lt_or_eq with hd | hd
        · exact hd
        · exfalso; apply hne
          ext i j
          fin_cases i <;> fin_cases j
          · simp [← h00, ha0]
          · simp [b] at hb; simp [hb]
          · simp [h10, hb]
          · simp [← h11, ← hd]
      refine ⟨![0, (Real.sqrt d : ℂ)], ?_, ?_⟩
      · intro h
        have := congrFun h 1
        simp at this
        linarith [Real.sqrt_eq_zero'.mp this]
      · ext i j
        fin_cases i <;> fin_cases j
        · simp [vecMulVec_apply, ← h00, ha0]
        · simp [vecMulVec_apply]; exact hb
        · simp [vecMulVec_apply, h10, hb]
        · simp [vecMulVec_apply]
          rw [← h11, ← Complex.ofReal_mul, Real.mul_self_sqrt hdpos.le]
  · rintro ⟨v, hv, rfl⟩
    refine ⟨posSemidef_vecMulVec_self_star v, ?_, ?_⟩
    · intro h0
      apply hv
      funext i
      have := congrFun (congrFun h0 i) i
      simp only [vecMulVec_apply, Pi.star_apply, RCLike.star_def, Complex.mul_conj,
        Matrix.zero_apply, Complex.ofReal_eq_zero, normSq_eq_zero] at this
      simpa using this
    · simp [det_fin_two, vecMulVec_apply]; ring


/-- C2.8 Boundary `= CP¹`: two null rays `[v v†]`, `[w w†]` (`v, w ≠ 0`) coincide iff
`v` and `w` span the same complex line, i.e. the same point of `CP¹`. -/
theorem cat_null_ray_CP1 (v w : Fin 2 → ℂ) (hv : v ≠ 0) :
    (∃ r : ℝ, 0 < r ∧ vecMulVec v (star v) = (r : ℂ) • vecMulVec w (star w)) ↔
      ∃ c : ℂ, c ≠ 0 ∧ v = c • w := by
  constructor
  · rintro ⟨r, hr, h⟩
    obtain ⟨k, hk⟩ := Function.ne_iff.mp hv
    have e : ∀ i j, v i * starRingEnd ℂ (v j) = (r : ℂ) * (w i * starRingEnd ℂ (w j)) := by
      intro i j
      have := congrFun (congrFun h i) j
      simpa [vecMulVec_apply] using this
    have hrC : (r : ℂ) ≠ 0 := by exact_mod_cast hr.ne'
    have hwk : w k ≠ 0 := by
      intro hw
      have := e k k
      rw [hw, zero_mul, mul_zero, Complex.mul_conj] at this
      exact hk (normSq_eq_zero.mp (by exact_mod_cast this))
    have hcwk : starRingEnd ℂ (w k) ≠ 0 := (map_ne_zero _).mpr hwk
    refine ⟨v k / w k, div_ne_zero hk hwk, ?_⟩
    funext j
    simp only [Pi.smul_apply, smul_eq_mul]
    have key : v j * w k = v k * w j := by
      apply mul_left_cancel₀ (mul_ne_zero hrC hcwk)
      linear_combination (v k) * e j k - (v j) * e k k
    field_simp
    linear_combination key
  · rintro ⟨c, hc, rfl⟩
    refine ⟨normSq c, normSq_pos.mpr hc, ?_⟩
    ext i j
    simp [vecMulVec_apply, Complex.normSq_eq_conj_mul_self]
    ring


/-! ## C2.9 The hyperbolic distance -/

theorem H3_coords {u : M2} (hu : u ∈ H3) :
    ∃ t x y z : ℝ, u = herm t x y z ∧ t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1 ∧ 0 < t := by
  obtain ⟨hH, hd, ht⟩ := hu
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm u hH
  refine ⟨t, x, y, z, rfl, ?_, ?_⟩
  · rw [det_herm] at hd; exact_mod_cast hd
  · rw [trace_herm, Complex.ofReal_re] at ht; linarith

/-- Reverse Cauchy–Schwarz on the hyperboloid, in coordinates. -/
theorem hyp_ineq (t x y z s a b c : ℝ) (ht : 0 < t) (hs : 0 < s)
    (h1 : t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 = 1) (h2 : s ^ 2 - a ^ 2 - b ^ 2 - c ^ 2 = 1) :
    1 ≤ t * s - x * a - y * b - z * c ∧
      (t * s - x * a - y * b - z * c = 1 → t = s ∧ x = a ∧ y = b ∧ z = c) := by
  set C := x * a + y * b + z * c with hC
  have key : (t * s) ^ 2 - (1 + C) ^ 2
      = ((x - a) ^ 2 + (y - b) ^ 2 + (z - c) ^ 2)
        + ((x * b - y * a) ^ 2 + (x * c - z * a) ^ 2 + (y * c - z * b) ^ 2) := by
    have : (t * s) ^ 2 = (1 + x ^ 2 + y ^ 2 + z ^ 2) * (1 + a ^ 2 + b ^ 2 + c ^ 2) := by
      rw [mul_pow]; congr 1 <;> linarith
    rw [this, hC]; ring
  have ht1 : 1 ≤ t := by nlinarith
  have hs1 : 1 ≤ s := by nlinarith
  have hts : 1 ≤ t * s := by nlinarith
  have hsq : (1 + C) ^ 2 ≤ (t * s) ^ 2 := by
    nlinarith [sq_nonneg (x - a), sq_nonneg (y - b), sq_nonneg (z - c), sq_nonneg (x * b - y * a),
      sq_nonneg (x * c - z * a), sq_nonneg (y * c - z * b)]
  have hge : 1 + C ≤ t * s := by
    rcases le_or_gt C 0 with hc | hc
    · linarith
    · nlinarith
  refine ⟨by linarith, fun heq => ?_⟩
  have hts' : t * s = 1 + C := by linarith
  rw [hts', sub_self] at key
  have q1 := sq_nonneg (x - a)
  have q2 := sq_nonneg (y - b)
  have q3 := sq_nonneg (z - c)
  have q4 := sq_nonneg (x * b - y * a)
  have q5 := sq_nonneg (x * c - z * a)
  have q6 := sq_nonneg (y * c - z * b)
  have hx : x = a := by
    have : (x - a) ^ 2 = 0 := by linarith
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
  have hy : y = b := by
    have : (y - b) ^ 2 = 0 := by linarith
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
  have hz : z = c := by
    have : (z - c) ^ 2 = 0 := by linarith
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
  subst hx hy hz
  refine ⟨?_, rfl, rfl, rfl⟩
  have : t ^ 2 = s ^ 2 := by linarith
  exact (pow_left_inj₀ ht.le hs.le two_ne_zero).mp this

/-- C2.9 For observers `u, w ∈ H³`: `⟨u,w⟩ ≥ 1`. -/
theorem cat_mink_H3_ge_one {u w : M2} (hu : u ∈ H3) (hw : w ∈ H3) : 1 ≤ mink u w := by
  obtain ⟨t, x, y, z, rfl, h1, ht⟩ := H3_coords hu
  obtain ⟨s, a, b, c, rfl, h2, hs⟩ := H3_coords hw
  rw [mink_herm]
  exact (hyp_ineq t x y z s a b c ht hs h1 h2).1

/-- C2.9 `⟨u,w⟩ = 1` iff `u = w`. -/
theorem cat_mink_H3_eq_one_iff {u w : M2} (hu : u ∈ H3) (hw : w ∈ H3) :
    mink u w = 1 ↔ u = w := by
  constructor
  · obtain ⟨t, x, y, z, rfl, h1, ht⟩ := H3_coords hu
    obtain ⟨s, a, b, c, rfl, h2, hs⟩ := H3_coords hw
    rw [mink_herm]
    intro h
    obtain ⟨rfl, rfl, rfl, rfl⟩ := (hyp_ineq t x y z s a b c ht hs h1 h2).2 h
    rfl
  · rintro rfl
    have := cat_mink_self u hu.1
    rw [hu.2.1] at this
    exact_mod_cast this

/-- The hyperbolic distance on `H³`: `cosh d(u,w) = ⟨u,w⟩`. -/
noncomputable def dH (u w : M2) : ℝ := Real.arcosh (mink u w)

/-- C2.9 `cosh d(u,w) = ⟨u,w⟩`. -/
theorem cat_cosh_dH {u w : M2} (hu : u ∈ H3) (hw : w ∈ H3) : Real.cosh (dH u w) = mink u w :=
  Real.cosh_arcosh (cat_mink_H3_ge_one hu hw)

/-- C2.9 `d(u,w) ≥ 0`. -/
theorem cat_dH_nonneg {u w : M2} (hu : u ∈ H3) (hw : w ∈ H3) : 0 ≤ dH u w :=
  Real.arcosh_nonneg (cat_mink_H3_ge_one hu hw)

/-- C2.9 `d(u,w) = 0` iff `u = w`. -/
theorem cat_dH_eq_zero_iff {u w : M2} (hu : u ∈ H3) (hw : w ∈ H3) : dH u w = 0 ↔ u = w := by
  rw [dH, Real.arcosh_eq_zero_iff (cat_mink_H3_ge_one hu hw), cat_mink_H3_eq_one_iff hu hw]

/-- C2.9 `d` is symmetric. -/
theorem cat_dH_symm (u w : M2) : dH u w = dH w u := by rw [dH, dH, cat_mink_symm]

/-- C2.9 `d` is `SL(2,ℂ)`-invariant. -/
theorem cat_dH_invariant (G : SL2) (u w : M2) :
    dH ((G : M2) * u * (G : M2)ᴴ) ((G : M2) * w * (G : M2)ᴴ) = dH u w := by
  rw [dH, dH, cat_mink_invariant]


/-! ## C2.10 Purity in `H³` -/

theorem one_mem_H3 : (1 : M2) ∈ H3 := H3one.2

/-- C2.10 helper: `⟨X/√det X, Y⟩ = ⟨X,Y⟩/√det X`. -/
theorem mink_klein (X Y : M2) : mink (klein X) Y = (Real.sqrt X.det.re)⁻¹ * mink X Y := by
  rw [klein, Complex.coe_smul, mink_smul_left]

/-- C2.10 helper: `t > |x|` puts `t + x·σ` in the open future cone. -/
theorem herm_mem_cone (t x y z : ℝ) (ht : 0 < t) (hD : 0 < t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) :
    herm t x y z ∈ Cone :=
  ⟨herm_isHermitian t x y z, by rw [det_herm, Complex.ofReal_re]; exact hD,
    by rw [trace_herm, Complex.ofReal_re]; linarith⟩

/-- The speed `v = |x|/t` of `X = t + x·σ` relative to the observer `1` (named `velCoord` to avoid clashing with `Galois.vel`). -/
noncomputable def velCoord (t x y z : ℝ) : ℝ := Real.sqrt (x ^ 2 + y ^ 2 + z ^ 2) / t

/-- C2.10 `⟨X̂, 1⟩ = γ = 1/√(1-v²)`. -/
theorem cat_purity_gamma (t x y z : ℝ) (ht : 0 < t) (hD : 0 < t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) :
    mink (klein (herm t x y z)) 1 = 1 / Real.sqrt (1 - velCoord t x y z ^ 2) := by
  have hv : 1 - velCoord t x y z ^ 2 = (t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) / t ^ 2 := by
    rw [velCoord, div_pow, Real.sq_sqrt (by positivity)]
    field_simp
    ring
  rw [mink_klein, det_herm, Complex.ofReal_re, ← herm_one, mink_herm, hv,
    Real.sqrt_div' _ (by positivity), Real.sqrt_sq ht.le]
  field_simp
  ring

/-- `γ = t / √(t² - |x|²)`. -/
theorem gamma_eq (t x y z : ℝ) :
    mink (klein (herm t x y z)) 1 = t / Real.sqrt (t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) := by
  rw [mink_klein, det_herm, Complex.ofReal_re, ← herm_one, mink_herm]
  ring

/-- C2.10 `v = tanh d(X̂, 1)`. -/
theorem cat_purity_tanh (t x y z : ℝ) (ht : 0 < t) (hD : 0 < t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) :
    velCoord t x y z = Real.tanh (dH (klein (herm t x y z)) 1) := by
  have hk := cat_klein_mem _ (herm_mem_cone t x y z ht hD)
  have hge := cat_mink_H3_ge_one hk one_mem_H3
  rw [dH, Real.tanh_arcosh hge, gamma_eq]
  set D := t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 with hDdef
  have hsD : 0 < Real.sqrt D := Real.sqrt_pos.mpr hD
  have h1 : (t / Real.sqrt D) ^ 2 - 1 = (x ^ 2 + y ^ 2 + z ^ 2) / D := by
    rw [div_pow, Real.sq_sqrt hD.le]
    field_simp
    rw [hDdef]; ring
  rw [h1, Real.sqrt_div' _ hD.le, velCoord]
  field_simp

/-- C2.10 `1 - tr ϱ̂² = ½ sech² d(X̂, 1)`. -/
theorem cat_purity_sech (t x y z : ℝ) (ht : 0 < t) (hD : 0 < t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) :
    1 - (rhohat (herm t x y z) * rhohat (herm t x y z)).trace
      = ((1 / 2 * (1 / Real.cosh (dH (klein (herm t x y z)) 1)) ^ 2 : ℝ) : ℂ) := by
  have hk := cat_klein_mem _ (herm_mem_cone t x y z ht hD)
  rw [cat_cosh_dH hk one_mem_H3, gamma_eq]
  have hr : rhohat (herm t x y z) = (((1 / (2 * t)) : ℝ) : ℂ) • herm t x y z := by
    rw [rhohat, trace_herm]; congr 1; push_cast; ring
  rw [hr, purity_velocity t x y z ht.ne']
  set D := t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 with hDdef
  have hsD : 0 < Real.sqrt D := Real.sqrt_pos.mpr hD
  rw [← Complex.ofReal_one, ← Complex.ofReal_sub]
  congr 1
  rw [div_pow, div_pow, Real.sq_sqrt hD.le]
  field_simp
  rw [hDdef]; ring


/-! ## C2.11 Concurrence relative to an observer -/

/-- `C_u X = √det X / ⟨X,u⟩`. -/
noncomputable def concU (u X : M2) : ℝ := Real.sqrt X.det.re / mink X u

/-- C2.11 `C_u X = sech d([X], u)` on the open cone. -/
theorem cat_concU_sech {u X : M2} (hu : u ∈ H3) (hX : X ∈ Cone) :
    concU u X = 1 / Real.cosh (dH (klein X) u) := by
  have hk := cat_klein_mem X hX
  rw [cat_cosh_dH hk hu, mink_klein, concU]
  have hs : 0 < Real.sqrt X.det.re := Real.sqrt_pos.mpr hX.2.1
  field_simp

/-- C2.11 `C` is natural on pairs: `C_{G u G†}(G X G†) = C_u X` for `G ∈ SL(2,ℂ)`. -/
theorem cat_concU_natural (G : SL2) (u X : M2) :
    concU ((G : M2) * u * (G : M2)ᴴ) ((G : M2) * X * (G : M2)ᴴ) = concU u X := by
  rw [concU, concU, det_congruence_SL _ _ G.det_coe, cat_mink_invariant]

/-- C2.11 At `u = 1` and `X = J J†`, `C = 2|det J| / tr(J J†)` (the concurrence
`CalChecks.Edge.conc`). -/
theorem cat_concU_closure (J : M2) :
    concU 1 (J * Jᴴ) = 2 * ‖J.det‖ / (J * Jᴴ).trace.re ∧ concU 1 (J * Jᴴ) = Edge.conc J := by
  have h : concU 1 (J * Jᴴ) = 2 * ‖J.det‖ / (J * Jᴴ).trace.re := by
    rw [concU, Edge.det_closure, Complex.ofReal_re, Real.sqrt_sq (norm_nonneg _)]
    have := cat_born_one (J * Jᴴ)
    rw [born] at this
    rw [this, div_div_eq_mul_div]
    ring
  exact ⟨h, h⟩

/-! ## C2.12 Boosts along a geodesic -/

/-- The boost `B_η = diag(e^{η/2}, e^{-η/2})`. -/
noncomputable def boost (η : ℝ) : M2 :=
  !![((Real.exp (η / 2) : ℝ) : ℂ), 0; 0, ((Real.exp (-(η / 2)) : ℝ) : ℂ)]

/-- C2.12 (EXISTING `CalChecks.Ent.boost_adds_rapidity`) collinear boosts add rapidities. -/
theorem cat_boost_adds_rapidity (ρ η ζ : ℝ) :
    (boost ζ).det = 1 ∧
    boost ζ * herm (ρ * Real.cosh η) 0 0 (ρ * Real.sinh η) * (boost ζ)ᴴ
      = herm (ρ * Real.cosh (η + ζ)) 0 0 (ρ * Real.sinh (η + ζ)) :=
  Ent.boost_adds_rapidity ρ η ζ

/-- C2.12 helper: `B_η B_η† = cosh η + sinh η σz`. -/
theorem boost_mul_conjTranspose (η : ℝ) :
    boost η * (boost η)ᴴ = herm (Real.cosh η) 0 0 (Real.sinh η) := by
  have := (cat_boost_adds_rapidity 1 0 η).2
  simpa [herm_one] using this

/-- C2.12 helper: `d(1, cosh η + sinh η σz) = |η|`. -/
theorem dH_one_herm_boost (η : ℝ) : dH 1 (herm (Real.cosh η) 0 0 (Real.sinh η)) = |η| := by
  rw [dH, ← herm_one, mink_herm, ← Real.cosh_abs η]
  simp only [mul_zero, zero_mul, sub_zero, one_mul]
  exact Real.arcosh_cosh (abs_nonneg η)

/-- C2.12 `d(1, B_η B_η†) = |η|`: the rapidity is geodesic length. -/
theorem cat_boost_distance (η : ℝ) : dH 1 (boost η * (boost η)ᴴ) = |η| := by
  rw [boost_mul_conjTranspose, dH_one_herm_boost]

/-- C2.12 Collinear rapidities add as distances: `d(1, B_ζ (B_η B_η†) B_ζ†) = |η + ζ|`. -/
theorem cat_boost_distance_add (η ζ : ℝ) :
    dH 1 (boost ζ * (boost η * (boost η)ᴴ) * (boost ζ)ᴴ) = |η + ζ| := by
  rw [boost_mul_conjTranspose]
  have := (cat_boost_adds_rapidity 1 η ζ).2
  simp only [one_mul] at this
  rw [this, dH_one_herm_boost]

/-! ## C2.13 Real channels, purity, projectors -/

/-- C2.13 (EXISTING `CalChecks.born_real_channels`) real channels give `J J† = (Σ r²) 1`. -/
theorem cat_born_real_channels (r : Fin 4 → ℝ) :
    carrier (fun a => (r a : ℂ)) * (carrier (fun a => (r a : ℂ)))ᴴ
      = ((r 0 ^ 2 + r 1 ^ 2 + r 2 ^ 2 + r 3 ^ 2 : ℝ) : ℂ) • (1 : M2) :=
  born_real_channels r

/-- C2.13 Real channels land on the observer ray: the Klein point of `J J†` is the observer
`1`, at distance `0`. -/
theorem cat_real_channels_observer (r : Fin 4 → ℝ)
    (hr : 0 < r 0 ^ 2 + r 1 ^ 2 + r 2 ^ 2 + r 3 ^ 2) :
    klein (carrier (fun a => (r a : ℂ)) * (carrier (fun a => (r a : ℂ)))ᴴ) = 1 ∧
      dH (klein (carrier (fun a => (r a : ℂ)) * (carrier (fun a => (r a : ℂ)))ᴴ)) 1 = 0 := by
  obtain ⟨hc, hk⟩ := cat_klein_H3 1 one_mem_H3
  have h : klein (carrier (fun a => (r a : ℂ)) * (carrier (fun a => (r a : ℂ)))ᴴ) = 1 := by
    rw [born_real_channels, cat_klein_dilation _ hr 1 hc, hk]
  exact ⟨h, by rw [h, cat_dH_eq_zero_iff one_mem_H3 one_mem_H3]⟩

/-- C2.13 (EXISTING `CalChecks.vsq_eq_one_iff`, `CalChecks.det_carrier`) the closure is pure
(`v = 1`) iff `det J = 0`. -/
theorem cat_pure_iff_det (Z : Fin 4 → ℂ)
    (hN : normSq (Z 0) + normSq (Z 1) + normSq (Z 2) + normSq (Z 3) ≠ 0) :
    vsq Z = 1 ↔ (carrier Z).det = 0 := by
  rw [det_carrier]; exact vsq_eq_one_iff Z hN

/-- C2.13 (EXISTING `CalChecks.born_singular_iff`) `det(J J†) = 0 ↔ Σ Z_a² = 0`. -/
theorem cat_born_singular_iff (Z : Fin 4 → ℂ) :
    (carrier Z * (carrier Z)ᴴ).det = 0 ↔ Z 0 ^ 2 + Z 1 ^ 2 + Z 2 ^ 2 + Z 3 ^ 2 = 0 :=
  born_singular_iff Z

/-- C2.13 `p = J/2 = (1 ± R)/2` is a dagger idempotent: `p = p† = p²`
(idempotence is the EXISTING `CalChecks.uniq_projector`). -/
theorem cat_dagger_projector (R : M2) (hH : Rᴴ = R) (hsq : R * R = 1) (s : ℝ) (hs : s * s = 1) :
    ((1 / 2 : ℂ) • (1 + (s : ℂ) • R))ᴴ = (1 / 2 : ℂ) • (1 + (s : ℂ) • R) ∧
      ((1 / 2 : ℂ) • (1 + (s : ℂ) • R)) * ((1 / 2 : ℂ) • (1 + (s : ℂ) • R))
        = (1 / 2 : ℂ) • (1 + (s : ℂ) • R) := by
  refine ⟨?_, uniq_projector R hsq s (by exact_mod_cast hs)⟩
  rw [conjTranspose_smul, conjTranspose_add, conjTranspose_one, conjTranspose_smul, hH]
  simp [Complex.conj_ofReal]

/-- C2.13 The projector `p = ½(1 ± R)` (with `R = n·σ`: Hermitian, `R² = 1`, `tr R = 0`) is a
sharp effect on the boundary `∂H³`: positive semidefinite, nonzero, with `det p = 0`. -/
theorem cat_dagger_projector_boundary (R : M2) (hH : Rᴴ = R) (hsq : R * R = 1)
    (htr : R.trace = 0) (s : ℝ) (hs : s * s = 1) :
    ((1 / 2 : ℂ) • (1 + (s : ℂ) • R)).PosSemidef ∧ (1 / 2 : ℂ) • (1 + (s : ℂ) • R) ≠ 0 ∧
      ((1 / 2 : ℂ) • (1 + (s : ℂ) • R)).det = 0 := by
  obtain ⟨hp, hpp⟩ := cat_dagger_projector R hH hsq s hs
  refine ⟨?_, ?_, ?_⟩
  · have : (1 / 2 : ℂ) • (1 + (s : ℂ) • R)
        = ((1 / 2 : ℂ) • (1 + (s : ℂ) • R))ᴴ * ((1 / 2 : ℂ) • (1 + (s : ℂ) • R)) := by
      rw [hp, hpp]
    rw [this]
    exact posSemidef_conjTranspose_mul_self _
  · intro h0
    have := congrArg Matrix.trace h0
    rw [trace_smul, trace_add, trace_smul, htr, trace_one] at this
    norm_num at this
  · have e := congrFun (congrFun hsq 0) 0
    simp [mul_apply, Fin.sum_univ_two] at e
    rw [trace_fin_two] at htr
    have hsC : (s : ℂ) * s = 1 := by exact_mod_cast hs
    simp [det_fin_two]
    linear_combination ((1 / 4 : ℂ) * (s : ℂ) + (1 / 4 : ℂ) * (s : ℂ) * (s : ℂ) * R 0 0) * htr
      - (1 / 4 : ℂ) * (s : ℂ) * (s : ℂ) * e - (1 / 4 : ℂ) * hsC

/-- C2.13 On the real subalgebra `ℍ ⊂ M₂(ℂ)` (real channels) the dagger and `adj` agree:
`J† = adj J`, so `J J† = J adj J = det J · 1`. -/
theorem cat_real_channels_dagger_adj (r : Fin 4 → ℝ) :
    (carrier (fun a => (r a : ℂ)))ᴴ = adjugate (carrier (fun a => (r a : ℂ))) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [carrier, e1, e2, e3, σx, σy, σz, adjugate_fin_two, conjTranspose_apply,
      Complex.ext_iff]

/-! ## C2.14 Clifford form -/

/-- C2.14 Transported by `cliffordEquiv`, `½ Re tr(X adj Y)` is the scalar part
`⟨X Ȳ⟩₀` of `X * cconj Y` (for all `X Y ∈ Cl(3,0)`). -/
theorem cat_mink_clifford (X Y : Cl3) :
    gradeZero (X * cconj Y) = algebraMap ℝ Cl3 (mink (cliffordEquiv X) (cliffordEquiv Y)) := by
  rw [gradeZero_eq, map_mul, dict_cconj]
  congr 1
  simp [mink, minkC]
  ring

/-- C2.14 On paravectors: `⟨X Ȳ⟩₀ = t t' - x x' - y y' - z z'`. -/
theorem cat_mink_clifford_pre (t x y z t' x' y' z' : ℝ) :
    gradeZero (pre t x y z * cconj (pre t' x' y' z'))
      = algebraMap ℝ Cl3 (t * t' - x * x' - y * y' - z * z') := by
  rw [cat_mink_clifford, cliffordEquiv_apply, cliffordEquiv_apply, F_pre, F_pre, mink_herm]

end CalChecks.Category

section AxiomCheck
open CalChecks.Category
#print axioms cat_minkC_real
#print axioms cat_mink_symm
#print axioms cat_mink_self
#print axioms cat_adj_contragredient
#print axioms cat_mink_invariant
#print axioms cat_mink_nondegenerate
#print axioms flatEquiv
#print axioms cat_H3_transitive
#print axioms cat_H3_stabilizer
#print axioms cat_born_natural
#print axioms cat_born_one
#print axioms cat_born_not_natural_state
#print axioms cat_effect_pairing
#print axioms cat_effect_sum_iff_unitary
#print axioms cat_def1_separates
#print axioms cat_def1_invariant_zero
#print axioms cat_def1_printed_false
#print axioms cat_klein_mem
#print axioms cat_klein_dilation
#print axioms cat_rhohat_dilation
#print axioms cat_klein_eq_iff
#print axioms cat_kleinQ_bijective
#print axioms cat_null_ray
#print axioms cat_null_ray_CP1
#print axioms cat_mink_H3_ge_one
#print axioms cat_mink_H3_eq_one_iff
#print axioms cat_cosh_dH
#print axioms cat_dH_eq_zero_iff
#print axioms cat_dH_invariant
#print axioms cat_purity_gamma
#print axioms cat_purity_tanh
#print axioms cat_purity_sech
#print axioms cat_concU_sech
#print axioms cat_concU_natural
#print axioms cat_concU_closure
#print axioms cat_boost_distance
#print axioms cat_boost_distance_add
#print axioms cat_boost_adds_rapidity
#print axioms cat_real_channels_observer
#print axioms cat_pure_iff_det
#print axioms cat_dagger_projector
#print axioms cat_dagger_projector_boundary
#print axioms cat_real_channels_dagger_adj
#print axioms cat_mink_clifford
#print axioms cat_mink_clifford_pre
end AxiomCheck
