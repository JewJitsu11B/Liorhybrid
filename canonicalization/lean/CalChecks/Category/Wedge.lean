/-
Category edition, module M5: generator slice, wedge, three-way.

* C5.1  `cat_wedge_self`, `cat_wedge_anticomm`, `cat_wedge_traceless`, `cat_wedge_equivariant`,
        `cat_wedge_equivariant_inf` (Lie-algebra form, sympy W3)
* C5.2  `wedgeLin`, `cat_wedge_bijective`, `wedgeEquiv`, `cat_finrank_wedge_source`, `cat_finrank_sl2R`
* C5.3  `cat_wedge_det_gram` (W1), `cat_gram_killing`, `cat_gram_trace` (W2), `cat_wedge_equivariant_inf` (W3),
        `cat_wedge_timelike_boost`, `cat_wedge_spacelike_rotation`,
        `cat_wedge_root_real`, `cat_wedge_boostlike_of_pos` (W4, general)
* C5.4  `cat_su2_invariant_quadratic`, `Qt_mem`, `Qx_mem`, `cat_su2_invariantForms_eq_span`,
        `cat_su2_invariantForms_linIndep`, `cat_su2_invariantForms_finrank`
* C5.5  `cat_slice_form`, `cat_slice_perp_nonneg`, `cat_slice_perp_orth`, `cat_slice_rest`
* C5.6  `cat_det_I_smul`, `cat_killing_centre`, `cat_killingForm_centre`,
        `cat_invariant_form_unique`, `cat_killingForm_real_rotation`,
        `cat_killingForm_real_boost`, `cat_killingForm_real_orthogonal`,
        `cat_killingForm_real_signature`, `cat_killingForm_real_ad_invariant` (all EXISTING
        re-exports or one-line consequences of them)
-/
import Mathlib
import CalChecks.Naturality

open Matrix Complex
open scoped ComplexOrder

namespace CalChecks.Category

open CalChecks

attribute [local instance] LieRing.ofAssociativeRing LieAlgebra.ofAssociativeAlgebra

/-! ## Pairing and wedge -/

/-- Complex Minkowski pairing `½ tr(X adj Y)` (local copy for this module). -/
noncomputable def wPairC (X Y : M2) : ℂ := (1 / 2 : ℂ) * (X * adjugate Y).trace

/-- Minkowski form `⟨X,Y⟩ = ½ Re tr(X adj Y)`. -/
noncomputable def wPair (X Y : M2) : ℝ := (wPairC X Y).re

/-- The wedge `w U V = ¼ (U adj V - V adj U)`. -/
noncomputable def wedge (U V : M2) : M2 := (1 / 4 : ℂ) • (U * adjugate V - V * adjugate U)

/-- Gram matrix of `(U, V)` for the Minkowski form. -/
noncomputable def gram (U V : M2) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![wPair U U, wPair U V; wPair V U, wPair V V]

/-- Complex Gram matrix (used for the polynomial identity behind W1). -/
noncomputable def gramC (U V : M2) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![wPairC U U, wPairC U V; wPairC V U, wPairC V V]

/-- C5.3 helper: the complex pairing in Minkowski coordinates. -/
theorem wPairC_herm (t x y z t' x' y' z' : ℝ) :
    wPairC (herm t x y z) (herm t' x' y' z')
      = ((t * t' - x * x' - y * y' - z * z' : ℝ) : ℂ) := by
  rw [herm_eq, herm_eq]
  simp [wPairC, adjugate_fin_two, trace_fin_two]
  ring_nf
  simp [Complex.I_sq]
  ring

/-- C5.3 helper: `⟨X,Y⟩ = t t' - x x' - y y' - z z'`. -/
theorem wPair_herm (t x y z t' x' y' z' : ℝ) :
    wPair (herm t x y z) (herm t' x' y' z') = t * t' - x * x' - y * y' - z * z' := by
  rw [wPair, wPairC_herm, Complex.ofReal_re]

/-- On Hermitian matrices the complex pairing is real. -/
theorem wPairC_eq_wPair {X Y : M2} (hX : Xᴴ = X) (hY : Yᴴ = Y) :
    wPairC X Y = (wPair X Y : ℂ) := by
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX
  obtain ⟨t', x', y', z', rfl⟩ := exists_herm Y hY
  rw [wPair, wPairC_herm, Complex.ofReal_re]

/-! ## C5.1 -/

/-- C5.1 The wedge is alternating: `w U U = 0`. -/
theorem cat_wedge_self (U : M2) : wedge U U = 0 := by
  simp [wedge]

/-- C5.1 The wedge is antisymmetric: `w U V = - w V U`. -/
theorem cat_wedge_anticomm (U V : M2) : wedge U V = -wedge V U := by
  simp only [wedge, ← smul_neg, neg_sub]

/-- C5.1 The wedge is traceless (for all `U V`, Hermitian or not). -/
theorem cat_wedge_traceless (U V : M2) : (wedge U V).trace = 0 := by
  simp [wedge, adjugate_fin_two, trace_fin_two, mul_apply, Fin.sum_univ_two]
  ring

/-- C5.1 helper: contragredient identity for determinant-one `G`. -/
theorem wedge_adj_congr (G X : M2) (hG : G.det = 1) :
    adjugate (G * X * Gᴴ) = (Gᴴ)⁻¹ * adjugate X * G⁻¹ := by
  have hGh : (Gᴴ).det = 1 := by rw [det_conjTranspose, hG, star_one]
  rw [adjugate_mul_distrib, adjugate_mul_distrib, Matrix.inv_def G, Matrix.inv_def Gᴴ, hG, hGh]
  simp [Matrix.mul_assoc]

/-- C5.1 Equivariance for any determinant-one matrix. -/
theorem wedge_equivariant_aux (G U V : M2) (hG : G.det = 1) :
    wedge (G * U * Gᴴ) (G * V * Gᴴ) = G * wedge U V * G⁻¹ := by
  have hGh : IsUnit (Gᴴ).det := by
    rw [det_conjTranspose, hG, star_one]; exact isUnit_one
  have key : ∀ X Y : M2, G * X * Gᴴ * adjugate (G * Y * Gᴴ) = G * (X * adjugate Y) * G⁻¹ := by
    intro X Y
    rw [wedge_adj_congr _ _ hG]
    simp only [Matrix.mul_assoc]
    rw [mul_nonsing_inv_cancel_left _ _ hGh]
  unfold wedge
  rw [key, key, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul]

/-- C5.1 Equivariance: `w (G U G†) (G V G†) = G (w U V) G⁻¹` for every `G ∈ SL(2,ℂ)`
(and all `U V`). -/
theorem cat_wedge_equivariant (G : SL2) (U V : M2) :
    wedge ((G : M2) * U * (G : M2)ᴴ) ((G : M2) * V * (G : M2)ᴴ)
      = (G : M2) * wedge U V * (G : M2)⁻¹ :=
  wedge_equivariant_aux _ U V G.det_coe

/-- C5.1 / W3 Infinitesimal equivariance: for `B ∈ sl(2,ℂ)`, `δU = B U + U B†`,
`δV = B V + V B†` gives `δw = [B, w]`. -/
theorem cat_wedge_equivariant_inf (B U V : M2) (hB : B.trace = 0) :
    wedge (B * U + U * Bᴴ) V + wedge U (B * V + V * Bᴴ) = B * wedge U V - wedge U V * B := by
  have h11 : B 1 1 = -B 0 0 := by
    rw [trace_fin_two] at hB; linear_combination hB
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [wedge, adjugate_fin_two, mul_apply, Fin.sum_univ_two, conjTranspose_apply, h11] <;>
    ring

/-! ## C5.3 Gram determinant and Killing norm (W1–W4) -/

/-- Polynomial identity behind W1, valid for all `U V ∈ M₂(ℂ)`:
`det (w U V) = ¼ det (complex Gram)`. -/
theorem wedge_det_gramC (U V : M2) : (wedge U V).det = (1 / 4) * (gramC U V).det := by
  simp [wedge, gramC, wPairC, det_fin_two, adjugate_fin_two, trace_fin_two, mul_apply,
    Fin.sum_univ_two]
  ring

/-- C5.3 / W1 For Hermitian `U V`: `w U V` is traceless and `det (w U V) = ¼ det (Gram U V)`
(in particular `det (w U V)` is real). -/
theorem cat_wedge_det_gram {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) :
    (wedge U V).trace = 0 ∧ (wedge U V).det = (((gram U V).det / 4 : ℝ) : ℂ) := by
  refine ⟨cat_wedge_traceless U V, ?_⟩
  rw [wedge_det_gramC]
  simp only [gramC, gram, det_fin_two_of, wPairC_eq_wPair hU hU, wPairC_eq_wPair hU hV,
    wPairC_eq_wPair hV hU, wPairC_eq_wPair hV hV]
  push_cast
  ring

/-- C5.3 helper: the real Killing form of a traceless matrix: `κ(A,A) = -16 Re det A`. -/
theorem killingForm_real_traceless (A : M2) (hA : A.trace = 0) :
    killingForm ℝ M2 A A = -16 * A.det.re := by
  rw [killingForm_real, killingForm_gl2, trace_sq_fin_two, hA]
  simp
  ring

/-- C5.3 / W2 For Hermitian `U V` (Schild's integrand):
`-det (Gram U V) = ¼ κ(w U V, w U V)`, with `κ` Mathlib's Killing form of `gl(2,ℂ)` regarded
as a real Lie algebra (`= 8 Re tr(AB)` on `sl(2,ℂ)`). -/
theorem cat_gram_killing {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) :
    -(gram U V).det = (1 / 4) * killingForm ℝ M2 (wedge U V) (wedge U V) := by
  obtain ⟨h0, h1⟩ := cat_wedge_det_gram hU hV
  rw [killingForm_real_traceless _ h0, h1, Complex.ofReal_re]
  ring

/-- C5.3 / W2 equivalently `8 Re tr((w U V)²) = -4 det (Gram U V)`. -/
theorem cat_gram_trace {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) :
    8 * ((wedge U V * wedge U V).trace).re = -4 * (gram U V).det := by
  obtain ⟨h0, h1⟩ := cat_wedge_det_gram hU hV
  rw [trace_sq_fin_two, h0, h1]
  simp
  ring

/-- C5.3 / W4 A timelike plane (`e₀ ∧ e₁`) is boost-like: its wedge is Hermitian and
`-det h > 0`. -/
theorem cat_wedge_timelike_boost :
    (wedge (herm 1 0 0 0) (herm 0 1 0 0))ᴴ = wedge (herm 1 0 0 0) (herm 0 1 0 0) ∧
      0 < -(gram (herm 1 0 0 0) (herm 0 1 0 0)).det := by
  refine ⟨?_, ?_⟩
  · rw [herm_eq, herm_eq]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [wedge, adjugate_fin_two, conjTranspose_apply]
  · simp [gram, det_fin_two_of, wPair_herm]

/-- C5.3 / W4 A spacelike plane (`e₁ ∧ e₂`) is rotation-like: its wedge is anti-Hermitian and
`-det h < 0`. -/
theorem cat_wedge_spacelike_rotation :
    (wedge (herm 0 1 0 0) (herm 0 0 1 0))ᴴ = -wedge (herm 0 1 0 0) (herm 0 0 1 0) ∧
      -(gram (herm 0 1 0 0) (herm 0 0 1 0)).det < 0 := by
  refine ⟨?_, ?_⟩
  · rw [herm_eq, herm_eq]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [wedge, adjugate_fin_two, conjTranspose_apply] <;>
      ring
  · simp [gram, det_fin_two_of, wPair_herm]

/-! ## C5.6 Existing facts, re-exported -/

/-- C5.6 `det ∘ (i·) = - det` (EXISTING: `CalChecks.det_I_smul`). -/
theorem cat_det_I_smul (X : M2) : (I • X).det = -X.det := det_I_smul X

/-- C5.6 The Killing form kills the centre (EXISTING: `CalChecks.killing_centre`). -/
theorem cat_killing_centre (c : ℂ) (B : M2) :
    LinearMap.trace ℂ M2 (adM (c • (1 : M2)) ∘ₗ adM B) = 0 := killing_centre c B

/-- C5.6 The same for Mathlib's `killingForm` (from `killing_centre`, `ad_eq_adM`). -/
theorem cat_killingForm_centre (c : ℂ) (B : M2) : killingForm ℂ M2 (c • (1 : M2)) B = 0 := by
  rw [killingForm_apply_apply, ad_eq_adM, ad_eq_adM, killing_centre]

/-- C5.6 `Hom_{SU(2)}(Sym² 3, 1)` is one-dimensional: an `so(3)`-invariant bilinear form on
`ℝ³` is a multiple of the dot product (EXISTING: `CalChecks.invariant_form_unique`). -/
theorem cat_invariant_form_unique (B : Matrix (Fin 3) (Fin 3) ℝ)
    (h : ∀ x y z : Fin 3 → ℝ,
      (crossProduct x y) ⬝ᵥ (B *ᵥ z) + y ⬝ᵥ (B *ᵥ (crossProduct x z)) = 0) :
    B = B 0 0 • (1 : Matrix (Fin 3) (Fin 3) ℝ) := invariant_form_unique B h

/-- C5.6 Real Killing form on rotations (EXISTING: `CalChecks.killingForm_real_rotation`). -/
theorem cat_killingForm_real_rotation (y1 y2 y3 : ℝ) :
    killingForm ℝ M2 (gen 0 y1 y2 y3) (gen 0 y1 y2 y3) = -16 * (y1 ^ 2 + y2 ^ 2 + y3 ^ 2) :=
  killingForm_real_rotation y1 y2 y3

/-- C5.6 Real Killing form on boosts (EXISTING: `CalChecks.killingForm_real_boost`). -/
theorem cat_killingForm_real_boost (x y z : ℝ) :
    killingForm ℝ M2 (herm 0 x y z) (herm 0 x y z) = 16 * (x ^ 2 + y ^ 2 + z ^ 2) :=
  killingForm_real_boost x y z

/-- C5.6 Rotations ⟂ boosts (EXISTING: `CalChecks.killingForm_real_orthogonal`). -/
theorem cat_killingForm_real_orthogonal (y1 y2 y3 x y z : ℝ) :
    killingForm ℝ M2 (gen 0 y1 y2 y3) (herm 0 x y z) = 0 :=
  killingForm_real_orthogonal y1 y2 y3 x y z

/-- C5.6 Signature `(3,3)` of the real Killing form on `sl(2,ℂ) = su(2) ⊕ i su(2)`:
`κ(R + K, R + K) = 16 |x|² - 16 |y|²` for a rotation `R = gen 0 y` and a boost `K = herm 0 x`
(assembled from the three EXISTING theorems). -/
theorem cat_killingForm_real_signature (y1 y2 y3 x y z : ℝ) :
    killingForm ℝ M2 (gen 0 y1 y2 y3 + herm 0 x y z) (gen 0 y1 y2 y3 + herm 0 x y z)
      = 16 * (x ^ 2 + y ^ 2 + z ^ 2) - 16 * (y1 ^ 2 + y2 ^ 2 + y3 ^ 2) := by
  simp only [map_add, LinearMap.add_apply]
  rw [LieModule.traceForm_comm ℝ M2 M2 (herm 0 x y z) (gen 0 y1 y2 y3),
    killingForm_real_rotation, killingForm_real_boost, killingForm_real_orthogonal]
  ring

/-- C5.6 Ad-invariance of the real Killing form: `κ(G A G⁻¹, G B G⁻¹) = κ(A, B)`
(from EXISTING `CalChecks.killing_ad_invariant` and `killingForm_real`). -/
theorem cat_killingForm_real_ad_invariant (G Gi A B : M2) (h : Gi * G = 1) :
    killingForm ℝ M2 (G * A * Gi) (G * B * Gi) = killingForm ℝ M2 A B := by
  rw [killingForm_real, killingForm_real, killingForm_apply_apply, killingForm_apply_apply,
    ad_eq_adM, ad_eq_adM, ad_eq_adM, ad_eq_adM, killing_ad_invariant _ _ _ _ h]

/-! ## C5.5 Slice form for an observer -/

/-- Observers: the hyperboloid `H³ = {u Hermitian, det u = 1, tr u > 0}`. -/
def wH3 : Set M2 := {u | uᴴ = u ∧ u.det = 1 ∧ 0 < u.trace.re}

/-- The component of `X` orthogonal to the observer `u`: `X_⊥u = X - ⟨X,u⟩ u`. -/
noncomputable def perp (u X : M2) : M2 := X - ((wPair X u : ℝ) : ℂ) • u

/-- `|X_⊥u|² := -⟨X_⊥u, X_⊥u⟩`. -/
noncomputable def perpSq (u X : M2) : ℝ := -wPair (perp u X) (perp u X)

/-- C5.5 helper: `X - a u` in Minkowski coordinates. -/
theorem herm_sub_smul (t x y z a u0 u1 u2 u3 : ℝ) :
    herm t x y z - (a : ℂ) • herm u0 u1 u2 u3
      = herm (t - a * u0) (x - a * u1) (y - a * u2) (z - a * u3) := by
  rw [herm_eq, herm_eq, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

/-- Reverse Cauchy–Schwarz behind C5.5: in Minkowski coordinates, for a unit timelike
`u`, `⟨X,u⟩² ≥ ⟨X,X⟩`. -/
theorem rev_cauchy_schwarz (t x y z u0 u1 u2 u3 : ℝ)
    (hu : u0 ^ 2 - u1 ^ 2 - u2 ^ 2 - u3 ^ 2 = 1) :
    t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 ≤ (t * u0 - x * u1 - y * u2 - z * u3) ^ 2 := by
  set a := t * u0 - x * u1 - y * u2 - z * u3 with ha
  set D := u0 ^ 2 - u1 ^ 2 - u2 ^ 2 - u3 ^ 2 with hD
  have key : u0 ^ 2 * (a ^ 2 - (t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2) * D)
      = (a * u1 - D * x) ^ 2 + (a * u2 - D * y) ^ 2 + (a * u3 - D * z) ^ 2
        + D * ((u2 * z - u3 * y) ^ 2 + (u3 * x - u1 * z) ^ 2 + (u1 * y - u2 * x) ^ 2) := by
    rw [ha, hD]; ring
  rw [hu] at key
  have hu0 : 0 < u0 ^ 2 := by nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
  have hrhs : 0 ≤ (a * u1 - 1 * x) ^ 2 + (a * u2 - 1 * y) ^ 2 + (a * u3 - 1 * z) ^ 2
        + 1 * ((u2 * z - u3 * y) ^ 2 + (u3 * x - u1 * z) ^ 2 + (u1 * y - u2 * x) ^ 2) := by
    positivity
  rw [← key] at hrhs
  have := nonneg_of_mul_nonneg_right hrhs hu0
  linarith [this]

/-- C5.5 Slice form: for every observer `u ∈ H³` and Hermitian `X`,
`det X = ⟨X,u⟩² - |X_⊥u|²` with `X_⊥u = X - ⟨X,u⟩u` and `|X_⊥u|² = -⟨X_⊥u, X_⊥u⟩`. -/
theorem cat_slice_form {u X : M2} (hu : u ∈ wH3) (hX : Xᴴ = X) :
    X.det = ((wPair X u ^ 2 - perpSq u X : ℝ) : ℂ) := by
  obtain ⟨hu1, hu2, -⟩ := hu
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX
  obtain ⟨u0, u1, u2, u3, rfl⟩ := exists_herm u hu1
  rw [det_herm] at hu2 ⊢
  have hD : u0 ^ 2 - u1 ^ 2 - u2 ^ 2 - u3 ^ 2 = 1 := by exact_mod_cast hu2
  simp only [perpSq, perp, wPair_herm, herm_sub_smul]
  congr 1
  linear_combination (-(t * u0 - x * u1 - y * u2 - z * u3) ^ 2) * hD

/-- C5.5 `|X_⊥u|² ≥ 0`: the orthogonal complement of an observer is spacelike. -/
theorem cat_slice_perp_nonneg {u X : M2} (hu : u ∈ wH3) (hX : Xᴴ = X) : 0 ≤ perpSq u X := by
  obtain ⟨hu1, hu2, -⟩ := hu
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX
  obtain ⟨u0, u1, u2, u3, rfl⟩ := exists_herm u hu1
  rw [det_herm] at hu2
  have hD : u0 ^ 2 - u1 ^ 2 - u2 ^ 2 - u3 ^ 2 = 1 := by exact_mod_cast hu2
  have h := rev_cauchy_schwarz t x y z u0 u1 u2 u3 hD
  simp only [perpSq, perp, wPair_herm, herm_sub_smul]
  nlinarith [h, hD]

/-- C5.5 `X_⊥u` is orthogonal to `u`: `⟨X_⊥u, u⟩ = 0`. -/
theorem cat_slice_perp_orth {u X : M2} (hu : u ∈ wH3) (hX : Xᴴ = X) :
    wPair (perp u X) u = 0 := by
  obtain ⟨hu1, hu2, -⟩ := hu
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm X hX
  obtain ⟨u0, u1, u2, u3, rfl⟩ := exists_herm u hu1
  rw [det_herm] at hu2
  have hD : u0 ^ 2 - u1 ^ 2 - u2 ^ 2 - u3 ^ 2 = 1 := by exact_mod_cast hu2
  simp only [perp, wPair_herm, herm_sub_smul]
  linear_combination (-(t * u0 - x * u1 - y * u2 - z * u3)) * hD

/-- C5.5 At the rest observer `u = 1`: `⟨X,1⟩ = ½ tr X` (Born) and
`|X_⊥1|² = x² + y² + z²`, so `det X = t² - |x|²`. -/
theorem cat_slice_rest (t x y z : ℝ) :
    wPair (herm t x y z) 1 = t ∧ perpSq 1 (herm t x y z) = x ^ 2 + y ^ 2 + z ^ 2 := by
  have h1 : (1 : M2) = herm 1 0 0 0 := by
    rw [herm_eq]; ext i j; fin_cases i <;> fin_cases j <;> simp
  rw [h1]
  simp only [perpSq, perp, wPair_herm, herm_sub_smul]
  constructor <;> ring

/-! ## C5.2 The wedge is an isomorphism `Λ²_ℝ Herm ≅ sl(2,ℂ)_ℝ` -/

/-- The Hermitian slice as a real subspace of `M₂(ℂ)`. -/
def HermW : Submodule ℝ M2 where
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

/-- `sl(2,ℂ)` regarded as a real vector space: traceless `2×2` complex matrices. -/
def SlW : Submodule ℝ M2 where
  carrier := {A | A.trace = 0}
  add_mem' := by
    intro a b ha hb
    change a.trace = 0 at ha
    change b.trace = 0 at hb
    change (a + b).trace = 0
    rw [trace_add, ha, hb, add_zero]
  zero_mem' := by simp
  smul_mem' := by
    intro r X hX
    change X.trace = 0 at hX
    change (r • X).trace = 0
    rw [trace_smul, hX, smul_zero]

/-- Real coordinates on `Herm`. -/
noncomputable def hermEquiv : HermW ≃ₗ[ℝ] (Fin 4 → ℝ) where
  toFun X := ![(((X : M2) 0 0).re + ((X : M2) 1 1).re) / 2, ((X : M2) 1 0).re,
    ((X : M2) 1 0).im, (((X : M2) 0 0).re - ((X : M2) 1 1).re) / 2]
  invFun v := ⟨herm (v 0) (v 1) (v 2) (v 3), herm_isHermitian _ _ _ _⟩
  map_add' X Y := by
    funext i; fin_cases i <;> simp <;> ring
  map_smul' r X := by
    funext i; fin_cases i <;> simp <;> ring
  left_inv X := by
    obtain ⟨X, hX⟩ := X
    change Xᴴ = X at hX
    have h00 := congrFun (congrFun hX 0) 0
    have h01 := congrFun (congrFun hX 0) 1
    have h11 := congrFun (congrFun hX 1) 1
    simp only [conjTranspose_apply] at h00 h01 h11
    have a := congrArg Complex.im h00
    have b := congrArg Complex.im h11
    have c := congrArg Complex.re h01
    have d := congrArg Complex.im h01
    simp at a b c d
    apply Subtype.ext
    simp only
    rw [herm_eq]
    ext i j
    fin_cases i <;> fin_cases j <;> apply Complex.ext <;> simp <;> linarith
  right_inv v := by
    funext i
    fin_cases i <;> simp [herm_eq]

/-- Real coordinates on `sl(2,ℂ)`. -/
noncomputable def slEquiv : SlW ≃ₗ[ℝ] (Fin 6 → ℝ) where
  toFun A := ![((A : M2) 0 0).re, ((A : M2) 0 0).im, ((A : M2) 0 1).re, ((A : M2) 0 1).im,
    ((A : M2) 1 0).re, ((A : M2) 1 0).im]
  invFun v := ⟨!![⟨v 0, v 1⟩, ⟨v 2, v 3⟩; ⟨v 4, v 5⟩, -⟨v 0, v 1⟩], by
    change (!![(⟨v 0, v 1⟩ : ℂ), ⟨v 2, v 3⟩; ⟨v 4, v 5⟩, -⟨v 0, v 1⟩]).trace = 0
    simp [trace_fin_two]⟩
  map_add' X Y := by
    funext i; fin_cases i <;> simp
  map_smul' r X := by
    funext i; fin_cases i <;> simp
  left_inv A := by
    obtain ⟨A, hA⟩ := A
    change A.trace = 0 at hA
    rw [trace_fin_two] at hA
    have h11 : A 1 1 = -A 0 0 := by linear_combination hA
    apply Subtype.ext
    ext i j
    fin_cases i <;> fin_cases j <;> simp [h11]
  right_inv v := by
    funext i
    fin_cases i <;> simp

instance : Module.Finite ℝ HermW := Module.Finite.equiv hermEquiv.symm
instance : Module.Finite ℝ SlW := Module.Finite.equiv slEquiv.symm

/-- C5.2 helper: `dim Herm = 4`. -/
theorem finrank_HermW : Module.finrank ℝ HermW = 4 := by
  rw [hermEquiv.finrank_eq, Module.finrank_fin_fun]

/-- C5.2 `dim_ℝ sl(2,ℂ) = 6`. -/
theorem cat_finrank_sl2R : Module.finrank ℝ SlW = 6 := by
  rw [slEquiv.finrank_eq, Module.finrank_fin_fun]

/-- C5.2 `dim Λ² Herm = 6`. -/
theorem cat_finrank_wedge_source : Module.finrank ℝ (⋀[ℝ]^2 HermW) = 6 := by
  rw [exteriorPower.finrank_eq, finrank_HermW]
  rfl

/-- C5.2 helper: additivity of the wedge in the first slot. -/
theorem wedge_add_left (U U' V : M2) : wedge (U + U') V = wedge U V + wedge U' V := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [wedge, adjugate_fin_two, mul_apply, Fin.sum_univ_two] <;> ring

/-- C5.2 helper: real homogeneity of the wedge in the first slot. -/
theorem wedge_smul_left (r : ℝ) (U V : M2) : wedge (r • U) V = r • wedge U V := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [wedge, adjugate_fin_two, mul_apply, Fin.sum_univ_two] <;> ring

/-- C5.2 helper: additivity of the wedge in the second slot. -/
theorem wedge_add_right (U V V' : M2) : wedge U (V + V') = wedge U V + wedge U V' := by
  rw [cat_wedge_anticomm, wedge_add_left, cat_wedge_anticomm V U, cat_wedge_anticomm V' U]
  abel

/-- C5.2 helper: real homogeneity of the wedge in the second slot. -/
theorem wedge_smul_right (r : ℝ) (U V : M2) : wedge U (r • V) = r • wedge U V := by
  rw [cat_wedge_anticomm, wedge_smul_left, cat_wedge_anticomm V U, smul_neg, neg_neg]

/-- The wedge as a real alternating map `Herm × Herm → sl(2,ℂ)`. -/
noncomputable def wedgeAlt : HermW [⋀^Fin 2]→ₗ[ℝ] SlW where
  toFun v := ⟨wedge (v 0) (v 1), cat_wedge_traceless _ _⟩
  map_update_add' m i x y := by
    apply Subtype.ext
    fin_cases i
    · simp [wedge_add_left]
    · simp [wedge_add_right]
  map_update_smul' m i r x := by
    apply Subtype.ext
    fin_cases i
    · simp [wedge_smul_left]
    · simp [wedge_smul_right]
  map_eq_zero_of_eq' v i j hij hne := by
    apply Subtype.ext
    fin_cases i <;> fin_cases j
    · exact absurd rfl hne
    · simp only [Fin.zero_eta, Fin.isValue, Fin.mk_one] at hij ⊢
      simp [hij, cat_wedge_self]
    · simp only [Fin.zero_eta, Fin.isValue, Fin.mk_one] at hij ⊢
      simp [hij, cat_wedge_self]
    · exact absurd rfl hne

/-- C5.2 The induced linear map `Λ²_ℝ Herm → sl(2,ℂ)_ℝ`, `U ∧ V ↦ w U V`. -/
noncomputable def wedgeLin : ⋀[ℝ]^2 HermW →ₗ[ℝ] SlW :=
  exteriorPower.alternatingMapLinearEquiv wedgeAlt

/-- C5.2 helper: `wedgeLin (U ∧ V) = w U V`. -/
theorem wedgeLin_apply (U V : HermW) :
    ((wedgeLin (exteriorPower.ιMulti ℝ 2 ![U, V]) : SlW) : M2) = wedge U V := by
  simp [wedgeLin, exteriorPower.alternatingMapLinearEquiv_apply_ιMulti, wedgeAlt]

/-- Basis vector of `Herm` from Minkowski coordinates. -/
def hermW (t x y z : ℝ) : HermW := ⟨herm t x y z, herm_isHermitian t x y z⟩

/-- `U ∧ V` in `Λ² Herm`. -/
noncomputable abbrev ιw (U V : HermW) : ⋀[ℝ]^2 HermW := exteriorPower.ιMulti ℝ 2 ![U, V]

/-- C5.2 helper: every traceless matrix is a combination of wedges of the basis `1, σx, σy, σz`. -/
theorem wedgeLin_surjective : Function.Surjective wedgeLin := by
  intro A
  obtain ⟨A, hA⟩ := A
  change A.trace = 0 at hA
  rw [trace_fin_two] at hA
  have h11 : A 1 1 = -A 0 0 := by linear_combination hA
  let E0 := hermW 1 0 0 0
  let E1 := hermW 0 1 0 0
  let E2 := hermW 0 0 1 0
  let E3 := hermW 0 0 0 1
  set a := A 0 0
  set b := A 0 1
  set c := A 1 0
  refine ⟨(-(b.re + c.re)) • ιw E0 E1 + (-(c.im - b.im)) • ιw E0 E2 + (-2 * a.re) • ιw E0 E3
      + (-2 * a.im) • ιw E1 E2 + (-(b.im + c.im)) • ιw E2 E3 + (b.re - c.re) • ιw E1 E3, ?_⟩
  apply Subtype.ext
  simp only [map_add, map_smul, Submodule.coe_add, Submodule.coe_smul, wedgeLin_apply]
  simp only [E0, E1, E2, E3, hermW, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [wedge, adjugate_fin_two, h11, a, b, c] <;> ring

/-- C5.2 The wedge `Λ²_ℝ Herm → sl(2,ℂ)_ℝ` is bijective (an isomorphism of 6-dimensional
real vector spaces; equivariance is C5.1). -/
theorem cat_wedge_bijective : Function.Bijective wedgeLin := by
  have hs := wedgeLin_surjective
  refine ⟨?_, hs⟩
  rwa [LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (by rw [cat_finrank_wedge_source, cat_finrank_sl2R])]

/-- C5.2 The wedge as a linear equivalence `Λ²_ℝ Herm ≃ sl(2,ℂ)_ℝ`. -/
noncomputable def wedgeEquiv : ⋀[ℝ]^2 HermW ≃ₗ[ℝ] SlW :=
  LinearEquiv.ofBijective wedgeLin cat_wedge_bijective

/-! ## C5.4 SU(2)-invariant quadratic forms on Herm -/

/-- Conjugation `X ↦ U X U†` as a real-linear endomorphism of `Herm`. -/
def conjH (U : M2) : HermW →ₗ[ℝ] HermW where
  toFun X := ⟨U * (X : M2) * Uᴴ, congruence_herm U _ X.2⟩
  map_add' X Y := Subtype.ext (by simp [Matrix.mul_add, Matrix.add_mul])
  map_smul' r X := Subtype.ext (by simp)

/-- C5.4 helper: underlying matrix of the conjugated point. -/
@[simp] theorem conjH_coe (U : M2) (X : HermW) : ((conjH U X : HermW) : M2) = U * X * Uᴴ := rfl

/-- The real quadratic forms on `Herm` invariant under `SU(2)` conjugation. -/
def invariantForms : Submodule ℝ (QuadraticForm ℝ HermW) where
  carrier := {Q | ∀ U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ, ∀ X, Q (conjH U X) = Q X}
  add_mem' := by
    intro Q R hQ hR U hU X
    simp [hQ U hU X, hR U hU X]
  zero_mem' := by simp
  smul_mem' := by
    intro r Q hQ U hU X
    simp [hQ U hU X]

/-- Born coordinate `t = ½ tr X` as a linear functional on `Herm`. -/
noncomputable def tLin : HermW →ₗ[ℝ] ℝ where
  toFun X := ((X : M2).trace).re / 2
  map_add' X Y := by simp [trace_add]; ring
  map_smul' r X := by simp [trace_smul]; ring

/-- C5.4 helper: additivity of the pairing. -/
theorem wPair_add_left (X X' Y : M2) : wPair (X + X') Y = wPair X Y + wPair X' Y := by
  simp [wPair, wPairC, Matrix.add_mul, trace_add]; ring

/-- C5.4 helper: real homogeneity of the pairing. -/
theorem wPair_smul_left (r : ℝ) (X Y : M2) : wPair (r • X) Y = r * wPair X Y := by
  have h1 : (r • X) = (r : ℂ) • X := (Complex.coe_smul r X).symm
  unfold wPair wPairC
  rw [h1, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul, mul_left_comm, Complex.re_ofReal_mul]

/-- C5.4 helper: symmetry of the pairing. -/
theorem wPair_symm (X Y : M2) : wPair X Y = wPair Y X := by
  simp only [wPair, wPairC, adjugate_fin_two, trace_fin_two, mul_apply, Fin.sum_univ_two]
  congr 1
  simp
  ring

/-- The Minkowski form as a bilinear form on `Herm`. -/
noncomputable def wPairB : LinearMap.BilinForm ℝ HermW :=
  LinearMap.mk₂ ℝ (fun X Y => wPair X Y)
    (fun _ _ _ => wPair_add_left _ _ _) (fun r _ _ => wPair_smul_left r _ _)
    (fun X Y Y' => by simp only [Submodule.coe_add]
                      rw [wPair_symm, wPair_add_left, wPair_symm, wPair_symm Y'])
    (fun r X Y => by simp only [Submodule.coe_smul]
                     rw [wPair_symm, wPair_smul_left, wPair_symm, smul_eq_mul])

/-- The invariant `t²`. -/
noncomputable def Qt : QuadraticForm ℝ HermW := QuadraticMap.linMulLin tLin tLin

/-- The Lorentz form `det X = ⟨X,X⟩` as a quadratic form on `Herm`. -/
noncomputable def Qdet : QuadraticForm ℝ HermW := LinearMap.BilinMap.toQuadraticMap wPairB

/-- The invariant `|x|² = t² - det X`. -/
noncomputable def Qx : QuadraticForm ℝ HermW := Qt - Qdet

/-- C5.4 helper: `t²` in coordinates. -/
theorem Qt_hermW (t x y z : ℝ) : Qt (hermW t x y z) = t ^ 2 := by
  simp [Qt, QuadraticMap.linMulLin_apply, tLin, hermW, herm_eq, trace_fin_two]
  ring

/-- C5.4 helper: `|x|²` in coordinates. -/
theorem Qx_hermW (t x y z : ℝ) : Qx (hermW t x y z) = x ^ 2 + y ^ 2 + z ^ 2 := by
  show Qt (hermW t x y z) - Qdet (hermW t x y z) = _
  rw [Qt_hermW]
  simp only [Qdet, LinearMap.BilinMap.toQuadraticMap_apply, wPairB, LinearMap.mk₂_apply, hermW,
    wPair_herm]
  ring

/-- C5.4 helper: coordinates expansion in the basis `1, σx, σy, σz`. -/
theorem hermW_decomp (t x y z : ℝ) :
    hermW t x y z = t • hermW 1 0 0 0 + x • hermW 0 1 0 0 + y • hermW 0 0 1 0
      + z • hermW 0 0 0 1 := by
  apply Subtype.ext
  simp only [hermW, Submodule.coe_add, Submodule.coe_smul, herm_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;> simp <;> try ring

/-- C5.4 helper: every point of `Herm` has Minkowski coordinates. -/
theorem exists_hermW (X : HermW) : ∃ t x y z : ℝ, X = hermW t x y z := by
  obtain ⟨t, x, y, z, h⟩ := exists_herm X.1 X.2
  exact ⟨t, x, y, z, Subtype.ext h.symm⟩

/-- `diag(i, -i) ∈ SU(2)`: the half turn about the 3-axis. -/
def U3 : M2 := !![I, 0; 0, -I]
/-- `iσx ∈ SU(2)`: the half turn about the 1-axis. -/
def U1 : M2 := !![0, I; I, 0]
/-- `½(1 + i(σx+σy+σz)) ∈ SU(2)`: the third turn permuting the axes. -/
noncomputable def Uc : M2 := !![⟨1 / 2, 1 / 2⟩, ⟨1 / 2, 1 / 2⟩; ⟨-1 / 2, 1 / 2⟩, ⟨1 / 2, -1 / 2⟩]

/-- C5.4 helper: `diag(i,-i) ∈ SU(2)`. -/
theorem U3_mem : U3 ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ := by
  rw [Matrix.mem_specialUnitaryGroup_iff, Matrix.mem_unitaryGroup_iff]
  refine ⟨?_, by simp [U3, det_fin_two]⟩
  ext i j
  fin_cases i <;> fin_cases j <;> simp [U3, mul_apply, Fin.sum_univ_two, star_apply]

/-- C5.4 helper: `iσx ∈ SU(2)`. -/
theorem U1_mem : U1 ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ := by
  rw [Matrix.mem_specialUnitaryGroup_iff, Matrix.mem_unitaryGroup_iff]
  refine ⟨?_, by simp [U1, det_fin_two]⟩
  ext i j
  fin_cases i <;> fin_cases j <;> simp [U1, mul_apply, Fin.sum_univ_two, star_apply]

/-- C5.4 helper: `½(1 + i(σx+σy+σz)) ∈ SU(2)`. -/
theorem Uc_mem : Uc ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ := by
  rw [Matrix.mem_specialUnitaryGroup_iff, Matrix.mem_unitaryGroup_iff]
  refine ⟨?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
      simp [Uc, mul_apply, Fin.sum_univ_two, star_apply] <;> norm_num
  · apply Complex.ext <;> simp [Uc, det_fin_two] <;> norm_num

/-- C5.4 helper: the half turn about the 3-axis. -/
theorem conj_U3 (t x y z : ℝ) : conjH U3 (hermW t x y z) = hermW t (-x) (-y) z := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, herm_eq, U3]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply]

/-- C5.4 helper: the half turn about the 1-axis. -/
theorem conj_U1 (t x y z : ℝ) : conjH U1 (hermW t x y z) = hermW t x (-y) (-z) := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, herm_eq, U1]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;> try ring

/-- C5.4 helper: the third turn cycling the axes. -/
theorem conj_Uc (t x y z : ℝ) : conjH Uc (hermW t x y z) = hermW t y z x := by
  apply Subtype.ext
  simp only [conjH_coe, hermW, herm_eq, Uc]
  ext i j
  fin_cases i <;> fin_cases j <;> apply Complex.ext <;>
    simp [mul_apply, Fin.sum_univ_two, conjTranspose_apply] <;> ring

/-- Basis `1, σx, σy, σz` of `Herm`. -/
def he0 : HermW := hermW 1 0 0 0
/-- `σx`. -/
def he1 : HermW := hermW 0 1 0 0
/-- `σy`. -/
def he2 : HermW := hermW 0 0 1 0
/-- `σz`. -/
def he3 : HermW := hermW 0 0 0 1

/-- C5.4 helper: expansion in the named basis. -/
theorem hermW_decomp' (t x y z : ℝ) :
    hermW t x y z = t • he0 + x • he1 + y • he2 + z • he3 := hermW_decomp t x y z

/-- C5.4 Every `SU(2)`-invariant real quadratic form on `Herm` is a combination of
`t²` and `|x|²`: `Q = Q(1) t² + Q(σx) |x|²`. -/
theorem cat_su2_invariant_quadratic (Q : QuadraticForm ℝ HermW)
    (hQ : ∀ U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ, ∀ X, Q (conjH U X) = Q X) :
    Q = Q he0 • Qt + Q he1 • Qx := by
  set B := QuadraticMap.associatedHom ℝ Q with hBdef
  have hB : ∀ U ∈ Matrix.specialUnitaryGroup (Fin 2) ℂ, ∀ X Y,
      B (conjH U X) (conjH U Y) = B X Y := by
    intro U hU X Y
    simp only [hBdef, QuadraticMap.associated_apply, ← map_add, hQ U hU]
  have hsym : ∀ X Y, B X Y = B Y X := fun X Y => QuadraticMap.associated_isSymm ℝ Q X Y
  have hQB : ∀ X, Q X = B X X := fun X => (QuadraticMap.associated_eq_self_apply ℝ Q X).symm
  have r01 := hB U3 U3_mem (hermW 1 0 0 0) (hermW 0 1 0 0)
  have r02 := hB U3 U3_mem (hermW 1 0 0 0) (hermW 0 0 1 0)
  have r03 := hB U1 U1_mem (hermW 1 0 0 0) (hermW 0 0 0 1)
  have r12 := hB U1 U1_mem (hermW 0 1 0 0) (hermW 0 0 1 0)
  have r13 := hB U3 U3_mem (hermW 0 1 0 0) (hermW 0 0 0 1)
  have r23 := hB U3 U3_mem (hermW 0 0 1 0) (hermW 0 0 0 1)
  have c1 := hB Uc Uc_mem (hermW 0 1 0 0) (hermW 0 1 0 0)
  have c2 := hB Uc Uc_mem (hermW 0 0 1 0) (hermW 0 0 1 0)
  simp only [conj_U3, conj_U1, conj_Uc] at r01 r02 r03 r12 r13 r23 c1 c2
  simp [hermW_decomp'] at r01 r02 r03 r12 r13 r23 c1 c2
  have e10 := hsym he1 he0
  have e20 := hsym he2 he0
  have e30 := hsym he3 he0
  have e21 := hsym he2 he1
  have e31 := hsym he3 he1
  have e32 := hsym he3 he2
  apply QuadraticMap.ext
  intro X
  obtain ⟨t, x, y, z, rfl⟩ := exists_hermW X
  rw [_root_.add_apply, _root_.smul_apply, _root_.smul_apply, Qt_hermW,
    Qx_hermW, hQB, hQB he0, hQB he1, hermW_decomp']
  simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
  have z01 : B he0 he1 = 0 := by linarith
  have z02 : B he0 he2 = 0 := by linarith
  have z03 : B he0 he3 = 0 := by linarith
  have z12 : B he1 he2 = 0 := by linarith
  have z13 : B he1 he3 = 0 := by linarith
  have z23 : B he2 he3 = 0 := by linarith
  rw [e10, e20, e30, e21, e31, e32, z01, z02, z03, z12, z13, z23, ← c2, c1]
  ring

/-- C5.4 helper: `½ tr(X adj X) = det X`. -/
theorem wPairC_self (X : M2) : wPairC X X = X.det := by
  simp [wPairC, adjugate_fin_two, trace_fin_two, mul_apply, det_fin_two]; ring

/-- C5.4 helper: `t² = (½ Re tr X)²`. -/
theorem Qt_apply (X : HermW) : Qt X = (((X : M2).trace).re / 2) ^ 2 := by
  simp [Qt, QuadraticMap.linMulLin_apply, tLin]; ring

/-- C5.4 helper: the Lorentz form is `Re det`. -/
theorem Qdet_apply (X : HermW) : Qdet X = ((X : M2).det).re := by
  simp [Qdet, LinearMap.BilinMap.toQuadraticMap_apply, wPairB, wPair, wPairC_self]

/-- C5.4 `t²` is `SU(2)`-invariant (indeed `U(2)`-invariant). -/
theorem Qt_mem : Qt ∈ invariantForms := by
  intro U hU X
  have hU' : star U * U = 1 :=
    Matrix.mem_unitaryGroup_iff'.mp (Matrix.mem_specialUnitaryGroup_iff.mp hU).1
  rw [Qt_apply, Qt_apply, conjH_coe, Matrix.trace_mul_cycle, ← Matrix.star_eq_conjTranspose, hU',
    Matrix.one_mul]

/-- C5.4 `det` is `SU(2)`-invariant. -/
theorem Qdet_mem : Qdet ∈ invariantForms := by
  intro U hU X
  rw [Qdet_apply, Qdet_apply, conjH_coe,
    det_congruence_SL _ _ (Matrix.mem_specialUnitaryGroup_iff.mp hU).2]

/-- C5.4 `|x|² = t² - det` is `SU(2)`-invariant. -/
theorem Qx_mem : Qx ∈ invariantForms := by
  intro U hU X
  show Qt (conjH U X) - Qdet (conjH U X) = Qt X - Qdet X
  rw [Qt_mem U hU X, Qdet_mem U hU X]

/-- C5.4 The `SU(2)`-invariant real quadratic forms on `Herm` are exactly the span of
`t²` and `|x|²`. -/
theorem cat_su2_invariantForms_eq_span :
    invariantForms = Submodule.span ℝ (Set.range ![Qt, Qx]) := by
  apply le_antisymm
  · intro Q hQ
    rw [cat_su2_invariant_quadratic Q hQ]
    exact add_mem (Submodule.smul_mem _ _ (Submodule.subset_span ⟨0, rfl⟩))
      (Submodule.smul_mem _ _ (Submodule.subset_span ⟨1, rfl⟩))
  · rw [Submodule.span_le]
    rintro _ ⟨i, rfl⟩
    fin_cases i
    · exact Qt_mem
    · exact Qx_mem

/-- C5.4 `t²` and `|x|²` are linearly independent. -/
theorem cat_su2_invariantForms_linIndep : LinearIndependent ℝ ![Qt, Qx] := by
  rw [LinearIndependent.pair_iffₛ]
  intro a b a' b' h
  have h0 := DFunLike.congr_fun h he0
  have h1 := DFunLike.congr_fun h he1
  simp only [_root_.add_apply, _root_.smul_apply, he0, he1, Qt_hermW, Qx_hermW,
    smul_eq_mul] at h0 h1
  constructor <;> nlinarith

/-- C5.4 The space of `SU(2)`-invariant real quadratic forms on `Herm` is 2-dimensional. -/
theorem cat_su2_invariantForms_finrank : Module.finrank ℝ invariantForms = 2 := by
  rw [cat_su2_invariantForms_eq_span, finrank_span_eq_card cat_su2_invariantForms_linIndep]
  simp


/-! ## C5.3 / W4 in general: the root of `-det h` is real exactly on boost-like planes -/

/-- C5.3 / W4 helper: right additivity of the pairing. -/
theorem wPair_add_right (X Y Y' : M2) : wPair X (Y + Y') = wPair X Y + wPair X Y' := by
  rw [wPair_symm, wPair_add_left, wPair_symm Y, wPair_symm Y']

/-- C5.3 / W4 helper: right real homogeneity of the pairing. -/
theorem wPair_smul_right (r : ℝ) (X Y : M2) : wPair X (r • Y) = r * wPair X Y := by
  rw [wPair_symm, wPair_smul_left, wPair_symm]

/-- C5.3 / W4 helper: the pairing on a combination `a U + b V`. -/
theorem wPair_comb (a b : ℝ) (U V : M2) :
    wPair (a • U + b • V) (a • U + b • V)
      = a ^ 2 * wPair U U + 2 * a * b * wPair U V + b ^ 2 * wPair V V := by
  simp only [wPair_add_left, wPair_add_right, wPair_smul_left, wPair_smul_right]
  rw [wPair_symm V U]
  ring

/-- C5.3 / W4 helper: real combinations of Hermitian matrices are Hermitian. -/
theorem herm_comb {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) (a b : ℝ) :
    (a • U + b • V)ᴴ = a • U + b • V := by
  rw [conjTranspose_add, conjTranspose_smul, conjTranspose_smul, hU, hV, star_trivial,
    star_trivial]

/-- C5.3 / W4 helper (reverse Cauchy–Schwarz, unnormalized): if `U` is timelike,
`⟨U,U⟩ > 0`, then `⟨U,U⟩⟨V,V⟩ ≤ ⟨U,V⟩²` for every Hermitian `V`. -/
theorem rev_cs_timelike {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V) (hpos : 0 < wPair U U) :
    wPair U U * wPair V V ≤ wPair U V ^ 2 := by
  obtain ⟨u0, u1, u2, u3, rfl⟩ := exists_herm U hU
  obtain ⟨t, x, y, z, rfl⟩ := exists_herm V hV
  simp only [wPair_herm] at hpos ⊢
  set D := u0 * u0 - u1 * u1 - u2 * u2 - u3 * u3 with hD
  set a := u0 * t - u1 * x - u2 * y - u3 * z with ha
  have key : u0 ^ 2 * (a ^ 2 - D * (t * t - x * x - y * y - z * z))
      = (a * u1 - D * x) ^ 2 + (a * u2 - D * y) ^ 2 + (a * u3 - D * z) ^ 2
        + D * ((u2 * z - u3 * y) ^ 2 + (u3 * x - u1 * z) ^ 2 + (u1 * y - u2 * x) ^ 2) := by
    rw [ha, hD]; ring
  have hu0 : 0 < u0 ^ 2 := by nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
  have hrhs : 0 ≤ (a * u1 - D * x) ^ 2 + (a * u2 - D * y) ^ 2 + (a * u3 - D * z) ^ 2
        + D * ((u2 * z - u3 * y) ^ 2 + (u3 * x - u1 * z) ^ 2 + (u1 * y - u2 * x) ^ 2) :=
    add_nonneg (by positivity) (mul_nonneg hpos.le (by positivity))
  rw [← key] at hrhs
  have := nonneg_of_mul_nonneg_right hrhs hu0
  linarith

/-- C5.3 helper: `det (Gram U V) = ⟨U,U⟩⟨V,V⟩ - ⟨U,V⟩²`. -/
theorem gram_det_eq (U V : M2) :
    (gram U V).det = wPair U U * wPair V V - wPair U V ^ 2 := by
  rw [gram, det_fin_two_of, wPair_symm V U]; ring

/-- C5.3 / W4 (general form): for all Hermitian `U V`, if the plane `span_ℝ{U,V}` contains a
timelike vector (a boost-like plane) then `-det h ≥ 0`, so Nambu–Goto's root `√(-det h)` is
real. -/
theorem cat_wedge_root_real {U V : M2} (hU : Uᴴ = U) (hV : Vᴴ = V)
    (h : ∃ a b : ℝ, 0 < wPair (a • U + b • V) (a • U + b • V)) :
    0 ≤ -(gram U V).det := by
  obtain ⟨a, b, hT⟩ := h
  set T := a • U + b • V with hTdef
  have hTH : Tᴴ = T := herm_comb hU hV a b
  have h1 := rev_cs_timelike hTH hV hT
  have h2 := rev_cs_timelike hTH hU hT
  have eTT := wPair_comb a b U V
  have eTV : wPair T V = a * wPair U V + b * wPair V V := by
    rw [hTdef, wPair_add_left, wPair_smul_left, wPair_smul_left]
  have eTU : wPair T U = a * wPair U U + b * wPair U V := by
    rw [hTdef, wPair_add_left, wPair_smul_left, wPair_smul_left, wPair_symm V U]
  rw [← hTdef] at eTT
  rw [eTT, eTV] at h1
  rw [eTT, eTU] at h2
  rw [eTT] at hT
  rw [gram_det_eq]
  -- h1 : a² (PR - S²) ≤ 0, h2 : b² (PR - S²) ≤ 0
  have k1 : a ^ 2 * (wPair U U * wPair V V - wPair U V ^ 2) ≤ 0 := by nlinarith [h1]
  have k2 : b ^ 2 * (wPair U U * wPair V V - wPair U V ^ 2) ≤ 0 := by nlinarith [h2]
  by_contra hneg
  push Not at hneg
  have hd : 0 < wPair U U * wPair V V - wPair U V ^ 2 := by linarith
  have ha : a ^ 2 ≤ 0 := by
    by_contra h'; push Not at h'; nlinarith [mul_pos h' hd]
  have hb : b ^ 2 ≤ 0 := by
    by_contra h'; push Not at h'; nlinarith [mul_pos h' hd]
  have ha0 : a = 0 := by nlinarith [sq_nonneg a]
  have hb0 : b = 0 := by nlinarith [sq_nonneg b]
  rw [ha0, hb0] at hT
  simp at hT

/-- C5.3 / W4 (general form, converse): for all Hermitian `U V`, if `-det h > 0` then the plane
`span_ℝ{U,V}` contains a timelike vector. Together with `cat_wedge_root_real`: `√(-det h)` is
real and nonzero only on boost-like planes, and on a plane with no timelike vector
(rotation-like) `-det h ≤ 0`. -/
theorem cat_wedge_boostlike_of_pos {U V : M2} (h : 0 < -(gram U V).det) :
    ∃ a b : ℝ, 0 < wPair (a • U + b • V) (a • U + b • V) := by
  rw [gram_det_eq] at h
  simp only [wPair_comb]
  set P := wPair U U
  set S := wPair U V
  set R := wPair V V
  rcases lt_trichotomy P 0 with hP | hP | hP
  · exact ⟨S, -P, by nlinarith⟩
  · rcases lt_trichotomy R 0 with hR | hR | hR
    · exact ⟨-R, S, by nlinarith⟩
    · refine ⟨S, 1, ?_⟩
      rw [hP, hR] at h ⊢
      nlinarith
    · exact ⟨0, 1, by nlinarith⟩
  · exact ⟨1, 0, by nlinarith⟩

/-! ## C5.6 completions -/

/-- C5.6 existence half of `Hom_{SU(2)}(Sym² 3, 1)`: the dot product (`B = 1`) is
`so(3)`-invariant. -/
theorem cat_invariant_form_one (x y z : Fin 3 → ℝ) :
    (crossProduct x y) ⬝ᵥ ((1 : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ z)
      + y ⬝ᵥ ((1 : Matrix (Fin 3) (Fin 3) ℝ) *ᵥ (crossProduct x z)) = 0 := by
  simp [one_mulVec, cross_apply, dotProduct, Fin.sum_univ_three]
  ring

/-- C5.6 `Hom_{SU(2)}(Sym² 3, 1)` is one-dimensional: a bilinear form `B` on `ℝ³` is
`so(3)`-invariant iff it is a real multiple of the (nonzero) dot product
(uniqueness is EXISTING `CalChecks.invariant_form_unique`). -/
theorem cat_invariant_forms_one_dim (B : Matrix (Fin 3) (Fin 3) ℝ) :
    (∀ x y z : Fin 3 → ℝ,
      (crossProduct x y) ⬝ᵥ (B *ᵥ z) + y ⬝ᵥ (B *ᵥ (crossProduct x z)) = 0)
      ↔ ∃ c : ℝ, B = c • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
  constructor
  · intro h
    exact ⟨B 0 0, invariant_form_unique B h⟩
  · rintro ⟨c, rfl⟩ x y z
    have := cat_invariant_form_one x y z
    simp only [smul_mulVec, dotProduct_smul, smul_eq_mul] at this ⊢
    rw [← mul_add, this, mul_zero]

/-- C5.6 helper: every traceless `A` splits as a rotation plus a boost,
`A = gen 0 y + herm 0 x` (`sl(2,ℂ)_ℝ = su(2) ⊕ i su(2)`). Re-export of `sl2_decomposition`
(Complete.lean). -/
theorem traceless_split (A : M2) (hA : A.trace = 0) :
    ∃ y1 y2 y3 x y z : ℝ, A = gen 0 y1 y2 y3 + herm 0 x y z := sl2_decomposition A hA

/-- C5.6 The real Killing form on `sl(2,ℂ)_ℝ` has signature `(3,3)`: every traceless `A`
is `R + K` with `κ(A,A) = 16 |x|² - 16 |y|²` (from EXISTING `killingForm_real_*`). -/
theorem cat_killingForm_real_signature_all (A : M2) (hA : A.trace = 0) :
    ∃ y1 y2 y3 x y z : ℝ, A = gen 0 y1 y2 y3 + herm 0 x y z ∧
      killingForm ℝ M2 A A = 16 * (x ^ 2 + y ^ 2 + z ^ 2) - 16 * (y1 ^ 2 + y2 ^ 2 + y3 ^ 2) := by
  obtain ⟨y1, y2, y3, x, y, z, rfl⟩ := traceless_split A hA
  exact ⟨y1, y2, y3, x, y, z, rfl, cat_killingForm_real_signature y1 y2 y3 x y z⟩

/-- C5.6 `det A = -(1/8) κ(A,A)` on `su(2)` (EXISTING: `CalChecks.det_su2_killing`). -/
theorem cat_det_su2_killing (y1 y2 y3 : ℝ) :
    (gen 0 y1 y2 y3).det
      = -(1 / 8) * LinearMap.trace ℂ M2 (adM (gen 0 y1 y2 y3) ∘ₗ adM (gen 0 y1 y2 y3)) :=
  det_su2_killing y1 y2 y3

#print axioms cat_wedge_self
#print axioms cat_wedge_anticomm
#print axioms cat_wedge_traceless
#print axioms cat_wedge_equivariant
#print axioms cat_wedge_equivariant_inf
#print axioms cat_wedge_bijective
#print axioms cat_finrank_wedge_source
#print axioms cat_finrank_sl2R
#print axioms cat_wedge_det_gram
#print axioms cat_gram_killing
#print axioms cat_gram_trace
#print axioms cat_wedge_timelike_boost
#print axioms cat_wedge_spacelike_rotation
#print axioms cat_su2_invariant_quadratic
#print axioms cat_su2_invariantForms_eq_span
#print axioms cat_su2_invariantForms_linIndep
#print axioms cat_su2_invariantForms_finrank
#print axioms cat_slice_form
#print axioms cat_slice_perp_nonneg
#print axioms cat_slice_perp_orth
#print axioms cat_slice_rest
#print axioms cat_det_I_smul
#print axioms cat_killing_centre
#print axioms cat_killingForm_centre
#print axioms cat_invariant_form_unique
#print axioms cat_killingForm_real_signature
#print axioms cat_killingForm_real_ad_invariant
#print axioms cat_wedge_root_real
#print axioms cat_wedge_boostlike_of_pos
#print axioms cat_invariant_forms_one_dim
#print axioms cat_killingForm_real_signature_all
#print axioms cat_det_su2_killing

end CalChecks.Category
