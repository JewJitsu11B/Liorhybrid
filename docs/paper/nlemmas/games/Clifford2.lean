import Mathlib

/-!
# Proposition 7.3(b),(c): `Cl(3,0) ≅ M₂(ℂ) ≅ ℂ ⊗ ℍ` and the central pseudoscalar

Complements `Clifford.lean`, which treats the left-multiplication representation on `Λ(ℝ³)`.
Here everything is stated for the abstract algebra `CliffordAlgebra Q30`, where
`Q30 v = v₀² + v₁² + v₂²` (all generators square to `+1`, the paper's `Cl(3,0)`).

* `cl30Equiv : CliffordAlgebra Q30 ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ`, sending `e_k` to the Pauli
  matrix `σ_k`.
* `m2TensorEquiv : ℂ ⊗[ℝ] ℍ[ℝ] ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ`.
* `cl30_pseudo_mem_center`, `cl30_pseudo_sq`: `e₁e₂e₃` is central with square `−1`.
-/

open Matrix
open scoped Quaternion TensorProduct

namespace CliffordCube2

/-! ## Pauli matrices -/

/-- The Pauli matrices `σ₁, σ₂, σ₃`. -/
def σ : Fin 3 → Matrix (Fin 2) (Fin 2) ℂ :=
  ![!![0, 1; 1, 0], !![0, -Complex.I; Complex.I, 0], !![1, 0; 0, -1]]

theorem σ_anticomm (k l : Fin 3) :
    σ k * σ l + σ l * σ k = (if k = l then 2 * (1 : ℝ) else 0) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  fin_cases k <;> fin_cases l <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [σ] <;> norm_num

/-- `σ₁σ₂σ₃ = i·1`. -/
theorem σ_triple : σ 0 * σ 1 * σ 2 = Complex.I • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [σ, Matrix.mul_apply, Fin.sum_univ_two]

/-- Polarised Clifford identity for anticommuting generators indexed by a finite type. -/
theorem anticomm_sum {ι R A : Type*} [Fintype ι] [DecidableEq ι] [CommRing R] [Ring A]
    [Algebra R A] (g : ι → A) (μ : ι → R)
    (h : ∀ k l, g k * g l + g l * g k = (if k = l then 2 * μ k else 0) • 1) (x y : ι → R) :
    (∑ k, x k • g k) * (∑ l, y l • g l) + (∑ l, y l • g l) * (∑ k, x k • g k) =
      (2 * ∑ k, μ k * x k * y k) • (1 : A) := by
  have expand : ∀ a b : ι → R,
      (∑ k, a k • g k) * (∑ l, b l • g l) = ∑ k, ∑ l, (a k * b l) • (g k * g l) := by
    intro a b
    simp only [Finset.sum_mul, Finset.mul_sum, smul_mul_smul_comm]
    exact Finset.sum_comm
  have swap : (∑ l, y l • g l) * (∑ k, x k • g k) = ∑ k, ∑ l, (x k * y l) • (g l * g k) := by
    rw [expand y x, Finset.sum_comm]
    simp_rw [mul_comm (y _) (x _)]
  rw [expand x y, swap, ← Finset.sum_add_distrib]
  simp_rw [← Finset.sum_add_distrib, ← smul_add, h, smul_smul, mul_ite, mul_zero, ite_smul,
    zero_smul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, ← Finset.sum_smul, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun k _ => by ring

/-! ## `Cl(3,0) ≅ M₂(ℂ)` -/

/-- The positive-definite form `v₀² + v₁² + v₂²` on `ℝ³`. -/
noncomputable def Q30 : QuadraticForm ℝ (Fin 3 → ℝ) :=
  QuadraticMap.weightedSumSquares ℝ (fun _ : Fin 3 => (1 : ℝ))

/-- `v ↦ Σ v_k σ_k`. -/
noncomputable def pauliMap : (Fin 3 → ℝ) →ₗ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  ∑ k, (LinearMap.proj k).smulRight (σ k)

theorem pauliMap_apply (v : Fin 3 → ℝ) : pauliMap v = ∑ k, v k • σ k := by
  simp [pauliMap]

theorem pauliMap_sq (v : Fin 3 → ℝ) : pauliMap v * pauliMap v = algebraMap ℝ _ (Q30 v) := by
  have h := anticomm_sum σ (fun _ => (1 : ℝ)) σ_anticomm v v
  rw [← pauliMap_apply, ← two_mul] at h
  rw [Algebra.algebraMap_eq_smul_one, Q30, QuadraticMap.weightedSumSquares_apply]
  have h2 : (2 : ℝ) • (pauliMap v * pauliMap v) =
      (2 : ℝ) • ((∑ k, (1 : ℝ) • (v k * v k)) • (1 : Matrix (Fin 2) (Fin 2) ℂ)) := by
    rw [two_smul, ← two_mul, h, smul_smul]
    congr 1
    simp only [smul_eq_mul]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by ring
  exact smul_right_injective _ two_ne_zero h2

/-- The algebra map `Cl(3,0) → M₂(ℂ)`, `e_k ↦ σ_k`. -/
noncomputable def cl30Hom : CliffordAlgebra Q30 →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  CliffordAlgebra.lift Q30 ⟨pauliMap, pauliMap_sq⟩

/-- The generator `e_k = ι(δ_k)` of `Cl(3,0)`. -/
noncomputable def e (k : Fin 3) : CliffordAlgebra Q30 := CliffordAlgebra.ι Q30 (Pi.single k 1)

theorem cl30Hom_e (k : Fin 3) : cl30Hom (e k) = σ k := by
  rw [e, cl30Hom, CliffordAlgebra.lift_ι_apply]
  show pauliMap (Pi.single k 1) = _
  rw [pauliMap_apply, Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

/-- `e_k² = 1` in `Cl(3,0)`. -/
theorem e_sq (k : Fin 3) : e k * e k = 1 := by
  rw [e, CliffordAlgebra.ι_sq_scalar, Q30, QuadraticMap.weightedSumSquares_apply]
  rw [Finset.sum_eq_single k]
  · simp
  · intro b _ hb; simp [hb]
  · simp

theorem finrank_cl30 : Module.finrank ℝ (CliffordAlgebra Q30) = 8 := by
  simp [(CliffordAlgebra.equivExterior Q30).finrank_eq,
    Module.finrank_eq_card_basis (Pi.basisFun ℝ (Fin 3)).ExteriorAlgebra]

theorem finrank_m2 : Module.finrank ℝ (Matrix (Fin 2) (Fin 2) ℂ) = 8 := by
  rw [Module.finrank_matrix, Complex.finrank_real_complex]; simp

/-- The pseudoscalar `e₁e₂e₃` of `Cl(3,0)`. -/
noncomputable def pseudo : CliffordAlgebra Q30 := e 0 * e 1 * e 2

theorem cl30Hom_pseudo : cl30Hom pseudo = Complex.I • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  rw [pseudo, map_mul, map_mul, cl30Hom_e, cl30Hom_e, cl30Hom_e, σ_triple]

/-- Explicit preimage of a complex `2×2` matrix: `M = a₀ + a₁σ₁ + a₂σ₂ + a₃σ₃` with complex
`a_k`, and `i·1` is the image of the pseudoscalar. -/
noncomputable def pre (M : Matrix (Fin 2) (Fin 2) ℂ) : CliffordAlgebra Q30 :=
  let a0 := (M 0 0 + M 1 1) / 2
  let a1 := (M 0 1 + M 1 0) / 2
  let a2 := Complex.I * (M 0 1 - M 1 0) / 2
  let a3 := (M 0 0 - M 1 1) / 2
  a0.re • 1 + a0.im • pseudo + a1.re • e 0 + a1.im • (pseudo * e 0) +
    a2.re • e 1 + a2.im • (pseudo * e 1) + a3.re • e 2 + a3.im • (pseudo * e 2)

theorem cl30Hom_pre (M : Matrix (Fin 2) (Fin 2) ℂ) : cl30Hom (pre M) = M := by
  simp only [pre, map_add, map_smul, map_mul, map_one, cl30Hom_pseudo, cl30Hom_e]
  ext i j
  fin_cases i <;> fin_cases j <;>
    apply Complex.ext <;>
    simp [σ, Complex.real_smul] <;> ring

theorem cl30Hom_surjective : Function.Surjective cl30Hom := fun M => ⟨pre M, cl30Hom_pre M⟩

/-- Prop 7.3(b): `Cl(3,0) → M₂(ℂ)`, `e_k ↦ σ_k`, is bijective (surjective, and both sides have
real dimension 8). -/
theorem prop73b_cl30Hom_bijective : Function.Bijective cl30Hom := by
  refine ⟨?_, cl30Hom_surjective⟩
  have : FiniteDimensional ℝ (CliffordAlgebra Q30) :=
    Module.finite_of_finrank_eq_succ finrank_cl30
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (f := cl30Hom.toLinearMap) (by rw [finrank_cl30, finrank_m2])).mpr cl30Hom_surjective

/-- Prop 7.3(b): `Cl(3,0) ≅ M₂(ℂ)` as `ℝ`-algebras. -/
noncomputable def cl30Equiv : CliffordAlgebra Q30 ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  AlgEquiv.ofBijective cl30Hom prop73b_cl30Hom_bijective

theorem cl30Equiv_e (k : Fin 3) : cl30Equiv (e k) = σ k := cl30Hom_e k

/-! ## `M₂(ℂ) ≅ ℂ ⊗_ℝ ℍ` -/

/-- Quaternion units in `M₂(ℂ)`: `i ↦ −iσ₁`, `j ↦ −iσ₂`, `k ↦ −iσ₃`. -/
def qBasis : QuaternionAlgebra.Basis (Matrix (Fin 2) (Fin 2) ℂ) (-1 : ℝ) 0 (-1) where
  i := !![0, -Complex.I; -Complex.I, 0]
  j := !![0, -1; 1, 0]
  k := !![-Complex.I, 0; 0, Complex.I]
  i_mul_i := by
    ext a b; fin_cases a <;> fin_cases b <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  j_mul_j := by
    ext a b; fin_cases a <;> fin_cases b <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]
  i_mul_j := by
    ext a b; fin_cases a <;> fin_cases b <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  j_mul_i := by
    ext a b; fin_cases a <;> fin_cases b <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two]

/-- `ℍ → M₂(ℂ)`. -/
noncomputable def quatHom : ℍ[ℝ] →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ := qBasis.liftHom

/-- `ℂ → M₂(ℂ)`, scalars. -/
noncomputable def cplxHom : ℂ →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  (Algebra.ofId ℂ (Matrix (Fin 2) (Fin 2) ℂ)).restrictScalars ℝ

/-- `ℂ ⊗_ℝ ℍ → M₂(ℂ)`, `z ⊗ q ↦ z · q`. -/
noncomputable def tensorHom : ℂ ⊗[ℝ] ℍ[ℝ] →ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  Algebra.TensorProduct.lift cplxHom quatHom fun z q => by
    show Commute (algebraMap ℂ _ z) _
    exact Algebra.commutes z _

theorem tensorHom_tmul (z : ℂ) (q : ℍ[ℝ]) :
    tensorHom (z ⊗ₜ q) = z • quatHom q := by
  rw [tensorHom, Algebra.TensorProduct.lift_tmul]
  show algebraMap ℂ _ z * _ = _
  rw [Algebra.algebraMap_eq_smul_one, smul_one_mul]

/-- Explicit preimage: `M = a₀ + a₁σ₁ + a₂σ₂ + a₃σ₃ = a₀ ⊗ 1 + (i a₁) ⊗ i + (i a₂) ⊗ j + (i a₃) ⊗ k`. -/
noncomputable def preT (M : Matrix (Fin 2) (Fin 2) ℂ) : ℂ ⊗[ℝ] ℍ[ℝ] :=
  ((M 0 0 + M 1 1) / 2) ⊗ₜ (⟨1, 0, 0, 0⟩ : ℍ[ℝ]) +
    (Complex.I * ((M 0 1 + M 1 0) / 2)) ⊗ₜ (⟨0, 1, 0, 0⟩ : ℍ[ℝ]) +
    (Complex.I * (Complex.I * (M 0 1 - M 1 0) / 2)) ⊗ₜ (⟨0, 0, 1, 0⟩ : ℍ[ℝ]) +
    (Complex.I * ((M 0 0 - M 1 1) / 2)) ⊗ₜ (⟨0, 0, 0, 1⟩ : ℍ[ℝ])

theorem tensorHom_preT (M : Matrix (Fin 2) (Fin 2) ℂ) : tensorHom (preT M) = M := by
  simp only [preT, map_add, tensorHom_tmul, quatHom, QuaternionAlgebra.Basis.liftHom_apply,
    QuaternionAlgebra.Basis.lift, qBasis]
  ext i j
  fin_cases i <;> fin_cases j <;>
    apply Complex.ext <;>
    simp [Algebra.algebraMap_eq_smul_one] <;> ring

theorem finrank_cH : Module.finrank ℝ (ℂ ⊗[ℝ] ℍ[ℝ]) = 8 := by
  rw [Module.finrank_tensorProduct, Complex.finrank_real_complex, Quaternion.finrank_eq_four]

theorem tensorHom_bijective : Function.Bijective tensorHom := by
  have hs : Function.Surjective tensorHom := fun M => ⟨preT M, tensorHom_preT M⟩
  refine ⟨?_, hs⟩
  exact (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (f := tensorHom.toLinearMap) (by rw [finrank_cH, finrank_m2])).mpr hs

/-- Prop 7.3(b): `ℂ ⊗_ℝ ℍ ≅ M₂(ℂ)` as `ℝ`-algebras. -/
noncomputable def m2TensorEquiv : ℂ ⊗[ℝ] ℍ[ℝ] ≃ₐ[ℝ] Matrix (Fin 2) (Fin 2) ℂ :=
  AlgEquiv.ofBijective tensorHom tensorHom_bijective

/-- Prop 7.3(b): `Cl(3,0) ≅ M₂(ℂ) ≅ ℂ ⊗_ℝ ℍ`. -/
noncomputable def cl30TensorEquiv : CliffordAlgebra Q30 ≃ₐ[ℝ] ℂ ⊗[ℝ] ℍ[ℝ] :=
  cl30Equiv.trans m2TensorEquiv.symm

/-! ## Prop 7.3(c): the pseudoscalar is central in `Cl(3,0)` with square `−1` -/

/-- Prop 7.3(c): `I = e₁e₂e₃` lies in the center of `Cl(3,0)`. -/
theorem prop73c_pseudo_mem_center : pseudo ∈ Subalgebra.center ℝ (CliffordAlgebra Q30) := by
  rw [Subalgebra.mem_center_iff]
  intro x
  apply prop73b_cl30Hom_bijective.1
  rw [map_mul, map_mul, cl30Hom_pseudo, smul_one_mul, mul_smul_one]

/-- Prop 7.3(c): `I² = −1` in `Cl(3,0)`. -/
theorem prop73c_pseudo_sq : pseudo * pseudo = -1 := by
  apply prop73b_cl30Hom_bijective.1
  rw [map_mul, cl30Hom_pseudo, map_neg, map_one, smul_mul_smul_comm, one_mul,
    Complex.I_mul_I, neg_one_smul]

end CliffordCube2

#print axioms CliffordCube2.σ_anticomm
#print axioms CliffordCube2.e_sq
#print axioms CliffordCube2.cl30Hom_e
#print axioms CliffordCube2.finrank_cl30
#print axioms CliffordCube2.prop73b_cl30Hom_bijective
#print axioms CliffordCube2.cl30Equiv_e
#print axioms CliffordCube2.cl30Hom_pre
#print axioms CliffordCube2.tensorHom_preT
#print axioms CliffordCube2.finrank_cH
#print axioms CliffordCube2.tensorHom_bijective
#print axioms CliffordCube2.prop73c_pseudo_mem_center
#print axioms CliffordCube2.prop73c_pseudo_sq
